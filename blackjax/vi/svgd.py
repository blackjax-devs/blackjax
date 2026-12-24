import copy
import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax.flatten_util import ravel_pytree

from blackjax.base import SamplingAlgorithm
from blackjax.types import ArrayLikeTree, ArrayTree

__all__ = [
    "as_top_level_api",
    "init",
    "build_kernel",
    "rbf_kernel",
    "update_median_heuristic",
]


class SVGDState(NamedTuple):
    particles: ArrayLikeTree
    kernel_parameters: dict[str, ArrayTree]
    opt_state: Any


def init(
    initial_particles: ArrayLikeTree,
    kernel_parameters: dict[str, Any],
    optimizer: optax.GradientTransformation,
) -> SVGDState:
    """
    Initializes Stein Variational Gradient Descent Algorithm.

    Parameters
    ----------
    initial_particles
        Initial set of particles to start the optimization.
    kernel_parameters
        Arguments to the kernel function.
    optimizer
        Optax compatible optimizer, which conforms to the ``optax.GradientTransformation`` protocol.

    Returns
    -------
    Initial SVGDState with the given particles, kernel parameters, and optimizer state.
    """
    opt_state = optimizer.init(initial_particles)
    return SVGDState(initial_particles, kernel_parameters, opt_state)


def build_kernel(optimizer: optax.GradientTransformation):
    """Build a SVGD kernel.

    Parameters
    ----------
    optimizer
        Optax optimizer used to apply the functional gradient update.

    Returns
    -------
    A ``kernel(state, grad_logdensity_fn, kernel, **grad_params) -> SVGDState``
    function that performs one SVGD step.
    """

    def kernel(
        state: SVGDState,
        grad_logdensity_fn: Callable,
        kernel: Callable,
        **grad_params,
    ) -> SVGDState:
        """
        Performs one step of Stein Variational Gradient Descent.

        See Algorithm 1 of :cite:p:`liu2016stein`.

        Parameters
        ----------
        state
            SVGDState object containing information about previous iteration
        grad_logdensity_fn
            gradient, or an estimate, of the target log density function to samples approximately from
        kernel
            positive semi definite kernel
        **grad_params
            additional parameters for `grad_logdensity_fn` function, for instance a minibatch parameter
            on a gradient estimator.

        Returns
        -------
        SVGDState containing new particles, optimizer state and kernel parameters.
        """
        particles, kernel_params, opt_state = state
        kernel = functools.partial(kernel, **kernel_params)

        def phi_star_summand(particle, particle_):
            gradient = grad_logdensity_fn(particle, **grad_params)
            k, grad_k = jax.value_and_grad(kernel, argnums=0)(particle, particle_)
            return jax.tree.map(lambda g, gk: -(k * g) - gk, gradient, grad_k)

        functional_gradient = jax.vmap(
            lambda p_: jax.tree.map(
                lambda phi_star: phi_star.mean(axis=0),
                jax.vmap(lambda p: phi_star_summand(p, p_))(particles),
            )
        )(particles)

        updates, opt_state = optimizer.update(functional_gradient, opt_state, particles)
        particles = optax.apply_updates(particles, updates)

        return SVGDState(particles, kernel_params, opt_state)

    return kernel


def rbf_kernel(x, y, length_scale=1):
    """Radial basis function (RBF / squared-exponential) kernel.

    Parameters
    ----------
    x
        First particle (PyTree).
    y
        Second particle (PyTree).
    length_scale
        Bandwidth of the kernel. Larger values produce smoother kernels.

    Returns
    -------
    Scalar kernel evaluation ``exp(-||x - y||^2 / length_scale)``.
    """
    arg = ravel_pytree(jax.tree.map(lambda x, y: (x - y) ** 2, x, y))[0]
    return jnp.exp(-(1 / length_scale) * arg.sum())


def median_heuristic(kernel_parameters, particles):
    """Set RBF ``length_scale`` using the median pairwise distance heuristic.

    Parameters
    ----------
    kernel_parameters
        Dict of kernel parameters. A new dict is returned with an updated
        ``"length_scale"``; the input dict is unchanged.
    particles
        Current particle set (PyTree with leading particle dimension).

    Returns
    -------
    Updated ``kernel_parameters`` dict with ``length_scale`` set to
    ``median(pairwise_distances)^2 / log(n_particles)``.
    """
    particle_array = jax.vmap(lambda p: ravel_pytree(p)[0])(particles)
    n_particles = particle_array.shape[0]
    dtype = particle_array.dtype
    updated_kernel_parameters = copy.copy(kernel_parameters)

    fallback = jnp.asarray(kernel_parameters.get("length_scale", 1.0), dtype=dtype)
    fallback = jnp.where(
        jnp.isfinite(fallback) & (fallback > 0),
        fallback,
        jnp.asarray(1.0, dtype=dtype),
    )

    if n_particles < 2:
        updated_kernel_parameters["length_scale"] = fallback
        return updated_kernel_parameters

    def distance(x, y):
        return jnp.linalg.norm(jnp.atleast_1d(x - y))

    vmapped_distance = jax.vmap(jax.vmap(distance, (None, 0)), (0, None))
    A = vmapped_distance(particle_array, particle_array)  # Calculate distance matrix
    pairwise_distances = A[
        jnp.tril_indices(n_particles, k=-1)
    ]  # Take values below the main diagonal into a vector
    median = jnp.median(pairwise_distances)
    length_scale = (median**2) / jnp.log(n_particles)
    updated_kernel_parameters["length_scale"] = jnp.where(
        jnp.isfinite(length_scale) & (length_scale > 0), length_scale, fallback
    )
    return updated_kernel_parameters


def update_median_heuristic(state: SVGDState) -> SVGDState:
    """Median heuristic for setting the bandwidth of RBF kernels.

    A reasonable middle-ground for choosing the ``length_scale`` of the RBF
    kernel is to pick the empirical median of the squared distance between
    particles. This strategy is called the median heuristic.

    Parameters
    ----------
    state
        Current SVGDState whose particles are used to compute the heuristic.

    Returns
    -------
    Updated SVGDState with ``kernel_parameters["length_scale"]`` set via
    the median heuristic.
    """

    position, kernel_parameters, opt_state = state
    return SVGDState(position, median_heuristic(kernel_parameters, position), opt_state)


def as_top_level_api(
    grad_logdensity_fn: Callable,
    optimizer,
    kernel: Callable = rbf_kernel,
    update_kernel_parameters: Callable = update_median_heuristic,
):
    """Implements the (basic) user interface for the svgd algorithm :cite:p:`liu2016stein`.

    Parameters
    ----------
    grad_logdensity_fn
        gradient, or an estimate, of the target log density function to samples approximately from
    optimizer
        Optax compatible optimizer, which conforms to the `optax.GradientTransformation` protocol
    kernel
        positive semi definite kernel
    update_kernel_parameters
        function that updates the kernel parameters given the current state of the particles

    Returns
    -------
    A ``SamplingAlgorithm``.
    """

    kernel_ = build_kernel(optimizer)

    def init_fn(
        initial_position: ArrayLikeTree,
        kernel_parameters: dict[str, Any] | None = None,
    ):
        if kernel_parameters is None:
            kernel_parameters = {"length_scale": 1.0}
        return init(initial_position, kernel_parameters, optimizer)

    def step_fn(state, **grad_params):
        state = kernel_(state, grad_logdensity_fn, kernel, **grad_params)
        return update_kernel_parameters(state)

    return SamplingAlgorithm(init_fn, step_fn)  # type: ignore[arg-type]
