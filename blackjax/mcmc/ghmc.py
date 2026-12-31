# Copyright 2020- The Blackjax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Public API for the Generalized (Non-reversible w/ persistent momentum) HMC Kernel"""

from collections.abc import Callable
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

import blackjax.mcmc.hmc as hmc
import blackjax.mcmc.integrators as integrators
import blackjax.mcmc.metrics as metrics
from blackjax.base import SamplingAlgorithm, build_sampling_algorithm
from blackjax.mcmc.proposal import nonreversible_slice_sampling
from blackjax.types import ArrayLikeTree, ArrayTree, Numeric, PRNGKey
from blackjax.util import generate_gaussian_noise

__all__ = ["GHMCState", "init", "build_kernel", "as_top_level_api"]


class GHMCState(NamedTuple):
    """State of the Generalized HMC algorithm.

    The Generalized HMC algorithm is persistent on its momentum, hence
    taking as input a position and momentum pair, updating and returning
    it for the next iteration. The algorithm also uses a persistent slice
    to perform a non-reversible Metropolis Hastings update, thus we also
    store the current slice variable and return its updated version after
    each iteration. To make computations more efficient, we also store
    the current logdensity as well as the current gradient of the
    logdensity.

    """

    position: ArrayTree
    momentum: ArrayTree
    logdensity: Numeric
    logdensity_grad: ArrayTree
    slice: Numeric


def init(
    position: ArrayLikeTree,
    logdensity_fn: Callable,
    rng_key: PRNGKey,
) -> GHMCState:
    logdensity, logdensity_grad = jax.value_and_grad(logdensity_fn)(position)

    key_momentum, key_slice = jax.random.split(rng_key)
    momentum = generate_gaussian_noise(key_momentum, position)
    slice = jax.random.uniform(key_slice, minval=-1.0, maxval=1.0)

    # position is stored unconverted, like hmc.HMCState: build_kernel below
    # re-feeds GHMCState.position straight into an IntegratorState.
    return GHMCState(
        cast(ArrayTree, position), momentum, logdensity, logdensity_grad, slice
    )


def _metric_from_momentum_inverse_scale(
    momentum_inverse_scale: ArrayLikeTree | metrics.MetricTypes,
    position: ArrayLikeTree | None = None,
) -> metrics.Metric:
    """Build the momentum ``Metric`` from ``momentum_inverse_scale``.

    Rich metrics (a ``Metric``, ``LowRankInverseMassMatrix``, a callable, or a
    dense ``(d, d)`` array) carry inverse-mass-matrix semantics and pass
    straight to ``default_metric`` -- like ``inverse_mass_matrix`` in hmc/nuts.
    The legacy scalar / 1-D / position-shaped-pytree form is a per-dimension
    inverse *scale* (used by MEADS): squared elementwise into an inverse
    variance first, preserved bit-for-bit. An array with the shape of an array
    ``position`` is such a scale, also when the position is a matrix.
    """
    x = momentum_inverse_scale
    if (
        isinstance(x, (metrics.Metric, metrics.LowRankInverseMassMatrix))
        or callable(x)
        # mypy cannot narrow a hasattr() check against ArrayLikeTree's
        # recursive Iterable/Mapping branches, so the runtime check below
        # is what actually rules out non-array pytrees here, not the type
        # system; the cast documents that once ndim is present, x is a rich
        # MetricTypes value (a dense array), not an arbitrary pytree.
        or (
            hasattr(x, "ndim")
            and cast(Any, x).ndim >= 2
            and cast(Any, x).shape != getattr(position, "shape", None)
        )
    ):
        return metrics.default_metric(cast(metrics.MetricTypes, x))
    return metrics.default_metric(ravel_pytree(x)[0] ** 2)


def build_kernel(
    noise_fn: Callable = lambda _: 0.0,
    divergence_threshold: float = 1000,
):
    """Build a Generalized HMC kernel.

    The Generalized HMC kernel performs a similar procedure to the standard HMC
    kernel with the difference of a persistent momentum variable and a non-reversible
    Metropolis-Hastings step instead of the standard Metropolis-Hastings acceptance
    step. This means that; apart from momentum and slice variables that are dependent
    on the previous momentum and slice variables, and a Metropolis-Hastings step
    performed (equivalently) as slice sampling; the standard HMC's implementation can
    be re-used to perform Generalized HMC sampling.

    Parameters
    ----------
    noise_fn
        A function that takes a PRNG key and returns a random value, added to
        the persistent slice variable at each step. By default it is always 0.
    divergence_threshold
        Value of the difference in energy above which we consider that the
        transition is divergent.

    Returns
    -------
    A kernel that takes a rng_key, a Pytree that contains the current state
    of the chain, and free parameters of the sampling mechanism; and that
    returns a new state of the chain along with information about the transition.

    """

    def kernel(
        rng_key: PRNGKey,
        state: GHMCState,
        logdensity_fn: Callable,
        step_size: float,
        momentum_inverse_scale: ArrayLikeTree | metrics.MetricTypes,
        alpha: float,
        delta: float,
    ) -> tuple[GHMCState, hmc.HMCInfo]:
        """Generate new sample with the Generalized HMC kernel.

        Parameters
        ----------
        rng_key
            JAX's pseudo random number generating key.
        state
            Current state of the chain.
        logdensity_fn
            (Unnormalized) Log density function being targeted.
        step_size
            Variable specifying the size of the integration step.
        momentum_inverse_scale
            Legacy usage: a Pytree with the same structure as the targeted
            position variable (or a scalar/1-D array) specifying the per
            dimension inverse *scale* applied to the persistent momentum
            variable prior to the integration step; it is squared elementwise
            to obtain the inverse mass matrix. To use a dense or low-rank
            metric (mirroring ``hmc``/``nuts``), pass a ``(d, d)`` array (the
            inverse mass matrix directly, no squaring), a
            :class:`~blackjax.mcmc.metrics.LowRankInverseMassMatrix`, a
            :class:`~blackjax.mcmc.metrics.Metric`, or a callable; these are
            forwarded to :func:`~blackjax.mcmc.metrics.default_metric`
            unchanged. An array with the same shape as the position is always a
            scale.
        alpha
            Variable specifying the degree of persistent momentum, complementary
            to independent new momentum.
        delta
            Fixed (non-random) amount of translation added at each new iteration
            to the slice variable for non-reversible slice sampling.

        """

        metric = _metric_from_momentum_inverse_scale(
            momentum_inverse_scale, state.position
        )

        symplectic_integrator = integrators.velocity_verlet(
            logdensity_fn, metric.kinetic_energy
        )
        proposal_generator = hmc.hmc_proposal(
            symplectic_integrator,
            metric.kinetic_energy,
            step_size,
            divergence_threshold=divergence_threshold,
            sample_proposal=nonreversible_slice_sampling,
        )

        key_momentum, key_noise = jax.random.split(rng_key)
        position, momentum, logdensity, logdensity_grad, slice = state
        # New momentum is persistent
        momentum = update_momentum(key_momentum, state, alpha, metric.sample_momentum)
        # Slice is non-reversible
        slice = ((slice + 1.0 + delta + noise_fn(key_noise)) % 2) - 1.0

        integrator_state = integrators.IntegratorState(
            position, momentum, logdensity, logdensity_grad
        )
        # Note that ghmc use nonreversible_slice_sampling, which overloads the pattern
        # of SampleProposal and do not actually return the acceptance rate.
        proposal, info, slice_next = proposal_generator(slice, integrator_state)
        proposal = hmc.flip_momentum(proposal)
        state = GHMCState(
            position=proposal.position,
            momentum=proposal.momentum,
            logdensity=proposal.logdensity,
            logdensity_grad=proposal.logdensity_grad,
            slice=slice_next,
        )

        return state, info

    return kernel


def update_momentum(rng_key, state, alpha, momentum_generator):
    """Persistent update of the momentum variable.

    Performs a persistent update of the momentum, taking as input the previous
    momentum, a random number generating key, the parameter alpha and the
    momentum generator function. Outputs
    an updated momentum that is a mixture of the previous momentum a new sample
    from a Gaussian density (dependent on alpha). The weights of the mixture of
    these two components are a function of alpha.

    """
    position, momentum, *_ = state

    momentum = jax.tree.map(
        lambda prev_momentum, shifted_momentum: (
            prev_momentum * jnp.sqrt(1.0 - alpha) + jnp.sqrt(alpha) * shifted_momentum
        ),
        momentum,
        momentum_generator(rng_key, position),
    )

    return momentum


def as_top_level_api(
    logdensity_fn: Callable,
    step_size: float,
    momentum_inverse_scale: ArrayLikeTree | metrics.MetricTypes,
    alpha: float,
    delta: float,
    *,
    divergence_threshold: int = 1000,
    noise_fn: Callable = lambda _: 0.0,
) -> SamplingAlgorithm:
    """Implements the (basic) user interface for the Generalized HMC kernel.

    The Generalized HMC kernel performs a similar procedure to the standard HMC
    kernel with the difference of a persistent momentum variable and a non-reversible
    Metropolis-Hastings step instead of the standard Metropolis-Hastings acceptance
    step.

    This means that the sampling of the momentum variable depends on the previous
    momentum, the rate of persistence depends on the alpha parameter, and that the
    Metropolis-Hastings accept/reject step is done through slice sampling with a
    non-reversible slice variable also dependent on the previous slice, the determinisitc
    transformation is defined by the delta parameter.

    The Generalized HMC does not have a trajectory length parameter, it always performs
    one iteration of the velocity verlet integrator with a given step size, making
    the algorithm a good candiate for running many chains in parallel.

    Examples
    --------

    A new Generalized HMC kernel can be initialized and used with the following code:

    .. code::

        ghmc_kernel = blackjax.ghmc(
            logdensity_fn, step_size, momentum_inverse_scale, alpha, delta
        )
        state = ghmc_kernel.init(position, rng_key)
        new_state, info = ghmc_kernel.step(rng_key, state)

    We can JIT-compile the step function for better performance

    .. code::

        step = jax.jit(ghmc_kernel.step)
        new_state, info = step(rng_key, state)

    Parameters
    ----------
    logdensity_fn
        The log-density function we wish to draw samples from.
    step_size
        The value to use for the step size in the velocity verlet integrator.
    momentum_inverse_scale
        Legacy usage: a Pytree with the same structure as the targeted
        position variable (or a scalar/1-D array) specifying the per
        dimension inverse *scale* applied to the persistent momentum
        variable prior to the integration step; it is squared elementwise
        to obtain the inverse mass matrix. To use a dense or low-rank
        metric (mirroring ``hmc``/``nuts``), pass a ``(d, d)`` array (the
        inverse mass matrix directly, no squaring), a
        :class:`~blackjax.mcmc.metrics.LowRankInverseMassMatrix`, a
        :class:`~blackjax.mcmc.metrics.Metric`, or a callable; these are
        forwarded to :func:`~blackjax.mcmc.metrics.default_metric`
        unchanged. An array with the same shape as the position is always a
        scale.
    alpha
        The value defining the persistence of the momentum variable.
    delta
        The value defining the deterministic translation of the slice variable.
    divergence_threshold
        The absolute value of the difference in energy between two states above
        which we say that the transition is divergent. The default value is
        commonly found in other libraries, and yet is arbitrary.
    noise_fn
        A function that takes a PRNG key and returns a random value, added to
        the persistent slice variable at each step. By default it is always 0.

    Returns
    -------
    A ``SamplingAlgorithm``.
    """

    kernel = build_kernel(noise_fn, divergence_threshold)
    # Build the metric once, not at every step. Only the position tells whether an
    # array with two or more dimensions is a scale, so `step` keeps the array too.
    shape: tuple[int, ...] = getattr(momentum_inverse_scale, "shape", ())
    metric = momentum_inverse_scale
    if len(shape) < 2 or (len(shape) == 2 and shape[0] == shape[1]):
        metric = _metric_from_momentum_inverse_scale(momentum_inverse_scale)

    def step_fn(rng_key: PRNGKey, state: GHMCState, logdensity_fn: Callable):
        is_scale = len(shape) >= 2 and shape == getattr(state.position, "shape", None)
        return kernel(
            rng_key,
            state,
            logdensity_fn,
            step_size,
            momentum_inverse_scale if is_scale else metric,
            alpha,
            delta,
        )

    return build_sampling_algorithm(
        step_fn, init, logdensity_fn, pass_rng_key_to_init=True
    )
