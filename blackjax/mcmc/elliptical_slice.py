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
"""Public API for the Elliptical Slice sampling Kernel"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from blackjax.base import SamplingAlgorithm, build_sampling_algorithm
from blackjax.types import Array, ArrayLikeTree, ArrayTree, Numeric, PRNGKey
from blackjax.util import generate_gaussian_noise

__all__ = [
    "EllipSliceState",
    "EllipSliceInfo",
    "init",
    "build_kernel",
    "as_top_level_api",
]


class EllipSliceState(NamedTuple):
    """State of the Elliptical Slice sampling algorithm.

    position
        Current position of the chain.
    logdensity
        Current value of the logdensity (evaluated at current position).

    """

    position: ArrayLikeTree
    logdensity: Array


class EllipSliceInfo(NamedTuple):
    r"""Additional information on the Elliptical Slice sampling chain.

    This additional information can be used for debugging or computing
    diagnostics.

    momentum
        The latent momentum variable returned at the end of the transition.
    theta
        A value between [-2\pi, 2\pi] identifying points in the ellipsis drawn
        from the positon and mommentum variables. This value indicates the theta
        value of the accepted proposal.
    subiter
        Number of sub iterations needed to accept a proposal. The more subiterations
        needed the less efficient the algorithm will be, and the more dependent the
        new value is likely to be to the previous value.

    """

    momentum: ArrayTree
    theta: Numeric
    subiter: int


def init(position: ArrayLikeTree, logdensity_fn: Callable):
    logdensity = logdensity_fn(position)
    return EllipSliceState(position, logdensity)


def build_kernel(cov_matrix: Array, mean: Array):
    """Build an Elliptical Slice sampling kernel :cite:p:`murray2010elliptical`.

    Parameters
    ----------
    cov_matrix
        The value of the covariance matrix of the gaussian prior distribution from
        the posterior we wish to sample.

    Returns
    -------
    A kernel that takes a rng_key and a Pytree that contains the current state
    of the chain and that returns a new state of the chain along with
    information about the transition.

    """
    ndim = jnp.ndim(cov_matrix)  # type: ignore[arg-type]

    if ndim == 1:  # diagonal covariance matrix
        cov_matrix_sqrt = jnp.sqrt(cov_matrix)

    elif ndim == 2:
        cov_matrix_sqrt = jax.lax.linalg.cholesky(cov_matrix)

    else:
        raise ValueError(
            "The mass matrix has the wrong number of dimensions:"
            f" expected 1 or 2, got {jnp.ndim(cov_matrix)}."  # type: ignore[arg-type]
        )

    def momentum_generator(rng_key, position):
        return generate_gaussian_noise(rng_key, position, mean, cov_matrix_sqrt)

    def kernel(
        rng_key: PRNGKey,
        state: EllipSliceState,
        logdensity_fn: Callable,
    ) -> tuple[EllipSliceState, EllipSliceInfo]:
        proposal_generator = elliptical_proposal(
            logdensity_fn, momentum_generator, mean
        )
        return proposal_generator(rng_key, state)

    return kernel


def as_top_level_api(
    loglikelihood_fn: Callable,
    *,
    mean: Array,
    cov: Array,
) -> SamplingAlgorithm:
    """Implements the (basic) user interface for the Elliptical Slice sampling kernel.

    Examples
    --------

    A new Elliptical Slice sampling kernel can be initialized and used with the following code:

    .. code::

        ellip_slice = blackjax.elliptical_slice(loglikelihood_fn, mean=mean, cov=cov)
        state = ellip_slice.init(position)
        new_state, info = ellip_slice.step(rng_key, state)

    We can JIT-compile the step function for better performance

    .. code::

        step = jax.jit(ellip_slice.step)
        new_state, info = step(rng_key, state)

    Parameters
    ----------
    loglikelihood_fn
        Only the log likelihood function from the posterior distributon we wish to sample.
    mean
        The mean of the gaussian prior distribution from the posterior we wish to sample.
    cov
        The covariance matrix of that prior distribution, or its diagonal.

    Returns
    -------
    A ``SamplingAlgorithm``.
    """
    kernel = build_kernel(cov, mean)
    return build_sampling_algorithm(kernel, init, loglikelihood_fn)


def elliptical_proposal(
    logdensity_fn: Callable,
    momentum_generator: Callable,
    mean: Array,
) -> Callable:
    """Build an Ellitpical slice sampling kernel.

    The algorithm samples a latent parameter, traces an ellipse connecting the
    initial position and the latent parameter and does slice sampling on this
    ellipse to output a new sample from the posterior distribution.

    Parameters
    ----------
    logdensity_fn
        A function that returns the log-likelihood at a given position.
    momentum_generator
        A function that generates a new latent momentum variable.

    Returns
    -------
    A kernel that takes a rng_key and a Pytree that contains the current state
    of the chain and that returns a new state of the chain along with
    information about the transition.

    """

    def generate(
        rng_key: PRNGKey, state: EllipSliceState
    ) -> tuple[EllipSliceState, EllipSliceInfo]:
        position, logdensity = state
        # Convert flat mean to pytree matching position structure
        flat_position, unravel_fn = ravel_pytree(position)
        mean_tree = unravel_fn(jnp.broadcast_to(jnp.asarray(mean), flat_position.shape))
        key_slice, key_momentum, key_uniform, key_theta = jax.random.split(rng_key, 4)
        # step 1: sample momentum
        momentum = momentum_generator(key_momentum, position)
        # step 2: get slice (y)
        dtype = jnp.result_type(logdensity)
        logy = logdensity - jax.random.exponential(key_uniform, dtype=dtype)
        # step 3: get theta (ellipsis move), set inital interval
        theta = 2 * jnp.pi * jax.random.uniform(key_theta, dtype=dtype)
        theta_min = theta - 2 * jnp.pi
        theta_max = theta
        # step 4: proposal
        p, m = ellipsis(position, momentum, theta, mean_tree)
        # step 5: acceptance
        logdensity = logdensity_fn(p)

        def slice_fn(vals):
            """Perform slice sampling around the ellipsis.

            Checks if the proposed position's likelihood is larger than the slice
            variable. Returns the position if True, shrinks the bracket for sampling
            `theta` and samples a new proposal if False.

            As the bracket `[theta_min, theta_max]` shrinks, the proposal gets closer
            to the original position, which has likelihood larger than the slice variable.
            It is guaranteed to stop in a finite number of iterations as long as the
            likelihood is continuous with respect to the parameter being sampled.

            """
            _, subiter, theta, theta_min, theta_max, *_ = vals
            thetak = jax.random.fold_in(key_slice, subiter)
            theta = jax.random.uniform(
                thetak, dtype=dtype, minval=theta_min, maxval=theta_max
            )
            p, m = ellipsis(position, momentum, theta, mean_tree)
            logdensity = logdensity_fn(p)
            theta_min = jnp.where(theta < 0, theta, theta_min)
            theta_max = jnp.where(theta > 0, theta, theta_max)
            subiter += 1
            return logdensity, subiter, theta, theta_min, theta_max, p, m

        # NaN fails every comparison, so test for it explicitly: such a proposal is
        # outside the slice. From a non-finite state the bracket may shrink to a
        # point that is never accepted, so there NaN still ends the loop.
        reject_nan = jnp.isfinite(state.logdensity)
        # A bracket this narrow has closed on the current position without accepting
        # anything, so end the loop. Either every proposal is NaN, e.g. because the
        # covariance is not positive definite, or rounding puts the log density
        # recomputed at the current position below the slice.
        min_width = jnp.finfo(dtype).eps ** 2

        def is_below_slice(logdensity):
            # A proposal on the slice is accepted: `logy` rounds to the current log
            # density when that is large, and nothing is above it at a maximum. A
            # point with zero density is never accepted.
            return (logdensity < logy) | (logdensity == -jnp.inf)

        def is_outside_slice(vals):
            logdensity, _, _, theta_min, theta_max, *_ = vals
            is_open = theta_max - theta_min > min_width
            is_rejected_nan = reject_nan & jnp.isnan(logdensity)
            return is_open & (is_below_slice(logdensity) | is_rejected_nan)

        logdensity, subiter, theta, *_, position, momentum = jax.lax.while_loop(
            is_outside_slice,
            slice_fn,
            (logdensity, 1, theta, theta_min, theta_max, p, m),
        )
        # The bracket closed on the current position: stay there.
        new_state = jax.tree.map(
            lambda current, new: jnp.where(is_below_slice(logdensity), current, new),
            state,
            EllipSliceState(position, logdensity),
        )
        return new_state, EllipSliceInfo(momentum, theta, subiter)

    return generate


def ellipsis(position, momentum, theta, mean):
    """Generate proposal from the ellipsis.

    Given a scalar theta indicating a point on the circumference of the ellipsis
    and the shared mean vector for both position and momentum variables,
    generate proposed position and momentum to later accept or reject
    depending on the slice variable.

    Parameters
    ----------
    position
        Current position (PyTree).
    momentum
        Latent momentum variable (PyTree matching position structure).
    theta
        Angle on the ellipse circumference.
    mean
        Shared mean (PyTree matching position structure).

    """
    cos_theta = jnp.cos(theta)
    sin_theta = jnp.sin(theta)
    # `theta` has the dtype of the log density, which may be wider.
    return (
        jax.tree.map(
            lambda p, m, mu: ((p - mu) * cos_theta + (m - mu) * sin_theta + mu).astype(
                m.dtype
            ),
            position,
            momentum,
            mean,
        ),
        jax.tree.map(
            lambda p, m, mu: ((m - mu) * cos_theta - (p - mu) * sin_theta + mu).astype(
                m.dtype
            ),
            position,
            momentum,
            mean,
        ),
    )
