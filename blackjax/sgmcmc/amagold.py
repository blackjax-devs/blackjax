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
"""Amortized Metropolis adjustment for stochastic gradient MCMC."""

import math
import operator
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from blackjax.base import SamplingAlgorithm, build_sampling_algorithm
from blackjax.mcmc.proposal import safe_energy_diff, static_binomial_sampling
from blackjax.types import Array, ArrayLikeTree, ArrayTree, PRNGKey
from blackjax.util import generate_gaussian_noise

__all__ = ["AMAGOLDState", "AMAGOLDInfo", "init", "build_kernel", "as_top_level_api"]


class AMAGOLDState(NamedTuple):
    """State at a Metropolis correction boundary.

    position
        Current sample.
    logdensity
        Full-data log density at the current position.
    momentum
        Persistent momentum, or None when refreshed at every transition.
    """

    position: ArrayLikeTree
    logdensity: Array
    momentum: ArrayTree | None


class AMAGOLDInfo(NamedTuple):
    """Diagnostics for a whole trajectory.

    acceptance_rate
        Probability of accepting the trajectory.
    is_accepted
        Whether the trajectory was accepted.
    """

    acceptance_rate: Array
    is_accepted: Array


def _draw_momentum(key, position, variance):
    # A strongly typed variance must not promote the momentum across steps.
    dtype = jnp.result_type(*jax.tree.leaves(position))
    return generate_gaussian_noise(
        key, position, sigma=jnp.sqrt(variance).astype(dtype)
    )


def init(
    position: ArrayLikeTree,
    logdensity_fn: Callable,
    *,
    rng_key: PRNGKey | None = None,
    resample_momentum: bool = True,
    momentum_variance: float = 1.0,
) -> AMAGOLDState:
    """Cache the full log density and optionally draw persistent momentum.

    Pass an independent initialization key when resample_momentum is False.
    """
    momentum = None
    if not resample_momentum:
        if rng_key is None:
            raise ValueError(
                "Persistent momentum requires an rng_key at initialization."
            )
        momentum = _draw_momentum(rng_key, position, momentum_variance)
    return AMAGOLDState(position, logdensity_fn(position), momentum)


def build_kernel() -> Callable:
    """Build a transition with one full log-density evaluation per trajectory.

    The number of integration steps must be static under JIT. The state
    determines whether to persist or resample momentum.
    """

    def kernel(
        rng_key: PRNGKey,
        state: AMAGOLDState,
        logdensity_fn: Callable,
        grad_estimator: Callable,
        minibatch_fn: Callable,
        step_size: float,
        num_integration_steps: int,
        friction: float = 0.1,
        momentum_variance: float = 1.0,
    ) -> tuple[AMAGOLDState, AMAGOLDInfo]:
        momentum_key, trajectory_key, accept_key = jax.random.split(rng_key, 3)
        momentum = state.momentum
        if momentum is None:
            momentum = _draw_momentum(momentum_key, state.position, momentum_variance)

        half_step = 0.5 * step_size / momentum_variance
        damping = step_size * friction
        noise_scale = jnp.sqrt(4 * damping * momentum_variance)

        def drift(position, momentum):
            return jax.tree.map(
                lambda x, p: x + jnp.asarray(half_step, p.dtype) * p, position, momentum
            )

        def kick(p, g, z):
            # Keep the scan carry stable for mixed-precision inputs.
            return jnp.asarray(
                ((1 - damping) * p + step_size * g + z) / (1 + damping), p.dtype
            )

        def integrate(carry, key):
            position, momentum, rho = carry
            batch_key, noise_key = jax.random.split(key)
            # Consecutive half drifts form the full interior position steps.
            midpoint = drift(position, momentum)
            grad = grad_estimator(midpoint, minibatch_fn(batch_key))
            noise = generate_gaussian_noise(noise_key, momentum, sigma=noise_scale)
            new_momentum = jax.tree.map(kick, momentum, grad, noise)
            # Algorithm 2 uses the energy gradient, the negative of grad.
            work = jax.tree.map(
                lambda g, p, q: jnp.vdot(g, p + q), grad, momentum, new_momentum
            )
            rho = rho - jnp.asarray(
                half_step * jax.tree.reduce(operator.add, work), rho.dtype
            )
            return (drift(midpoint, new_momentum), new_momentum, rho), None

        keys = jax.random.split(trajectory_key, num_integration_steps)
        # The full density and the trajectory may use different precision.
        dtype = jnp.result_type(state.logdensity, *jax.tree.leaves(momentum))
        initial = (state.position, momentum, jnp.zeros((), dtype))
        (position, final_momentum, rho), _ = jax.lax.scan(integrate, initial, keys)

        logdensity = logdensity_fn(position)
        log_accept = safe_energy_diff(logdensity - state.logdensity, -rho)
        log_accept = jnp.where(jnp.isfinite(logdensity), log_accept, -jnp.inf)
        # On rejection, reverse the momentum at the start of the trajectory.
        rejected = state
        if state.momentum is not None:
            rejected = state._replace(
                momentum=jax.tree.map(jnp.negative, state.momentum)
            )
        proposed = AMAGOLDState(
            position, logdensity, None if state.momentum is None else final_momentum
        )
        result, (accepted, probability, _) = static_binomial_sampling(
            accept_key, log_accept, rejected, proposed
        )
        return result, AMAGOLDInfo(probability, accepted)

    return kernel


def as_top_level_api(
    logdensity_fn: Callable,
    grad_estimator: Callable,
    minibatch_fn: Callable,
    step_size: float,
    num_integration_steps: int = 10,
    friction: float = 0.1,
    momentum_variance: float = 1.0,
    resample_momentum: bool = True,
) -> SamplingAlgorithm:
    """Sample with AMAGOLD, Algorithm 2 of :cite:p:`zhang2020amagold`.

    Each step proposes a trajectory using stochastic gradients and applies
    one Metropolis correction. Only the corrected state is a chain sample.
    Start at a finite log density. Proposed nonfinite log densities are
    rejected. For traced parameters, callers must ensure the bounds below.

    Parameters
    ----------
    logdensity_fn
        Deterministic full-data log density, including the prior.
    grad_estimator
        Function of (position, minibatch) estimating the gradient of the
        full log density, e.g. from ``blackjax.sgmcmc.grad_estimator``.
    minibatch_fn
        JAX-compatible function of a PRNG key drawing an independent
        minibatch of fixed shape at each integration step. Its distribution
        must be independent of position and the other draws.
    step_size
        Positive integration step size.
    num_integration_steps
        Number of stochastic gradient evaluations per correction.
    friction
        Nonnegative friction coefficient (beta in the paper).
    momentum_variance
        Positive scalar variance of each momentum component.
    resample_momentum
        Draw new momentum at every transition. If False, supply an
        initialization key to ``sampler.init(position, rng_key)`` and use
        positive friction to inject noise along the trajectory.

    Returns
    -------
    A sampling algorithm with a ``step(rng_key, state)`` transition.
    """
    try:
        steps = operator.index(num_integration_steps)
    except TypeError as exc:
        raise ValueError("num_integration_steps must be a static integer.") from exc
    if isinstance(num_integration_steps, bool) or steps < 1:
        raise ValueError("num_integration_steps must be a positive integer.")

    for name, value in (
        ("step_size", step_size),
        ("momentum_variance", momentum_variance),
        ("friction", friction),
    ):
        if isinstance(value, jax.core.Tracer):
            continue
        if jnp.ndim(value) != 0:
            raise ValueError(f"{name} must be a scalar.")
        scalar = float(value)
        if not math.isfinite(scalar):
            raise ValueError(f"{name} must be finite.")
        if scalar < 0 or (scalar == 0 and name != "friction"):
            bound = "nonnegative" if name == "friction" else "positive"
            raise ValueError(f"{name} must be {bound}.")

    def init_fn(position, logdensity_fn, rng_key):
        return init(
            position,
            logdensity_fn,
            rng_key=rng_key,
            resample_momentum=resample_momentum,
            momentum_variance=momentum_variance,
        )

    return build_sampling_algorithm(
        build_kernel(),
        init_fn,
        logdensity_fn,
        kernel_args=(
            grad_estimator,
            minibatch_fn,
            step_size,
            steps,
            friction,
            momentum_variance,
        ),
        pass_rng_key_to_init=True,
    )
