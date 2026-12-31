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
"""All things related to SMC effective sample size"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from blackjax.types import Array, ArrayLikeTree


def ess(log_weights: Array) -> float | Array:
    """Compute the effective sample size.

    Parameters
    ----------
    log_weights: Array
        Log-weights of the sample, shape (n_particles,).

    Returns
    -------
    ess: float | Array
        The effective sample size.
    """
    return jnp.exp(log_ess(log_weights))


def log_ess(log_weights: Array) -> float | Array:
    """Compute the logarithm of the effective sample size.

    Parameters
    ----------
    log_weights: Array
        Log-weights of the sample, shape (n_particles,).

    Returns
    -------
    log_ess: float | Array
        The logarithm of the effective sample size.
    """
    # ESS is invariant to a common offset; remove it before subtracting log sums.
    log_weights = log_weights - jax.lax.stop_gradient(jnp.max(log_weights))
    return 2 * logsumexp(log_weights) - logsumexp(2 * log_weights)


def ess_solver(
    logdensity_fn: Callable,
    particles: ArrayLikeTree,
    target_ess: float | Array,
    max_delta: float | Array,
    root_solver: Callable,
    weights: Array | None = None,
) -> float | Array:
    """ESS solver for computing the next increment of SMC tempering.

    Parameters
    ----------
    logdensity_fn: Callable
        The log probability function we wish to sample from.
    particles: ArrayLikeTree
        Current particles of the tempered SMC algorithm.
    target_ess: float | Array
        Target effective sample size (ESS) for the next increment of SMC tempering.
        When too few particles have a non-zero likelihood to reach it, the
        target applies to those particles alone.
    max_delta: float | Array
        Maximum acceptable delta increment.
    root_solver: Callable
        A solver to find the root of a function. Signature is
        root_solver(fun, min_delta, max_delta). Use e.g. dichotomy from
        blackjax.smc.solver.
    weights: Array | None
        Normalized weights of the particles, which will be resampled before the
        increment is applied. The default is equal weights.

    Returns
    -------
    delta: float | Array
        The increment that solves for the target ESS.

    """
    logdensity = logdensity_fn(particles).ravel()
    # A NaN likelihood counts as zero, as in the weight update of ``smc.base.step``.
    logdensity = jnp.where(jnp.isnan(logdensity), -jnp.inf, logdensity)
    n_particles = logdensity.shape[0]
    if weights is None:
        weights = jnp.full(n_particles, 1 / n_particles, logdensity.dtype)
    # Any delta > 0 removes the particles whose likelihood is zero, so the ESS
    # cannot exceed the (weighted) number of the others. A higher target has no solution but
    # delta = 0, and the temperature would never move.
    n_nonzero = n_particles * jnp.sum(weights, where=~jnp.isneginf(logdensity))
    n_available = jnp.where(
        n_nonzero > n_particles * target_ess, n_particles, n_nonzero
    )
    target_val = jnp.log(n_available * target_ess)

    def fun_to_solve(delta: float | Array) -> Array:
        # NOTE: sign must match the SMC weight update in
        # ``blackjax.smc.tempered`` (`log_weights_fn` uses
        # ``delta * loglikelihood_fn(position)``). A sign mismatch makes the
        # bisection find a δ that targets the wrong distribution, which is
        # silent for symmetric log-likelihoods but breaks adaptive tempering
        # on asymmetric ones. See issue #914.
        log_weights = jnp.nan_to_num(delta * logdensity)
        # ESS after resampling: n E[w]^2 / E[w^2], with averages over ``weights``.
        shift = jnp.max(log_weights, where=weights > 0, initial=-jnp.inf)
        log_weights = log_weights - shift
        ess_val = (
            jnp.log(n_particles)
            + 2 * logsumexp(log_weights, b=weights)
            - logsumexp(2 * log_weights, b=weights)
        )

        return ess_val - target_val

    estimated_delta = root_solver(fun_to_solve, 0.0, max_delta)
    return estimated_delta
