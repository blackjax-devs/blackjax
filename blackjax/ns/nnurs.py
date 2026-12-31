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
"""Nested No-Underrun Sampling, nested sampling with NURS as the inner kernel.

The counterpart of :mod:`blackjax.ns.nss` for :mod:`blackjax.mcmc.nurs`: every
replacement particle takes the same number of likelihood evaluations, so the particles
that are replaced together never wait for one another.
"""

from collections.abc import Callable
from functools import partial

import jax

from blackjax.base import SamplingAlgorithm
from blackjax.mcmc.nurs import build_kernel as build_nurs_kernel
from blackjax.ns.adaptive import init
from blackjax.ns.base import init_state_strategy
from blackjax.ns.from_mcmc import build_kernel as build_from_mcmc_kernel
from blackjax.ns.from_mcmc import update_with_mcmc_take_last
from blackjax.ns.nss import (
    adaptive_covariance_factor,
    covariance_proposal,
    live_covariance,
    live_covariance_factor,
    slice_constrained_step,
)

__all__ = ["init", "build_kernel", "as_top_level_api"]


def _resolve_inner_kernel_params(
    proposal: Callable, inner_kernel_params: Callable | None, default: Callable
) -> Callable:
    if inner_kernel_params is not None:
        return inner_kernel_params
    return default if proposal is covariance_proposal else live_covariance


def build_kernel(
    init_state_fn: Callable,
    num_inner_steps: int,
    num_delete: int = 1,
    max_doublings: int = 3,
    threshold: float = 1e-3,
    selection: str = "metropolized",
    vectorize_doublings: bool = True,
    jitter: float = 0.5,
    proposal: Callable = covariance_proposal,
    inner_kernel_params: Callable | None = None,
    update_strategy: Callable = update_with_mcmc_take_last,
) -> Callable:
    """Build the Nested No-Underrun Sampling (``nnurs``) kernel.

    Composes :func:`blackjax.mcmc.nurs.build_kernel` with
    :func:`~blackjax.ns.nss.slice_constrained_step` and
    :func:`~blackjax.ns.from_mcmc.build_kernel`. By default, each replacement
    step takes a hit-and-run NURS move in the live-point covariance metric
    (:func:`~blackjax.ns.nss.covariance_proposal`, matching Bou-Rabee et al. 2025).

    Parameters
    ----------
    init_state_fn
        Builds a particle state from a position and birth log-likelihood.
    num_inner_steps
        Number of NURS steps per replacement particle. Use at least
        ``max(5, 2 * dim)``, as for :mod:`blackjax.ns.nss`, and check that the
        evidence is stable when you double it. A step can stay put, so with few
        steps some replacements are exact copies of another live particle.
    num_delete
        Number of particles deleted and replaced per step (default ``1``).
    max_doublings
        Maximum NURS orbit doublings per step (default ``3``, up to 8 points).
    threshold
        Endpoint-to-total mass stopping threshold ``eps`` (default ``1e-3``).
    selection
        NURS orbit selection rule: ``"metropolized"`` (default) or
        ``"categorical"``.
    vectorize_doublings
        If ``True`` (default), evaluate all ``2 ** max_doublings - 1`` lattice
        points in a single ``jax.vmap`` wave per step.
    jitter
        Relative spread of the NURS lattice spacing, in ``[0, 1)`` (default
        ``0.5``).
    proposal
        Proposal factory ``(init_state_fn, loglikelihood_0, **params) ->
        proposal_generator`` (:func:`~blackjax.ns.nss.covariance_proposal` by default), where
        ``params`` is the output of ``inner_kernel_params``.
    inner_kernel_params
        Live-particle parameter callback ``(rng_key, state, info, params) ->
        params``. When ``None``, uses :func:`~blackjax.ns.nss.live_covariance_factor` with the
        default proposal and :func:`~blackjax.ns.nss.live_covariance` otherwise.
    update_strategy
        Inner-kernel factory
        (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).

    Returns
    -------
    A kernel ``kernel(rng_key, state)`` that returns ``(new_state, info)``.
    """
    inner_kernel_params = _resolve_inner_kernel_params(
        proposal, inner_kernel_params, live_covariance_factor
    )
    nurs_kernel = build_nurs_kernel(
        max_doublings=max_doublings,
        threshold=threshold,
        selection=selection,
        vectorize_doublings=vectorize_doublings,
        jitter=jitter,
    )
    constrained_step_fn = slice_constrained_step(init_state_fn, nurs_kernel, proposal)
    return build_from_mcmc_kernel(
        constrained_step_fn,
        num_inner_steps,
        inner_kernel_params,
        num_delete,
        update_strategy=update_strategy,
    )


def as_top_level_api(
    logprior_fn: Callable,
    loglikelihood_fn: Callable,
    num_inner_steps: int,
    num_delete: int = 1,
    max_doublings: int = 3,
    threshold: float = 1e-3,
    selection: str = "metropolized",
    vectorize_doublings: bool = True,
    jitter: float = 0.5,
    proposal: Callable = covariance_proposal,
    inner_kernel_params: Callable | None = None,
    update_strategy: Callable = update_with_mcmc_take_last,
) -> SamplingAlgorithm:
    """Creates a Nested No-Underrun Sampling (``nnurs``) algorithm, ``blackjax.nnurs``.

    Nested Sampling with a vectorized hit-and-run No-Underrun Sampler
    (Bou-Rabee et al. 2025) inner kernel in the live-point covariance metric
    with online lattice-spacing adaptation.

    Parameters
    ----------
    logprior_fn
        Log-prior of a single particle.
    loglikelihood_fn
        Log-likelihood of a single particle.
    num_inner_steps
        Number of NURS steps per replacement particle. Use at least
        ``max(5, 2 * dim)``, as for :mod:`blackjax.ns.nss`, and check that the
        evidence is stable when you double it. A step can stay put, so with few
        steps some replacements are exact copies of another live particle.
    num_delete
        Number of particles deleted and replaced per step (default ``1``).
    max_doublings
        Maximum NURS orbit doublings per step (default ``3``).
    threshold
        Endpoint-to-total mass stopping threshold ``eps`` (default ``1e-3``).
    selection
        NURS orbit selection rule: ``"metropolized"`` (default) or
        ``"categorical"``.
    vectorize_doublings
        If ``True`` (default), evaluate all ``2 ** max_doublings - 1`` lattice
        points in a single ``jax.vmap`` wave per step.
    jitter
        Relative spread of the NURS lattice spacing, in ``[0, 1)`` (default
        ``0.5``).
    proposal
        Proposal factory (:func:`~blackjax.ns.nss.covariance_proposal` by default).
    inner_kernel_params
        Live-particle parameter callback. When ``None``, uses
        ``adaptive_covariance_factor(statistic="is_accepted", target=0.6,
        initial_scale=1.0)`` with the default proposal, which tunes the lattice
        spacing to a 0.6 move rate (near optimal for ``max_doublings=3`` on
        ellipsoidal contours), and :func:`~blackjax.ns.nss.live_covariance` otherwise. Pass
        :func:`~blackjax.ns.nss.live_covariance_factor` for a fixed spacing.
    update_strategy
        Inner-kernel factory
        (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).

    Returns
    -------
    A ``SamplingAlgorithm`` whose ``step(rng_key, state)`` returns
    ``(new_state, info)``.

    Notes
    -----
    The live particles in the run state (``state.particles``) are **not** posterior
    samples: they are the current likelihood shell and at termination collapse to
    the highest-likelihood mode. For correctly-weighted posterior draws, pass the
    dead points through :func:`~blackjax.ns.utils.finalise` and resample with
    :func:`~blackjax.ns.utils.sample`.

    Because the adapted spacing ``scale`` is folded into :func:`~blackjax.ns.nss.covariance_proposal`,
    ``info.update_info.step_size`` records the jitter factor in ``[1 - jitter,
    1 + jitter]`` while the adapted scale is stored in
    ``state.inner_kernel_params["scale"]``.
    """
    # Directions have Mahalanobis length 2, so the mean lattice spacing is 2 * scale;
    # on ellipsoidal contours a 0.6 move rate settles near scale 1.
    inner_kernel_params = _resolve_inner_kernel_params(
        proposal,
        inner_kernel_params,
        adaptive_covariance_factor(
            statistic="is_accepted", target=0.6, initial_scale=1.0
        ),
    )
    init_state_fn = partial(
        init_state_strategy,
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
    )
    kernel = build_kernel(
        init_state_fn,
        num_inner_steps,
        num_delete,
        max_doublings=max_doublings,
        threshold=threshold,
        selection=selection,
        vectorize_doublings=vectorize_doublings,
        jitter=jitter,
        proposal=proposal,
        inner_kernel_params=inner_kernel_params,
        update_strategy=update_strategy,
    )

    def init_fn(position, rng_key=None):
        return init(
            position,
            init_state_fn=jax.vmap(init_state_fn),
            update_inner_kernel_params_fn=inner_kernel_params,
            rng_key=rng_key,
        )

    def step_fn(rng_key, state):
        return kernel(rng_key, state)

    return SamplingAlgorithm(init_fn, step_fn)
