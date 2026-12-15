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
"""Nested Slice Sampling (NSS) algorithm.

An example implementation of Nested Sampling with a slice sampler as the inner
MCMC kernel (Yallup, Kroupa & Handley, 2026, arXiv:2601.23252). The default
:func:`build_kernel` uses hit-and-run moves shaped by the live-point covariance;
:func:`build_swig_kernel` offers an axis-aligned slice-within-Gibbs alternative;
:func:`build_nurs_kernel` replaces slice sampling with the vectorized
No-Underrun Sampler (Bou-Rabee et al., 2025, arXiv:2501.18548).
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.flatten_util
import jax.numpy as jnp

from blackjax import SamplingAlgorithm
from blackjax.mcmc.slice import SliceInfo, random_order, stepping_out
from blackjax.mcmc.slice import build_kernel as build_slice_kernel
from blackjax.mcmc.slice import build_nurs_kernel as build_mcmc_nurs_kernel
from blackjax.ns.adaptive import init
from blackjax.ns.base import NSInfo, NSState, init_state_strategy
from blackjax.ns.from_mcmc import build_kernel as build_from_mcmc_kernel
from blackjax.ns.from_mcmc import update_with_mcmc_take_last
from blackjax.smc.tuning.from_particles import (
    particles_covariance_matrix,
    particles_stds,
)
from blackjax.types import Array, ArrayTree, PRNGKey

__all__ = [
    "as_top_level_api",
    "build_kernel",
    "build_nurs_kernel",
    "build_swig_kernel",
    "coordinate_constrained_step",
    "coordinate_proposal",
    "covariance_proposal",
    "init",
    "live_covariance",
    "live_covariance_factor",
    "live_widths",
    "nurs_as_top_level_api",
    "robbins_monro_covariance_factor",
    "robbins_monro_nurs_covariance_factor",
    "slice_constrained_step",
    "swig_as_top_level_api",
]

# Theorem 3 of Yallup, Kroupa & Handley (2026, arXiv:2601.23252): in a
# high-dimensional ellipsoid the expected slice cost is minimised at
# w_* = kappa_inf * E[l] with kappa_inf ≈ 1.3035. Since E[N_out] = E[l] / w
# holds identically for any geometry (Theorem 1), the optimal expected number
# of stepping-out expansions is the universal constant 1 / kappa_inf ≈ 0.767.
_OPTIMAL_SLICE_WIDTH_RATIO = 1.3035
_TARGET_STEPPING_OUT_EXPANSIONS = 1.0 / _OPTIMAL_SLICE_WIDTH_RATIO


def sample_direction_from_covariance_factor(
    rng_key: PRNGKey, position: ArrayTree, covariance_factor: Array
) -> ArrayTree:
    """Sample a covariance-shaped direction with Mahalanobis norm 2.

    Given a lower-triangular factor ``L`` satisfying ``L @ L.T = C``, draws
    ``z ~ N(0, I)`` and returns ``2 * L @ z / ||z||``. The factor can therefore
    be computed once per outer nested-sampling step and reused by every inner
    slice step.

    Parameters
    ----------
    rng_key
        Key used to draw the standard-normal direction.
    position
        Position PyTree whose structure the returned direction must match.
    covariance_factor
        Lower-triangular Cholesky factor of the live-point covariance.

    Returns
    -------
    A direction PyTree with length 2 in the live covariance metric.
    """
    _, unravel_fn = jax.flatten_util.ravel_pytree(position)
    dimension = covariance_factor.shape[-1]
    standard_direction = jax.random.normal(
        rng_key,
        shape=(dimension,),
        dtype=covariance_factor.dtype,
    )
    direction = (
        2.0
        * (covariance_factor @ standard_direction)
        / jnp.linalg.norm(standard_direction)
    )
    return unravel_fn(direction)


def sample_direction_from_covariance(
    rng_key: PRNGKey, position: ArrayTree, cov: Array
) -> ArrayTree:
    """Sample a direction from a covariance matrix.

    This compatibility helper factors ``cov`` for each call. The default NSS
    kernel uses :func:`sample_direction_from_covariance_factor` so that the
    factorization is performed outside the inner sampling loop.

    Parameters
    ----------
    rng_key
        Key used to draw the standard-normal direction.
    position
        Position PyTree whose structure the returned direction must match.
    cov
        Live-point covariance matrix.

    Returns
    -------
    A direction PyTree with length 2 in the live covariance metric.
    """
    covariance_factor = jnp.linalg.cholesky(cov)
    return sample_direction_from_covariance_factor(rng_key, position, covariance_factor)


def covariance_proposal(
    init_state_fn: Callable,
    loglikelihood_0: Array,
    cov: Array | None = None,
    *,
    covariance_factor: Array | None = None,
    scale: float | Array = 1.0,
) -> Callable:
    """Proposal generator for nested slice and NURS sampling.

    The nested-sampling analogue of
    :func:`~blackjax.mcmc.slice.direction_proposal`: it steps along a
    covariance-shaped direction (optionally scaled by ``scale``) and gates the
    hard likelihood constraint into ``is_valid``. The returned ``slice_fn``
    builds the candidate particle (recording its log-likelihood, computed once)
    and reports it admissible only when ``loglikelihood > loglikelihood_0``.
    Override it to write a custom nested stepper.

    The default NSS / NNURS kernels supply ``covariance_factor`` so the Cholesky
    factorization is shared by all inner steps. ``cov`` remains supported for
    covariance-based custom parameter callbacks and direct callers.

    Parameters
    ----------
    init_state_fn
        Builds a particle state from a position and birth log-likelihood.
    loglikelihood_0
        Hard lower likelihood threshold for valid proposals.
    cov
        Live-point covariance matrix. Used only when ``covariance_factor`` is
        not supplied.
    covariance_factor
        Precomputed lower-triangular Cholesky factor of the live covariance.
    scale
        Multiplicative scalar applied to ``covariance_factor`` to tune the
        initial slice bracket width or NURS lattice spacing (default ``1.0``).

    Returns
    -------
    A proposal generator consumed by the univariate slice / NURS kernel.
    """
    if covariance_factor is None:
        if cov is None:
            raise ValueError("Specify either cov or covariance_factor")
        covariance_factor = jnp.linalg.cholesky(cov)
    elif cov is not None:
        raise ValueError("Specify only one of cov and covariance_factor")

    scaled_factor = (
        jnp.asarray(scale, dtype=covariance_factor.dtype) * covariance_factor
    )

    def proposal_generator(rng_key, position, logdensity_fn):
        del logdensity_fn  # NS gates on the recorded loglikelihood, not logdensity
        direction = sample_direction_from_covariance_factor(
            rng_key, position, scaled_factor
        )

        def slice_fn(t):
            x = jax.tree.map(lambda p, d: p + t * d, position, direction)
            new_state = init_state_fn(x, loglikelihood_birth=loglikelihood_0)
            return new_state, new_state.loglikelihood > loglikelihood_0

        return slice_fn

    return proposal_generator


def coordinate_proposal(
    init_state_fn: Callable, loglikelihood_0: Array, i: Array, width: Array
) -> Callable:
    """Per-axis proposal generator for nested slice-within-Gibbs (SwiG).

    The coordinate counterpart of :func:`covariance_proposal`: it steps along
    axis ``i`` scaled by ``width`` (the direction ``width * e_i``) and gates the
    hard likelihood constraint into ``is_valid``. Like :func:`covariance_proposal`,
    the move's scale lives in the direction, so the univariate slice always runs at
    unit width. The returned ``slice_fn`` builds the candidate particle (recording
    its log-likelihood) and reports it admissible only when
    ``loglikelihood > loglikelihood_0``; it threads the full particle, so the
    recorded loglikelihood survives the sweep. Override it to write a custom
    nested coordinate stepper.
    """

    def proposal_generator(rng_key, position, logdensity_fn):
        del rng_key, logdensity_fn  # axis move is deterministic; gate on loglik
        flat, unravel_fn = jax.flatten_util.ravel_pytree(position)

        def slice_fn(t):
            x = unravel_fn(flat.at[i].add(t * width))
            new_state = init_state_fn(x, loglikelihood_birth=loglikelihood_0)
            return new_state, new_state.loglikelihood > loglikelihood_0

        return slice_fn

    return proposal_generator


def live_covariance(
    rng_key: PRNGKey | None,
    state: NSState,
    info: NSInfo | None,
    params: dict[str, ArrayTree] | None = None,
) -> dict[str, ArrayTree]:
    """Compute the live-point covariance for covariance-based custom proposals.

    Parameters
    ----------
    rng_key
        Unused key required by the adaptive-kernel callback protocol.
    state
        Nested-sampling state containing the current live particles.
    info
        Unused transition information required by the callback protocol.
    params
        Unused previous parameters required by the callback protocol.

    Returns
    -------
    A parameter dictionary containing the live-point covariance.
    """
    # rng_key, info and params are unused here but required by the
    # adaptive-kernel callback protocol (update_inner_kernel_params_fn).
    del rng_key, info, params
    return {
        "cov": jnp.atleast_2d(particles_covariance_matrix(state.particles.position))
    }


def live_covariance_factor(
    rng_key: PRNGKey | None,
    state: NSState,
    info: NSInfo | None,
    params: dict[str, ArrayTree] | None = None,
) -> dict[str, ArrayTree]:
    """Factor the live-point covariance once per nested-sampling step.

    Parameters
    ----------
    rng_key
        Unused key required by the adaptive-kernel callback protocol.
    state
        Nested-sampling state containing the current live particles.
    info
        Unused transition information required by the callback protocol.
    params
        Unused previous parameters required by the callback protocol.

    Returns
    -------
    A parameter dictionary containing the lower-triangular Cholesky factor.
    """
    del rng_key, info, params
    covariance = jnp.atleast_2d(particles_covariance_matrix(state.particles.position))
    return {"covariance_factor": jnp.linalg.cholesky(covariance)}


def robbins_monro_covariance_factor(
    target_expansions: float | None = _TARGET_STEPPING_OUT_EXPANSIONS,
    gain: float = 0.5,
    initial_scale: float = 1.0,
    log_scale_bounds: tuple[float, float] = (-10.0, 3.0),
    max_log_step: float = 1.0,
) -> Callable:
    """Build an ``inner_kernel_params`` callback with online RM width tuning.

    Pairs :func:`live_covariance_factor` with a scalar multiplier ``scale``
    adapted by Robbins--Monro stochastic approximation using Theorem 1--3 of
    Yallup, Kroupa & Handley (2026, arXiv:2601.23252). Because
    ``E[N_out] = E[l] / w`` holds identically for any contour geometry and the
    optimal width satisfies ``w_* = kappa_inf * E[l]`` (``kappa_inf ≈ 1.3035``),
    updating

    .. code::

        delta = clip(gain * (mean(N_out) - target_expansions),
                     -max_log_step, max_log_step)
        log s_{k+1} = clip(log s_k + delta, log_min, log_max)

    with ``target_expansions = 1 / kappa_inf ≈ 0.767`` tracks the optimal slice
    width online even on curved, thin-shell, or multimodal contours.

    Adaptation reads ``info.update_info.num_expansions``; if a custom
    ``update_strategy`` returns an ``update_info`` without a non-``None``
    ``num_expansions`` attribute, ``scale`` is left unchanged.

    Parameters
    ----------
    target_expansions
        Target mean number of stepping-out expansions per slice
        (default ``1 / 1.3035 ≈ 0.767``). Pass ``None`` to keep ``scale``
        fixed at ``initial_scale``.
    gain
        Robbins--Monro step gain applied to ``mean(N_out) - target_expansions``
        (default ``0.5``).
    initial_scale
        Initial slice-width multiplier seeded at ``init`` (default ``1.0``).
        Clipped to ``[exp(log_min), exp(log_max)]``.
    log_scale_bounds
        ``(min, max)`` clip bounds for ``log(scale)`` (default ``(-10.0, 3.0)``).
    max_log_step
        Symmetric per-step clamp on the log-scale increment (default ``1.0``),
        preventing a single high-expansion tangent slice from slamming
        ``scale`` into the upper bound.

    Returns
    -------
    An adaptive-kernel callback ``(rng_key, state, info, params) -> params``
    returning ``{"covariance_factor": L, "scale": scale}``.
    """
    log_min, log_max = log_scale_bounds
    if initial_scale <= 0.0:
        raise ValueError(f"initial_scale must be > 0, got {initial_scale}")
    if gain < 0.0:
        raise ValueError(f"gain must be >= 0, got {gain}")
    if max_log_step < 0.0:
        raise ValueError(f"max_log_step must be >= 0, got {max_log_step}")
    if log_min > log_max:
        raise ValueError(
            f"log_scale_bounds must satisfy min <= max, got {log_scale_bounds}"
        )
    if target_expansions is not None and target_expansions < 0.0:
        raise ValueError(f"target_expansions must be >= 0, got {target_expansions}")

    def update_params(
        rng_key: PRNGKey | None,
        state: NSState,
        info: NSInfo | None,
        params: dict[str, ArrayTree] | None = None,
    ) -> dict[str, ArrayTree]:
        factor = jnp.asarray(
            live_covariance_factor(rng_key, state, info, params)["covariance_factor"]
        )
        if info is None or params is None or "scale" not in params:
            log_init = jnp.clip(
                jnp.log(jnp.asarray(initial_scale, dtype=factor.dtype)),
                min=log_min,
                max=log_max,
            )
            scale = jnp.exp(log_init).astype(factor.dtype)
        else:
            prev_scale = jnp.asarray(params["scale"], dtype=factor.dtype)
            expansions = getattr(info.update_info, "num_expansions", None)
            if target_expansions is not None and expansions is not None:
                mean_expansions = jnp.mean(jnp.asarray(expansions, dtype=factor.dtype))
                delta = jnp.clip(
                    gain * (mean_expansions - target_expansions),
                    min=-max_log_step,
                    max=max_log_step,
                )
                prev_log = jnp.log(prev_scale)
                log_scale = prev_log + delta
                log_scale = jnp.where(jnp.isfinite(log_scale), log_scale, prev_log)
                scale = jnp.exp(jnp.clip(log_scale, min=log_min, max=log_max)).astype(
                    factor.dtype
                )
            else:
                scale = prev_scale
        return {"covariance_factor": factor, "scale": scale}

    return update_params


def live_widths(
    rng_key: PRNGKey | None,
    state: NSState,
    info: NSInfo | None,
    params: dict[str, ArrayTree] | None = None,
) -> dict[str, ArrayTree]:
    """Per-axis live-point spread (std): the per-coordinate slice widths for SwiG.

    The coordinate counterpart of :func:`live_covariance_factor`: only the marginal
    per-axis spread is used, so axis correlations are deliberately ignored -- the
    defining trait of a coordinate (slice-within-Gibbs) move. Overridable via the
    ``inner_kernel_params`` seam of :func:`build_swig_kernel` and
    :func:`swig_as_top_level_api`, mirroring :func:`live_covariance_factor`.
    """
    # rng_key, info and params are unused here but required by the
    # adaptive-kernel callback protocol (update_inner_kernel_params_fn).
    return {"widths": particles_stds(state.particles.position)}


def slice_constrained_step(
    init_state_fn: Callable, slice_kernel: Callable, proposal: Callable
) -> Callable:
    """The slice-family constrained inner step for nested sampling.

    Runs ``slice_kernel`` with a constrained proposal generator built by
    ``proposal(init_state_fn, loglikelihood_0, **params)``; the proposal's
    ``slice_fn`` gates ``is_valid`` on the likelihood contour, so the slice
    shrinks until it lands inside it (no wasted steps). The slice counterpart to
    :func:`reject_constrained_step`, consumed by
    :func:`~blackjax.ns.from_mcmc.build_kernel`.
    """

    def step(rng_key, state, loglikelihood_0, **params):
        proposal_generator = proposal(init_state_fn, loglikelihood_0, **params)
        return slice_kernel(rng_key, state, None, proposal_generator)

    return step


def _resolve_inner_kernel_params(
    proposal: Callable,
    inner_kernel_params: Callable | None,
    adapt_width: bool = True,
) -> Callable:
    """Choose optimized defaults without breaking covariance-based proposals."""
    if inner_kernel_params is not None:
        return inner_kernel_params
    if proposal is covariance_proposal:
        if adapt_width:
            return robbins_monro_covariance_factor()
        return live_covariance_factor
    return live_covariance


def build_kernel(
    init_state_fn: Callable,
    num_inner_steps: int,
    num_delete: int = 1,
    max_steps: int = 200,
    max_shrinkage: int = 100,
    proposal: Callable = covariance_proposal,
    inner_kernel_params: Callable | None = None,
    update_strategy: Callable = update_with_mcmc_take_last,
    adapt_width: bool = False,
) -> Callable:
    """Build the Nested Slice Sampling kernel.

    Parameters
    ----------
    init_state_fn
        Builds a particle state from a position and birth log-likelihood.
    num_inner_steps
        Number of slice steps per new particle. Prefer
        ``num_inner_steps >= max(5, 2 * dim)`` for reliable mixing (bare ``dim`` is
        the minimum; see :func:`as_top_level_api`).
    num_delete
        Number of particles deleted and replaced per step (default 1).
    max_steps
        Cap on stepping-out expansions per slice (default 200).
    max_shrinkage
        Cap on shrinkage evaluations per slice (default 100).
    proposal
        Proposal factory ``(init_state_fn, loglikelihood_0, **params) ->
        proposal_generator`` (:func:`covariance_proposal` by default). The
        default proposal consumes a precomputed ``covariance_factor`` and
        optional ``scale``. Override to write a custom nested stepper.
    inner_kernel_params
        Computes the inner-kernel parameters from the live points each step,
        ``(rng_key, state, info, params) -> params``. When ``None``, uses
        :func:`robbins_monro_covariance_factor` (when ``adapt_width=True``) or
        :func:`live_covariance_factor` (when ``adapt_width=False``) with the
        default proposal, and :func:`live_covariance` with a custom proposal,
        preserving the existing covariance-based extension seam.
    update_strategy
        Inner-kernel factory
        (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).
        See :func:`~blackjax.ns.from_mcmc.build_kernel` for the contract.
    adapt_width
        Whether to enable online Robbins--Monro slice-width adaptation when
        using the default proposal and ``inner_kernel_params=None``
        (default ``False`` on the low-level kernel to preserve pytree
        compatibility with :func:`live_covariance_factor` at ``init``;
        :func:`as_top_level_api` defaults to ``True``). When setting
        ``adapt_width=True`` on ``build_kernel``, pair ``init`` with
        :func:`robbins_monro_covariance_factor`.

    Returns
    -------
    A kernel ``kernel(rng_key, state)`` that returns ``(new_state, info)``.
    """
    inner_kernel_params = _resolve_inner_kernel_params(
        proposal, inner_kernel_params, adapt_width=adapt_width
    )
    slice_kernel = build_slice_kernel(
        interval=stepping_out,
        max_expansions=max_steps,
        max_shrinkage=max_shrinkage,
    )
    constrained_step_fn = slice_constrained_step(init_state_fn, slice_kernel, proposal)
    return build_from_mcmc_kernel(
        constrained_step_fn,
        num_inner_steps,
        inner_kernel_params,
        num_delete,
        update_strategy=update_strategy,
    )


def coordinate_constrained_step(
    init_state_fn: Callable,
    slice_kernel: Callable,
    proposal: Callable = coordinate_proposal,
    coordinate_order: Callable = random_order,
) -> Callable:
    """The coordinate-sweep constrained inner step for nested sampling (SwiG).

    The slice-within-Gibbs counterpart of :func:`slice_constrained_step`: one call
    sweeps every axis once -- in the order set by ``coordinate_order`` -- updating
    each by a univariate slice from the per-axis proposal generator
    ``proposal(init_state_fn, loglikelihood_0, i, width)`` (:func:`coordinate_proposal`
    by default, the axis analogue of :func:`covariance_proposal` passed to
    :func:`slice_constrained_step`), which steps along ``width * e_i`` and gates the
    likelihood contour into ``is_valid``. As with the hit-and-run path the scale
    lives in the direction, so the univariate slice runs at unit width. Consumed by
    :func:`~blackjax.ns.from_mcmc.build_kernel` exactly like the hit-and-run step.
    """

    def step(rng_key, state, loglikelihood_0, widths):
        order_key, sweep_key = jax.random.split(rng_key)
        flat, unravel_fn = jax.flatten_util.ravel_pytree(state.position)
        d = flat.shape[0]
        order = coordinate_order(order_key, d)

        def body(carry_state, inp):
            key, i, width = inp
            # Scale lives in the proposal's direction (width * e_i), so the slice
            # runs at unit width -- symmetric with the hit-and-run path.
            proposal_generator = proposal(init_state_fn, loglikelihood_0, i, width)
            return slice_kernel(key, carry_state, None, proposal_generator)

        keys = jax.random.split(sweep_key, order.shape[0])
        final_state, swept = jax.lax.scan(body, state, (keys, order, widths[order]))

        # Sum the per-axis counters and scatter the brackets back into the
        # position structure, matching :func:`~blackjax.mcmc.slice.coordinate_slice`.
        def stitch(v):
            return unravel_fn(jnp.zeros(d, v.dtype).at[order].set(v))

        info = SliceInfo(
            is_accepted=jnp.all(swept.is_accepted),
            num_expansions=jnp.sum(swept.num_expansions),
            num_shrink=jnp.sum(swept.num_shrink),
            bracket_left=stitch(swept.bracket_left),
            bracket_right=stitch(swept.bracket_right),
        )
        return final_state, info

    return step


def build_swig_kernel(
    init_state_fn: Callable,
    num_inner_steps: int,
    num_delete: int = 1,
    max_steps: int = 200,
    max_shrinkage: int = 100,
    proposal: Callable = coordinate_proposal,
    coordinate_order: Callable = random_order,
    inner_kernel_params: Callable = live_widths,
    update_strategy: Callable = update_with_mcmc_take_last,
) -> Callable:
    """Build the Nested Slice-within-Gibbs (SwiG) kernel.

    The coordinate counterpart of :func:`build_kernel`: each inner step is a full
    coordinate *sweep* rather than a hit-and-run move. Axes are visited in the
    order set by ``coordinate_order`` (:func:`~blackjax.mcmc.slice.random_order`
    by default, or :func:`~blackjax.mcmc.slice.fixed_order`), and each is updated
    by a univariate slice gated on the likelihood contour and scaled by that
    axis's live width (the per-axis spread of the live points; correlations are
    ignored). Prefer this when the target is close to axis-aligned, or when its
    correlations are unreliable to estimate. Pair with
    :func:`swig_as_top_level_api` for the bundled (init, step) algorithm.

    Parameters
    ----------
    init_state_fn
        Builds a particle state from a position and birth log-likelihood.
    num_inner_steps
        Number of coordinate sweeps per new particle. Prefer
        ``num_inner_steps >= max(5, 2 * dim)`` for reliable mixing (bare ``dim`` is
        the minimum; see :func:`swig_as_top_level_api`).
    num_delete
        Number of particles deleted and replaced per step (default 1).
    max_steps
        Cap on stepping-out expansions per univariate slice (default 200).
    max_shrinkage
        Cap on shrinkage evaluations per univariate slice (default 100).
    proposal
        Per-axis proposal factory ``(init_state_fn, loglikelihood_0, i, width)
        -> proposal_generator`` (:func:`coordinate_proposal` by default). The
        coordinate analogue of the ``proposal`` seam on :func:`build_kernel`.
    coordinate_order
        Sweep-order primitive ``(rng_key, d) -> indices``
        (:func:`~blackjax.mcmc.slice.random_order` by default).
    inner_kernel_params
        Computes the inner-kernel parameters from the live points each step,
        ``(rng_key, state, info, params) -> params`` (:func:`live_widths` by
        default, the per-axis live-point spread).
    update_strategy
        Inner-kernel factory
        (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).
        See :func:`~blackjax.ns.from_mcmc.build_kernel` for the contract.

    Returns
    -------
    A kernel ``kernel(rng_key, state)`` that returns ``(new_state, info)``.
    """
    slice_kernel = build_slice_kernel(
        interval=stepping_out,
        max_expansions=max_steps,
        max_shrinkage=max_shrinkage,
    )
    constrained_step_fn = coordinate_constrained_step(
        init_state_fn,
        slice_kernel,
        proposal=proposal,
        coordinate_order=coordinate_order,
    )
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
    max_steps: int = 200,
    max_shrinkage: int = 100,
    proposal: Callable = covariance_proposal,
    inner_kernel_params: Callable | None = None,
    update_strategy: Callable = update_with_mcmc_take_last,
    adapt_width: bool = True,
) -> SamplingAlgorithm:
    """Creates a Nested Slice Sampling (NSS) algorithm, ``blackjax.nss``.

    Nested Sampling with a hit-and-run slice inner kernel: each particle
    replacement runs ``num_inner_steps`` constrained slice moves along
    directions shaped by the live-point covariance.

    Parameters
    ----------
    logprior_fn
        Log-prior of a single particle.
    loglikelihood_fn
        Log-likelihood of a single particle.
    num_inner_steps
        Number of slice steps per new particle. Use
        ``num_inner_steps >= max(5, 2 * dim)`` for reliable mixing within the
        likelihood contour; bare ``dim`` is the minimum and can bias the evidence
        *upward* for ``dim > 10`` (the inner chain must decorrelate the new particle
        from the deleted one, not merely satisfy the constraint).
    num_delete
        Number of particles deleted and replaced per step (default 1).
    max_steps
        Cap on stepping-out expansions per slice (default 200).
    max_shrinkage
        Cap on shrinkage evaluations per slice (default 100).
    proposal
        Proposal factory ``(init_state_fn, loglikelihood_0, **params) ->
        proposal_generator`` (:func:`covariance_proposal` by default). The
        default proposal consumes a precomputed ``covariance_factor`` and
        optional ``scale``. Override to write a custom nested stepper.
    inner_kernel_params
        Computes the inner-kernel parameters from the live points,
        ``(rng_key, state, info, params) -> params``. When ``None``, uses
        :func:`robbins_monro_covariance_factor` (when ``adapt_width=True``) or
        :func:`live_covariance_factor` (when ``adapt_width=False``) with the
        default proposal, and :func:`live_covariance` with a custom proposal.
        Used both to seed ``init`` and to update each step.
    update_strategy
        Inner-kernel factory
        (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).
        See :func:`~blackjax.ns.from_mcmc.build_kernel` for the contract.
    adapt_width
        Whether to enable online Robbins--Monro slice-width adaptation when
        using the default proposal and ``inner_kernel_params=None``
        (default ``True``).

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

    The covariance-shaped proposal bridges between modes only up to moderate
    separation. For strongly multimodal targets, ensure the initial live points
    span every mode (and consider a clustering inner kernel); minor modes are still
    weighted correctly in the resampled posterior, but may be absent from the final
    live set.
    """
    inner_kernel_params = _resolve_inner_kernel_params(
        proposal, inner_kernel_params, adapt_width=adapt_width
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
        max_steps=max_steps,
        max_shrinkage=max_shrinkage,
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


def swig_as_top_level_api(
    logprior_fn: Callable,
    loglikelihood_fn: Callable,
    num_inner_steps: int,
    num_delete: int = 1,
    max_steps: int = 200,
    max_shrinkage: int = 100,
    proposal: Callable = coordinate_proposal,
    coordinate_order: Callable = random_order,
    inner_kernel_params: Callable = live_widths,
    update_strategy: Callable = update_with_mcmc_take_last,
) -> SamplingAlgorithm:
    """Creates a Nested Slice-within-Gibbs (SwiG) sampling algorithm, ``blackjax.nsswig``.

    Nested Sampling with an axis-aligned slice-within-Gibbs inner kernel: each
    particle replacement runs ``num_inner_steps`` constrained coordinate sweeps,
    each axis scaled by the live-point spread (correlations are ignored). The
    coordinate counterpart of :func:`as_top_level_api`; prefer it when the target
    is close to axis-aligned or its correlations are unreliable to estimate.

    Parameters
    ----------
    logprior_fn
        Log-prior of a single particle.
    loglikelihood_fn
        Log-likelihood of a single particle.
    num_inner_steps
        Number of coordinate sweeps per new particle. Use
        ``num_inner_steps >= max(5, 2 * dim)`` for reliable mixing within the
        likelihood contour; bare ``dim`` is the minimum and can bias the evidence
        *upward* for ``dim > 10`` (the inner chain must decorrelate the new particle
        from the deleted one, not merely satisfy the constraint).
    num_delete
        Number of particles deleted and replaced per step (default 1).
    max_steps
        Cap on stepping-out expansions per univariate slice (default 200).
    max_shrinkage
        Cap on shrinkage evaluations per univariate slice (default 100).
    proposal
        Per-axis proposal factory ``(init_state_fn, loglikelihood_0, i, width)
        -> proposal_generator`` (:func:`coordinate_proposal` by default), the
        coordinate analogue of the ``proposal`` seam on :func:`as_top_level_api`.
    coordinate_order
        Sweep-order primitive ``(rng_key, d) -> indices``
        (:func:`~blackjax.mcmc.slice.random_order` by default).
    inner_kernel_params
        Computes the inner-kernel parameters from the live points,
        ``(rng_key, state, info, params) -> params`` (:func:`live_widths` by
        default). Used both to seed ``init`` and to update each step.
    update_strategy
        Inner-kernel factory
        (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).
        See :func:`~blackjax.ns.from_mcmc.build_kernel` for the contract.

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

    For strongly multimodal targets, ensure the initial live points span every mode
    (the axis-aligned per-particle proposal does not bridge well-separated modes);
    minor modes are still weighted correctly in the resampled posterior, but may be
    absent from the final live set.
    """
    init_state_fn = partial(
        init_state_strategy,
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
    )
    kernel = build_swig_kernel(
        init_state_fn,
        num_inner_steps,
        num_delete,
        max_steps=max_steps,
        max_shrinkage=max_shrinkage,
        proposal=proposal,
        coordinate_order=coordinate_order,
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


def robbins_monro_nurs_covariance_factor(
    target_move_rate: float | None = 0.6,
    gain: float = 0.5,
    initial_scale: float = 0.5,
    log_scale_bounds: tuple[float, float] = (-10.0, 3.0),
) -> Callable:
    """Build an ``inner_kernel_params`` callback for Nested NURS (``nnurs``).

    Pairs :func:`live_covariance_factor` (for strictly affine-invariant
    hit-and-run directions in the live-point covariance metric) with a scalar
    multiplier ``scale`` adapted online via Robbins--Monro stochastic
    approximation targeting ``mean(is_accepted) = target_move_rate``:

    .. code::

        log s_{k+1} = clip(log s_k + gain * (mean(moved) - target_move_rate),
                           log_min, log_max)

    Adaptation reads ``info.update_info.is_accepted``; if a custom
    ``update_strategy`` returns an ``update_info`` without a non-``None``
    ``is_accepted`` attribute, ``scale`` is left unchanged. Because ``scale``
    is folded into :func:`covariance_proposal` while the inner NURS kernel runs
    at unit base spacing, ``info.update_info.step_size`` reports the unit
    jitter in ``[0.5, 1.5]`` and the adapted scale lives in
    ``state.inner_kernel_params["scale"]``.

    Parameters
    ----------
    target_move_rate
        Target fraction of NURS transitions that move to a distinct point in
        ``O \\ {theta_0}`` (default ``0.6``). Pass ``None`` to keep ``scale``
        fixed at ``initial_scale``.
    gain
        Robbins--Monro step gain (default ``0.5``).
    initial_scale
        Initial direction multiplier seeded at ``init`` (default ``0.5``, which
        gives unit Mahalanobis lattice spacing since
        :func:`sample_direction_from_covariance_factor` has Mahalanobis norm 2).
        Clipped to ``[exp(log_min), exp(log_max)]``.
    log_scale_bounds
        ``(min, max)`` clip bounds for ``log(scale)`` (default
        ``(-10.0, 3.0)``).

    Returns
    -------
    An adaptive-kernel callback ``(rng_key, state, info, params) -> params``
    returning ``{"covariance_factor": L, "scale": scale}``.
    """
    log_min, log_max = log_scale_bounds
    if initial_scale <= 0.0:
        raise ValueError(f"initial_scale must be > 0, got {initial_scale}")
    if gain < 0.0:
        raise ValueError(f"gain must be >= 0, got {gain}")
    if log_min > log_max:
        raise ValueError(
            f"log_scale_bounds must satisfy min <= max, got {log_scale_bounds}"
        )
    if target_move_rate is not None and not (0.0 < target_move_rate < 1.0):
        raise ValueError(f"target_move_rate must be in (0, 1), got {target_move_rate}")

    def update_params(
        rng_key: PRNGKey | None,
        state: NSState,
        info: NSInfo | None,
        params: dict[str, ArrayTree] | None = None,
    ) -> dict[str, ArrayTree]:
        factor = jnp.asarray(
            live_covariance_factor(rng_key, state, info, params)["covariance_factor"]
        )
        if info is None or params is None or "scale" not in params:
            log_init = jnp.clip(
                jnp.log(jnp.asarray(initial_scale, dtype=factor.dtype)),
                min=log_min,
                max=log_max,
            )
            scale = jnp.exp(log_init).astype(factor.dtype)
        else:
            prev = jnp.asarray(params["scale"], dtype=factor.dtype)
            accepted = getattr(info.update_info, "is_accepted", None)
            if target_move_rate is not None and accepted is not None:
                move_rate = jnp.mean(jnp.asarray(accepted, dtype=factor.dtype))
                prev_log = jnp.log(prev)
                log_s = prev_log + gain * (move_rate - target_move_rate)
                log_s = jnp.where(jnp.isfinite(log_s), log_s, prev_log)
                scale = jnp.exp(jnp.clip(log_s, min=log_min, max=log_max)).astype(
                    factor.dtype
                )
            else:
                scale = prev
        return {"covariance_factor": factor, "scale": scale}

    return update_params


def _resolve_nurs_inner_kernel_params(
    proposal: Callable,
    inner_kernel_params: Callable | None,
    adapt_width: bool = True,
) -> Callable:
    if inner_kernel_params is not None:
        return inner_kernel_params
    if proposal is covariance_proposal:
        if adapt_width:
            return robbins_monro_nurs_covariance_factor()
        return live_covariance_factor
    return live_covariance


def build_nurs_kernel(
    init_state_fn: Callable,
    num_inner_steps: int,
    num_delete: int = 1,
    max_doublings: int = 3,
    threshold: float = 1e-3,
    selection: str = "metropolized",
    vectorize_doublings: bool = True,
    proposal: Callable = covariance_proposal,
    inner_kernel_params: Callable | None = None,
    update_strategy: Callable = update_with_mcmc_take_last,
    adapt_width: bool = False,
) -> Callable:
    """Build the Nested No-Underrun Sampling (``nnurs``) kernel.

    Composes :func:`~blackjax.mcmc.slice.build_nurs_kernel` with
    :func:`slice_constrained_step` and
    :func:`~blackjax.ns.from_mcmc.build_kernel`. By default, each replacement
    step takes a hit-and-run NURS move in the live-point covariance metric
    (:func:`covariance_proposal`, matching Bou-Rabee et al. 2025).

    Parameters
    ----------
    init_state_fn
        Builds a particle state from a position and birth log-likelihood.
    num_inner_steps
        Number of NURS steps per replacement particle.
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
    proposal
        Proposal factory ``(init_state_fn, loglikelihood_0, **params) ->
        proposal_generator`` (:func:`covariance_proposal` by default).
    inner_kernel_params
        Live-particle parameter callback ``(rng_key, state, info, params) ->
        params``. Defaults to :func:`robbins_monro_nurs_covariance_factor`
        (when ``adapt_width=True``) or :func:`live_covariance_factor` (when
        ``adapt_width=False``) with :func:`covariance_proposal`, else
        :func:`live_covariance`.
    update_strategy
        Inner-kernel factory
        (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).
    adapt_width
        Whether to enable online Robbins--Monro lattice-spacing adaptation when
        using the default proposal and ``inner_kernel_params=None`` (default
        ``False`` on the low-level kernel for pytree compatibility with
        :func:`live_covariance_factor` at ``init``; :func:`nurs_as_top_level_api`
        defaults to ``True``).

    Returns
    -------
    A kernel ``kernel(rng_key, state)`` that returns ``(new_state, info)``.
    """
    inner_kernel_params = _resolve_nurs_inner_kernel_params(
        proposal, inner_kernel_params, adapt_width=adapt_width
    )
    nurs_kernel = build_mcmc_nurs_kernel(
        max_doublings=max_doublings,
        threshold=threshold,
        selection=selection,
        vectorize_doublings=vectorize_doublings,
    )
    constrained_step_fn = slice_constrained_step(init_state_fn, nurs_kernel, proposal)
    return build_from_mcmc_kernel(
        constrained_step_fn,
        num_inner_steps,
        inner_kernel_params,
        num_delete,
        update_strategy=update_strategy,
    )


def nurs_as_top_level_api(
    logprior_fn: Callable,
    loglikelihood_fn: Callable,
    num_inner_steps: int,
    num_delete: int = 1,
    max_doublings: int = 3,
    threshold: float = 1e-3,
    selection: str = "metropolized",
    vectorize_doublings: bool = True,
    proposal: Callable = covariance_proposal,
    inner_kernel_params: Callable | None = None,
    update_strategy: Callable = update_with_mcmc_take_last,
    adapt_width: bool = True,
) -> SamplingAlgorithm:
    """Creates a Nested No-Underrun Sampling (``nnurs``) algorithm, ``blackjax.nnurs``.

    Nested Sampling with a vectorized hit-and-run No-Underrun Sampler
    (Bou-Rabee et al. 2025) inner kernel in the live-point covariance metric
    with online Robbins--Monro lattice-spacing adaptation.

    Parameters
    ----------
    logprior_fn
        Log-prior of a single particle.
    loglikelihood_fn
        Log-likelihood of a single particle.
    num_inner_steps
        Number of NURS steps per replacement particle.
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
    proposal
        Proposal factory (:func:`covariance_proposal` by default).
    inner_kernel_params
        Live-particle parameter callback. When ``None``, uses
        :func:`robbins_monro_nurs_covariance_factor` (when ``adapt_width=True``)
        or :func:`live_covariance_factor` (when ``adapt_width=False``) with
        :func:`covariance_proposal`, and :func:`live_covariance` with a custom
        proposal.
    update_strategy
        Inner-kernel factory
        (default: :func:`~blackjax.ns.from_mcmc.update_with_mcmc_take_last`).
    adapt_width
        Whether to enable online Robbins--Monro lattice-spacing adaptation when
        using the default proposal and ``inner_kernel_params=None`` (default
        ``True``).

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

    Because the adapted spacing ``scale`` is folded into :func:`covariance_proposal`,
    ``info.update_info.step_size`` records the unit jitter in ``[0.5, 1.5]`` while
    the adapted scale is stored in ``state.inner_kernel_params["scale"]``.
    """
    inner_kernel_params = _resolve_nurs_inner_kernel_params(
        proposal, inner_kernel_params, adapt_width=adapt_width
    )
    init_state_fn = partial(
        init_state_strategy,
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
    )
    kernel = build_nurs_kernel(
        init_state_fn,
        num_inner_steps,
        num_delete,
        max_doublings=max_doublings,
        threshold=threshold,
        selection=selection,
        vectorize_doublings=vectorize_doublings,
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
