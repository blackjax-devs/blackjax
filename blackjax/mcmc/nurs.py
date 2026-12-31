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
"""Public API for the No-Underrun Sampler (NURS).

NURS :cite:p:`bourabee2025no` is a gradient-free, locally adaptive hit-and-run
sampler. It builds a lattice orbit along a random line, by repeated doubling, until
the endpoints carry negligible mass relative to the orbit, and then draws the next
state from the orbit. All points of the lattice can be evaluated in one batch, while a
slice sampler has to wait for the longest of its parallel searches.

The line comes from the proposal generators of :mod:`blackjax.mcmc.slice`.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import random

from blackjax.base import SamplingAlgorithm, build_sampling_algorithm
from blackjax.mcmc.slice import SliceState, direction_proposal, init
from blackjax.types import Array, ArrayTree, PRNGKey

__all__ = ["SliceState", "NURSInfo", "init", "build_kernel", "as_top_level_api"]


class NURSInfo(NamedTuple):
    """Additional information on a No-Underrun Sampler (NURS) transition.

    is_accepted
        Whether the chain moved to a distinct point in the orbit
        (``O \\ {theta_0}``).
    num_doublings
        Number of doubling rounds evaluated before stopping or reaching
        ``max_doublings``.
    orbit_size
        Final accepted orbit size (a power of two in
        ``[1, 2 ** max_doublings]``).
    step_size
        Realized jittered lattice spacing ``h`` used for this transition.

    """

    is_accepted: Array
    num_doublings: Array
    orbit_size: Array
    step_size: Array


def _sub_orbit_stops(logw: Array, log_eps: Array) -> Array:
    """Sub-stopping condition of NURS (Bou-Rabee et al. 2025, Section 2.1).

    Checks every contiguous dyadic sub-orbit of length ``>= 2`` inside ``logw``
    (whose length must be a power of two). A sub-orbit stops iff its total mass
    is strictly positive (``jnp.isfinite(tot_sum)``) and the sum of its two
    endpoint masses is at most ``eps`` times its total mass. Ignoring zero-mass
    sub-orbits is a pure symmetric function of the orbit (preserving exact
    detailed balance) while preventing hard-constrained boundary walkers from
    halting prematurely on exterior extensions.
    """
    n = logw.shape[0]
    if n < 2:
        return jnp.asarray(False)
    stopped = jnp.asarray(False)
    seg_len = 2
    while seg_len <= n:
        segs = logw.reshape(-1, seg_len)
        end_sum = jnp.logaddexp(segs[:, 0], segs[:, -1])
        tot_sum = jax.scipy.special.logsumexp(segs, axis=1)
        stopped = stopped | jnp.any(
            jnp.isfinite(tot_sum) & (end_sum <= log_eps + tot_sum)
        )
        seg_len *= 2
    return stopped


class _NURSOrbit(NamedTuple):
    """Running state of a NURS dyadic lattice orbit."""

    left_idx: Array
    right_idx: Array
    logw_left: Array
    logw_right: Array
    logw_excl: Array
    chosen_excl: ArrayTree
    chosen_logw: Array
    num_doublings: Array
    stopped: Array


def _nurs_merge_round(
    orbit: _NURSOrbit,
    ext_states,
    ext_logw: Array,
    go_right: Array,
    logw0: Array,
    log_eps: Array,
    check_stop: bool,
    gumbel_key: PRNGKey,
    merge_key: PRNGKey,
) -> _NURSOrbit:
    """Merge one doubling extension ``E`` into the running NURS orbit."""
    n_ext = ext_logw.shape[0]
    dtype = logw0.dtype
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)

    ext_sub = _sub_orbit_stops(ext_logw, log_eps) if check_stop else jnp.asarray(False)
    ext_tot = jax.scipy.special.logsumexp(ext_logw)
    gumbel = random.gumbel(gumbel_key, (n_ext,), dtype=dtype)
    scores = jnp.where(jnp.isfinite(ext_logw), ext_logw + gumbel, neg_inf)
    pick = jnp.argmax(scores)
    ext_pick = jax.tree.map(lambda x: x[pick], ext_states)
    ext_pick_logw = ext_logw[pick]

    active = jnp.logical_not(orbit.stopped)
    do_merge = active & jnp.logical_not(ext_sub)
    new_logw_excl = jnp.where(
        do_merge, jnp.logaddexp(orbit.logw_excl, ext_tot), orbit.logw_excl
    )

    has_ext = jnp.isfinite(ext_tot)
    log_prob_ext = jnp.where(
        has_ext & jnp.isfinite(new_logw_excl),
        ext_tot - new_logw_excl,
        neg_inf,
    )
    take_ext = (
        do_merge
        & has_ext
        & (random.uniform(merge_key, dtype=dtype) < jnp.exp(log_prob_ext))
    )
    new_chosen_excl = jax.tree.map(
        lambda new, old: jnp.where(take_ext, jnp.asarray(new, dtype=old.dtype), old),
        ext_pick,
        orbit.chosen_excl,
    )
    new_chosen_logw = jnp.where(take_ext, ext_pick_logw, orbit.chosen_logw)

    new_left_idx = jnp.where(
        do_merge & jnp.logical_not(go_right), orbit.left_idx - n_ext, orbit.left_idx
    )
    new_right_idx = jnp.where(
        do_merge & go_right, orbit.right_idx + n_ext, orbit.right_idx
    )
    new_logw_left = jnp.where(
        do_merge & jnp.logical_not(go_right), ext_logw[0], orbit.logw_left
    )
    new_logw_right = jnp.where(do_merge & go_right, ext_logw[-1], orbit.logw_right)

    if check_stop:
        full_tot = jnp.logaddexp(logw0, new_logw_excl)
        full_end = jnp.logaddexp(new_logw_left, new_logw_right)
        full_stop = jnp.isfinite(full_tot) & (full_end <= log_eps + full_tot)
    else:
        full_stop = jnp.asarray(False)

    new_stopped = orbit.stopped | (active & (ext_sub | full_stop))
    new_num_doublings = jnp.where(active, orbit.num_doublings + 1, orbit.num_doublings)
    return _NURSOrbit(
        left_idx=new_left_idx,
        right_idx=new_right_idx,
        logw_left=new_logw_left,
        logw_right=new_logw_right,
        logw_excl=new_logw_excl,
        chosen_excl=new_chosen_excl,
        chosen_logw=new_chosen_logw,
        num_doublings=new_num_doublings,
        stopped=new_stopped,
    )


def _nurs_select(
    rng_key: PRNGKey,
    current_state,
    chosen_excl,
    logw0: Array,
    logw_excl: Array,
    chosen_logw: Array,
    selection: str,
) -> tuple[ArrayTree, Array]:
    """Select the next state from the finalized NURS orbit."""
    dtype = logw0.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    has_other = jnp.isfinite(logw_excl)

    if selection == "metropolized":
        # Metropolized selection on O \ {theta_0} (Liu 1996): accept the draw
        # theta' ~ pi|_{O \ {theta_0}} with probability
        # min(1, W(O \ {theta_0}) / W(O \ {theta'})), where
        # W(O \ {theta'}) = w_0 + (W(O \ {theta_0}) - w').
        ratio = jnp.where(
            has_other,
            jnp.clip(jnp.exp(chosen_logw - logw_excl), min=0.0, max=1.0),
            jnp.asarray(1.0, dtype=dtype),
        )
        log_rem = jnp.where(
            ratio < 1.0,
            logw_excl + jnp.log1p(-ratio),
            neg_inf,
        )
        logw_excl_chosen = jnp.logaddexp(logw0, log_rem)
        log_move = jnp.where(
            has_other,
            jnp.where(
                jnp.isfinite(logw_excl_chosen),
                jnp.minimum(zero, logw_excl - logw_excl_chosen),
                jnp.where(logw_excl_chosen == neg_inf, zero, neg_inf),
            ),
            neg_inf,
        )
    else:
        logw_total = jnp.logaddexp(logw0, logw_excl)
        log_move = jnp.where(
            has_other & jnp.isfinite(logw_total),
            logw_excl - logw_total,
            neg_inf,
        )

    move = has_other & (random.uniform(rng_key, dtype=dtype) < jnp.exp(log_move))
    new_state = jax.tree.map(
        lambda new, old: jnp.where(move, jnp.asarray(new, dtype=old.dtype), old),
        chosen_excl,
        current_state,
    )
    return new_state, move


def _univariate_nurs(
    rng_key: PRNGKey,
    slice_fn: Callable,
    current_state,
    step_size: float,
    max_doublings: int,
    threshold: float,
    selection: str,
    vectorize_doublings: bool,
    jitter: float,
):
    """One univariate No-Underrun Sampler (NURS) step along ``slice_fn``."""
    if jnp.ndim(step_size) != 0:
        raise ValueError(
            "step_size must be a scalar; scale directions per dimension through "
            f"the proposal instead, got shape {jnp.shape(step_size)}"
        )
    current_state = jax.tree.map(jnp.asarray, current_state)
    raw_logw0 = jnp.asarray(current_state.logdensity)
    dtype = (
        raw_logw0.dtype
        if jnp.issubdtype(raw_logw0.dtype, jnp.floating)
        else jnp.result_type(raw_logw0, float)
    )
    logw0 = jnp.asarray(raw_logw0, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    check_stop = threshold > 0.0
    log_eps = jnp.asarray(jnp.log(threshold), dtype=dtype) if check_stop else neg_inf

    jitter_key, dir_key, loop_key, sel_key = random.split(rng_key, 4)
    # Jitter the spacing rather than shift the start point (Bou-Rabee et al.
    # 2025, Algorithm 2), which would cost an extra, sequential evaluation.
    h = jnp.asarray(step_size, dtype=dtype) * random.uniform(
        jitter_key, minval=1.0 - jitter, maxval=1.0 + jitter, dtype=dtype
    )

    orbit = _NURSOrbit(
        left_idx=jnp.asarray(0),
        right_idx=jnp.asarray(0),
        logw_left=logw0,
        logw_right=logw0,
        logw_excl=neg_inf,
        chosen_excl=current_state,
        chosen_logw=neg_inf,
        num_doublings=jnp.asarray(0),
        stopped=jnp.asarray(False),
    )

    def eval_offsets(offsets: Array):
        states, valid = jax.vmap(slice_fn)(offsets.astype(dtype) * h)
        logw = jnp.asarray(states.logdensity, dtype=dtype)
        # A NaN counts as zero density: it would spoil the sums over the orbit
        # and cancel the whole move.
        return states, jnp.where(valid & ~jnp.isnan(logw), logw, neg_inf)

    if max_doublings > 0:
        go_rights = random.bernoulli(dir_key, 0.5, (max_doublings,))
        round_keys = random.split(loop_key, max_doublings)

        if vectorize_doublings:
            # Precompute all 2^M - 1 offsets from the coin flips and evaluate
            # the entire lattice in a single vectorized vmap wave.
            lf = jnp.asarray(0)
            rt = jnp.asarray(0)
            offset_chunks = []
            for j in range(1, max_doublings + 1):
                n_ext = 1 << (j - 1)
                go_right = go_rights[j - 1]
                base = jnp.where(go_right, rt + 1, lf - n_ext)
                offset_chunks.append(base + jnp.arange(n_ext))
                lf = jnp.where(go_right, lf, lf - n_ext)
                rt = jnp.where(go_right, rt + n_ext, rt)

            all_offsets = jnp.concatenate(offset_chunks, axis=0)
            all_states, all_logw = eval_offsets(all_offsets)

            start = 0
            for j in range(1, max_doublings + 1):
                n_ext = 1 << (j - 1)
                end = start + n_ext
                kg, km = random.split(round_keys[j - 1])
                ext_states = jax.tree.map(lambda x: x[start:end], all_states)
                ext_logw = all_logw[start:end]
                orbit = _nurs_merge_round(
                    orbit,
                    ext_states,
                    ext_logw,
                    go_rights[j - 1],
                    logw0,
                    log_eps,
                    check_stop,
                    kg,
                    km,
                )
                start = end
        else:
            for j in range(1, max_doublings + 1):
                n_ext = 1 << (j - 1)
                go_right = go_rights[j - 1]
                kg, km = random.split(round_keys[j - 1])

                def _eval_round(
                    o: _NURSOrbit,
                    _n_ext=n_ext,
                    _go_right=go_right,
                    _kg=kg,
                    _km=km,
                ) -> _NURSOrbit:
                    base = jnp.where(_go_right, o.right_idx + 1, o.left_idx - _n_ext)
                    offsets = base + jnp.arange(_n_ext)
                    ext_states, ext_logw = eval_offsets(offsets)
                    return _nurs_merge_round(
                        o,
                        ext_states,
                        ext_logw,
                        _go_right,
                        logw0,
                        log_eps,
                        check_stop,
                        _kg,
                        _km,
                    )

                orbit = jax.lax.cond(
                    orbit.stopped,
                    lambda o: o,
                    _eval_round,
                    orbit,
                )

    new_state, is_accepted = _nurs_select(
        sel_key,
        current_state,
        orbit.chosen_excl,
        logw0,
        orbit.logw_excl,
        orbit.chosen_logw,
        selection,
    )
    orbit_size = orbit.right_idx - orbit.left_idx + 1
    info = NURSInfo(
        is_accepted=is_accepted,
        num_doublings=orbit.num_doublings,
        orbit_size=orbit_size,
        step_size=h,
    )
    return new_state, info


def build_kernel(
    max_doublings: int = 3,
    threshold: float = 1e-3,
    selection: str = "metropolized",
    vectorize_doublings: bool = True,
    jitter: float = 0.5,
) -> Callable:
    """Build a No-Underrun Sampler (NURS) kernel driven by a proposal generator.

    NURS (Bou-Rabee et al. 2025) is a gradient-free hit-and-run sampler that
    reuses the exact ``proposal_generator(rng_key, position, logdensity_fn) ->
    slice_fn(t) -> (state, is_valid)`` contract of
    :func:`blackjax.mcmc.slice.build_kernel`. At each step it jitters the lattice
    spacing ``h ~ Uniform(1 - jitter, 1 + jitter) * step_size``, expands a
    symmetric dyadic lattice orbit along ``slice_fn`` until the No-Underrun
    condition holds or ``max_doublings`` is reached, and draws the next state
    from the orbit.

    This departs from Algorithm 2 of Bou-Rabee et al. (2025) in three ways, all
    of which keep the kernel reversible:

    - The lattice spacing is jittered instead of shifting the start point with a
      Metropolis step.
    - The default selection is Metropolized on ``O \\ {theta_0}`` (Liu 1996),
      which leaves the current point more often than the paper's categorical
      selection.
    - An orbit stops when the *sum* of its two endpoint densities is at most
      ``threshold`` times the sum over the orbit. Equation (3) of the paper
      compares their maximum with ``threshold * h`` times that sum, so its
      thresholds do not carry over. Orbits without any mass never stop.

    Parameters
    ----------
    max_doublings
        Maximum number of doubling rounds (orbit size at most
        ``2 ** max_doublings``, default ``3``).
    threshold
        Endpoint-to-total mass stopping threshold ``eps`` (default ``1e-3``).
        Set to ``0.0`` to disable early stopping.
    selection
        Orbit selection rule: ``"metropolized"`` (default, Metropolized
        sampling on ``O \\ {theta_0}``) or ``"categorical"`` (categorical
        sampling on ``O``).
    vectorize_doublings
        If ``True`` (default), precompute all ``2 ** max_doublings - 1``
        lattice offsets from the direction flips and evaluate them in a single
        ``jax.vmap`` wave (matching :func:`doubling` and faster under batched /
        GPU workloads). If ``False``, evaluate each doubling round lazily under
        ``jax.lax.cond`` so early stopping avoids further target evaluations.
    jitter
        Relative spread of the lattice spacing, in ``[0, 1)`` (default
        ``0.5``). ``0`` fixes the spacing, which makes the chain reducible when
        directions take finitely many values (e.g. one-dimensional targets).

    Returns
    -------
    A kernel ``(rng_key, state, logdensity_fn, proposal_generator,
    step_size=1.0) -> (new_state, NURSInfo)``.
    """
    if max_doublings < 0:
        raise ValueError(f"max_doublings must be >= 0, got {max_doublings}")
    if threshold < 0.0:
        raise ValueError(f"threshold must be >= 0.0, got {threshold}")
    if selection not in ("metropolized", "categorical"):
        raise ValueError(
            f"selection must be 'metropolized' or 'categorical', got {selection!r}"
        )
    if not 0.0 <= jitter < 1.0:
        raise ValueError(f"jitter must be in [0, 1), got {jitter}")

    def kernel(
        rng_key: PRNGKey,
        state: SliceState,
        logdensity_fn: Callable,
        proposal_generator: Callable,
        step_size: float = 1.0,
    ) -> tuple[SliceState, NURSInfo]:
        prop_key, nurs_key = random.split(rng_key)
        slice_fn = proposal_generator(prop_key, state.position, logdensity_fn)
        new_state, info = _univariate_nurs(
            nurs_key,
            slice_fn,
            state,
            step_size,
            max_doublings,
            threshold,
            selection,
            vectorize_doublings,
            jitter,
        )
        return new_state, info

    return kernel


def as_top_level_api(
    logdensity_fn: Callable,
    *,
    step_size: float = 1.0,
    proposal_generator: Callable = direction_proposal(),
    max_doublings: int = 3,
    threshold: float = 1e-3,
    selection: str = "metropolized",
    vectorize_doublings: bool = True,
    jitter: float = 0.5,
) -> SamplingAlgorithm:
    """No-Underrun Sampler (NURS), ``blackjax.nurs``.

    A gradient-free, locally adaptive hit-and-run MCMC kernel (Bou-Rabee et al.
    2025). Each step draws a line via ``proposal_generator`` (default
    :func:`direction_proposal`, isotropic unit directions), builds a symmetric
    dyadic lattice orbit with jittered spacing ``h ~ Uniform(1 - jitter, 1 +
    jitter) * step_size``, and selects the next state from the orbit. See
    :func:`build_kernel` for how this differs from the paper's Algorithm 2.

    Examples
    --------

    .. code::

        sampler = blackjax.nurs(logdensity_fn, step_size=1.0)
        state = sampler.init(position)
        new_state, info = sampler.step(rng_key, state)

    Parameters
    ----------
    logdensity_fn
        Log-density of the distribution to sample from.
    step_size
        Base lattice spacing ``h`` along the proposed direction (default
        ``1.0``).
    proposal_generator
        Proposal generator ``(rng_key, position, logdensity_fn) -> slice_fn``,
        where ``slice_fn(t) -> (state, is_valid)``. Defaults to
        ``direction_proposal()``.
    max_doublings
        Maximum number of orbit doublings (default ``3``, up to 8 lattice
        points).
    threshold
        Endpoint-to-total mass stopping threshold ``eps`` (default ``1e-3``).
    selection
        ``"metropolized"`` (default) or ``"categorical"``.
    vectorize_doublings
        If ``True`` (default), evaluate all ``2 ** max_doublings - 1`` lattice
        points in a single ``jax.vmap`` wave; if ``False``, stop lazily per
        doubling round.
    jitter
        Relative spread of the lattice spacing, in ``[0, 1)`` (default
        ``0.5``).

    Returns
    -------
    A ``SamplingAlgorithm``.
    """
    kernel = build_kernel(
        max_doublings=max_doublings,
        threshold=threshold,
        selection=selection,
        vectorize_doublings=vectorize_doublings,
        jitter=jitter,
    )
    return build_sampling_algorithm(
        kernel, init, logdensity_fn, kernel_args=(proposal_generator, step_size)
    )
