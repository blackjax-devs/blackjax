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
"""Public API for the Slice sampling family.

Every slice update is univariate: a one-dimensional slice through the current
point. Multivariate behaviour is determined entirely by the proposal generator
that produces the line, ``proposal_generator(rng_key, position, logdensity_fn)
-> slice_fn`` with ``slice_fn(t) -> (state, is_valid)``. The candidate state is
threaded straight through the kernel, so a proposal can record extra quantities
on it.

Samplers built on this spine:

1. Multivariate slice: one univariate slice along a random direction. This is
   the top-level ``blackjax.slice_sampling`` (:func:`as_top_level_api`), with
   the direction drawn by :func:`direction_proposal` (a ``scale``-shaped random
   direction, unit by default). Chaining such random-direction moves is the
   hit-and-run strategy.

2. Coordinate-wise (slice-within-Gibbs, :func:`coordinate_slice`): sweep the
   coordinate axes in turn, updating each full conditional with a univariate
   slice.

3. No-Underrun Sampler (NURS, :func:`nurs`): a gradient-free, locally adaptive
   hit-and-run sampler (Bou-Rabee et al. 2025) that builds a symmetric dyadic
   lattice orbit along the proposed line until the endpoints carry negligible
   mass relative to the orbit, then draws from the orbit via Metropolized or
   categorical selection.

For the slice samplers (not NURS), the one-dimensional interval is built by the
stepping-out or doubling procedure of Neal (2003), passed as a callable
(``interval=stepping_out`` or ``interval=doubling``), then narrowed by
shrinkage to draw the new point. Doubling additionally applies the Fig. 6
acceptance test. Additional constraints are not built in but added downstream
by overriding the proposal, which gates on ``is_valid`` and may record extra
quantities on the state.

References
----------
.. [1] Radford M. Neal, "Slice sampling", The Annals of Statistics,
   Ann. Statist. 31(3), 705-767, (June 2003).
.. [2] Nawaf Bou-Rabee, Bob Carpenter, Sifan Liu, and Stefan Oberdörster,
   "The No-Underrun Sampler: A Locally-Adaptive, Gradient-Free MCMC Method",
   arXiv:2501.18548 (2025).
"""

from collections.abc import Callable
from typing import NamedTuple, TypeAlias

import jax
import jax.flatten_util
import jax.numpy as jnp
from jax import random

from blackjax.base import SamplingAlgorithm, build_sampling_algorithm
from blackjax.types import Array, ArrayLikeTree, ArrayTree, PRNGKey
from blackjax.util import generate_gaussian_noise

AcceptFn: TypeAlias = Callable[[Array], Array]

__all__ = [
    "SliceState",
    "SliceInfo",
    "NURSInfo",
    "init",
    "build_kernel",
    "build_coordinate_kernel",
    "build_nurs_kernel",
    "as_top_level_api",
    "coordinate_slice",
    "nurs",
    "direction_proposal",
    "coordinate_proposal",
    "sample_direction",
    "stepping_out",
    "doubling",
    "random_order",
    "fixed_order",
]


class SliceState(NamedTuple):
    """State of the Slice sampling chain.

    position
        Current position of the chain.
    logdensity
        Log-density of the target at ``position``.

    """

    position: ArrayLikeTree
    logdensity: float


class SliceInfo(NamedTuple):
    """Additional information on a Slice sampling transition.

    is_accepted
        Whether shrinkage found a valid point within ``max_shrinkage`` steps.
        Always ``True`` for an unconstrained target (the slice always contains
        the current point); can be ``False`` when the proposal gates a
        constraint into ``is_valid`` and the budget is exhausted, leaving the
        chain in place.
        For the coordinate sweep it is ``True`` only if every coordinate
        succeeded.
    num_expansions
        Number of interval expansions (stepping-out steps or doublings).
        Summed over coordinates for the sweep.
    num_shrink
        Number of shrinkage evaluations taken to find the new point.
        Summed over coordinates for the sweep.
    bracket_left, bracket_right
        The realized slice bracket in the 1-D slice coordinate ``t``, where the
        current point sits at ``t = 0`` (so typically
        ``bracket_left <= 0 <= bracket_right``). For the multivariate slice these
        are scalars; for the coordinate sweep they are per-axis ``t`` values, a
        PyTree aligned with ``position``. The bracket width is
        ``bracket_right - bracket_left``.

    """

    is_accepted: Array
    num_expansions: Array
    num_shrink: Array
    bracket_left: ArrayTree
    bracket_right: ArrayTree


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


def init(position: ArrayLikeTree, logdensity_fn: Callable) -> SliceState:
    """Create an initial state from a position and log-density function."""
    return SliceState(position, logdensity_fn(position))


def stepping_out(
    rng_key: PRNGKey, in_slice: Callable, width: float, max_expansions: int
) -> tuple[Array, Array, Array, AcceptFn]:
    """Neal (2003) Fig. 3 stepping-out interval, in t-space (x0 at t=0).

    An interval procedure is a pluggable callable (pass it as
    ``interval=stepping_out``). It returns its own acceptance test so the kernel
    never branches on a name; stepping-out needs none, so ``accept_fn`` always
    returns ``True``.

    Returns
    -------
    The tuple ``(left, right, num_expansions, accept_fn)``: the bracket
    endpoints, the number of expansions, and the acceptance test.
    """
    u_key, jk_key = random.split(rng_key)
    dtype = jnp.result_type(float, width)
    u = random.uniform(u_key, dtype=dtype)
    left = -width * u
    right = left + width

    v = random.uniform(jk_key, dtype=dtype)
    j = jnp.floor(max_expansions * v).astype(int)
    k = (max_expansions - 1) - j

    # The in-slice test of each bracket end is computed once, in the loop body,
    # and carried in the loop state. Evaluating it in the loop condition instead
    # makes it run twice per step under ``vmap`` (to decide whether to continue
    # and to select which elements to update); the two copies can round
    # differently in float32, and the loop then never ends.
    def cond(carry):
        _, n, inside = carry
        return inside & (n > 0)

    def expand(step):
        def body(carry):
            t, n, _ = carry
            return t + step, n - 1, in_slice(t + step)

        return body

    left, jl, _ = jax.lax.while_loop(cond, expand(-width), (left, j, in_slice(left)))
    right, kr, _ = jax.lax.while_loop(cond, expand(width), (right, k, in_slice(right)))
    num_expansions = (j - jl) + (k - kr)
    accept_fn = lambda t: jnp.asarray(True)  # noqa: E731  (stepping-out: no test)
    return left, right, num_expansions, accept_fn


def _best_interval(x: Array) -> Array:
    """Index of the first ``True`` (else the last), for the doubling cap."""
    k = x.shape[0]
    mults = jnp.arange(2 * k, k, -1, dtype=x.dtype)
    shifts = jnp.arange(k, dtype=x.dtype)
    return jnp.argmax(mults * x + shifts).astype(int)


def doubling(
    rng_key: PRNGKey, in_slice: Callable, width: float, max_expansions: int
) -> tuple[Array, Array, Array, AcceptFn]:
    """Neal (2003) Fig. 4 doubling interval, vectorized, in t-space.

    Expands one (randomly chosen) side at a time, doubling the bracket each
    step, until both ends are outside the slice or ``max_expansions`` is hit. A
    pluggable interval callable, like :func:`stepping_out`. Its ``accept_fn`` is
    Neal's Fig. 6 acceptance test bound to this (original) bracket, which is
    required for doubling's reversibility.

    Returns
    -------
    The tuple ``(left, right, num_expansions, accept_fn)``: the bracket
    endpoints, the number of expansions, and the acceptance test.
    """
    key1, key2 = random.split(rng_key)
    dtype = jnp.result_type(float, width)
    initial_left = -width * random.uniform(key1, dtype=dtype)
    initial_right = initial_left + width

    k = max_expansions + 1
    left_expands = random.bernoulli(key2, 0.5, (k,))
    step_widths = width * (2.0 ** jnp.arange(k, dtype=dtype))

    # Exclusive cumsum: level j reflects expansions at steps 0..j-1; index 0 is
    # the initial (un-doubled) interval.
    left_inc = jnp.concatenate(
        [jnp.zeros(1, dtype), jnp.cumsum(jnp.where(left_expands, step_widths, 0))[:-1]]
    )
    right_inc = jnp.concatenate(
        [jnp.zeros(1, dtype), jnp.cumsum(jnp.where(left_expands, 0, step_widths))[:-1]]
    )
    lefts = initial_left - left_inc
    rights = initial_right + right_inc

    both_out = jnp.logical_and(
        jnp.logical_not(jax.vmap(in_slice)(lefts)),
        jnp.logical_not(jax.vmap(in_slice)(rights)),
    )
    idx = _best_interval(both_out.astype(int))
    left, right = lefts[idx], rights[idx]
    accept_fn = lambda t: _doubling_accept(in_slice, t, left, right, width)  # noqa: E731
    return left, right, idx, accept_fn


def _doubling_accept(
    in_slice: Callable, t: Array, left: Array, right: Array, width: float
) -> Array:
    """Neal (2003) Fig. 6 acceptance test for a doubling-found interval.

    Works on the original bracket ``(left, right)`` (not the shrunk one),
    bisecting toward ``t`` until the sub-interval is within ~``width`` (the
    1.1 factor guards round-off), rejecting if the doubling started from ``t``
    would have stopped earlier. ``x0`` is at ``t = 0``.
    """

    def cond(carry):
        left, right, _, ok = carry
        return (right - left > 1.1 * width) & ok

    def body(carry):
        left, right, d, _ = carry
        mid = 0.5 * (left + right)
        d = d | ((0.0 < mid) & (t >= mid)) | ((0.0 >= mid) & (t < mid))
        right = jnp.where(t < mid, mid, right)
        left = jnp.where(t >= mid, mid, left)
        both_out = jnp.logical_not(in_slice(left)) & jnp.logical_not(in_slice(right))
        ok = jnp.logical_not(d & both_out)
        return left, right, d, ok

    _, _, _, ok = jax.lax.while_loop(
        cond, body, (left, right, jnp.asarray(False), jnp.asarray(True))
    )
    return ok


def _shrink(
    rng_key: PRNGKey,
    slice_fn: Callable,
    level: Array,
    accept_fn: Callable,
    left: Array,
    right: Array,
    current_state,
    max_shrinkage: int,
):
    """Neal (2003) Fig. 5 shrinkage, in t-space (x0 at t=0).

    Threads the accepted candidate state through the loop, so whatever the
    proposal records on it (e.g. a nested-sampling ``loglikelihood``) is carried
    out rather than recomputed. Budget-capped; on exhaustion the chain stays put
    (``current_state`` is returned).
    """

    def cond(carry):
        _, _, _, _, n, _, found = carry
        return jnp.logical_not(found) & (n < max_shrinkage)

    def body(carry):
        _, left, right, key, n, state, _ = carry
        key, subkey = random.split(key)
        t = left + random.uniform(subkey, dtype=left.dtype) * (right - left)
        candidate, is_valid = slice_fn(t)
        found = (candidate.logdensity >= level) & is_valid & accept_fn(t)
        left = jnp.where(t < 0.0, t, left)
        right = jnp.where(t >= 0.0, t, right)
        state = jax.tree.map(
            lambda new, old: jnp.where(found, new, old), candidate, state
        )
        return t, left, right, key, n + 1, state, found

    init = (
        jnp.zeros_like(left),
        left,
        right,
        rng_key,
        jnp.asarray(0),
        current_state,
        jnp.asarray(False),
    )
    _, _, _, _, n, state, found = jax.lax.while_loop(cond, body, init)
    return state, n, found


def _univariate_slice(
    rng_key: PRNGKey,
    slice_fn: Callable,
    current_state,
    width: float,
    interval: Callable,
    max_expansions: int,
    max_shrinkage: int,
):
    """One univariate slice through the current point.

    ``slice_fn(t) -> (state, is_valid)`` produces the candidate at coordinate
    ``t``.
    """
    level_key, interval_key, shrink_key = random.split(rng_key, 3)
    # Everything along the slice is drawn in the chain's own dtype: JAX's
    # default float is float64 under x64 and would widen a float32 chain.
    dtype = jnp.result_type(current_state.logdensity)
    level = current_state.logdensity - random.exponential(level_key, dtype=dtype)

    # ``slice_fn(t) -> (state, is_valid)`` is the slice function: it builds the
    # candidate state at coordinate ``t`` (computing whatever it records) and
    # reports whether it is admissible (where a constraint is consumed). A point
    # is in the slice iff its density is above the level and it is valid.
    def in_slice(t):
        candidate, is_valid = slice_fn(t)
        return (candidate.logdensity >= level) & is_valid

    # ``interval`` is a pluggable procedure (doubling / stepping_out) that
    # returns the bracket and its own acceptance test, so there is no name match.
    left, right, num_expansions, accept_fn = interval(
        interval_key, in_slice, jnp.asarray(width, dtype), max_expansions
    )

    new_state, num_shrink, is_accepted = _shrink(
        shrink_key,
        slice_fn,
        level,
        accept_fn,
        left,
        right,
        current_state,
        max_shrinkage,
    )
    info = SliceInfo(
        is_accepted=is_accepted,
        num_expansions=num_expansions,
        num_shrink=num_shrink,
        bracket_left=left,
        bracket_right=right,
    )
    return new_state, info


def build_kernel(
    interval: Callable = doubling,
    max_expansions: int = 10,
    max_shrinkage: int = 100,
) -> Callable:
    """Build a slice kernel driven by a proposal generator.

    The kernel performs one univariate slice using ``proposal_generator``, a
    callable ``(rng_key, position, logdensity_fn) -> slice_fn`` where
    ``slice_fn(t) -> (state, is_valid)`` builds the candidate state at coordinate
    ``t`` and reports whether it is admissible. Because the candidate state is
    threaded straight out, the proposal can record extra quantities on it and
    consume a constraint through ``is_valid``. To sample under a constraint,
    override the proposal generator rather than the kernel.

    Parameters
    ----------
    interval
        Interval-finding procedure, passed directly as a callable. Use
        :func:`doubling` (the default, Neal Fig. 4 with the Fig. 6 acceptance
        test) or :func:`stepping_out` (Neal Fig. 3).
    max_expansions
        Cap on interval expansions (doublings or stepping-out steps).
    max_shrinkage
        Cap on shrinkage evaluations. Bounds the loop; on exhaustion the chain
        stays put.

    Returns
    -------
    A kernel that takes a rng_key, the current state, a log-density function, a
    proposal generator and a bracket width, and returns a new state along with
    information about the transition.
    """

    def kernel(
        rng_key: PRNGKey,
        state: SliceState,
        logdensity_fn: Callable,
        proposal_generator: Callable,
        width: float = 1.0,
    ) -> tuple[SliceState, SliceInfo]:
        prop_key, slice_key = random.split(rng_key)
        slice_fn = proposal_generator(prop_key, state.position, logdensity_fn)
        new_state, info = _univariate_slice(
            slice_key, slice_fn, state, width, interval, max_expansions, max_shrinkage
        )
        return new_state, info

    return kernel


def random_order(rng_key: PRNGKey, d: int) -> Array:
    """A fresh random permutation of the ``d`` coordinate indices (the default)."""
    return random.permutation(rng_key, d)


def fixed_order(rng_key: PRNGKey, d: int) -> Array:
    """Sweep the coordinates in fixed natural order ``0, 1, ..., d - 1``."""
    del rng_key
    return jnp.arange(d)


def coordinate_proposal(
    rng_key: PRNGKey,
    position: ArrayLikeTree,
    logdensity_fn: Callable,
    i: int,
) -> Callable:
    """Default per-axis proposal for the coordinate sweep.

    The coordinate analogue of :func:`direction_proposal`: a unit step along
    flattened axis ``i`` (the one-hot direction ``e_i``), so ``x(t)`` is
    ``position`` with ``flat[i] += t`` and the current point sits at ``t = 0``.
    Shares the ``slice_fn(t) -> (state, is_valid)`` contract of the multivariate
    proposals.

    A constraint is added the same way as on the multivariate path -- by
    overriding the proposal (``axis_proposal``) to gate ``is_valid``; there is no
    built-in constraint argument.
    """
    del rng_key  # the coordinate move is deterministic given the axis
    flat, unravel_fn = jax.flatten_util.ravel_pytree(position)

    def slice_fn(t):
        x = unravel_fn(flat.at[i].add(t))
        return SliceState(x, logdensity_fn(x)), True

    return slice_fn


def build_coordinate_kernel(
    interval: Callable = doubling,
    axis_proposal: Callable = coordinate_proposal,
    coordinate_order: Callable = random_order,
    initial_widths: float | Array = 1.0,
    max_expansions: int = 10,
    max_shrinkage: int = 100,
) -> Callable:
    """Build a coordinate-wise (slice-within-Gibbs) kernel.

    One step updates each scalar coordinate's full conditional with a univariate
    slice, in the order given by ``coordinate_order``, the choice function
    ``(rng_key, d) -> indices`` (:func:`random_order`, the default, or
    :func:`fixed_order`). Each coordinate move is drawn by ``axis_proposal``, the
    per-axis analogue of the multivariate ``proposal_generator``
    (:func:`coordinate_proposal` by default); override it to gate a constraint
    into ``is_valid``. ``initial_widths`` is a scalar (applied to every
    coordinate) or a length-``D`` array of per-coordinate bracket widths.

    Returns
    -------
    A kernel that takes a rng_key, the current state and a log-density function,
    and returns a new state along with information about the transition.
    """

    def kernel(
        rng_key: PRNGKey, state: SliceState, logdensity_fn: Callable
    ) -> tuple[SliceState, SliceInfo]:
        flat0, unravel_fn = jax.flatten_util.ravel_pytree(state.position)
        d = flat0.shape[0]
        widths = jnp.broadcast_to(
            jnp.asarray(initial_widths, flat0.dtype).ravel(), (d,)
        )

        order_key, scan_key = random.split(rng_key)
        # ``coordinate_order`` is the choice function ``(rng_key, d) -> indices``
        # (random_order by default, or fixed_order): which coordinates to update
        # and in what order.
        order = coordinate_order(order_key, d)
        m = order.shape[0]

        def body(carry, inp):
            position, logdensity = carry
            key, i, w = inp
            prop_key, slice_key = random.split(key)
            # Same two steps as the multivariate kernel: build the proposal for
            # this axis, then run the univariate slice along it.
            slice_fn = axis_proposal(prop_key, position, logdensity_fn, i)
            new_state, info = _univariate_slice(
                slice_key,
                slice_fn,
                SliceState(position, logdensity),
                w,
                interval,
                max_expansions,
                max_shrinkage,
            )
            return (new_state.position, new_state.logdensity), info

        keys = random.split(scan_key, m)
        (pos_final, ld_final), swept = jax.lax.scan(
            body, (state.position, state.logdensity), (keys, order, widths[order])
        )
        # The sweep does D univariate slices. Summarise the counters over the
        # sweep, and stitch the per-coordinate bracket endpoints back into the
        # position structure (scatter to natural order, then unravel) so that
        # ``info.bracket_left``/``bracket_right`` align with ``position``.
        stitch = lambda v: unravel_fn(  # noqa: E731
            jnp.zeros(d, v.dtype).at[order].set(v)
        )
        info = SliceInfo(
            is_accepted=jnp.all(swept.is_accepted),
            num_expansions=jnp.sum(swept.num_expansions),
            num_shrink=jnp.sum(swept.num_shrink),
            bracket_left=stitch(swept.bracket_left),
            bracket_right=stitch(swept.bracket_right),
        )
        return SliceState(pos_final, ld_final), info

    return kernel


def sample_direction(
    rng_key: PRNGKey, position: ArrayLikeTree, scale: float | Array = 1.0
) -> ArrayTree:
    """A random slice direction shaped by ``scale`` and normalized to unit length.

    ``scale`` is a scalar (isotropic), a vector (per-coordinate / diagonal) or a
    dense matrix (a full preconditioner, applied as a linear map to
    standard-normal noise, so its covariance is ``scale @ scale.T``). Defaults
    to ``1.0`` (uniformly random unit directions).
    """
    noise = generate_gaussian_noise(rng_key, position, sigma=scale)
    flat, unravel_fn = jax.flatten_util.ravel_pytree(noise)
    return unravel_fn(flat / jnp.linalg.norm(flat))


def direction_proposal(scale: float | Array = 1.0) -> Callable:
    """Proposal-generator factory: slice along a random ``scale``-shaped direction.

    See :func:`sample_direction` for ``scale`` (scalar / vector / dense, unit by
    default). Pass as
    ``slice_sampling(logp, proposal_generator=direction_proposal(scale))``.
    """

    def proposal_generator(rng_key, position, logdensity_fn):
        direction = sample_direction(rng_key, position, scale)

        def slice_fn(t):
            x = jax.tree.map(lambda p, d: p + t * d, position, direction)
            return SliceState(x, logdensity_fn(x)), True

        return slice_fn

    return proposal_generator


def as_top_level_api(
    logdensity_fn: Callable,
    *,
    proposal_generator: Callable = direction_proposal(),
    width: float = 1.0,
    interval: Callable = doubling,
    max_expansions: int = 10,
    max_shrinkage: int = 100,
) -> SamplingAlgorithm:
    """Multivariate slice sampler, ``blackjax.slice_sampling``.

    Each step takes one univariate slice along a random direction (chaining such
    moves is the hit-and-run strategy) drawn by ``proposal_generator``. The
    default :func:`direction_proposal` draws a uniformly random direction; pass
    ``direction_proposal(scale)`` to precondition, or override with your own
    proposal to gate a constraint or record extra quantities on the state, as
    nested sampling does. For coordinate-wise slice-within-Gibbs, use
    :func:`coordinate_slice`.

    Examples
    --------

    A new slice sampling kernel can be initialized and used with the following
    code:

    .. code::

        slice_sampling = blackjax.slice_sampling(logdensity_fn)
        state = slice_sampling.init(position)
        new_state, info = slice_sampling.step(rng_key, state)

    Parameters
    ----------
    logdensity_fn
        Log-density of the distribution to sample from.
    proposal_generator
        Proposal generator ``(rng_key, position, logdensity_fn) -> slice_fn``,
        where ``slice_fn(t) -> (state, is_valid)``. Defaults to
        ``direction_proposal()`` (isotropic unit directions).
    width
        Initial bracket width along the direction (default 1.0).
    interval
        Interval procedure :func:`doubling` (default) or :func:`stepping_out`,
        passed as a callable.
    max_expansions, max_shrinkage
        Caps on interval expansion and shrinkage.

    Returns
    -------
    A ``SamplingAlgorithm``.
    """
    kernel = build_kernel(interval, max_expansions, max_shrinkage)
    return build_sampling_algorithm(
        kernel, init, logdensity_fn, kernel_args=(proposal_generator, width)
    )


def coordinate_slice(
    logdensity_fn: Callable,
    *,
    max_expansions: int = 10,
    initial_widths: float | Array = 1.0,
    interval: Callable = doubling,
    coordinate_order: Callable = random_order,
    axis_proposal: Callable = coordinate_proposal,
    max_shrinkage: int = 100,
) -> SamplingAlgorithm:
    """Coordinate-wise (slice-within-Gibbs) slice sampler.

    Updates each scalar coordinate's full conditional with a univariate slice,
    swept in the order given by ``coordinate_order``. The single-variable
    counterpart to the multivariate :func:`as_top_level_api`.

    Parameters
    ----------
    logdensity_fn
        Log-density of the distribution to sample from.
    max_expansions
        Cap on interval expansions per coordinate (default 10).
    initial_widths
        Scalar or per-coordinate initial bracket width(s) (default 1.0).
    interval
        Interval procedure :func:`doubling` (default) or :func:`stepping_out`,
        passed as a callable.
    coordinate_order
        Choice function ``(rng_key, d) -> indices``, either :func:`random_order`
        (default) or :func:`fixed_order`.
    axis_proposal
        Per-axis proposal ``(rng_key, position, logdensity_fn, i) -> slice_fn``
        (:func:`coordinate_proposal` by default). Override to gate a constraint
        into ``is_valid``, as a custom ``proposal_generator`` does for
        :func:`as_top_level_api`.
    max_shrinkage
        Cap on shrinkage evaluations per coordinate.

    Returns
    -------
    A ``SamplingAlgorithm``.
    """
    kernel = build_coordinate_kernel(
        interval=interval,
        axis_proposal=axis_proposal,
        coordinate_order=coordinate_order,
        initial_widths=initial_widths,
        max_expansions=max_expansions,
        max_shrinkage=max_shrinkage,
    )
    return build_sampling_algorithm(kernel, init, logdensity_fn)


def _sub_orbit_stops(logw: Array, log_eps: Array) -> Array:
    """Theorem 2.1 dyadic sub-orbit stopping check for NURS.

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
    # 2025, Algorithm 1), which would cost an extra, sequential evaluation.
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
        logw = jnp.where(
            valid,
            jnp.asarray(states.logdensity, dtype=dtype),
            neg_inf,
        )
        return states, logw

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


def build_nurs_kernel(
    max_doublings: int = 3,
    threshold: float = 1e-3,
    selection: str = "metropolized",
    vectorize_doublings: bool = True,
    jitter: float = 0.5,
) -> Callable:
    """Build a No-Underrun Sampler (NURS) kernel driven by a proposal generator.

    NURS (Bou-Rabee et al. 2025) is a gradient-free hit-and-run sampler that
    reuses the exact ``proposal_generator(rng_key, position, logdensity_fn) ->
    slice_fn(t) -> (state, is_valid)`` contract of :func:`build_kernel`. At
    each step it jitters the lattice spacing ``h ~ Uniform(1 - jitter, 1 +
    jitter) * step_size``, expands a symmetric dyadic lattice orbit along
    ``slice_fn`` until the Theorem 2.1 endpoint-mass stopping criterion fires
    or ``max_doublings`` is reached, and draws the next state from the orbit.

    This departs from Algorithm 1 of Bou-Rabee et al. (2025) in two ways, both
    of which keep the kernel reversible: the lattice spacing is jittered instead
    of shifting the start point with a Metropolis step, and the default
    selection is Metropolized on ``O \\ {theta_0}`` (Liu 1996), which moves
    further per step than the paper's categorical selection.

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


def nurs(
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
    :func:`build_nurs_kernel` for how this differs from the paper's Algorithm 1.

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
    kernel = build_nurs_kernel(
        max_doublings=max_doublings,
        threshold=threshold,
        selection=selection,
        vectorize_doublings=vectorize_doublings,
        jitter=jitter,
    )
    return build_sampling_algorithm(
        kernel, init, logdensity_fn, kernel_args=(proposal_generator, step_size)
    )
