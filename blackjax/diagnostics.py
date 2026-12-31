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
"""MCMC and variational inference diagnostics."""

from collections.abc import Callable
from typing import NamedTuple, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.fftpack import next_fast_len

from blackjax.types import Array, ArrayLike, ArrayLikeTree, ArrayTree, PRNGKey

#: A real multi-dimensional array -- unlike ArrayLike, excludes the bare
#: Python/numpy scalar branches, since every diagnostic in this module calls
#: .shape/.mean/.var directly on its input (tests pass both jax Arrays and
#: plain numpy arrays, never a bare scalar).
ChainArray: TypeAlias = Array | np.ndarray

__all__ = [
    "potential_scale_reduction",
    "nested_rhat",
    "effective_sample_size",
    "rhat",
    "ess_bulk",
    "ess_tail",
    "pareto_khat",
    "psis_weights",
    "VSBCResult",
    "vsbc",
    "DivergenceConcentrationReport",
    "divergence_concentration",
    "divergence_concentration_from_counts",
    "format_divergence_warning",
    "imq_kernel",
    "kernelized_stein_discrepancy",
]


def _remove_common_offset(x: ChainArray, axes: tuple[int, ...]) -> ChainArray:
    """Preserve differences between chain means before reducing large draws."""
    if not jnp.issubdtype(x.dtype, jnp.floating) or 0 in x.shape:
        return x
    # Use the point of the pooled range closest to zero for each parameter.
    # This keeps the same origin across chains and leaves mixed signs alone.
    lower = x.min(axis=axes, keepdims=True)
    upper = x.max(axis=axes, keepdims=True)
    return x - (lower.clip(0, None) + upper.clip(None, 0))


def potential_scale_reduction(
    input_array: ChainArray, chain_axis: int = 0, sample_axis: int = 1
) -> Array:
    """Gelman and Rubin (1992)'s potential scale reduction for computing multiple MCMC chain convergence.

    Parameters
    ----------
    input_array:
        An array representing multiple chains of MCMC samples. The array must
        contains a chain dimension and a sample dimension.
    chain_axis
        The axis indicating the multiple chains. Default to 0.
    sample_axis
        The axis indicating a single chain of MCMC samples. Default to 1.

    Returns
    -------
    NDArray of the resulting statistics (r-hat), with the chain and sample dimensions squeezed.

    Notes
    -----
    The diagnostic is computed by:

    .. math:: \\hat{R} = \\sqrt{\\frac{\\hat{V}}{W}}

    where :math:`W` is the within-chain variance and :math:`\\hat{V}` is the posterior variance
    estimate for the pooled traces. This is the potential scale reduction factor, which
    converges to unity when each of the traces is a sample from the target posterior. Values
    greater than one indicate that one or more chains have not yet converged :cite:p:`stan_rhat,gelman1992inference`.

    """
    assert input_array.shape[chain_axis] > 1, (
        "potential_scale_reduction as implemented only works for two or more chains."
    )

    num_samples = input_array.shape[sample_axis]
    input_array = _remove_common_offset(input_array, (chain_axis, sample_axis))
    # Compute stats for each chain
    per_chain_mean = input_array.mean(axis=sample_axis, keepdims=True)
    per_chain_var = input_array.var(axis=sample_axis, ddof=1, keepdims=True)
    # Compute between-chain stats
    between_chain_variance = num_samples * per_chain_mean.var(
        axis=chain_axis, ddof=1, keepdims=True
    )
    # Compute within-chain stats
    within_chain_variance = per_chain_var.mean(axis=chain_axis, keepdims=True)
    # Estimate of marginal posterior variance
    rhat_value = jnp.sqrt(
        (between_chain_variance / within_chain_variance + num_samples - 1)
        / (num_samples)
    )
    return rhat_value.squeeze()


def nested_rhat(
    input_array: ChainArray,
    superchain_axis: int = 0,
    chain_axis: int = 1,
    sample_axis: int = 2,
) -> Array:
    r"""Nested :math:`\hat{R}` for assessing MCMC convergence with many short chains.

    Nested :math:`\hat{R}` generalises the potential scale reduction factor to
    a *nested* design where chains are grouped into *superchains*.  It monitors
    the nonstationary variance (related to warmup bias) while the persistent
    variance shrinks with the number of chains, making it well-suited for the
    many-short-chains regime common on GPUs.

    Parameters
    ----------
    input_array
        An array whose axes include a superchain dimension, a chain dimension,
        and a sample dimension.  Any remaining axes are treated as parameter
        dimensions and the diagnostic is computed element-wise over them.
    superchain_axis
        The axis indexing superchains (K).  Default 0.
    chain_axis
        The axis indexing chains within a superchain (M).  Default 1.
    sample_axis
        The axis indexing samples within a chain (N).  Default 2.

    Returns
    -------
    Array
        Nested :math:`\hat{R}_\nu` with the superchain, chain, and sample
        dimensions squeezed out.

    Notes
    -----
    Following Definition 2.2 in :cite:p:`margossian2025nested`, we compute

    .. math::

        \hat{B}_\nu = \frac{1}{K-1}\sum_{k=1}^{K}
            \bigl(\bar{f}^{(\cdot\cdot k)} - \bar{f}^{(\cdots)}\bigr)^2,

    .. math::

        \hat{W}_\nu = \frac{1}{K}\sum_{k=1}^{K}
            \bigl(\hat{B}_k + \hat{W}_k\bigr),

    where :math:`\hat{B}_k` is the between-chain variance within superchain
    *k* (0 when *M* = 1) and :math:`\hat{W}_k` is the within-chain variance
    (0 when *N* = 1).  Then

    .. math::

        \hat{R}_\nu = \sqrt{1 + \frac{\hat{B}_\nu}{\hat{W}_\nu}}.

    When *M* = 1 this is close to, but not the same as,
    :func:`potential_scale_reduction`: the latter has :math:`(N-1)/N` in place of
    the 1 under the square root.

    The chains of a superchain should start from the same point, and different
    superchains from different points. Otherwise the diagnostic cannot detect that
    the chains still depend on where they started.
    """
    K = input_array.shape[superchain_axis]
    M = input_array.shape[chain_axis]
    N = input_array.shape[sample_axis]

    assert K > 1, (
        "nested_rhat requires at least 2 superchains "
        f"(got {K} along superchain_axis={superchain_axis})."
    )
    assert M > 1 or N > 1, (
        "nested_rhat requires either M > 1 (chains per superchain) or "
        "N > 1 (samples per chain)."
    )

    input_array = _remove_common_offset(
        input_array, (superchain_axis, chain_axis, sample_axis)
    )
    # --- means at each level ---
    # chain mean: average over samples for each chain
    # f_bar^(.mk) — shape keeps superchain and chain dims
    chain_mean = jnp.mean(input_array, axis=sample_axis, keepdims=True)

    # superchain mean: average chain means within each superchain
    # f_bar^(..k) — shape keeps superchain dim
    superchain_mean = jnp.mean(chain_mean, axis=chain_axis, keepdims=True)

    # grand mean: average over superchains
    # f_bar^(...)
    grand_mean = jnp.mean(superchain_mean, axis=superchain_axis, keepdims=True)

    # --- between-superchain variance B_hat_nu  (eq. 6) ---
    # 1/(K-1) * sum_k (f_bar^(..k) - f_bar^(...))^2
    B_nu = jnp.sum(
        jnp.square(superchain_mean - grand_mean),
        axis=superchain_axis,
        keepdims=True,
    ) / (K - 1)

    # --- within-superchain components (per superchain k) ---
    # B_hat_k: between-chain variance within superchain k
    if M > 1:
        # 1/(M-1) * sum_m (f_bar^(.mk) - f_bar^(..k))^2
        B_k = jnp.sum(
            jnp.square(chain_mean - superchain_mean),
            axis=chain_axis,
            keepdims=True,
        ) / (M - 1)
    else:
        B_k = jnp.zeros_like(superchain_mean)

    # W_hat_k: within-chain variance
    if N > 1:
        # 1/M * sum_m [ 1/(N-1) * sum_n (f^(nmk) - f_bar^(.mk))^2 ]
        per_chain_var = jnp.sum(
            jnp.square(input_array - chain_mean),
            axis=sample_axis,
            keepdims=True,
        ) / (N - 1)
        W_k = jnp.mean(per_chain_var, axis=chain_axis, keepdims=True)
    else:
        W_k = jnp.zeros_like(superchain_mean)

    # W_hat_nu = 1/K * sum_k (B_hat_k + W_hat_k)   (eq. 7)
    W_nu = jnp.mean(B_k + W_k, axis=superchain_axis, keepdims=True)

    # R_hat_nu = sqrt(1 + B_hat_nu / W_hat_nu)      (eq. 8)
    nested_rhat_value = jnp.sqrt(1.0 + B_nu / W_nu)

    return nested_rhat_value.squeeze()


def rhat(input_array: ChainArray, chain_axis: int = 0, sample_axis: int = 1) -> Array:
    """Rank-normalized split-R̂ (Vehtari et al. 2021).

    The modern improved R̂ diagnostic.  Combines two split-chain R̂ values —
    one on rank-normalized draws and one on rank-normalized *folded* draws —
    and returns the maximum.  The folded component catches scale/variance
    non-convergence that the bulk component can miss.

    This matches the default ``az.rhat(method="rank")`` convention in ArviZ.

    Parameters
    ----------
    input_array
        An array representing multiple chains of MCMC samples. The array must
        contain a chain dimension and a sample dimension.  At least 2 chains
        and at least 4 draws per chain are required.
    chain_axis
        The axis indicating the multiple chains. Default 0.
    sample_axis
        The axis indicating a single chain of MCMC samples. Default 1.

    Returns
    -------
    NDArray of the resulting R̂ values, with chain and sample dimensions
    squeezed.  Values close to 1.0 indicate convergence; values above 1.01
    suggest chains have not converged.

    Notes
    -----
    Algorithm (Vehtari et al. 2021, § 4):

    1. Split each chain in half → 2× chains.
    2. Rank-normalize with the Blom plotting position
       :math:`z_r = \\Phi^{-1}((r - 3/8) / (n + 1/4))` over the joint pool.
    3. Compute the standard split-R̂ on the rank-normalized draws (**bulk**).
    4. Compute the folded draws :math:`|x - \\mathrm{median}(x)|`, rank-normalize
       them, and compute split-R̂ again (**tail**).
    5. Return :math:`\\max(\\hat{R}_{\\text{bulk}}, \\hat{R}_{\\text{tail}})`.

    .. warning::

       ``NaN`` from this function does **not** uniquely mean "the draws
       contained a missing observation".  The folded component subtracts the
       pooled median, so when at least half of a component's pooled draws are
       ``+inf`` (or ``-inf``) the median is infinite and the fold evaluates
       ``inf - inf``, which is ``NaN``.  Such a component returns ``NaN`` from
       :func:`rhat` while containing no ``NaN`` at all — and while
       :func:`ess_bulk` and :func:`ess_tail` still return finite values for it.
       Infinity handling is a separate open question from the missing-data
       contract; this is documented, not yet decided.

    References
    ----------
    .. cite:p:`vehtari2021rank`
    """
    x = _to_standard_axes(jnp.asarray(input_array), chain_axis, sample_axis)
    # Split each chain in half → (2*nchains, nsamples//2, …).
    x_split = _split_chains(x)

    # Bulk: rank-normalize split draws, then compute split-R̂.
    x_rn = _rank_normalize(x_split)
    rhat_bulk = potential_scale_reduction(x_rn, chain_axis=0, sample_axis=1)

    # Tail: fold the split draws about their joint median, rank-normalize,
    # then compute split-R̂.  Catches variance non-convergence.
    nchains_split = x_split.shape[0]
    nsamples_split = x_split.shape[1]
    extra_shape = x_split.shape[2:]
    x_flat = x_split.reshape(nchains_split * nsamples_split, *extra_shape)
    # Global median per trailing dimension (scalar when extra_shape is empty).
    x_folded = jnp.abs(x_split - jnp.median(x_flat, axis=0))
    x_folded_rn = _rank_normalize(x_folded)
    rhat_tail = potential_scale_reduction(x_folded_rn, chain_axis=0, sample_axis=1)

    return jnp.maximum(rhat_bulk, rhat_tail)


def effective_sample_size(
    input_array: ChainArray, chain_axis: int = 0, sample_axis: int = 1
) -> Array:
    """Compute estimate of the effective sample size (ess).

    Parameters
    ----------
    input_array:
        An array representing multiple chains of MCMC samples. The array must
        contains a chain dimension and a sample dimension.
    chain_axis
        The axis indicating the multiple chains. Default to 0.
    sample_axis
        The axis indicating a single chain of MCMC samples. Default to 1.

    Returns
    -------
    NDArray of the resulting statistics (ess), with the chain and sample dimensions squeezed.
    Variables whose within-chain variance is numerically zero have an effective
    sample size of zero.  Variables containing a ``NaN`` draw are undefined and
    report ``NaN``; the reduction is per variable, so an independent finite
    variable is unaffected.  Infinities are ordered values and are not treated
    as missing.

    Notes
    -----
    The basic ess (:math:`N_{\\mathit{eff}}`) diagnostic is computed by:

    .. math:: \\hat{N}_{\\mathit{eff}} = \\frac{MN}{\\hat{\\tau}}

    .. math:: \\hat{\\tau} = -1 + 2 \\sum_{t'=0}^K \\hat{P}_{t'}

    where :math:`M` is the number of chains, :math:`N` the number of draws,
    :math:`\\hat{\\rho}_t` is the estimated _autocorrelation at lag :math:`t`, and
    :math:`K` is the last integer for which :math:`\\hat{P}_{K} = \\hat{\\rho}_{2K} +
    \\hat{\\rho}_{2K+1}` is still positive :cite:p:`stan_ess,gelman1995bayesian`.

    The current implementation is similar to Stan, which uses Geyer's initial monotone sequence
    criterion :cite:p:`geyer1992practical,geyer2011introduction`.

    """
    input_shape = input_array.shape
    sample_axis = sample_axis if sample_axis >= 0 else len(input_shape) + sample_axis
    num_chains = input_shape[chain_axis]
    num_samples = input_shape[sample_axis]
    assert num_samples > 1, (
        f"The input array must have at least 2 samples, got only {num_samples}."
    )

    first_sample = jnp.take(input_array, jnp.array([0]), axis=sample_axis)
    has_within_chain_variation = jnp.any(
        input_array != first_sample,
        axis=(chain_axis, sample_axis),
        keepdims=True,
    )

    input_array = _remove_common_offset(input_array, (chain_axis, sample_axis))
    mean_across_chain = input_array.mean(axis=sample_axis, keepdims=True)
    # Compute autocovariance estimates for every lag for the input array using FFT.
    centered_array = input_array - mean_across_chain
    m = next_fast_len(2 * num_samples)
    ifft_ary = jnp.fft.rfft(centered_array, n=m, axis=sample_axis)
    ifft_ary *= jnp.conjugate(ifft_ary)
    autocov_value = jnp.fft.irfft(ifft_ary, n=m, axis=sample_axis)
    autocov_value = (
        jnp.take(autocov_value, jnp.arange(num_samples), axis=sample_axis) / num_samples
    )
    mean_autocov_var = autocov_value.mean(chain_axis, keepdims=True)
    mean_var0 = (
        jnp.take(mean_autocov_var, jnp.array([0]), axis=sample_axis)
        * num_samples
        / (num_samples - 1.0)
    )
    is_numerically_degenerate = jnp.isfinite(mean_var0) & (
        ~has_within_chain_variation | (mean_var0 <= 0.0)
    )
    weighted_var = mean_var0 * (num_samples - 1.0) / num_samples
    weighted_var = jax.lax.cond(
        num_chains > 1,
        lambda mean_across_chain: (
            weighted_var + mean_across_chain.var(axis=chain_axis, ddof=1, keepdims=True)
        ),
        lambda _: weighted_var,
        operand=mean_across_chain,
    )
    weighted_var = jnp.where(
        is_numerically_degenerate, jnp.ones_like(weighted_var), weighted_var
    )

    # Autocorrelation estimates, one per pair (rho_2t, rho_2t+1). As in Stan
    # (and ArviZ), the pairs examined stop at lag num_samples - 2.
    num_pairs = max((num_samples - 1) // 2, 1)
    mean_autocov_var_tp1 = jnp.take(
        mean_autocov_var, jnp.arange(1, 2 * num_pairs), axis=sample_axis
    )
    rho_hat = jnp.concatenate(
        [
            jnp.ones_like(mean_var0),
            1.0 - (mean_var0 - mean_autocov_var_tp1) / weighted_var,
        ],
        axis=sample_axis,
    )
    rho_hat = jnp.moveaxis(rho_hat, sample_axis, 0)
    rho_hat = rho_hat.reshape((num_pairs, 2) + rho_hat.shape[1:])
    rho_hat_even = rho_hat[:, 0]
    pair_sum = rho_hat[:, 0] + rho_hat[:, 1]

    # Geyer's initial positive sequence: the sum runs over the pairs before
    # the first non-positive one (or before the last pair examined).
    is_positive = pair_sum > 0.0
    last_pair = jnp.where(
        jnp.all(is_positive, axis=0),
        num_pairs - 1,
        jnp.argmin(is_positive, axis=0),
    )

    # Geyer's initial monotone sequence: each pair sum is capped by the
    # previous one, which amounts to a running minimum.
    monotone_sum = jax.lax.cummin(pair_sum, axis=0)
    pair_index = jnp.arange(num_pairs).reshape((-1,) + (1,) * last_pair.ndim)
    positive_sum = jnp.sum(jnp.where(pair_index < last_pair, monotone_sum, 0.0), axis=0)

    # Improved estimate: the even autocorrelation of the pair that stopped
    # the sequence is added once, outside the monotone sequence. Stan keeps
    # it when it is positive or when that pair was itself retained.
    rho_hat_even_last = jnp.take_along_axis(rho_hat_even, last_pair[None], axis=0)[0]
    pair_sum_last = jnp.take_along_axis(pair_sum, last_pair[None], axis=0)[0]
    improved = jnp.where(
        (rho_hat_even_last > 0.0) | (pair_sum_last >= 0.0), rho_hat_even_last, 0.0
    )

    # compute effective sample size
    ess_raw = num_chains * num_samples
    tau_hat = -1.0 + 2.0 * positive_sum + improved

    tau_hat = jnp.maximum(tau_hat, 1 / np.log10(ess_raw))
    ess = ess_raw / tau_hat
    ess = jnp.where(is_numerically_degenerate.squeeze(), 0.0, ess.squeeze())

    # A NaN draw is a missing observation, not a value the estimator can use.
    # Geyer's truncation above gates on partial sums being > 0, and every such
    # comparison is False for NaN, so the truncation collapses and tau_hat
    # falls back to its 1 / log10(MN) floor — manufacturing a large, entirely
    # fictitious sample size.  Report the component as undefined instead.  The
    # reduction runs over the chain and draw axes only, so a contaminated
    # component never poisons an independent finite one, and ``.squeeze()``
    # mirrors the squeeze applied to ``ess`` just above.
    has_nan = jnp.any(jnp.isnan(input_array), axis=(chain_axis, sample_axis))
    ess = jnp.where(jnp.squeeze(has_nan), jnp.nan, ess)

    return ess


def splitR(position, num_chains, superchain_size, func_for_splitR=jnp.square):
    """:func:`nested_rhat` of ``func_for_splitR`` at the current position of each chain.

    Parameters
    ----------
    position
        Positions of the chains, with a leading axis of length ``num_chains``.
        Consecutive chains belong to the same superchain.
    num_chains
        Total number of chains.
    superchain_size
        Number of chains per superchain, at least 2.
    func_for_splitR
        Function of one position, returning a one-dimensional array.

    Returns
    -------
    One value per output of ``func_for_splitR``.
    """
    values = jax.vmap(func_for_splitR)(position)  # shape = (# chains, # func)
    num_superchains = num_chains // superchain_size
    draws = values.reshape(num_superchains, superchain_size, 1, values.shape[-1])
    return nested_rhat(draws).reshape(values.shape[-1])


def _to_standard_axes(x: Array, chain_axis: int, sample_axis: int) -> Array:
    """Move chain and sample dimensions to positions 0 and 1 via ``jnp.transpose``.

    All other dimensions are appended in their original relative order.  The
    function handles negative axis indices correctly.
    """
    ndim = x.ndim
    c = chain_axis % ndim
    s = sample_axis % ndim
    rest = [i for i in range(ndim) if i != c and i != s]
    return jnp.transpose(x, [c, s] + rest)


def _split_chains(x: Array) -> Array:
    """Split each chain in half along the sample axis (axis 1).

    Parameters
    ----------
    x
        Array of shape ``(nchains, nsamples, …)``.  If ``nsamples`` is odd the
        middle sample is dropped so both halves are equal-length, as in Stan
        and ArviZ.

    Returns
    -------
    Array of shape ``(2 * nchains, nsamples // 2, …)``.
    """
    nsamples = x.shape[1]
    half = nsamples // 2
    first = x[:, :half]
    second = x[:, nsamples - half :]
    return jnp.concatenate([first, second], axis=0)


def _average_ranks(x_flat: Array) -> Array:
    """One-indexed ranks along axis 0, averaging the ranks of tied values.

    Equal values form a *tie group* and all receive the mean of the ordinal
    ranks that the group spans.  This makes the ranking invariant to the
    permutation of the pooled draws, which ordinal (``argsort``-of-``argsort``)
    ranking is not.

    Parameters
    ----------
    x_flat
        Array of shape ``(n, …)``; ranks are computed along axis 0
        independently for each element of the trailing dimensions.

    Returns
    -------
    Array of the same shape holding 1-indexed average ranks.

    Notes
    -----
    The implementation is written with sort and cumulative-reduction
    primitives only, so it is ``jit``/``vmap``-compatible and has no
    data-dependent shapes.

    A ``NaN`` is a missing or invalid observation, not an ordered value that
    could be tied with anything, so a component containing one cannot be
    ranked: the whole component returns ``NaN``.  The reduction runs over
    axis 0 alone, so an invalid component never poisons an independent finite
    sibling.

    Infinities are ordered values and are ranked normally *by this function*.
    That does not make the whole diagnostic pipeline infinity-safe: see the
    note on folding in :func:`rhat`.
    """
    n = x_flat.shape[0]
    extra_shape = x_flat.shape[1:]

    order = jnp.argsort(x_flat, axis=0)
    x_sorted = jnp.take_along_axis(x_flat, order, axis=0)

    # Adjacent sorted entries share a tie group when they are equal.
    same_as_prev = x_sorted[1:] == x_sorted[:-1]
    true_row = jnp.ones((1, *extra_shape), dtype=bool)
    is_first = jnp.concatenate([true_row, ~same_as_prev], axis=0)
    is_last = jnp.concatenate([~same_as_prev, true_row], axis=0)

    positions = jnp.broadcast_to(
        jnp.arange(n).reshape((n, *(1,) * len(extra_shape))), x_flat.shape
    )
    # Running max/min of the group boundary markers gives, for every sorted
    # position, the first and last 0-indexed position of its tie group.
    group_start = jax.lax.cummax(jnp.where(is_first, positions, 0), axis=0)
    group_end = jax.lax.cummin(
        jnp.where(is_last, positions, n - 1), axis=0, reverse=True
    )

    # Mean of the 1-indexed ordinal ranks spanned by the group.
    avg_rank_sorted = (group_start + group_end) / 2.0 + 1.0

    # Scatter back to the original positions.
    inverse = jnp.argsort(order, axis=0)
    ranks = jnp.take_along_axis(avg_rank_sorted, inverse, axis=0)

    # A component holding a missing observation has no valid ranking.
    contaminated = jnp.any(jnp.isnan(x_flat), axis=0, keepdims=True)
    return jnp.where(contaminated, jnp.nan, ranks)


def _propagate_nan_components(value: Array, x: Array) -> Array:
    """Set the entries of ``value`` whose draws contain a ``NaN`` to ``NaN``.

    Parameters
    ----------
    value
        Diagnostic values of shape ``x.shape[2:]``.
    x
        Draws of shape ``(nchains, nsamples, …)``.

    Returns
    -------
    ``value`` with every contaminated component replaced by ``NaN``.

    Notes
    -----
    The reduction runs over the chain and draw axes only, so a component
    holding a missing observation never poisons an independent finite one.

    ``x`` here is the *split* array, so with an odd number of draws the middle
    draw has already been trimmed by :func:`_split_chains` and a ``NaN``
    sitting only in that draw is not seen.  The contract is therefore "a
    ``NaN`` among the draws the diagnostic actually uses", which is narrower
    than "a ``NaN`` anywhere in the input".

    The guard is needed because the estimators downstream do not propagate
    ``NaN`` on their own.  Geyer's initial-positive-sequence truncation in
    :func:`effective_sample_size` compares partial autocorrelation sums
    against zero; every such comparison is ``False`` for ``NaN``, so the
    truncation collapses and :math:`\\hat{\\tau}` falls back to its
    ``1 / log10(MN)`` floor — turning an all-``NaN`` input into a large and
    entirely fictitious sample size instead of ``NaN``.
    """
    contaminated = jnp.any(jnp.isnan(x), axis=(0, 1))
    # ``effective_sample_size`` ends with a bare ``.squeeze()``, which drops
    # genuine size-1 event axes as well as the chain/draw axes.  Squeeze the
    # mask the same way, or ``jnp.where`` broadcasts a (…, 1) mask against a
    # squeezed value and silently changes both the shape and the numbers.
    return jnp.where(jnp.squeeze(contaminated), jnp.nan, value)


def _rank_normalize(x: Array) -> Array:
    """Rank-normalize draws using the Blom plotting position.

    Ranks are computed over the joint pool of all ``nchains * nsamples`` values
    independently for each element of the trailing dimensions.

    Parameters
    ----------
    x
        Array of shape ``(nchains, nsamples, …)`` with chains on axis 0 and
        draws on axis 1.

    Returns
    -------
    Array of the same shape containing rank-normalized z-scores.

    Notes
    -----
    The plotting position follows Vehtari et al. (2021), equation (12):

    .. math:: z_r = \\Phi^{-1}\\!\\left(\\frac{r - 3/8}{n + 1/4}\\right)

    where :math:`r` is the 1-indexed rank and :math:`n = \\text{nchains}
    \\times \\text{nsamples}`.

    Tied draws receive the *average* of the ordinal ranks their tie group
    spans (see :func:`_average_ranks`), matching Vehtari et al. (2021) and
    ``scipy.stats.rankdata(method="average")``.  Ordinal ranking would give
    equal values different scores depending on where they sit in the pooled
    array, manufacturing chain/time structure out of ties — a constant input
    would acquire a spurious spread, and repeated states would inflate R̂ and
    deflate bulk ESS.  The damage scales with how large and how scattered the
    tie groups are: it is severe for indicator and discrete observables, and
    mild for rejection repeats in a continuous chain, where the repeats form
    short contiguous runs.  A constant input now maps to a constant field of
    zeros, leaving R̂ undefined (0/0) and the ESS degeneracy guard free to
    report 0.
    """
    nchains, nsamples = x.shape[0], x.shape[1]
    extra_shape = x.shape[2:]
    n = nchains * nsamples

    # Pool chains and draws into the leading axis: (n, …extra).
    x_flat = x.reshape(n, *extra_shape)

    # Average ranks, so that tied draws receive identical scores.
    ranks = _average_ranks(x_flat)

    # Blom plotting position.
    z = jax.scipy.special.ndtri((ranks - 3.0 / 8) / (n + 1.0 / 4))

    return z.reshape(nchains, nsamples, *extra_shape)


def ess_bulk(
    input_array: ChainArray, chain_axis: int = 0, sample_axis: int = 1
) -> Array:
    """Bulk effective sample size (rank-normalized split-chain ESS).

    Computes the bulk ESS from Vehtari et al. (2021): rank-normalizes draws
    after splitting each chain in half, then applies the standard
    autocorrelation-based :func:`effective_sample_size` estimator.  This
    diagnostic is robust to non-stationarity and multimodality.

    Parameters
    ----------
    input_array
        An array representing multiple chains of MCMC samples. The array must
        contain a chain dimension and a sample dimension.
    chain_axis
        The axis indicating the multiple chains. Default 0.
    sample_axis
        The axis indicating a single chain of MCMC samples. Default 1.

    Returns
    -------
    NDArray of the resulting bulk-ESS, with chain and sample dimensions squeezed.

    Notes
    -----
    Algorithm:

    1. Split each chain in half → 2× chains.
    2. Pool all draws and rank-normalize with :math:`z_r = \\Phi^{-1}((r-3/8)/(n+1/4))`.
    3. Apply :func:`effective_sample_size` to the rank-normalized draws.

    References
    ----------
    .. cite:p:`vehtari2021rank`
    """
    x = _to_standard_axes(jnp.asarray(input_array), chain_axis, sample_axis)
    x_split = _split_chains(x)
    x_rn = _rank_normalize(x_split)
    # A contaminated component is already all-NaN after _rank_normalize, and
    # effective_sample_size propagates that on its own.
    return effective_sample_size(x_rn)


def ess_tail(
    input_array: ChainArray,
    chain_axis: int = 0,
    sample_axis: int = 1,
    prob: float = 0.90,
) -> Array:
    """Tail effective sample size.

    Computes the tail ESS from Vehtari et al. (2021) as the minimum of the
    ESS of the lower- and upper-tail indicator functions applied to split-chain
    draws.

    The tail quantiles are determined by ``prob``: the lower tail uses the
    ``(1 - prob) / 2`` quantile and the upper tail uses the
    ``(1 + prob) / 2`` quantile.  The default ``prob=0.90`` corresponds to
    the 5th/95th percentiles, matching ArviZ's default ``prob=(0.05, 0.95)``.

    .. warning::

       The agreement with ``az.ess(method="tail")`` holds for **continuous**
       draws only.  The upper-tail indicator here is
       :math:`\\mathbf{1}(x \\ge q_{\\text{high}})`, whereas Vehtari et al.
       and ArviZ use :math:`\\mathbf{1}(x \\le q)` for both tails.  On
       continuous draws the two are exact complements and the ESS is
       identical, but on tied draws they are not: for iid Bernoulli(0.1),
       :math:`P(x \\ge q_{95})` is 0.097 rather than 0.05, and for a 5-level
       grid it is 0.21.  This is a separate known defect in the tail
       estimator's tie handling, tracked independently of the
       rank-normalization fix; note that simply switching to ``<=`` does not
       resolve it, since that indicator is identically 1 on such draws and
       would be reported as degenerate.

    Parameters
    ----------
    input_array
        An array representing multiple chains of MCMC samples. The array must
        contain a chain dimension and a sample dimension.
    chain_axis
        The axis indicating the multiple chains. Default 0.
    sample_axis
        The axis indicating a single chain of MCMC samples. Default 1.
    prob
        Central-interval probability that determines the tail quantiles.
        Lower quantile: ``(1 - prob) / 2``; upper quantile:
        ``(1 + prob) / 2``.  Default ``0.90`` gives the 5th/95th-percentile
        tail, matching ``az.ess(method="tail")`` (ArviZ default).

    Returns
    -------
    NDArray of the resulting tail-ESS, with chain and sample dimensions squeezed.

    Notes
    -----
    Algorithm:

    1. Split each chain in half → 2× chains.
    2. Compute pooled lower/upper quantiles (at ``(1-prob)/2`` and
       ``(1+prob)/2``) across all split chains and draws.
    3. Form indicator series :math:`\\mathbf{1}(x \\le q_{\\text{low}})` and
       :math:`\\mathbf{1}(x \\ge q_{\\text{high}})`.
    4. Compute :func:`effective_sample_size` for each indicator.
    5. Return :math:`\\min(\\text{ESS}_\\text{lower}, \\text{ESS}_\\text{upper})`.

    References
    ----------
    .. cite:p:`vehtari2021rank`
    """
    x = _to_standard_axes(jnp.asarray(input_array), chain_axis, sample_axis)
    x_split = _split_chains(x)

    extra_shape = x.shape[2:]

    # Tail quantiles derived from the central-interval probability.
    q_low = (1.0 - prob) / 2.0
    q_high = (1.0 + prob) / 2.0

    # Pooled quantiles over all chains and draws (before splitting, so an odd
    # middle draw still counts, as in ArviZ), per trailing dimension.
    x_flat = x.reshape(x.shape[0] * x.shape[1], *extra_shape)
    q_lo = jnp.quantile(x_flat, q_low, axis=0)
    q_hi = jnp.quantile(x_flat, q_high, axis=0)

    # Indicator series (float for ESS computation).
    # Broadcast q_lo/q_hi over the (chain, draw) leading axes.
    I_lower = (x_split <= q_lo[None, None]).astype(float)
    I_upper = (x_split >= q_hi[None, None]).astype(float)

    ess_lower = effective_sample_size(I_lower)
    ess_upper = effective_sample_size(I_upper)

    # A NaN draw makes the pooled quantiles NaN, every indicator comparison
    # False, and the resulting all-zero series degenerate — which would report
    # 0 rather than "undefined".  Guard once on the reduced value: the
    # indicators themselves are never NaN, so the estimator cannot propagate
    # this on its own the way it does for ess_bulk.
    return _propagate_nan_components(jnp.minimum(ess_lower, ess_upper), x_split)


def pareto_khat(x: ArrayLike, tail: str = "both", tail_frac: float = 0.10) -> Array:
    """Pareto shape parameter k̂ for tail diagnosis.

    Fits a Generalised Pareto Distribution (GPD) to the upper and/or lower
    tail of a 1-D sample and returns the estimated shape parameter k̂.

    Parameters
    ----------
    x
        1-D array of draws (or any array; it is ravelled before use).
    tail
        Which tail to fit: ``"upper"``, ``"lower"``, or ``"both"`` (default).
        When ``"both"``, returns the maximum of the two k̂ estimates.
    tail_frac
        Fraction of samples used as the tail. Default 0.10 (10 %).
        A minimum of 5 tail samples is always enforced.

    Returns
    -------
    Scalar Array: the Pareto shape estimate k̂.  Values below 0.5 indicate
    reliable tail estimates; 0.5–0.7 are moderate; above 0.7 may be
    unreliable.

    Notes
    -----
    Uses the Zhang & Stephens (2009) empirical-Bayes estimator implemented
    in the internal :func:`_gpdfit`.  The upper tail is modelled directly;
    the lower tail is reflected and modelled as an upper tail.
    """
    if tail not in ("upper", "lower", "both"):
        raise ValueError(f"tail must be 'upper', 'lower', or 'both', got {tail!r}.")

    x_flat = jnp.asarray(x).ravel()
    n = x_flat.shape[0]
    tail_size = max(int(tail_frac * n), 5)
    if n <= tail_size:
        return jnp.asarray(jnp.inf)

    x_sorted = jnp.sort(x_flat)  # ascending

    if tail in ("upper", "both"):
        upper_tail = x_sorted[n - tail_size :]
        threshold_upper = x_sorted[n - tail_size - 1]
        exc_upper = upper_tail - threshold_upper  # >= 0, ascending
        k_upper, _ = _gpdfit(exc_upper)

    if tail in ("lower", "both"):
        # Reflect the lower tail so it becomes an upper-tail problem.
        lower_tail_reflected = -x_sorted[:tail_size][::-1]  # ascending
        threshold_lower = -x_sorted[tail_size]
        exc_lower = lower_tail_reflected - threshold_lower  # >= 0, ascending
        k_lower, _ = _gpdfit(exc_lower)

    if tail == "upper":
        return k_upper
    if tail == "lower":
        return k_lower
    return jnp.maximum(k_upper, k_lower)


def _gpdfit(exceedances: Array) -> tuple[Array, Array]:
    """Empirical Bayes GPD fit via Zhang & Stephens (2009).

    Fits a Generalised Pareto Distribution to ``exceedances`` (a 1-D array of
    non-negative values in *ascending* order) using the Bayesian model-averaging
    estimator.  All operations on fixed-shape arrays so the function is
    JIT-compatible (``exceedances.shape[0]`` must be static).
    """
    n = exceedances.shape[0]  # static at trace time
    prior_bs, prior_k = 3, 10
    m_est = 30 + int(n**0.5)  # static

    # Guard against the degenerate case where all exceedances are zero
    # (e.g. all importance weights equal).  In that case k=0, sigma=0
    # and the caller will leave the tail unchanged.
    tiny = jnp.finfo(exceedances.dtype).tiny
    is_degenerate = exceedances[-1] < tiny
    safe_exc = jnp.where(is_degenerate, jnp.ones_like(exceedances), exceedances)

    # Grid of candidate rate parameters b.
    # If >= 25% of tail exceedances are zero (e.g. ties at the threshold or
    # underflowed tail ratios), fall back to the smallest positive exceedance
    # so the prior scale does not divide by zero.
    q25 = safe_exc[int(n / 4 + 0.5) - 1]
    min_pos = jnp.min(jnp.where(safe_exc >= tiny, safe_exc, safe_exc[-1]))
    scale_exc = jnp.where(q25 >= tiny, q25, min_pos)
    b = 1.0 - jnp.sqrt(m_est / (jnp.arange(1, m_est + 1) - 0.5))
    b = b / (prior_bs * scale_exc)
    b = b + 1.0 / safe_exc[-1]

    # k estimate for each b (mean log1p).
    k_ary = jnp.mean(jnp.log1p(-b[:, None] * safe_exc[None, :]), axis=1)

    # Profile log-likelihood weights.
    len_scale = n * (jnp.log(-b / k_ary) - k_ary - 1.0)
    w = jax.nn.softmax(len_scale)

    # Posterior mean of b, then derive k and sigma.
    b_post = jnp.sum(b * w)
    k = jnp.mean(jnp.log1p(-b_post * safe_exc))
    sigma = -k / b_post
    # Weakly informative prior shrinks k toward 0.5.
    k = (n * k + prior_k * 0.5) / (n + prior_k)

    k = jnp.where(is_degenerate, jnp.zeros(()), k)
    sigma = jnp.where(is_degenerate, jnp.zeros(()), sigma)
    return k, sigma


def _gpinv(p: Array, k: Array, sigma: Array) -> Array:
    """GPD quantile function (inverse CDF)."""
    return jnp.where(
        jnp.abs(k) < 1e-10,
        -sigma * jnp.log1p(-p),
        sigma * jnp.expm1(-k * jnp.log1p(-p)) / k,
    )


def psis_weights(log_ratios: Array, r_eff: float = 1.0) -> tuple[Array, Array]:
    """Pareto Smoothed Importance Sampling (PSIS) log weights.

    Implements the PSIS smoothing step from :cite:p:`vehtari2017practical`:
    the ``M`` largest importance ratios (in ratio space) are replaced by sorted
    Generalised Pareto quantiles fitted by the empirical Bayes estimator of
    Zhang & Stephens (2009), then all weights are normalised.

    This is a pure-JAX, JIT-compatible implementation faithful to Algorithm 1
    of Vehtari, Gelman & Gabry (2017).

    Parameters
    ----------
    log_ratios
        Log importance ratios ``log p(θ) − log q(θ)``, shape ``(n,)``.
        Need not be normalised.
    r_eff
        Relative effective sample size of the proposal, ``S_eff / n``.
        Use the default of ``1.0`` for i.i.d. draws (e.g. Pathfinder);
        set to the actual ESS ratio for correlated MCMC chains.  Values
        below 1 increase the tail size ``M`` to compensate for correlation.

    Returns
    -------
    log_weights
        Normalised log importance weights, shape ``(n,)``.
        ``jnp.exp(log_weights).sum() == 1`` up to floating-point precision.
    pareto_k
        Pareto shape parameter estimate (scalar ``Array``).  Values below 0.5
        indicate reliable estimates; 0.5–0.7 are moderate; above 0.7 may give
        unreliable estimates.  ``jnp.inf`` means the tail was too small to fit
        (fewer than 5 samples).

    Notes
    -----
    Tail size: ``M = min(floor(3*sqrt(n/r_eff)), n//5)``, matching the paper.
    The GPD is only applied when ``k >= 1/3``; lighter tails are left
    unsmoothed (only normalised).  Fitting uses empirical Bayes in
    importance-ratio space, the same approach as ArviZ.  A draw with a log
    ratio of ``-inf`` gets no weight.  If all draws have one, every weight is NaN.
    """
    n = log_ratios.shape[0]
    M = min(max(int(3.0 * (n / r_eff) ** 0.5), 5), n // 5)

    if M < 5:
        # Too few tail samples for a reliable GPD fit; return normalised
        # weights and k=inf to signal this to the caller.
        # Promote before log_softmax subtracts the maximum to avoid integer overflow.
        if not jnp.issubdtype(log_ratios.dtype, jnp.inexact):
            dtype = jnp.float64 if log_ratios.dtype.itemsize == 8 else jnp.float32
            log_ratios = log_ratios.astype(dtype)
        log_w = jax.nn.log_softmax(log_ratios)
        return log_w, jnp.asarray(jnp.inf)

    # Stabilise numerically.
    lw = log_ratios - log_ratios.max()

    # Sort ascending so that the M largest are at positions [n-M:].
    sorted_idx = jnp.argsort(lw)
    lw_sorted = lw[sorted_idx]

    # Threshold: largest value below the tail (in log and ratio space).
    threshold_log = lw_sorted[n - M - 1]
    threshold_ratio = jnp.exp(threshold_log)

    # Work in ratio (non-log) space for GPD fitting, as in the original paper.
    tail_ratio = jnp.exp(lw_sorted[n - M :])  # ascending, shape (M,)
    exceedances = tail_ratio - threshold_ratio  # >= 0, ascending

    k, sigma = _gpdfit(exceedances)

    # Uniform quantile positions within the tail: (0.5/M, 1.5/M, ..., (M-0.5)/M).
    p = (jnp.arange(M) + 0.5) / M  # ascending
    smoothed = threshold_ratio + _gpinv(p, k, sigma)
    # Cap smoothed values at the observed tail maximum.
    smoothed = jnp.minimum(smoothed, tail_ratio[-1])

    # Only replace the tail when k >= 1/3 (paper Algorithm 1, step 7).
    # For lighter tails the raw order statistics are already reliable.
    lw_smooth = jnp.where(
        k >= 1.0 / 3.0,
        lw_sorted.at[n - M :].set(jnp.log(smoothed)),
        lw_sorted,
    )
    # The tail can reach into the draws with a ratio of zero. They keep zero weight.
    lw_smooth = jnp.where(jnp.isneginf(lw_sorted), -jnp.inf, lw_smooth)

    # Restore original ordering and normalise.
    lw_orig = jnp.zeros_like(lw_smooth).at[sorted_idx].set(lw_smooth)
    log_w = lw_orig - jax.nn.logsumexp(lw_orig)
    return log_w, k


class DivergenceConcentrationReport(NamedTuple):
    """Per-run divergence-concentration diagnostic report.

    All fields are plain JAX numerics — no strings — so the statistic
    itself stays JIT-compilable.  Pass the report to
    :func:`format_divergence_warning` to render a human-readable message
    from concrete (non-traced) values.

    Attributes
    ----------
    warn
        Bool. Whether a minority of chains (see the module notes on
        :func:`divergence_concentration`) crossed ``rate_threshold``.
    flagged
        Bool array, shape ``(n_chains,)``. Which chains crossed
        ``rate_threshold``, independent of whether ``warn`` ends up true.
    num_flagged
        Number of flagged chains, ``flagged.sum()``.
    rates
        Per-chain sampling-phase divergence rate, shape ``(n_chains,)``.
    early_rate, late_rate
        Per-chain divergence rate in the first and last quarter of the
        sampling draws, shape ``(n_chains,)``. ``NaN`` when computed from
        :func:`divergence_concentration_from_counts` (no per-draw
        resolution available).
    median_other_rate
        For each chain, the median ``rates`` value across the *other*
        ``n_chains - 1`` chains, shape ``(n_chains,)``. ``NaN`` when
        ``n_chains <= 1``.
    total_divergences
        Total divergence count ``D`` summed over all chains.
    num_chains
        Number of chains ``M``.
    rate_threshold
        The threshold that was applied (echoed back for the message /
        for callers that only keep the report).
    multinomial_p_value
        Bonferroni-corrected exchangeable-null tail probability for the
        single worst chain, ``min(1, M * P(Binomial(D, 1/M) >= d_max))``.
        Context only; never drives ``warn``. ``NaN`` when ``D=0``.
    """

    warn: Array
    flagged: Array
    num_flagged: Array
    rates: Array
    early_rate: Array
    late_rate: Array
    median_other_rate: Array
    total_divergences: Array
    num_chains: Array
    rate_threshold: Array
    multinomial_p_value: Array


def divergence_concentration(
    is_divergent: ArrayLike,
    *,
    rate_threshold: float = 0.02,
) -> DivergenceConcentrationReport:
    """Flag a run where sampling-phase divergences concentrate on a minority of chains.

    Parameters
    ----------
    is_divergent
        Per-draw divergence flags (bool or 0/1) for the sampling
        (post-warmup) phase only, shape ``(n_chains, n_draws)``.
    rate_threshold
        Minimum per-chain divergence rate for chain ``k`` to count as
        flagged. Default ``0.02`` (2%).

    Returns
    -------
    :class:`DivergenceConcentrationReport`. ``warn`` is true iff between
    1 and ``max(1, n_chains // 4)`` chains are flagged -- a
    minority-outlier trigger; an ensemble where most/all chains cross the
    threshold returns populated fields but no warning.

    Notes
    -----
    - Counting is sampling-phase only; warmup divergences are out of scope.
    - Concatenating warmup draws in front of sampling draws dilutes a real
      signal below threshold rather than raising a false alarm -- slice to
      sampling draws only before calling this.
    - ``multinomial_p_value`` is context only; it never decides ``warn``.
    """
    # NaN must flag, not silently pass.
    is_divergent = jnp.asarray(is_divergent).astype(bool)
    n_draws = is_divergent.shape[-1]
    num_chains = is_divergent.shape[-2]
    counts = jnp.sum(is_divergent, axis=-1)

    quarter = max(n_draws // 4, 1)
    early_rate = jnp.sum(is_divergent[:, :quarter], axis=-1) / quarter
    late_rate = jnp.sum(is_divergent[:, n_draws - quarter :], axis=-1) / quarter

    return _divergence_concentration_core(
        counts,
        n_draws,
        num_chains,
        early_rate,
        late_rate,
        rate_threshold=rate_threshold,
    )


def divergence_concentration_from_counts(
    chain_divergence_counts: ArrayLike,
    n_draws: int,
    *,
    rate_threshold: float = 0.02,
) -> DivergenceConcentrationReport:
    """Same as :func:`divergence_concentration`, from precomputed per-chain counts.

    Use when per-draw flags are not retained but per-chain totals are.
    ``early_rate`` / ``late_rate`` are ``NaN`` (no per-draw resolution for
    a quarter profile); :func:`format_divergence_warning` omits that part
    of the message rather than printing "nan%".

    Parameters
    ----------
    chain_divergence_counts
        Per-chain divergence counts for the sampling phase, shape
        ``(n_chains,)``.
    n_draws
        Number of sampling draws per chain.
    rate_threshold
        See :func:`divergence_concentration`.

    Returns
    -------
    :class:`DivergenceConcentrationReport`
    """
    # NaN must flag (as fully divergent), not silently pass.
    counts = jnp.asarray(chain_divergence_counts).astype(float)
    counts = jnp.clip(jnp.nan_to_num(counts, nan=float(n_draws)), 0.0, float(n_draws))
    num_chains = counts.shape[-1]
    nan_quarters = jnp.full((num_chains,), jnp.nan)
    return _divergence_concentration_core(
        counts,
        n_draws,
        num_chains,
        nan_quarters,
        nan_quarters,
        rate_threshold=rate_threshold,
    )


def _divergence_concentration_core(
    counts: Array,
    n_draws: int,
    num_chains: int,
    early_rate: Array,
    late_rate: Array,
    *,
    rate_threshold: float,
) -> DivergenceConcentrationReport:
    total = jnp.sum(counts, axis=-1)
    max_count = jnp.max(counts, axis=-1)

    rates = counts / n_draws
    flagged = rates >= rate_threshold
    num_flagged = jnp.sum(flagged, axis=-1)
    cap = jnp.maximum(1, num_chains // 4)
    warn = (num_flagged >= 1) & (num_flagged <= cap)

    # Static per-chain index gather keeps this jit-safe (num_chains is a
    # Python int); no "others" exist when num_chains == 1.
    if num_chains > 1:
        median_other_rate = jnp.stack(
            [
                jnp.median(
                    rates[
                        jnp.concatenate([jnp.arange(k), jnp.arange(k + 1, num_chains)])
                    ]
                )
                for k in range(num_chains)
            ]
        )
    else:
        median_other_rate = jnp.full((num_chains,), jnp.nan)

    # Exact binomial tail via the regularized incomplete beta function;
    # D == 0 is guarded so betainc never sees a == 0.
    has_divergences = total > 0
    safe_total = jnp.where(has_divergences, total, 1)
    safe_max = jnp.where(has_divergences, max_count, 1)
    tail = jax.scipy.special.betainc(
        safe_max.astype(float),
        (safe_total - safe_max + 1).astype(float),
        1.0 / num_chains,
    )
    p_value = jnp.where(
        has_divergences,
        jnp.minimum(1.0, num_chains * tail),
        jnp.asarray(jnp.nan),
    )

    return DivergenceConcentrationReport(
        warn=warn,
        flagged=flagged,
        num_flagged=num_flagged,
        rates=rates,
        early_rate=early_rate,
        late_rate=late_rate,
        median_other_rate=median_other_rate,
        total_divergences=total,
        num_chains=jnp.asarray(num_chains),
        rate_threshold=jnp.asarray(rate_threshold),
        multinomial_p_value=p_value,
    )


def format_divergence_warning(report: DivergenceConcentrationReport) -> str:
    """Render a :class:`DivergenceConcentrationReport` as a human-readable message.

    Returns ``""`` when ``report.warn`` is false. Otherwise returns one
    sentence per flagged chain (newline-separated when more than one
    chain is flagged). Not JIT-compatible by design — call it on concrete
    report values (e.g. after a sampling run has completed), not inside
    traced code.

    Parameters
    ----------
    report
        A report produced by :func:`divergence_concentration` or
        :func:`divergence_concentration_from_counts`.

    Returns
    -------
    ``str``, empty when there is nothing to warn about.
    """
    if not bool(report.warn):
        return ""

    lines = []
    flagged = np.asarray(report.flagged)
    for k_np in np.flatnonzero(flagged):
        k = int(k_np)
        pct = "%.1f" % (float(report.rates[k]) * 100.0)
        median = "%.1f" % (float(report.median_other_rate[k]) * 100.0)
        early = float(report.early_rate[k])
        late = float(report.late_rate[k])
        if np.isfinite(early) and np.isfinite(late):
            early_str = "%.1f" % (early * 100.0)
            late_str = "%.1f" % (late * 100.0)
            quarters = f" ({early_str}% in the first quarter, {late_str}% in the last)"
        else:
            quarters = ""
        lines.append(
            f"chain {k}: {pct}% of its sampling draws diverged{quarters} — "
            f"significantly more than the other chains ({median}% median)"
            "; draws from this chain, especially early ones, may be "
            "untrustworthy."
        )
    return "\n".join(lines)


def imq_kernel(x: Array, y: Array, c: float = 1.0, beta: float = -0.5) -> Array:
    """Inverse multiquadric kernel ``(c² + ||x-y||²)**beta``.

    Use ``c > 0`` and ``-1 < beta < 0``. Bind non-default parameters with
    ``functools.partial``. Convergence guarantees additionally require target
    conditions; see :cite:p:`gorham2017kernels`.
    """
    return (c**2 + jnp.sum((x - y) ** 2)) ** beta


def kernelized_stein_discrepancy(
    samples: ArrayLikeTree,
    grad_logdensity_fn: Callable,
    kernel: Callable,
    *,
    statistic: str = "v",
) -> Array:
    """Estimate squared kernelized Stein discrepancy with a V- or U-statistic.

    Parameters
    ----------
    samples
        PyTree (an array, or a dict/tuple/NamedTuple of per-field arrays) whose
        leaves share a leading ``num_samples`` axis. Chain dimensions must be
        pooled explicitly before calling this function.
    grad_logdensity_fn
        Target score function, mapping one sample (one leading-axis slice of
        ``samples``, with the same PyTree structure) to the gradient of its log
        density. For example, ``jax.grad(logdensity_fn)``. The normalizing
        constant is not required.
    kernel
        Scalar-valued, twice differentiable positive semidefinite kernel taking
        two flattened sample vectors. Bind kernel parameters such as bandwidth
        with ``functools.partial``. The kernel must satisfy the target's Stein
        boundary conditions; choosing an appropriate kernel is the caller's
        responsibility.

    statistic
        ``"v"`` includes diagonal pairs; ``"u"`` excludes them and requires at
        least two draws. The U-statistic can be negative, even in exact arithmetic.

    Returns
    -------
    Estimate of squared KSD, not a calibrated p-value or convergence certificate.
    The V-statistic has a sample-dependent diagonal bias of order ``1/n``.

    Notes
    -----
    Complements rather than replaces R-hat. Approximately independent draws are
    assumed; autocorrelation and an unvisited mode can make the result misleading.
    A positive semidefinite kernel alone does not identify every distribution:
    this requires additional conditions, including integral strict positive
    definiteness :cite:p:`liu2016kernelized`. Gaussian RBF kernels do not in
    general detect non-convergence in dimension three or higher. IMQ kernels
    have convergence guarantees for suitable targets, but targets with bounded
    scores, including some heavy-tailed targets, remain a gap
    :cite:p:`gorham2017kernels`.

    Uses the score/kernel derivative expression in :cite:p:`liu2016kernelized`.
    Rows are processed sequentially and columns are vectorized. The computation
    has quadratic cost in sample count and mixed Hessians with ``d²`` entries;
    temporary pairwise storage scales as ``O(n*d²)`` rather than ``O(n²*d²)``.
    The supplied functions must support JAX differentiation and transformations.
    No clipping is applied to either statistic.
    """
    if statistic not in ("v", "u"):
        raise ValueError("statistic must be v or u")
    flat = jax.vmap(lambda s: ravel_pytree(s)[0])(samples)
    scores = jax.vmap(lambda s: ravel_pytree(grad_logdensity_fn(s))[0])(samples)
    kernel_value_and_grad = jax.value_and_grad(kernel, argnums=(0, 1))
    mixed_derivative = jax.jacfwd(jax.grad(kernel, argnums=0), argnums=1)

    def stein_kernel(x, y, score_x, score_y):
        value, (grad_x, grad_y) = kernel_value_and_grad(x, y)
        return (
            value * jnp.dot(score_x, score_y)
            + jnp.dot(score_x, grad_y)
            + jnp.dot(grad_x, score_y)
            + jnp.trace(mixed_derivative(x, y))
        )

    def row_sum(args):
        x, score_x = args
        return jax.vmap(stein_kernel, in_axes=(None, 0, None, 0))(
            x, flat, score_x, scores
        ).sum()

    n = flat.shape[0]
    total = jax.lax.map(row_sum, (flat, scores)).sum()
    if statistic == "v":
        return total / n**2
    diagonal = jax.vmap(stein_kernel)(flat, flat, scores, scores).sum()
    return (total - diagonal) / (n * (n - 1))


class VSBCResult(NamedTuple):
    """Marginal calibration probabilities, two-sided KS distance and nominal p-value."""

    probabilities: Array
    statistic: Array
    nominal_pvalue: Array


def _vsbc_ks(z: Array) -> tuple[Array, Array]:
    """Compare one marginal with its reflection using R's two-sample KS convention.

    ``z`` holds the z-scores of the truths. Comparing ``z`` with ``-z`` gives the same
    statistic as comparing ``ndtr(z)`` with ``1 - ndtr(z)``, but ``ndtr`` rounds to 1
    for z above about 5.5 in float32, which breaks the symmetry of the two tails.
    """
    n = z.shape[0]
    pooled = jnp.concatenate((z, -z))
    order = jnp.argsort(pooled)
    values = pooled[order]
    # Evaluate the empirical CDF difference only after each complete tie group.
    ends = jnp.append(values[:-1] != values[1:], True)
    gap = jnp.cumsum(jnp.where(order < n, 1, -1))
    h = jnp.max(jnp.where(ends, jnp.abs(gap), 0))
    d = h.astype(z.dtype) / n

    if n * n < 10000:
        # Exact two-sample permutation tail. At pooled prefix k with i labels
        # from sample one, the last label is from sample one with probability i/k.
        # Track the chance of having reached gap h, avoiding 1 - CDF cancellation.
        i = jnp.arange(n + 1)

        def advance(k, prev):
            weight = i.astype(z.dtype) / k
            prob = weight * jnp.roll(prev, 1) + (1 - weight) * prev
            hit = ends[k - 1] & (jnp.abs(2 * i - k) >= h)
            return jnp.where(hit, 1, prob)

        p = jax.lax.fori_loop(1, 2 * n + 1, advance, jnp.zeros(n + 1, z.dtype))[n]
    else:
        # Kolmogorov survival series at sqrt(n/2) * d. Below 0.16 the
        # tail rounds to 1 in float64. Else 30 terms give error < 1e-20.
        x = jnp.sqrt(n / 2.0) * d
        j = jnp.arange(1, 31, dtype=z.dtype)
        terms = jnp.exp(-2 * (j * x) ** 2)
        p = jnp.where(x < 0.16, 1, 2 * jnp.sum(terms[::2] - terms[1::2]))

    valid = jnp.all(jnp.isfinite(z))
    return jnp.where(valid, d, jnp.nan), jnp.where(valid, jnp.clip(p, 0, 1), jnp.nan)


def vsbc(
    rng_key: PRNGKey,
    sample_prior: Callable,
    simulate_data: Callable,
    fit_and_sample: Callable,
    num_replications: int,
) -> ArrayTree:
    """Variational simulation-based calibration (VSBC) of Gaussian approximations.

    Checks whether the marginal means of a variational approximation are biased on
    average over datasets simulated from the model :cite:p:`yao2018yes`.

    Parameters
    ----------
    rng_key
        Key split between the replications.
    sample_prior
        Function ``key -> truth`` that draws the parameters, a PyTree, from the prior.
    simulate_data
        Function ``(key, truth) -> data`` that simulates a dataset.
    fit_and_sample
        Function ``(key, data) -> draws`` that fits a Gaussian approximation to
        ``data`` and samples from it. ``draws`` has the structure of ``truth`` with an
        extra leading axis of at least two draws, in the same coordinates (e.g. the
        log for scale parameters).
    num_replications
        Number of simulated datasets, at least 2.

    Returns
    -------
    The ``truth`` PyTree with each leaf replaced by a ``VSBCResult``.
    ``probabilities`` has a leading replication axis; ``statistic`` and
    ``nominal_pvalue`` have the shape of the leaf. They are NaN for a marginal where
    any fit is not finite or has zero standard deviation.

    Notes
    -----
    As in the authors' R code, each probability is the Gaussian CDF at the truth,
    using the mean and standard deviation of the draws. ``statistic`` is the
    two-sample Kolmogorov-Smirnov distance between the probabilities and their
    reflections about 0.5, so it measures asymmetry.

    ``nominal_pvalue`` treats the two samples as independent, which they are not. It
    is too small: without any bias it falls below 0.05 in about 10% of the cases.

    Symmetry does not establish that the approximation has the right width, or that
    it is accurate on one given dataset.

    To use with ``jax.jit``, close over the callbacks and ``num_replications``, or
    mark them static.
    """
    if num_replications < 2:
        raise ValueError("VSBC requires at least two replications.")

    def z_score(truth, draws):
        draws = jnp.asarray(draws)
        if draws.shape[1:] != jnp.shape(truth) or not draws.ndim or draws.shape[0] < 2:
            raise ValueError("Expected at least two draws matching the truth shape.")
        mean = jnp.mean(draws, axis=0)
        sd = jnp.std(draws, axis=0, ddof=1)
        valid = jnp.isfinite(truth) & jnp.isfinite(mean) & jnp.isfinite(sd) & (sd > 0)
        return jnp.where(valid, (truth - mean) / sd, jnp.nan)

    def replicate(key):
        prior_key, data_key, fit_key = jax.random.split(key, 3)
        truth = sample_prior(prior_key)
        data = simulate_data(data_key, truth)
        return jax.tree.map(z_score, truth, fit_and_sample(fit_key, data))

    def summarize(z):
        d, p = jax.vmap(_vsbc_ks, in_axes=1)(z.reshape(num_replications, -1))
        probabilities = jax.scipy.special.ndtr(z)
        return VSBCResult(probabilities, d.reshape(z.shape[1:]), p.reshape(z.shape[1:]))

    z_scores = jax.lax.map(replicate, jax.random.split(rng_key, num_replications))
    return jax.tree.map(summarize, z_scores)
