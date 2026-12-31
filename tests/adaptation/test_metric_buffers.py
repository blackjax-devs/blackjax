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
"""Golden and contract tests for blackjax.adaptation.metric_buffers (D-layer).

Test strategy
-------------
Each test class follows the **frozen-inline-reference pattern**: the reference
implementation is embedded directly (not imported) so that any mutation to the
production module does not silently alias the golden.

Coverage plan
~~~~~~~~~~~~~
- **CGL-merge (Chan–Golub–LeVeque) exactness**: merged blocks == single-pass
  moments on the same data (f64, tight atol 1e-10).
- **Pop-oldest exactness**: merge of k-1 blocks equals recomputation from
  scratch on the same draws, for all valid k values.
- **reset_window equivalence**: ``push_split`` zeros the accumulator; a
  subsequent ``update`` restart is equivalent to accumulating from scratch.
- **Ensemble draw-axis split semantics**: all n_chains fold into one block
  per time-step, not one block per chain.
- **Diagonal-reference contract**: ``get_diag_reference`` equals
  ``diag(merged_M2) / max(count-1, 1)`` from the merged block.
- **Scan-carry shape stability**: a scan that updates and pushes splits is
  traced once and matches the same steps run one by one.
- **requires_draws default-off**: passing ``True`` raises
  ``NotImplementedError``.
- **f32 merge-accuracy golden**: run LAST (see class-level box-gate note);
  f32 Chan-merged moments vs f64 reference at d≈400, n≈64k.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from blackjax.adaptation.metric_buffers import (
    MomentBlock,
    accumulating_split_pop_buffer,
    cgl_merge_two,
    cgl_update_batch,
    diag_from_moment_block,
    ensemble_batch_buffer,
    late_start,
    merge_block_ring,
    reset_window_buffer,
)
from blackjax.adaptation.metric_estimators import sample_covariance_eigh_low_rank
from tests.fixtures import BlackJAXTest

# ---------------------------------------------------------------------------
# Frozen inline reference implementations (parity goldens)
# NOT imports — embedded to prevent silent aliasing.
# ---------------------------------------------------------------------------


def _ref_single_pass_moments(draws: np.ndarray):
    """Reference: single-pass mean and M2 via numpy (exact for comparison)."""
    n = draws.shape[0]
    mean = draws.mean(axis=0)
    centered = draws - mean
    m2 = centered.T @ centered  # (d, d)
    return float(n), mean, m2


def _ref_single_pass_diag_moments(draws: np.ndarray):
    """Reference: single-pass mean and diagonal M2 via numpy."""
    n = draws.shape[0]
    mean = draws.mean(axis=0)
    centered = draws - mean
    m2_diag = np.sum(centered**2, axis=0)  # (d,)
    return float(n), mean, m2_diag


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_draws(key, n, d, scale=1.0):
    """Correlated Gaussian draws, shape (n, d)."""
    rho = 0.6
    corr = rho * np.ones((d, d)) + (1 - rho) * np.eye(d)
    L = np.linalg.cholesky(corr)
    z = jax.random.normal(key, (n, d))
    return np.array(z @ (scale * L).T)


def _make_block(n_f, mean, m2, dtype=np.float64):
    """Helper: wrap numpy arrays into a MomentBlock at the given dtype."""
    return MomentBlock(
        count=jnp.asarray(n_f, dtype=dtype),
        mean=jnp.asarray(mean, dtype=dtype),
        m2=jnp.asarray(m2, dtype=dtype),
    )


class X64BufferTest(BlackJAXTest):
    """Runs in float64, so that moments can be compared to an absolute 1e-9.

    Accuracy in float32 is the subject of ``F32MergeAccuracyGoldenTest``.
    """

    def setUp(self):
        super().setUp()
        self.enterContext(jax.enable_x64())


def _compiled(buffer):
    """Compile each callable of a buffer once instead of dispatching op by op."""
    return type(buffer)(*map(jax.jit, buffer))


def _feed(buffer, state, batches):
    for batch in batches:
        state = buffer.update(state, jnp.asarray(batch))
    return state


def _feed_splits(buffer, splits):
    """One batched update per split, with ``push_split`` between splits."""
    state = buffer.init()
    for i, draws in enumerate(splits):
        if i:
            state = buffer.push_split(state)
        state = buffer.update(state, jnp.asarray(draws))
    return state


def _assert_moments_of(block, draws, what):
    """``block`` holds exactly the single-pass moments of ``draws``."""
    expected = _ref_single_pass_moments(draws)
    for name, actual, desired in zip(("count", "mean", "M2"), block, expected):
        np.testing.assert_allclose(
            actual, desired, rtol=0.0, atol=1e-9, err_msg=f"{what}: {name}"
        )


# ---------------------------------------------------------------------------
# 1. Chan-merge exactness
# ---------------------------------------------------------------------------


def _tols_for_dtype(dtype):
    """Return (atol, rtol) for parity checks at a given dtype.

    f64 (with ``jax_enable_x64=True``): tight absolute tolerance 1e-9.
    f32 (JAX default): relative tolerance 1e-4 with absolute tolerance floor 1e-4.
    Relative tolerance is more robust than absolute for M2 values (which scale
    with n × variance), but the absolute floor guards against false failures on
    near-zero elements and accumulated f32 errors in the M2 matrix across
    multiple CGL-merge blocks where a single rounding step can produce relative
    error ~ 1.6e-2 even when both operands are small (e.g., M2 elements ~ 1e-4).

    The rtol=1e-4 bound accounts for values near zero: when the true mean is
    O(1e-4), one extra f32 rounding step produces absolute error O(eps·|sum|)
    whose relative magnitude vs the mean can reach ~1e-4.  A tighter rtol=1e-5
    falsely rejects valid f32 arithmetic at that scale.  The atol=1e-4 floor
    accommodates accumulated error in M2 (a d×d matrix with d=10) where
    relative error on small elements can exceed the rtol threshold despite valid
    f32 arithmetic.
    """
    if np.dtype(dtype) == np.float64:
        return 1e-9, 0.0  # atol, rtol
    return 1e-4, 1e-4  # atol, rtol for f32


def _assert_allclose_dtype(actual, desired, dtype, err_msg=""):
    """allclose wrapper applying dtype-appropriate tolerances."""
    atol, rtol = _tols_for_dtype(dtype)
    np.testing.assert_allclose(actual, desired, atol=atol, rtol=rtol, err_msg=err_msg)


class CGLMergeTwoTest(BlackJAXTest):
    """CGL-merge (Chan–Golub–LeVeque) of two pre-accumulated blocks == single-pass on the union.

    Tests run at the dtype JAX was launched with.  When ``jax_enable_x64=True``
    inputs are cast to f64 and tolerance is 1e-9; otherwise f32 at 1e-5.
    The f32 case does not invalidate the golden — both the merge AND the
    reference run the same f32 arithmetic, so agreement to 1e-5 is tight.
    """

    def _compute_dtype(self):
        """f64 if x64 enabled, else f32 — consistent with JAX's behaviour."""
        return np.float64 if jax.config.jax_enable_x64 else np.float32

    def test_merge_with_empty_block(self):
        """Merging with an empty block (count=0) returns the non-empty block."""
        dtype = self._compute_dtype()
        key = self.next_key()
        d, n = 8, 20
        draws = _make_draws(key, n, d).astype(dtype)
        ref_n, ref_mean, ref_m2 = _ref_single_pass_moments(draws)

        block = _make_block(ref_n, ref_mean, ref_m2, dtype=dtype)
        empty = MomentBlock(
            count=jnp.asarray(0.0, dtype=jnp.asarray(ref_n).dtype),
            mean=jnp.zeros((d,), dtype=jnp.asarray(ref_mean).dtype),
            m2=jnp.zeros((d, d), dtype=jnp.asarray(ref_m2).dtype),
        )

        # empty ∪ block
        merged_1 = cgl_merge_two(empty, block)
        _assert_allclose_dtype(np.array(merged_1.mean), ref_mean.astype(dtype), dtype)
        _assert_allclose_dtype(np.array(merged_1.m2), ref_m2.astype(dtype), dtype)
        self.assertAlmostEqual(float(merged_1.count), ref_n, places=5)

        # block ∪ empty
        merged_2 = cgl_merge_two(block, empty)
        _assert_allclose_dtype(np.array(merged_2.mean), ref_mean.astype(dtype), dtype)
        _assert_allclose_dtype(np.array(merged_2.m2), ref_m2.astype(dtype), dtype)

        # empty ∪ empty: no 0/0
        jax.tree.map(np.testing.assert_array_equal, cgl_merge_two(empty, empty), empty)

    def test_diagonal_variant(self):
        """chan_merge_two works for diagonal M2 (1-D m2 field)."""
        dtype = self._compute_dtype()
        key_a, key_b = jax.random.split(self.next_key(), 2)
        d, n_a, n_b = 15, 30, 50
        draws_a = _make_draws(key_a, n_a, d).astype(dtype)
        draws_b = _make_draws(key_b, n_b, d).astype(dtype)

        na_f, mean_a, m2_a_diag = _ref_single_pass_diag_moments(draws_a)
        nb_f, mean_b, m2_b_diag = _ref_single_pass_diag_moments(draws_b)

        block_a = MomentBlock(
            count=jnp.asarray(na_f, dtype=dtype),
            mean=jnp.asarray(mean_a, dtype=dtype),
            m2=jnp.asarray(m2_a_diag, dtype=dtype),
        )
        block_b = MomentBlock(
            count=jnp.asarray(nb_f, dtype=dtype),
            mean=jnp.asarray(mean_b, dtype=dtype),
            m2=jnp.asarray(m2_b_diag, dtype=dtype),
        )
        merged = cgl_merge_two(block_a, block_b)

        all_draws = np.concatenate([draws_a, draws_b], axis=0)
        ref_n, ref_mean, ref_m2_diag = _ref_single_pass_diag_moments(all_draws)

        _assert_allclose_dtype(np.array(merged.mean), ref_mean.astype(dtype), dtype)
        _assert_allclose_dtype(np.array(merged.m2), ref_m2_diag.astype(dtype), dtype)

    def test_merge_equals_single_pass_x64(self):
        """cgl_merge_two agrees with single-pass moments at f64 tight tolerance.

        Explicitly enables x64 via context manager so that the atol=1e-9 path
        exercises even when JAX is running in f32-default mode (the default CI
        environment).
        """
        with jax.enable_x64():
            dtype = np.float64
            d, n_a, n_b = 10, 20, 30
            key_a, key_b = jax.random.split(self.next_key(), 2)
            draws_a = _make_draws(key_a, n_a, d).astype(dtype)
            draws_b = _make_draws(key_b, n_b, d).astype(dtype)

            all_draws = np.concatenate([draws_a, draws_b], axis=0)
            ref_n, ref_mean, ref_m2 = _ref_single_pass_moments(all_draws)

            na_f, mean_a, m2_a = _ref_single_pass_moments(draws_a)
            nb_f, mean_b, m2_b = _ref_single_pass_moments(draws_b)
            block_a = _make_block(na_f, mean_a, m2_a, dtype=dtype)
            block_b = _make_block(nb_f, mean_b, m2_b, dtype=dtype)
            merged = cgl_merge_two(block_a, block_b)

            np.testing.assert_allclose(
                np.array(merged.mean),
                ref_mean.astype(dtype),
                atol=1e-9,
                rtol=0.0,
                err_msg="x64: merged mean != single-pass mean",
            )
            np.testing.assert_allclose(
                np.array(merged.m2),
                ref_m2.astype(dtype),
                atol=1e-9,
                rtol=0.0,
                err_msg="x64: merged M2 != single-pass M2",
            )


class CGLUpdateBatchTest(X64BufferTest):
    """cgl_update_batch(block, batch) == single pass on everything seen so far."""

    def test_batches_accumulate_to_single_pass(self):
        """A single (1, d) draw into an empty block, then a larger batch."""
        d = 12
        draws = _make_draws(self.next_key(), 41, d)
        empty = MomentBlock(jnp.zeros(()), jnp.zeros((d,)), jnp.zeros((d, d)))
        first = cgl_update_batch(empty, jnp.asarray(draws[:1]))
        self.assertEqual(float(first.count), 1.0)
        np.testing.assert_allclose(first.mean, draws[0], rtol=0.0, atol=1e-9)
        updated = cgl_update_batch(first, jnp.asarray(draws[1:]))
        _assert_moments_of(updated, draws, "batch update")


# ---------------------------------------------------------------------------
# 2. merge_block_ring exactness
# ---------------------------------------------------------------------------


class MergeBlockRingTest(BlackJAXTest):
    """merge_block_ring(counts, means, m2s) == single-pass on all draws.

    Tests at the dtype JAX was launched with; tolerance matches precision.
    When run with ``jax_enable_x64=True`` the tolerance is 1e-9 (f64 tight),
    meeting the Chan-merge exactness golden requirement.
    """

    def test_ring_with_empty_slots(self):
        """Empty slots (count=0) are transparent to the merge."""
        dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
        k, d, n = 4, 6, 25
        key = self.next_key()
        draws = _make_draws(key, n, d).astype(dtype)
        n_f, mean_, m2_ = _ref_single_pass_moments(draws)

        # k-1 empty slots; only the first slot carries data
        empty_counts = [0.0] * (k - 1)
        counts = jnp.asarray([n_f] + empty_counts, dtype=dtype)
        means = jnp.stack(
            [jnp.asarray(mean_, dtype=dtype)] + [jnp.zeros((d,), dtype=dtype)] * (k - 1)
        )
        m2s = jnp.stack(
            [jnp.asarray(m2_, dtype=dtype)] + [jnp.zeros((d, d), dtype=dtype)] * (k - 1)
        )

        merged = merge_block_ring(counts, means, m2s)

        _assert_allclose_dtype(np.array(merged.mean), mean_.astype(dtype), dtype)
        _assert_allclose_dtype(np.array(merged.m2), m2_.astype(dtype), dtype)
        self.assertAlmostEqual(float(merged.count), n_f, places=5)

    def test_ring_merge_equals_single_pass_x64(self):
        """merge_block_ring agrees with single-pass moments at f64 tight tolerance.

        Explicitly enables x64 via context manager so that atol=1e-9 exercises
        even in f32-default CI.
        """
        with jax.enable_x64():
            dtype = np.float64
            k, d, n_per_block = 4, 10, 30
            keys = jax.random.split(self.next_key(), k)
            draws_list = [
                _make_draws(keys[i], n_per_block, d).astype(dtype) for i in range(k)
            ]

            counts, means, m2s = [], [], []
            for draws in draws_list:
                n, mean, m2 = _ref_single_pass_moments(draws)
                counts.append(n)
                means.append(mean)
                m2s.append(m2)

            counts_arr = jnp.asarray(counts, dtype=dtype)
            means_arr = jnp.asarray(means, dtype=dtype)
            m2s_arr = jnp.asarray(m2s, dtype=dtype)
            merged = merge_block_ring(counts_arr, means_arr, m2s_arr)

            all_draws = np.concatenate(draws_list, axis=0)
            ref_n, ref_mean, ref_m2 = _ref_single_pass_moments(all_draws)

            np.testing.assert_allclose(
                np.array(merged.mean),
                ref_mean.astype(dtype),
                atol=1e-9,
                rtol=0.0,
                err_msg="x64: ring merge mean != single-pass mean",
            )
            np.testing.assert_allclose(
                np.array(merged.m2),
                ref_m2.astype(dtype),
                atol=1e-9,
                rtol=0.0,
                err_msg="x64: ring merge M2 != single-pass M2",
            )


# ---------------------------------------------------------------------------
# 3. reset_window policy
# ---------------------------------------------------------------------------


class ResetWindowBufferTest(X64BufferTest):
    """Policy 1: reset_window_buffer correctness."""

    def test_single_draws_match_single_pass(self):
        """Unbatched (d,) draws, one update call each."""
        buffer = _compiled(reset_window_buffer(8))
        draws = _make_draws(self.next_key(), 40, 8)
        state = _feed(buffer, buffer.init(), draws)
        _assert_moments_of(buffer.get_moments(state), draws, "single draws")

    def test_push_split_restarts_from_empty(self):
        """push_split drops the whole window; the next one starts fresh.

        This is also what a caller sees who pushes before reading: count=0.
        """
        d = 10
        buffer = _compiled(reset_window_buffer(d))
        old, new = (_make_draws(self.next_key(), 30, d) for _ in range(2))
        emptied = buffer.push_split(_feed(buffer, buffer.init(), [old]))
        jax.tree.map(
            lambda leaf: np.testing.assert_array_equal(leaf, 0.0),
            buffer.get_moments(emptied),
        )
        block = buffer.get_moments(_feed(buffer, emptied, [new]))
        _assert_moments_of(block, new, "window after reset")

    def test_diagonal_variant(self):
        """diagonal=True keeps only the per-coordinate sum of squares."""
        buffer = _compiled(reset_window_buffer(12, diagonal=True))
        draws = _make_draws(self.next_key(), 50, 12)
        block = buffer.get_moments(_feed(buffer, buffer.init(), np.split(draws, 5)))
        _, mean, m2_diag = _ref_single_pass_diag_moments(draws)
        self.assertEqual(float(block.count), 50.0)
        _assert_allclose_dtype(block.mean, mean, np.float64, err_msg="mean")
        _assert_allclose_dtype(block.m2, m2_diag, np.float64, err_msg="diagonal M2")


# ---------------------------------------------------------------------------
# 4. accumulating_split_pop policy
# ---------------------------------------------------------------------------


class AccumulatingSplitPopTest(X64BufferTest):
    """Policy 2: accumulating_split_pop_buffer correctness."""

    @parameterized.named_parameters(
        ("k3_one_wrap", 3, 1),
        # k=4 catches stride-2 ring-pointer aliasing, invisible at k=3.
        ("k4_two_wraps", 4, 2),
    )
    def test_pop_oldest_exactness(self, k, n_wraps):
        """After the ring wraps, the moments are those of the last k splits."""
        d, n_per_split, n_splits = 6, 15, k * n_wraps + 1
        draws = _make_draws(self.next_key(), n_splits * n_per_split, d)
        buffer = _compiled(accumulating_split_pop_buffer(d, k))
        state = _feed_splits(buffer, np.split(draws, n_splits))
        _assert_moments_of(
            buffer.get_moments(state), draws[-k * n_per_split :], "retained splits"
        )

    def test_support_reports_correct_totals(self):
        """get_support returns (total_count, per_block_counts)."""
        buffer = _compiled(accumulating_split_pop_buffer(5, 3))
        draws = _make_draws(self.next_key(), 25, 5)
        state = _feed_splits(buffer, [draws[:15], draws[15:]])
        total, per_block = buffer.get_support(state)
        self.assertEqual(float(total), 25.0)
        np.testing.assert_array_equal(per_block, [15.0, 10.0, 0.0])

    def test_push_before_read_loses_only_the_oldest_split(self):
        """Violating read-before-push on a full ring drops one split, not all."""
        d, k, n_per_split = 6, 3, 20
        draws = _make_draws(self.next_key(), k * n_per_split, d)
        buffer = _compiled(accumulating_split_pop_buffer(d, k))
        state = _feed_splits(buffer, np.split(draws, k))
        _assert_moments_of(buffer.get_moments(state), draws, "full ring")
        block = buffer.get_moments(buffer.push_split(state))
        _assert_moments_of(block, draws[n_per_split:], "after early push")


class BufferValidationTest(BlackJAXTest):
    """Factory and trace-time argument checks."""

    def test_invalid_arguments_raise(self):
        for name, build in {
            "k < 1": lambda: accumulating_split_pop_buffer(5, 0),
            "n_chains < 1": lambda: ensemble_batch_buffer(5, 0, 3),
            "offset_steps < 0": lambda: late_start(reset_window_buffer(5), -1),
        }.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "must be >="):
                build()

    def test_requires_draws_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            reset_window_buffer(5, requires_draws=True)
        with self.assertRaises(NotImplementedError):
            accumulating_split_pop_buffer(5, 3, requires_draws=True)
        with self.assertRaises(NotImplementedError):
            ensemble_batch_buffer(5, 4, 3, requires_draws=True)

    def test_wrong_number_of_chains_raises_at_trace_time(self):
        buffer = ensemble_batch_buffer(8, 32, 3)
        with self.assertRaisesRegex(ValueError, "expected batch.shape"):
            jax.eval_shape(buffer.update, buffer.init(), jnp.zeros((16, 8)))


# ---------------------------------------------------------------------------
# 5. ensemble_batch policy (draw-axis split semantics)
# ---------------------------------------------------------------------------


class EnsembleBatchBufferTest(X64BufferTest):
    """Policy 3: ensemble_batch_buffer correctness + draw-axis split contract."""

    def test_splits_partition_time_not_chains(self):
        """Each split pools all chains of its time range into one block."""
        d, n_chains = 6, 8
        draws = _make_draws(self.next_key(), 2 * n_chains, d)
        buffer = _compiled(ensemble_batch_buffer(d, n_chains, k=4))
        state = _feed_splits(buffer, np.split(draws, 2))
        _, per_block = buffer.get_support(state)
        np.testing.assert_array_equal(per_block, [n_chains, n_chains, 0, 0])
        _assert_moments_of(buffer.get_moments(state), draws, "two ensemble splits")


# ---------------------------------------------------------------------------
# 5b. Exact parity: ensemble_batch_buffer == _lrd_accumulator_update under x64
# ---------------------------------------------------------------------------


class EnsembleMeadsParityX64Test(BlackJAXTest):
    """Under x64, ensemble_batch_buffer == _lrd_accumulator_update at exact (0.0) parity.

    Pinned after the dtype bug fix: with count/counts using the ambient float
    dtype (not hardcoded float32), the Chan merge weights are computed at f64
    precision, giving bit-identical results with the MEADS in-tree accumulator
    on the same data.  This test is the canary — if it fails, the dtype bug
    has been reintroduced.
    """

    def test_exact_parity_x64(self):
        """ensemble_batch_buffer == _lrd_accumulator_update, bit-exact under x64."""
        with jax.enable_x64():
            d, n_chains, n_steps = 8, 12, 3
            key = self.next_key()
            keys = jax.random.split(key, n_steps)
            # Cast to f64 inside x64 context so JAX promotes arithmetic to f64.
            batches = [
                jax.random.normal(keys[i], (n_chains, d)).astype(jnp.float64)
                for i in range(n_steps)
            ]

            # ensemble_batch_buffer with k=1 (single accumulating block, no ring)
            init, update, _, get_moments, _, _ = ensemble_batch_buffer(d, n_chains, k=1)
            state = init()
            for batch in batches:
                state = update(state, batch)
            block = get_moments(state)

            # Pre-refactor frozen accumulator (reference golden, defined in
            # section 11 below — not imported, to prevent silent aliasing)
            acc = _frozen_lrd_accumulator_init(d)
            for batch in batches:
                acc = _frozen_lrd_accumulator_update(acc, batch)

            # Bit-exact parity: 0.0 difference, not just small difference
            np.testing.assert_array_equal(
                np.array(block.count),
                np.array(acc.count),
                err_msg="count differs: dtype bug reintroduced?",
            )
            np.testing.assert_array_equal(
                np.array(block.mean),
                np.array(acc.mean),
                err_msg="mean differs: Chan weight precision mismatch",
            )
            np.testing.assert_array_equal(
                np.array(block.m2),
                np.array(acc.m2),
                err_msg="M2 differs: Chan weight precision mismatch",
            )


# ---------------------------------------------------------------------------
# 6. Diagonal-reference contract
# ---------------------------------------------------------------------------


class DiagReferenceTest(X64BufferTest):
    """Step-size proxy: diag(merged M2) / (count - 1), or ones below 2 samples."""

    def test_diag_reference_is_variance_of_all_retained_draws(self):
        d, k = 10, 3
        draws = _make_draws(self.next_key(), 150, d)
        buffer = _compiled(accumulating_split_pop_buffer(d, k))
        state = _feed_splits(buffer, np.split(draws, k))
        np.testing.assert_allclose(
            buffer.get_diag_reference(state),
            np.var(draws, axis=0, ddof=1),
            rtol=0.0,
            atol=1e-9,
        )

    def test_diagonal_block_uses_m2_directly(self):
        draws = _make_draws(self.next_key(), 100, 15)
        block = _make_block(*_ref_single_pass_diag_moments(draws))
        np.testing.assert_allclose(
            diag_from_moment_block(block),
            np.var(draws, axis=0, ddof=1),
            rtol=0.0,
            atol=1e-9,
        )

    def test_fewer_than_two_samples_return_ones(self):
        """M2 is 0 at n=1 by definition; a zero proxy would stall adaptation."""
        d = 8
        for count in (0.0, 1.0):
            block = MomentBlock(
                jnp.asarray(count), jnp.full((d,), 2.0), jnp.zeros((d, d))
            )
            np.testing.assert_array_equal(
                diag_from_moment_block(block), 1.0, err_msg=f"n={count}"
            )

    def test_two_samples_are_enough(self):
        """n=2 is the first meaningful Bessel-corrected variance."""
        draws = _make_draws(self.next_key(), 2, 4)
        block = _make_block(*_ref_single_pass_moments(draws))
        np.testing.assert_allclose(
            diag_from_moment_block(block),
            np.var(draws, axis=0, ddof=1),
            rtol=0.0,
            atol=1e-9,
        )


# ---------------------------------------------------------------------------
# 7. late_start composability
# ---------------------------------------------------------------------------


class LateStartTest(X64BufferTest):
    """Policy 4: late_start offset wrapper, one draw per update call."""

    def test_each_window_gets_its_own_offset(self):
        """push_split resets the counter: the skip is not cumulative."""
        d, offset, n = 5, 2, 6
        buffer = _compiled(late_start(reset_window_buffer(d), offset_steps=offset))
        state = buffer.init()
        for window in ("first", "second"):
            self.assertEqual(int(state.num_skipped), 0, f"{window} window")
            draws = _make_draws(self.next_key(), n, d)
            state = _feed(buffer, state, draws)
            self.assertEqual(int(state.num_skipped), offset)
            _assert_moments_of(
                buffer.get_moments(state), draws[offset:], f"{window} window"
            )
            state = buffer.push_split(state)

    def test_zero_offset_skips_nothing(self):
        buffer = _compiled(late_start(reset_window_buffer(5), offset_steps=0))
        draws = _make_draws(self.next_key(), 3, 5)
        state = _feed(buffer, buffer.init(), draws)
        _assert_moments_of(buffer.get_moments(state), draws, "offset 0")

    def test_delegates_to_ring_policy(self):
        """Every split of a ring skips its own offset; reads see all of them."""
        d, k, n_per_split, offset = 5, 3, 4, 1
        buffer = _compiled(late_start(accumulating_split_pop_buffer(d, k), offset))
        splits = [_make_draws(self.next_key(), n_per_split, d) for _ in range(k)]
        state = buffer.init()
        for i, draws in enumerate(splits):
            if i:
                state = buffer.push_split(state)
            state = _feed(buffer, state, draws)
        kept = np.concatenate([draws[offset:] for draws in splits])
        _assert_moments_of(buffer.get_moments(state), kept, "late-start ring")
        total, per_block = buffer.get_support(state)
        self.assertEqual(float(total), len(kept))
        np.testing.assert_array_equal(per_block, n_per_split - offset)
        np.testing.assert_allclose(
            buffer.get_diag_reference(state),
            np.var(kept, axis=0, ddof=1),
            rtol=0.0,
            atol=1e-9,
        )

    def test_offset_counts_calls_not_draws(self):
        """For ensembles, offset_steps=2 skips 2 calls = 2 * n_chains draws."""
        d, n_chains, offset, n_calls = 5, 8, 2, 4
        buffer = _compiled(late_start(ensemble_batch_buffer(d, n_chains, k=3), offset))
        draws = _make_draws(self.next_key(), n_calls * n_chains, d)
        state = _feed(buffer, buffer.init(), np.split(draws, n_calls))
        _assert_moments_of(
            buffer.get_moments(state), draws[offset * n_chains :], "calls skipped"
        )


# ---------------------------------------------------------------------------
# 8. Scan-carry shape stability
# ---------------------------------------------------------------------------


class ScanCarryShapeTest(X64BufferTest):
    def test_multi_window_scan_traces_once(self):
        """The state is a valid scan carry through updates and split pushes."""
        d, k, n_per_split, n_splits = 6, 3, 5, 4
        n_steps = n_splits * n_per_split
        buffer = accumulating_split_pop_buffer(d, k)

        def step(state, xs):
            draw, starts_split = xs
            state = jax.lax.cond(starts_split, buffer.push_split, lambda s: s, state)
            return buffer.update(state, draw), None

        traces = []

        @jax.jit
        def run_scan(draws):
            traces.append(draws.shape)
            starts_split = jnp.arange(n_steps) % n_per_split == 0
            starts_split = starts_split.at[0].set(False)
            return jax.lax.scan(step, buffer.init(), (draws, starts_split))[0]

        for _ in range(2):
            draws = _make_draws(self.next_key(), n_steps, d)
            state = run_scan(jnp.asarray(draws))
            _assert_moments_of(
                buffer.get_moments(state), draws[-k * n_per_split :], "scanned ring"
            )
        self.assertLen(traces, 1, "the second run was traced again")


# ---------------------------------------------------------------------------
# 9. f32 merge-accuracy golden (computationally heavy — run LAST)
#
# This test is computationally heavy (d≈400, n≈64k) and is positioned last
# in the test file so that lighter tests run first.
#
# Tolerance derivation (relative):
#   Each Chan merge step introduces relative floating-point error O(ε_mach) into M2.
#   With k merges (k=8), the cumulative relative error is O(k · ε_mach):
#     8 × 1.2e-7 ≈ 1e-6 per entry, relative to |M2[i,j]|.
#   Absolute error per M2 entry ~ 1e-6 × |M2| ~ 1e-6 × n × σ² ≈ 0.06
#   for this test (n=64k, scale~1).  Observed max absolute error ~0.013.
#
#   An absolute tolerance of ≤ 15.0 would be ~1135× too conservative: a
#   structurally broken merge (e.g., dropped cross-terms) can score ~13.95
#   absolute and still pass.  We instead use RELATIVE tolerance (rtol ≈ 1e-4)
#   and anchor downstream: feed f32 vs f64 moments through
#   sample_covariance_eigh_low_rank and assert eigenvalue rtol ≤ 1e-3.
# ---------------------------------------------------------------------------


class F32MergeAccuracyGoldenTest(BlackJAXTest):
    """f32 Chan-merge accuracy vs f64 reference at d≈400, n≈64k."""

    def test_f32_ring_merge_vs_f64_reference(self):
        """f32 Chan-merged M2 vs f64 reference at large (d, n).

        Merges k=8 blocks, each with n_per_block=8000 draws (total n=64000)
        at d=400.

        Pass criteria:
        1. RELATIVE M2 tolerance: max|f32 - f64| / max|f64| ≤ 1e-4.
           This is ~O(k · ε_mach) = ~8×1.2e-7 with ~3 orders of slack.
           Unlike the former absolute ≤15.0 bound, a dropped-cross structural
           bug (scoring ~13.95 absolute, ~2e-4 relative) FAILS this check.
        2. Downstream eigenvalue tolerance: eigenvalues from f32-promoted M2
           vs f64 M2, fed through sample_covariance_eigh_low_rank, agree to
           rtol ≤ 1e-3.
        3. Mean tolerance: max|f32_mean - f64_mean| ≤ 1e-3 (mean is a linear
           statistic, far less sensitive to cancellation than M2).
        """
        k, d, n_per_block = 8, 400, 8000
        keys = jax.random.split(self.next_key(), k)

        draws_list_f64 = [
            np.array(_make_draws(keys[i], n_per_block, d)).astype(np.float64)
            for i in range(k)
        ]
        draws_list_f32 = [d_.astype(np.float32) for d_ in draws_list_f64]

        # f64 reference: single-pass on all draws
        all_draws_f64 = np.concatenate(draws_list_f64, axis=0)
        ref_n, ref_mean_f64, ref_m2_f64 = _ref_single_pass_moments(all_draws_f64)

        # f32 Chan-merge via the production merge_block_ring
        counts_f32, means_f32, m2s_f32 = [], [], []
        for draws in draws_list_f32:
            n, mean, m2 = _ref_single_pass_moments(draws)
            counts_f32.append(np.float32(n))
            means_f32.append(mean.astype(np.float32))
            m2s_f32.append(m2.astype(np.float32))

        counts_arr = jnp.asarray(counts_f32)
        means_arr = jnp.asarray(means_f32)
        m2s_arr = jnp.asarray(m2s_f32)

        merged_f32 = merge_block_ring(counts_arr, means_arr, m2s_arr)

        m2_f32_promoted = np.array(
            merged_f32.m2, dtype=np.float64
        )  # upcast for comparison
        m2_f64 = ref_m2_f64
        n_total = k * n_per_block

        abs_err = np.abs(m2_f32_promoted - m2_f64)
        max_abs_err = float(np.max(abs_err))
        m2_scale = float(np.max(np.abs(m2_f64)))
        rel_err = max_abs_err / max(m2_scale, 1.0)

        # Criterion 1: relative M2 bound (~O(k · eps_mach) with 3 orders of slack)
        self.assertLessEqual(
            rel_err,
            1e-4,
            msg=(
                f"f32 Chan-merge relative error {format(rel_err, '.4g')} > 1e-4 "
                f"(d={d}, n={n_total}, k={k}) -- may indicate dropped cross-terms"
            ),
        )

        # Criterion 2: downstream eigenvalue tolerance under x64.
        # Measured floors on within-dominated data (k=8 blocks, same distribution, 8 seeds):
        #   correct-merge noise ceiling: 4.7e-7
        #   dropped-cross bug floor:     7.3e-5   → 158× separation at threshold 1e-5
        # IMPORTANT: anyone changing this test's data or dimensions must re-derive
        # these floors — the threshold 1e-5 sits 158× below the bug floor only for
        # within-dominated blocks at this (d, k, n_per_block).
        max_rank = 10
        with jax.enable_x64():
            metric_f32 = sample_covariance_eigh_low_rank(
                jnp.asarray(m2_f32_promoted),
                jnp.asarray(float(merged_f32.count)),
                max_rank,
            )
            metric_f64 = sample_covariance_eigh_low_rank(
                jnp.asarray(m2_f64), jnp.asarray(ref_n), max_rank
            )
        np.testing.assert_allclose(
            np.array(metric_f32.lam),
            np.array(metric_f64.lam),
            rtol=1e-5,
            err_msg=(
                f"downstream eigenvalues from f32-merged M2 diverge from f64 reference "
                f"(d={d}, n={n_total}, k={k}, max_rank={max_rank}) -- "
                f"correct-merge ceiling 4.7e-7 < threshold 1e-5 < dropped-cross floor 7.3e-5"
            ),
        )

        # Criterion 3: mean tolerance (linear statistic, far less cancellation)
        mean_f32 = np.array(merged_f32.mean, dtype=np.float64)
        mean_err = float(np.max(np.abs(mean_f32 - ref_mean_f64)))
        self.assertLessEqual(
            mean_err,
            1e-3,
            msg=f"f32 mean error {format(mean_err, '.4g')} > 1e-3",
        )

    def test_f32_ring_merge_between_dominated(self):
        """Between-block-dominated data: eigenvalue criterion fires reliably at rtol=1e-5.

        Same-distribution blocks (the within-dominated case above) have the cross
        term as a ~3e-4 perturbation; Weyl's bound then guarantees eigenvalues shift
        ≤ that fraction → criterion-2 is blind at 1e-5.  Between-dominated blocks
        (distinct block means, ~5σ between-block dispersion) make the cross term
        O(1) of the covariance; dropping it shifts eigenvalues by >> 1e-5.

        This data ensures the eigenvalue criterion is structurally discriminating —
        a dropped-cross bug fails at 34× and the correct merge passes at 158×.
        Anyone changing data/dimension here must re-derive those margins.
        """
        k, d, n_per_block = 8, 20, 4000
        rng = np.random.default_rng(9)
        rho = 0.6
        corr = rho * np.ones((d, d)) + (1 - rho) * np.eye(d)
        L = np.linalg.cholesky(corr)

        # Build k blocks with distinct block means (~5σ between-block dispersion)
        draws_list_f32 = []
        draws_list_f64 = []
        for i in range(k):
            mu = rng.standard_normal(d) * 5.0  # between-block spread >> within std ~1
            z = np.array(jax.random.normal(jax.random.key(100 + i), (n_per_block, d)))
            x_f64 = (z @ L.T + mu).astype(np.float64)
            draws_list_f64.append(x_f64)
            draws_list_f32.append(x_f64.astype(np.float32))

        # f64 reference: single-pass on all draws
        all_f64 = np.concatenate(draws_list_f64, axis=0)
        ref_n, ref_mean_f64, ref_m2_f64 = _ref_single_pass_moments(all_f64)

        # f32 Chan-merged blocks
        counts_f32, means_f32, m2s_f32 = [], [], []
        for draws in draws_list_f32:
            n, mean, m2 = _ref_single_pass_moments(draws)
            counts_f32.append(np.float32(n))
            means_f32.append(mean.astype(np.float32))
            m2s_f32.append(m2.astype(np.float32))

        merged_f32 = merge_block_ring(
            jnp.asarray(counts_f32),
            jnp.asarray(means_f32),
            jnp.asarray(m2s_f32),
        )
        m2_f32_promoted = np.array(merged_f32.m2, dtype=np.float64)
        n_total = k * n_per_block

        # Eigenvalue check: between-dominated cross-term is O(1) of covariance
        # → eigenvalue shift >> 1e-5 for dropped-cross bug (observed: ~7.3e-5 in
        #   within-dominated; between-dominated yields significantly larger margin).
        max_rank = 10
        with jax.enable_x64():
            metric_f32 = sample_covariance_eigh_low_rank(
                jnp.asarray(m2_f32_promoted),
                jnp.asarray(float(merged_f32.count)),
                max_rank,
            )
            metric_f64 = sample_covariance_eigh_low_rank(
                jnp.asarray(ref_m2_f64), jnp.asarray(ref_n), max_rank
            )
        np.testing.assert_allclose(
            np.array(metric_f32.lam),
            np.array(metric_f64.lam),
            rtol=1e-5,
            err_msg=(
                f"between-dominated: eigenvalues diverge from f64 reference "
                f"(d={d}, n={n_total}, k={k}) -- cross-term missing from merge?"
            ),
        )


# ---------------------------------------------------------------------------
# 10. merge_block_ring k=1 short-circuit
# ---------------------------------------------------------------------------


class MergeBlockRingK1ShortCircuitTest(BlackJAXTest):
    """merge_block_ring at k=1 takes a static Python short-circuit (not a scan).

    The short-circuit returns MomentBlock(counts[0], means[0], m2s[0]) directly,
    which is bit-identical to what a length-1 scan would produce but avoids
    ~1.6× compile overhead at d=400 for the reset_window_buffer use-case.
    """

    def test_k1_returns_single_slot_contents(self):
        """merge_block_ring at k=1 returns the single slot, unmodified."""
        d, n = 20, 50
        key = self.next_key()
        draws = jax.random.normal(key, (n, d))
        mean = jnp.mean(draws, axis=0)
        m2 = (draws - mean).T @ (draws - mean)

        counts = jnp.array([float(n)])
        means = jnp.array([np.array(mean)])
        m2s = jnp.array([np.array(m2)])

        merged = merge_block_ring(counts, means, m2s)

        np.testing.assert_array_equal(
            np.array(merged.count),
            np.array(counts[0]),
            err_msg="k=1: count must equal the single slot count",
        )
        np.testing.assert_array_equal(
            np.array(merged.mean),
            np.array(means[0]),
            err_msg="k=1: mean must equal the single slot mean (bit-identical)",
        )
        np.testing.assert_array_equal(
            np.array(merged.m2),
            np.array(m2s[0]),
            err_msg="k=1: m2 must equal the single slot m2 (bit-identical)",
        )


# ---------------------------------------------------------------------------
# 11. Frozen pre-refactor MEADS accumulator (reference used by EnsembleMeadsParityX64Test)
# ---------------------------------------------------------------------------

# Frozen copy of the bespoke Chan/Welford accumulator that lived in
# meads_adaptation.py before the buffer-layer refactor.  Embedded here (not
# imported) so that any future mutation to the production module cannot alias
# the golden used by EnsembleMeadsParityX64Test (§5b).


class _FrozenLRDAccumulatorState(NamedTuple):
    """Bespoke pre-refactor Chan/Welford state: (mean, m2, count)."""

    mean: jnp.ndarray
    m2: jnp.ndarray
    # `count` shadows tuple.count (Callable[[Any], int]); mypy's typeshed
    # stub for tuple has no way to express a NamedTuple field overriding it.
    count: jnp.ndarray  # type: ignore[assignment]


def _frozen_lrd_accumulator_init(d: int) -> _FrozenLRDAccumulatorState:
    return _FrozenLRDAccumulatorState(
        mean=jnp.zeros((d,)), m2=jnp.zeros((d, d)), count=jnp.zeros(())
    )


def _frozen_lrd_accumulator_update(
    acc: _FrozenLRDAccumulatorState, batch: jnp.ndarray
) -> _FrozenLRDAccumulatorState:
    mean_a, m2_a, n_a = acc
    n_b = batch.shape[0]
    mean_b = jnp.mean(batch, axis=0)
    centered_b = batch - mean_b[None, :]
    m2_b = centered_b.T @ centered_b
    delta = mean_b - mean_a
    n_ab = n_a + n_b
    mean_ab = mean_a + delta * (n_b / n_ab)
    m2_ab = m2_a + m2_b + jnp.outer(delta, delta) * (n_a * n_b / n_ab)
    return _FrozenLRDAccumulatorState(mean=mean_ab, m2=m2_ab, count=n_ab)


if __name__ == "__main__":
    absltest.main()
