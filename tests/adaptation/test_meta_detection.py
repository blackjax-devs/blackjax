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

"""Tests for multi-chain detection statistics (:mod:`blackjax.adaptation.meta._detection`)
and the time-major pool router (:mod:`blackjax.adaptation.meta._router`).

Coverage:
- TestMultiChainRouting: which core ``staged_adaptation`` builds, and its fences.
- TestTBranch, TestWBranch: what each detection branch accepts and refuses.
- TestDeferral: mode splits are handed off, alone or next to an escalation.
- TestMultiChainX64: the same decisions in float64.
- TestTimeMajorLayout: _build_pc_centered_time_major_pool layout invariants.
- TestNullEdgeFormula: calibration of the W-branch null edge.
"""

import functools
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from blackjax.adaptation.meta import (
    MetaAdaptationCoreState,
    MultiChainMetaAdaptationCoreState,
    build_multi_chain_meta_core,
    decode_gates,
    extract_multi_chain_verdict,
)
from blackjax.adaptation.meta._calibration import (
    _DETECTION_BRANCH_BETWEEN_MEANS,
    _DETECTION_BRANCH_BOTH,
    _DETECTION_BRANCH_NONE,
    _DETECTION_BRANCH_POOLED_WITHIN,
    _MC_COLLINEARITY_TOL,
    _W_BRANCH_NULL_EDGE_TW_FACTOR,
    _W_BRANCH_PSI_FLOOR,
    _mc_unimodality_threshold,
    _w_branch_null_edge,
)
from blackjax.adaptation.meta._detection import (
    _compute_pooled_within_spectrum,
    _loo_detection_passes,
)
from blackjax.adaptation.meta._router import _build_pc_centered_time_major_pool
from blackjax.adaptation.meta._schedule import _build_mc_window_schedule
from blackjax.adaptation.meta._signals import _compute_r2_score_linearity
from blackjax.adaptation.staged_adaptation import _resolve_metric_and_schedule
from tests.adaptation._meta_fixtures import (
    _make_mc_ar_null,
    _make_mc_coexistence,
    _make_mc_deep_spread,
    _make_mc_isotropic,
    _make_mc_misaligned_buffers,
    _make_mc_multi_spread,
    _make_mc_split_means,
    _make_mode_split_chains,
    _make_overdispersed_slow_chains,
    _make_underdispersed_chains,
)
from tests.fixtures import BlackJAXTest, run_metric_windows

_M, _D = 8, 20
_BUDGET = 50_000
_W_FIRED = (_DETECTION_BRANCH_POOLED_WITHIN, _DETECTION_BRANCH_BOTH)
_T_GATES = (
    "t_magnitude",
    "t_collinearity",
    "t_loo",
    "t_support",
    "t_unimodality",
    "t_r2_routed",
)


def _make_mc_orthogonal_means(M, n, d, seed):
    """Chain means along M orthogonal directions: strong scatter, no slow direction.

    A smaller, evenly spaced offset along one more direction fixes the leading
    direction, so the unimodality gate sees even gaps for every seed.
    """
    k_dir, k_noise = jax.random.split(jax.random.key(seed))
    Q, _ = jnp.linalg.qr(jax.random.normal(k_dir, (d, M + 1)))
    means = 5.0 * Q[:, :M].T + jnp.linspace(-4.0, 4.0, M)[:, None] * Q[:, M]
    draws = jax.random.normal(k_noise, (M, n, d)) * 0.3 + means[:, None, :]
    return draws, -draws


def _jitted_core():
    # Telemetry only adds the gate readings to the state.
    core = build_multi_chain_meta_core(_BUDGET, _M, max_rank=10, telemetry=True)
    return core._replace(final=jax.jit(core.final))


@functools.cache
def _windows():
    """State after each window of every scenario, from one compiled ``final()``.

    Read-only for callers.
    """
    slow = _make_overdispersed_slow_chains(
        _D, 500, _M, slow_offset_scale=5.0, within_chain_noise=0.1, seed=210
    )
    split = _make_mc_split_means(_M, 500, _D, split_scale=10.0, seed=45)
    mode_split = _make_mode_split_chains(
        _D, 500, _M, mode_separation=8.0, within_chain_noise=0.1, seed=230
    )
    misaligned = _make_mc_misaligned_buffers(
        _D, 500, _M, rank=1, lam_spike=25.0, seed=204
    )
    coexistence = _make_mc_coexistence(
        _M, 150, _D, lam_within=25.0, split_scale=8.0, seed=44
    )
    deep = _make_mc_deep_spread(_M, 150, _D, lam_within=25.0, seed=50)
    return run_metric_windows(
        _jitted_core(),
        _D,
        {
            "slow_then_split": [slow, split, split],
            "mode_split": [mode_split, mode_split],
            "orthogonal_means": [_make_mc_orthogonal_means(_M, 500, _D, seed=212)],
            "misaligned": [misaligned] * 3,
            "underdispersed": [_make_underdispersed_chains(_D, 500, _M, seed=240)],
            "coexistence": [coexistence, coexistence],
            "deep_spread": [deep],
            "deep_spread_nan_row": [(deep[0].at[0, 5].set(jnp.nan), deep[1])],
            "deep_spread_one_draw": [deep, (deep[0][:, :1], deep[1][:, :1])],
            "multi_spread": [
                _make_mc_multi_spread(_M, 200, _D, n_dirs=5, lam_within=15.0, seed=13)
            ],
            "isotropic": [_make_mc_isotropic(_M, 200, _D, seed=21)],
            "ar_null": [_make_mc_ar_null(_M, 60, _D, rho=0.8, seed=200)],
        },
    )


def _gates(state):
    return decode_gates(state.publication.gate_predicate_true)


def _verdict(state):
    return extract_multi_chain_verdict(
        state, max_grad_budget=_BUDGET, num_warmup_steps=2500
    )


class TestMultiChainRouting(BlackJAXTest):
    """n_chains selects the controller; too few chains are refused or warned about."""

    def test_n_chains_selects_the_core(self):
        """n_chains=1 is the single-chain controller, not a one-chain ensemble."""
        for kwargs in ({}, {"n_chains": 1}):
            core, _ = _resolve_metric_and_schedule(
                "auto", None, max_grad_budget=5000, **kwargs
            )
            self.assertIsInstance(core.init(5), MetaAdaptationCoreState, msg=kwargs)

        core, _ = _resolve_metric_and_schedule(
            "auto", None, max_grad_budget=5000, n_chains=_M
        )
        state = core.init(5)
        self.assertIsInstance(state, MultiChainMetaAdaptationCoreState)
        self.assertEqual(state.draws_buffer.shape[::2], (_M, 5))

    def test_m6_fence_warns_below_min_chains(self):
        """build_multi_chain_meta_core warns when n_chains < _MC_MIN_CHAINS=6."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build_multi_chain_meta_core(50000, n_chains=4)
        self.assertEqual(len(caught), 1, "Expected exactly one warning for n_chains=4")
        self.assertIn(
            "6",
            str(caught[0].message),
            "Warning should mention the minimum recommended chain count",
        )

    def test_two_chains_cannot_use_the_between_chain_branch(self):
        """One chain is left after leaving one out; 0 / 0 must not decide this."""
        with self.assertWarnsRegex(UserWarning, "only the within-chain signal"):
            build_multi_chain_meta_core(50000, n_chains=2)
        with jax.debug_nans(True):
            passes = _loo_detection_passes(
                jnp.array([[-9.0, 0.0], [9.0, 0.0]]),
                jnp.ones(2),
                jnp.int32(50),
                2,
                2,
                5.0,
            )
        self.assertFalse(passes)


class TestTBranch(BlackJAXTest):
    """Between-chain detection: a rank-1 slow direction, and nothing else."""

    def test_overdispersed_slow_direction_escalates(self):
        """Chains stuck along one slow direction escalate after one window (KEY)."""
        state = _windows()["slow_then_split"][0]
        self.assertTrue(state.has_escalated, "stuck chains must escalate")
        self.assertEqual(state.detection_branch, _DETECTION_BRANCH_BETWEEN_MEANS)
        # The scatter of the chain means is rank 1 along the slow direction.
        self.assertGreaterEqual(state.chain_collinearity, _MC_COLLINEARITY_TOL)
        self.assertTrue(state.unimodality_passed, "evenly spaced means are unimodal")
        self.assertFalse(state.deferred_to_ensemble, "this is not a mode split")

    def test_collinearity_alone_blocks_orthogonal_chain_means(self):
        """Scatter without a common direction passes every T gate but collinearity."""
        state = _windows()["orthogonal_means"][0]
        gates = _gates(state)
        blocked = [name for name in _T_GATES if not gates[name]]
        self.assertEqual(blocked, ["t_collinearity"])
        self.assertLess(state.chain_collinearity, _MC_COLLINEARITY_TOL)
        self.assertFalse(state.has_escalated, "collinearity gate must block")

    def test_misaligned_chain_covariances_do_not_escalate(self):
        """Zero-mean chains, each with its own spike direction, are a null.

        Several gates refuse, so this guards the conjunction and no single gate.
        """
        for window, state in enumerate(_windows()["misaligned"]):
            self.assertFalse(state.has_escalated, f"escalated in window {window + 1}")

    def test_under_dispersed_start_one_sided_safe(self):
        """Chains that all start together may miss a slow direction, never invent one."""
        state = _windows()["underdispersed"][0]
        self.assertFalse(state.has_escalated, "no between-chain scatter to act on")
        verdict = _verdict(state)
        self.assertEqual(verdict.route, "diagonal")
        self.assertEqual(verdict.flags["start_dispersion_adequacy"], "not_assessed")
        self.assertEqual(verdict.flags["mode_coverage"], "multi_chain_uncertified")


class TestWBranch(BlackJAXTest):
    """Pooled within-chain detection: magnitude screens, the consistency Ψ decides."""

    def test_shared_within_chain_spread_escalates(self):
        """One dominant direction, and the k=5 comparable directions W is meant for."""
        for scenario in ("deep_spread", "multi_spread"):
            state = _windows()[scenario][0]
            gates = _gates(state)
            self.assertTrue(gates["w_magnitude"], f"{scenario}: lam1 below the edge")
            self.assertTrue(gates["w_psi"], f"{scenario}: chains look inconsistent")
            self.assertGreater(state.chain_consistency_psi, _W_BRANCH_PSI_FLOOR)
            self.assertTrue(np.isfinite(state.r1_top), scenario)
            self.assertTrue(state.has_escalated, scenario)
            self.assertIn(state.detection_branch, _W_FIRED, scenario)
            imm = state.inverse_mass_matrix
            self.assertTrue(np.all(np.isfinite(imm.sigma)), scenario)
            self.assertEqual(imm.U.shape, (_D, 10))
            self.assertTrue(np.all(np.isfinite(state.mu_star)), scenario)

    def test_isotropic_chains_do_not_escalate(self):
        state = _windows()["isotropic"][0]
        edge = _w_branch_null_edge(_M, jnp.int32(200), _D)
        self.assertLessEqual(state.within_lam1, 1.3 * edge, "isotropic lam1")
        self.assertLess(state.chain_consistency_psi, _W_BRANCH_PSI_FLOOR)
        self.assertFalse(state.has_escalated)
        self.assertEqual(state.detection_branch, _DETECTION_BRANCH_NONE)

    def test_psi_alone_blocks_autocorrelated_chains(self):
        """AR(1) chains inflate lam1 past the edge; only Ψ tells them from structure.

        Each chain's noise is independent, so the off-diagonal correlations of
        the two chain halves do not agree.
        """
        state = _windows()["ar_null"][0]
        gates = _gates(state)
        w_gates = ("w_magnitude", "w_psi", "w_r1", "w_r2_raw")
        blocked = [name for name in w_gates if not gates[name]]
        self.assertEqual(blocked, ["w_psi"])
        self.assertLess(state.chain_consistency_psi, _W_BRANCH_PSI_FLOOR)
        self.assertFalse(state.has_escalated, "Ψ gate must refuse")

    def test_nan_draw_does_not_reach_the_w_diagnostics(self):
        """A NaN row is zeroed before the SVD and the Gram products (F7)."""
        state = _windows()["deep_spread_nan_row"][0]
        self.assertTrue(np.isfinite(state.within_lam1), "within_lam1")
        self.assertTrue(np.isfinite(state.chain_consistency_psi), "Ψ")


class TestUnusableWindow(BlackJAXTest):
    """A window without a usable estimate leaves the metric in force."""

    def test_nan_draw_keeps_the_metric(self):
        state = _windows()["deep_spread_nan_row"][0]
        np.testing.assert_array_equal(state.inverse_mass_matrix.sigma, 1.0)

    def test_one_draw_keeps_the_metric(self):
        """The scale of one draw would be the floor 1e-10 of the estimator."""
        before, after = _windows()["deep_spread_one_draw"]
        jax.tree.map(
            np.testing.assert_array_equal,
            after.inverse_mass_matrix,
            before.inverse_mass_matrix,
        )

    def test_multi_chain_schedule_has_no_window_of_one_draw(self):
        schedule = np.asarray(_build_mc_window_schedule(312, 8, 25))
        window_ends = np.flatnonzero(schedule[:, 1]) + 1
        np.testing.assert_array_equal(window_ends, [26, 65, 123, 265])


class TestDeferral(BlackJAXTest):
    """Mode splits go to the ensemble; they do not undo a past escalation."""

    def test_mode_split_defers_and_never_escalates(self):
        """KEY negative: 4+4 chains at two modes are not a slow direction.

        The unimodality gate blocks in both windows; the handoff needs both.
        """
        self.assertEqual(_mc_unimodality_threshold(_M), 4.54, "v2.1 null q99")

        first, second = _windows()["mode_split"]
        for window, state in enumerate((first, second)):
            blocked = [name for name in _T_GATES if not _gates(state)[name]]
            self.assertEqual(blocked, ["t_unimodality"], f"window {window + 1}")
            self.assertFalse(state.has_escalated, f"escalated in window {window + 1}")
            self.assertFalse(state.unimodality_passed, f"window {window + 1}")
        self.assertFalse(first.deferred_to_ensemble, "one flag must not defer")
        self.assertTrue(second.deferred_to_ensemble, "two flags must defer")

        flags = _verdict(second).flags
        self.assertEqual(flags["unimodality_gate"], "flag")
        self.assertTrue(flags["deferred_to_ensemble"])

    def test_w_escalation_deferred_is_legal_coexistence(self):
        """W escalates on within-chain spread while the T branch defers a split (F5).

        The latch excludes a T escalation in the same window, not a W one.
        """
        first, second = _windows()["coexistence"]
        self.assertTrue(first.has_escalated, "window 1: W must escalate")
        self.assertFalse(first.deferred_to_ensemble, "window 1: only one flag")

        self.assertTrue(second.has_escalated, "the W latch must hold")
        self.assertTrue(
            second.deferred_to_ensemble,
            "deferral must depend on ~escalate_T, not on ~has_escalated",
        )
        self.assertEqual(second.detection_branch, _DETECTION_BRANCH_POOLED_WITHIN)

        verdict = _verdict(second)
        self.assertEqual(verdict.route, "low_rank")
        for flag, expected in {
            "metric_route_status": "historical_gate_pass",
            "metric_route_basis": "pooled_within",
            "metric_scope": "within_chain_conditional",
            "observed_ensemble_evidence": "persistent_disagreement_signal",
            "global_exploration": "not_established",
            "handoff": "population",
            "mode_coverage": "multi_chain_uncertified",
        }.items():
            self.assertEqual(verdict.flags[flag], expected, msg=flag)

    def test_historical_t_escalation_can_defer_on_later_split(self):
        """A prior T-route selection may coexist with later split evidence."""
        state = _windows()["slow_then_split"][2]
        self.assertTrue(state.has_escalated)
        self.assertTrue(state.deferred_to_ensemble)
        self.assertEqual(state.detection_branch, _DETECTION_BRANCH_BETWEEN_MEANS)

        verdict = _verdict(state)
        self.assertEqual(verdict.route, "low_rank")
        self.assertEqual(verdict.flags["handoff"], "population")


class TestMultiChainX64(BlackJAXTest):
    """float64 buffers must trace, stay finite and give the float32 decisions."""

    def test_w_branch_decisions_hold_in_x64(self):
        jax.config.update("jax_enable_x64", True)
        self.addCleanup(jax.config.update, "jax_enable_x64", False)
        fixtures = {
            "deep_spread": _make_mc_deep_spread(_M, 150, _D, lam_within=25.0, seed=51),
            "isotropic": _make_mc_isotropic(_M, 200, _D, seed=54),
            "ar_null": _make_mc_ar_null(_M, 60, _D, rho=0.8, seed=200),
        }
        states = run_metric_windows(
            _jitted_core(),
            _D,
            {
                name: [(draws.astype(jnp.float64), grads.astype(jnp.float64))]
                for name, (draws, grads) in fixtures.items()
            },
        )
        for name, (state,) in states.items():
            self.assertEqual(state.draws_buffer.dtype, np.float64)
            self.assertEqual(state.has_escalated, name == "deep_spread", msg=name)
            for field in ("within_lam1", "chain_consistency_psi", "r1_top"):
                self.assertTrue(np.isfinite(getattr(state, field)), f"{name}.{field}")
            self.assertTrue(np.all(np.isfinite(state.inverse_mass_matrix.sigma)), name)
        self.assertIn(states["deep_spread"][0].detection_branch, _W_FIRED)


class TestTimeMajorLayout(BlackJAXTest):
    """_build_pc_centered_time_major_pool puts valid rows first (no padding contamination)."""

    def test_valid_rows_are_contiguous_and_chain_centered(self):
        """Row ``t * M + m`` is (chain m, step t); the mask covers the first n * M."""
        M, n, B, d = 4, 30, 64, 10
        draws = jax.random.normal(jax.random.key(1), (M, B, d))
        chain_means = draws.mean(axis=1)
        pool = jax.jit(_build_pc_centered_time_major_pool, static_argnums=4)
        pc_draws, _, step_mask = pool(draws, -draws, chain_means, jnp.int32(n), M)

        self.assertEqual(pc_draws.shape, (B * M, d))
        np.testing.assert_array_equal(step_mask, np.arange(B * M) < n * M)
        chain, step = 2, 5
        np.testing.assert_allclose(
            pc_draws[step * M + chain],
            draws[chain, step] - chain_means[chain],
            atol=1e-5,
            err_msg="row t * M + m must hold the centered draw of (chain m, step t)",
        )

    def test_padding_invariant_to_buffer_size(self):
        """Pooled rows and the R² computed from them do not depend on B (F1).

        A chain-major layout would scatter the valid rows, so that the
        ``arange < n_pool`` mask cuts off chains instead of padding.
        """
        M, n, d = 4, 30, 10
        max_rank = 2
        n_pool = n * M  # 120 valid rows; projected tier fires (n_pool ≥ 8*(k+1)=24)
        k_draws, k_noise = jax.random.split(jax.random.key(777))
        draws = jax.random.normal(k_draws, (M, n, d))
        grads = -draws + 0.1 * jax.random.normal(k_noise, (M, n, d))

        @functools.partial(jax.jit, static_argnums=0)
        def run(B):
            pad = [(0, 0), (0, B - n), (0, 0)]
            pc_draws, pc_grads, mask = _build_pc_centered_time_major_pool(
                jnp.pad(draws, pad), jnp.pad(grads, pad), draws.mean(1), jnp.int32(n), M
            )
            r2, _ = _compute_r2_score_linearity(
                pc_draws,
                pc_grads,
                jnp.ones(d),
                jnp.int32(n_pool),
                jnp.eye(d)[:, :max_rank],
                max_rank,
            )
            return pc_draws[:n_pool], mask[:n_pool], r2

        rows_b64, mask_b64, r2_b64 = run(64)
        rows_b200, mask_b200, r2_b200 = run(200)
        np.testing.assert_allclose(rows_b64, rows_b200, atol=1e-6)
        np.testing.assert_array_equal(mask_b64, np.ones(n_pool))
        np.testing.assert_array_equal(mask_b200, np.ones(n_pool))
        self.assertFalse(np.isnan(r2_b64), "the projected fit must not be deferred")
        self.assertAlmostEqual(
            float(r2_b64), float(r2_b200), places=4, msg="R² depends on B"
        )


class TestNullEdgeFormula(BlackJAXTest):
    """_w_branch_null_edge computes TW_FACTOR*(1 + sqrt(d/N))^2 with N=M*(n-1)."""

    def test_edge_values(self):
        for n, d, expected in (
            (33, 16, 1.02 * 1.25**2),  # d/N = 16/256
            (9, 16, 1.02 * 1.5**2),  # fewer draws, higher edge
            (33, 64, 1.02 * 1.5**2),  # more dimensions, higher edge
        ):
            edge = float(_w_branch_null_edge(8, jnp.int32(n), d))
            self.assertAlmostEqual(edge, expected, places=5, msg=f"n={n}, d={d}")

    def test_empirical_null_lam1_under_edge(self):
        """Fraction of iid-null lam1 values exceeding edge is small at (M=8, n=40, d=20).

        F8: replaces the self-referential test that imported _W_BRANCH_NULL_EDGE_TW_FACTOR
        into its expected value (making the constant's numeric value completely unprotected).
        This test validates the factor's VALUE against iid-null spectra.

        Runs 200 iid draws sets (with correct per-chain centering on actual sample means)
        and checks that fewer than 15% of null spectra exceed the edge.  The true
        null FPR at this edge should be ~1%; 15% provides headroom for 200-rep MC
        noise while still catching a wildly mis-calibrated constant (e.g. 0.5 or 5.0).
        """
        M, n, d = 8, 40, 20
        N_reps = 200
        key = jax.random.key(9999)
        W_diag = jnp.ones(d, dtype=jnp.float32)  # identity whitening
        n_arr = jnp.array(n, dtype=jnp.int32)
        max_rank = 10

        edge = float(np.asarray(_w_branch_null_edge(M, n_arr, d)))

        n_above = 0
        keys = jax.random.split(key, N_reps)
        for i in range(N_reps):
            # iid null: M chains of N(0,I) draws
            draws = jax.random.normal(keys[i], (M, n, d)).astype(jnp.float32)
            # Correct centering: use the actual per-chain sample mean so that
            # _compute_pooled_within_spectrum receives properly centered residuals.
            chain_means = draws.mean(axis=1)  # (M, d)
            lam1, _ = _compute_pooled_within_spectrum(
                draws, chain_means, W_diag, n_arr, M, max_rank
            )
            if float(np.asarray(lam1)) > edge:
                n_above += 1

        frac_above = n_above / N_reps
        self.assertLess(
            frac_above,
            0.15,
            f"Too many iid-null lam1 exceed edge={edge:.4f}: "  # noqa: E231
            f"{n_above}/{N_reps} ({frac_above:.1%}). "  # noqa: E231
            f"True null FPR is ~1%: 15% cap catches badly miscalibrated"
            f" _W_BRANCH_NULL_EDGE_TW_FACTOR={_W_BRANCH_NULL_EDGE_TW_FACTOR}.",
        )
