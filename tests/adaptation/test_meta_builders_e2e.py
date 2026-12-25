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

"""Builder and e2e tests for :mod:`blackjax.adaptation.meta.builders`.

Coverage:
- TestEscalationDecisionTable, TestDeployedMetric: single-chain controller
  decisions and what they deploy, on purpose-built buffers.
- TestCoreProtocol: initial state, buffer accumulation.
- TestStagedAdaptationWiring: how ``staged_adaptation(metric="auto")`` derives
  its schedule, step count and warnings. Trace only, nothing is compiled.
- TestMeanPoolStepSize: one dual-averaging update per multi-chain step.
- TestWarmupRuns: full warmups that must escalate or survive x64.

Multi-chain controller decisions are tested in ``test_meta_detection.py``.
"""

import functools
import warnings

import jax
import jax.numpy as jnp
import numpy as np

import blackjax
from blackjax.adaptation.low_rank_adaptation import build_growing_window_schedule
from blackjax.adaptation.meta import (
    MetaAdaptationVerdict,
    build_meta_adaptation_core,
    extract_meta_verdict,
)
from blackjax.adaptation.meta._calibration import (
    _LAM_NONTRIVIAL_TOL,
    _R2_DEFERRED,
    _R2_FULL_AFFINE,
    _R_MIN,
    _S_MIN,
)
from blackjax.adaptation.staged_adaptation import (
    _make_engine,
    _resolve_metric_and_schedule,
    build_schedule,
)
from blackjax.adaptation.step_size import dual_averaging_adaptation
from blackjax.mcmc.metrics import LowRankInverseMassMatrix
from tests.adaptation._meta_fixtures import (
    _make_correlated_buffer,
    _make_high_sgap_curvature_buffer,
    _make_isotropic_buffer,
    _make_marginal_sgap_curvature_buffer,
)
from tests.fixtures import (
    BlackJAXTest,
    fill_metric_buffers,
    run_metric_windows,
    std_normal_logdensity,
)

_D, _N, _MAX_RANK = 20, 500, 10
_BUDGET = 50_000
_BUDGET_STEPS = _BUDGET // 20


@functools.cache
def _fixtures():
    """Draw and gradient blocks of the single-chain scenarios."""
    return {
        # Rank-2 spike with its exact linear score: every gate can pass.
        "spike": _make_correlated_buffer(_D, _N, rank=2, lam_spike=20.0, seed=62),
        # The same kind of spike with random gradients: only R² refuses.
        "spike_random_score": _make_high_sgap_curvature_buffer(
            _D, _N, rank=2, lam_spike=20.0, seed=36
        ),
        "marginal_random_score": _make_marginal_sgap_curvature_buffer(_D, _N, seed=42),
        "isotropic": _make_isotropic_buffer(_D, _N, seed=31),
    }


@functools.cache
def _windows():
    """State after each window of every scenario, from one compiled ``final()``.

    Read-only for callers.
    """
    core = build_meta_adaptation_core(_BUDGET, max_rank=_MAX_RANK)
    core = core._replace(final=jax.jit(core.final))
    n_windows = {
        "spike": 4,
        "spike_random_score": 2,
        "marginal_random_score": 2,
        "isotropic": 3,
    }
    fixtures = _fixtures()
    windows = run_metric_windows(
        core, _D, {name: [fixtures[name]] * n for name, n in n_windows.items()}
    )
    # The second spike window again, with the budget nearly spent before it.
    jammed = windows["spike"][0]._replace(budget_used=jnp.int32(_BUDGET_STEPS - 5))
    windows["spike_out_of_budget"] = [
        jax.device_get(core.final(fill_metric_buffers(jammed, *fixtures["spike"])))
    ]
    one_draw = [block[:1] for block in fixtures["spike"]]
    windows["spike_then_one_draw"] = [
        jax.device_get(core.final(fill_metric_buffers(windows["spike"][0], *one_draw)))
    ]
    return windows


def _verdict(state):
    return extract_meta_verdict(
        state, max_grad_budget=_BUDGET, num_warmup_steps=_BUDGET_STEPS
    )


class TestEscalationDecisionTable(BlackJAXTest):
    """Each escalation gate blocks independently; monotone escalation verified."""

    def test_two_stable_windows_escalate_and_one_does_not(self):
        """The stability gate has nothing to compare the first S_gap with."""
        first, second = _windows()["spike"][:2]
        self.assertFalse(first.has_escalated, "no prior S_gap: must not escalate")
        self.assertFalse(np.isnan(first.s_gap_curr), "S_gap must be stored")
        self.assertTrue(second.has_escalated, "two stable reads: must escalate")
        self.assertEqual(second.inverse_mass_matrix.sigma.shape, (_D,))
        self.assertEqual(second.inverse_mass_matrix.U.shape, (_D, _MAX_RANK))

    def test_s_gap_magnitude_blocks_isotropic(self):
        """A linear score without structure: only the S_gap magnitude refuses."""
        for window, state in enumerate(_windows()["isotropic"]):
            self.assertGreater(state.r2_latest, _R_MIN)
            self.assertLess(state.s_gap_curr, _S_MIN)
            self.assertFalse(state.has_escalated, f"escalated in window {window + 1}")

    def test_budget_deadline_blocks_tight_budget(self):
        """Deadline gate blocks when remaining budget < 2k + step-size buffer.

        The control is the same window with a fresh budget, which escalates.
        """
        (jammed,) = _windows()["spike_out_of_budget"]
        self.assertFalse(jammed.has_escalated, "deadline gate must block")
        self.assertTrue(_windows()["spike"][1].has_escalated, "control must escalate")

    def test_funnel_refusal_isolates_r2_gate(self):
        """Correlated draws + random grads: high S_gap but R²≈0 → reparam_suggested.

        The S_gap gate passes, which leaves R² as the only gate that refuses.
        """
        state = _windows()["spike_random_score"][1]
        self.assertGreater(state.s_gap_curr, _S_MIN, "S_gap must not be the blocker")
        self.assertEqual(state.r2_mode, _R2_FULL_AFFINE, "R² must not be deferred")
        self.assertLess(state.r2_latest, _R_MIN)
        self.assertFalse(state.has_escalated, "R² gate must block")

        verdict = _verdict(state)
        self.assertEqual(verdict.route, "reparam_suggested")
        self.assertTrue(verdict.flags["reparam_hint"])
        self.assertEqual(verdict.flags["high_d_r2_mode"], "full_affine")

    def test_monotone_escalation(self):
        """Once escalated, the flag and the stored rank stay."""
        _, second, *later = _windows()["spike"]
        for state in later:
            self.assertTrue(state.has_escalated, "has_escalated must stay True")
            self.assertEqual(state.escalation_rank, second.escalation_rank)

    def test_high_d_linear_spike_escalates(self):
        """High-d linear spike (d=120, rank=3): projected R² tier passes → escalates.

        Regression guard for the projected-R²-both-sides fix.  Before the fix,
        radon-like targets at d>>k produced projected R²≈0 (full d-dim response
        regressed on k features) and emitted reparam_suggested.  After the fix,
        projecting both sides onto U_k gives R²≈1 → escalates.
        """
        d = 120
        core = build_meta_adaptation_core(_BUDGET, max_rank=_MAX_RANK)
        core = core._replace(final=jax.jit(core.final))
        window = _make_correlated_buffer(d, 600, rank=3, lam_spike=25.0, seed=45)
        state = run_metric_windows(core, d, {"spike": [window, window]})["spike"][1]
        self.assertTrue(
            state.has_escalated,
            f"r2={float(state.r2_latest):.3f}, s_gap={float(state.s_gap_curr):.2f}",
        )
        self.assertEqual(_verdict(state).route, "low_rank")

    def test_marginal_s_gap_stays_diagonal(self):
        """Marginal-band S_gap ∈ [_S_MIN, 2·_S_MIN): stays diagonal and is flagged.

        The rank-1 spike points off-axis: Welford whitening would cancel an
        axis-aligned one exactly.  Comparing the stored S_gap with a direct
        eigenvalue ratio catches a cut at the wrong index (k - 1 or k + 1).
        """
        state = _windows()["marginal_random_score"][1]
        self.assertFalse(state.has_escalated, "R² must block")
        self.assertGreaterEqual(state.s_gap_curr, _S_MIN, "below the marginal band")
        self.assertLess(state.s_gap_curr, 2.0 * _S_MIN, "above the marginal band")

        verdict = _verdict(state)
        self.assertTrue(verdict.flags["marginal_s_gap"])
        self.assertIn(verdict.route, ("diagonal", "reparam_suggested"))

        draws = np.asarray(_fixtures()["marginal_random_score"][0], dtype=np.float64)
        whitened = (draws - draws.mean(0)) / draws.std(0, ddof=1)
        eigenvalues = np.linalg.svd(whitened, compute_uv=False) ** 2 / _N
        self.assertGreater(eigenvalues[0], 2.0, "one eigenvalue is informative")
        self.assertLess(eigenvalues[1], 2.0, "only one eigenvalue is informative")
        np.testing.assert_allclose(
            state.s_gap_curr,
            eigenvalues[0] / eigenvalues[1],
            rtol=1e-5,
            err_msg="S_gap must be lambda_1 / lambda_{k+1} with k=1",
        )


class TestDeployedMetric(BlackJAXTest):
    """What the controller deploys and reports once it has decided."""

    def test_diagonal_sigma_is_welford_not_fisher(self):
        """Stay-diagonal IMM uses Welford sigma (sample std), not Fisher sigma.

        Recovers-classical anchor: the welford diagonal is the measured nutpie
        baseline (fisher-diag = 0.11x welford on funnel, 0.62x on german).
        Correlated draws with random gradients keep the controller diagonal
        while the anisotropy makes the two differ.
        """
        state = _windows()["spike_random_score"][0]
        self.assertFalse(state.has_escalated)
        draws = np.asarray(_fixtures()["spike_random_score"][0], dtype=np.float64)
        np.testing.assert_allclose(
            state.inverse_mass_matrix.sigma,
            draws.std(0, ddof=1),
            rtol=1e-4,
            err_msg="Stay-diagonal sigma must equal Welford sample std",
        )
        np.testing.assert_array_equal(state.inverse_mass_matrix.U, 0.0)
        np.testing.assert_array_equal(state.inverse_mass_matrix.lam, 1.0)

    def test_window_of_one_draw_keeps_the_metric(self):
        (after,) = _windows()["spike_then_one_draw"]
        jax.tree.map(
            np.testing.assert_array_equal,
            after.inverse_mass_matrix,
            _windows()["spike"][0].inverse_mass_matrix,
        )

    def test_effective_rank_and_nominal_rank_semantics(self):
        """effective_rank counts the deployed lam; nominal_rank is the stored rank.

        The selector's count and the number of directions the Fisher estimator
        deploys differ on this fixture, so reporting one as the other fails.
        """
        state = _windows()["spike"][1]
        verdict = _verdict(state)
        self.assertEqual(verdict.route, "low_rank")
        self.assertGreater(state.escalation_rank, 0)
        self.assertEqual(verdict.flags["nominal_rank"], state.escalation_rank)

        lam = state.inverse_mass_matrix.lam
        deployed_rank = int(np.sum(np.abs(lam - 1.0) > _LAM_NONTRIVIAL_TOL))
        self.assertGreater(deployed_rank, 0, "escalated without any direction")
        self.assertEqual(verdict.effective_rank, deployed_rank)
        self.assertNotEqual(
            verdict.effective_rank,
            verdict.flags["nominal_rank"],
            "the fixture no longer tells the two ranks apart",
        )

    def test_converged_at_step_sets_on_airm_convergence(self):
        """Identical escalated windows converge, and the verdict reports the saving.

        Regression guard: converged_at_step was never set, so budget_returned
        was always 0.
        """
        windows = _windows()["spike"]
        self.assertEqual(windows[1].converged_at_step, -1, "one window is not enough")
        self.assertGreaterEqual(windows[3].converged_at_step, 0)
        verdict = _verdict(windows[3])
        self.assertGreater(verdict.budget_returned_steps, 0)
        self.assertEqual(verdict.exit_reason, "airm_velocity_converged")


class TestCoreProtocol(BlackJAXTest):
    """State before the first window, and buffer accumulation."""

    def test_initial_state_is_diagonal_and_unassessed(self):
        state = build_meta_adaptation_core(_BUDGET, max_rank=5).init(10)
        imm = state.inverse_mass_matrix
        self.assertIsInstance(imm, LowRankInverseMassMatrix)
        np.testing.assert_array_equal(imm.U, np.zeros((10, 5)))
        np.testing.assert_array_equal(imm.lam, np.ones(5))
        self.assertEqual(int(state.converged_at_step), -1)
        self.assertEqual(int(state.r2_mode), _R2_DEFERRED)

        verdict = _verdict(state)
        self.assertIsInstance(verdict, MetaAdaptationVerdict)
        self.assertEqual(verdict.route, "diagonal")
        self.assertEqual(verdict.effective_rank, 0)
        self.assertEqual(verdict.confidence, "low")
        self.assertEqual(verdict.exit_reason, "warmup_complete")
        self.assertEqual(verdict.budget_returned_steps, 0)
        self.assertEqual(verdict.buffer_policy, "reset")
        for flag, expected in {
            "reparam_hint": False,
            "marginal_s_gap": False,
            "wall_cost_discount": False,
            "high_d_r2_mode": "deferred",
            "mode_coverage": "single_chain_uncertified",
            "nominal_rank": 0,
        }.items():
            self.assertEqual(verdict.flags[flag], expected, msg=flag)

    def test_update_accumulates_into_buffer(self):
        """update() writes one row and advances both counters by 1."""
        core = build_meta_adaptation_core(_BUDGET, max_rank=5)
        state = core.init(10)
        self.assertEqual(int(state.buffer_idx), 0)

        state = core.update(state, jnp.full(10, 2.0), jnp.ones(10))
        self.assertEqual(int(state.buffer_idx), 1)
        self.assertEqual(int(state.budget_used), 1)
        np.testing.assert_array_equal(state.draws_buffer[:2, 0], [2.0, 0.0])
        np.testing.assert_array_equal(state.grads_buffer[:2, 0], [1.0, 0.0])


def _auto_warmup(logdensity_fn=std_normal_logdensity, **kwargs):
    return blackjax.staged_adaptation(
        blackjax.nuts, logdensity_fn, metric="auto", **kwargs
    )


def _trace(warmup, position, **run_kwargs):
    """Trace a warmup without compiling it; returns abstract ``(results, info)``."""
    run = functools.partial(warmup.run, **run_kwargs)
    return jax.eval_shape(run, jax.random.key(0), position)


def _num_steps(warmup, position, **run_kwargs):
    _, info = _trace(warmup, position, **run_kwargs)
    return jax.tree.leaves(info)[0].shape[0]


class TestStagedAdaptationWiring(BlackJAXTest):
    """metric='auto' derives num_steps, schedule and warnings from the budget."""

    def test_auto_missing_budget_raises(self):
        """staged_adaptation(metric='auto') without max_grad_budget raises ValueError."""
        with self.assertRaisesRegex(ValueError, "max_grad_budget"):
            _auto_warmup()

    def test_auto_uses_growing_window_schedule(self):
        """metric='auto' defaults to growing windows and keeps an explicit schedule.

        Regression guard: an `is build_schedule` sentinel could not tell "nothing
        passed" from "Stan's schedule passed", so the latter was swapped.
        """
        for explicit, expected in (
            (None, build_growing_window_schedule),
            (build_schedule, build_schedule),
        ):
            _, resolved = _resolve_metric_and_schedule(
                "auto", explicit, max_grad_budget=5000
            )
            self.assertIs(resolved, expected)

    def test_explicit_schedule_is_used_for_any_number_of_chains(self):
        calls = []

        def schedule_fn(num_steps):
            calls.append(num_steps)
            return build_schedule(num_steps)

        for n_chains, position in ((1, jnp.zeros(3)), (8, jnp.zeros((8, 3)))):
            calls.clear()
            warmup = _auto_warmup(
                max_grad_budget=50_000, n_chains=n_chains, schedule_fn=schedule_fn
            )
            _trace(warmup, position, num_steps=100)
            self.assertIn(100, calls, f"schedule_fn was ignored, {n_chains=}")

    def test_num_steps_is_derived_from_the_budget(self):
        """20 gradients per step; the chains share the budget."""
        self.assertEqual(
            _num_steps(_auto_warmup(max_grad_budget=30_000), jnp.zeros(5)), 1500
        )
        multi_chain = _auto_warmup(max_grad_budget=30_000, n_chains=8)
        self.assertEqual(_num_steps(multi_chain, jnp.zeros((8, 5))), 1500 // 8)

    def test_explicit_num_steps_honored(self):
        """Explicit num_steps bypasses derivation for both auto and non-auto metrics."""
        welford = blackjax.staged_adaptation(
            blackjax.nuts, std_normal_logdensity, metric="welford_diag"
        )
        for warmup in (_auto_warmup(max_grad_budget=30_000), welford):
            self.assertEqual(_num_steps(warmup, jnp.zeros(5), num_steps=50), 50)

    def test_low_budget_warning_fires_for_high_d(self):
        """d=100 needs windows of 408 draws; 100 steps cannot hold one.

        It must not matter whether the 100 steps are derived or explicit.
        """
        for budget, run_kwargs in ((2000, {}), (50_000, {"num_steps": 100})):
            warmup = _auto_warmup(max_grad_budget=budget)
            with self.assertWarnsRegex(UserWarning, "rank-detection"):
                _trace(warmup, jnp.zeros(100), **run_kwargs)

    def test_no_low_budget_warning_when_it_does_not_apply(self):
        """Neither with enough budget nor for a metric without rank detection."""
        welford = blackjax.staged_adaptation(
            blackjax.nuts, std_normal_logdensity, metric="welford_diag"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _trace(_auto_warmup(max_grad_budget=50_000), jnp.zeros(5))
            _trace(welford, jnp.zeros(100), num_steps=50)

    def test_multi_chain_accepts_a_pytree_position(self):
        """A dict-of-arrays position must not crash the rank-support warning check.

        Regression: the check called ``jnp.asarray(position)[0]``, so
        ``metric="auto"`` with several chains raised for every structured
        position before any tracing started.
        """
        warmup = _auto_warmup(max_grad_budget=5000, n_chains=8)
        position = {"a": jnp.zeros((8, 3)), "b": jnp.zeros((8, 2))}
        results, _ = _trace(warmup, position, num_steps=20)
        imm = results.parameters["inverse_mass_matrix"]
        self.assertIsInstance(imm, LowRankInverseMassMatrix)
        self.assertEqual(imm.sigma.shape, (5,))


class TestMeanPoolStepSize(BlackJAXTest):
    """M chains at one shared step size give one acceptance observation, not M.

    M sequential dual-averaging updates inflate the primal gain ~√M and advance
    the Polyak schedule M times too fast, which causes limit cycles.
    """

    def test_one_update_at_the_mean_acceptance_rate(self):
        target_rate = 0.80
        rates = jnp.array([0.55, 0.65, 0.75, 0.85])

        da_init, da_update, _ = dual_averaging_adaptation(target_rate)
        expected = da_update(da_init(0.1), jnp.mean(rates))

        engine_init, engine_update, _ = _make_engine(
            build_meta_adaptation_core(max_grad_budget=5000),
            target_acceptance_rate=target_rate,
            n_da_updates=len(rates),
        )
        state = engine_init(jnp.zeros(10), 0.1)
        fast_stage = (jnp.int32(0), jnp.bool_(False))
        new_state = engine_update(
            state, fast_stage, jnp.zeros(10), jnp.zeros(10), rates
        )

        self.assertEqual(
            int(new_state.ss_state.step) - int(state.ss_state.step),
            1,
            "the step counter must advance once per warmup step, not once per chain",
        )
        np.testing.assert_allclose(
            jnp.exp(new_state.ss_state.log_step_size_avg),
            jnp.exp(expected.log_step_size_avg),
            rtol=1e-5,
            err_msg="must equal one update at mean(rates)",
        )


class TestWarmupRuns(BlackJAXTest):
    """Compiled warmups on targets the controller must handle end to end."""

    def test_escalated_e2e_smoke_f32_and_x64(self):
        """Escalated e2e smoke: non-axis-aligned spike target escalates under both f32 and x64.

        Regression guard for the x64 dtype crash in the R² deferred branch / update
        slice: the suite was previously green only because all tests ran f32.  Under
        x64 the dynamic_update_slice and _deferred branches both crashed at trace time.

        The logdensity uses a NON-AXIS-ALIGNED random direction u so that Welford
        diagonal whitening leaves residual off-diagonal anisotropy:

            [D^{-1} Sigma D^{-1}]_{ij} = (lam-1)*u_i*u_j / sqrt((1+(lam-1)*u_i^2)(1+(lam-1)*u_j^2))

        For axis-aligned u=e_1 those off-diagonals are all zero, D^{-1}SigmaD^{-1}=I,
        S_gap=1 and the controller NEVER escalates (U=0 always).  A random u produces
        residual off-diagonal structure with a whitened top eigenvalue well above
        _S_MIN=2.0, driving escalation within the slow-window budget below.

        Budget choice: the default growing-window schedule
        (``build_growing_window_schedule``, early_window_size=10, window_size=80)
        uses FIXED absolute window sizes for everything but the early/final-buffer
        fractions, so at num_steps=400 there are only two main-phase windows (80,
        then 140 once the ``is_late`` rule absorbs the remainder) -- i.e. only one
        pairwise comparison against ``_S_GAP_STABILITY_TOL=0.3``.  Estimating a
        d=5 whitened-spectrum S_gap from one ~80-140-draw autocorrelated NUTS
        window is intrinsically noisy, so that single stability check is close to
        a coin flip regardless of spike strength: at num_steps=400, over 60
        random seeds, only ~70% escalate in both f32 and x64 on jax 0.10.2, and
        this fixture's old seed escalated with per-dtype margins thin enough to
        flip under legitimate cross-platform/cross-jax-version floating-point
        drift (observed: passed on jax 0.10.0 on both aarch64 and x86_64, failed
        on jax 0.10.2 on x86_64 -- same seed, same assertions). num_steps=1600
        gives the schedule several large, well-supported main-phase windows
        instead of one, which raises the both-dtype escalation rate to ~98% on
        jax 0.10.2 / ~92% on jax 0.10.0 over the same 60 seeds (vs ~70% at 400),
        without touching any controller threshold.
        """
        n_dims = 5
        lam_spike = 25.0

        # Fixed random unit vector, seeded by authoring date, so the fixture is
        # deterministic.
        u_raw = jax.random.normal(jax.random.key(20261002), (n_dims,))
        u_dir = u_raw / jnp.linalg.norm(u_raw)

        # Sigma^{-1} = I - (lam-1)/lam * outer(u, u)  [matrix-inversion lemma]
        cov_inv = jnp.eye(n_dims) - (lam_spike - 1.0) / lam_spike * jnp.outer(
            u_dir, u_dir
        )

        def logdensity_fn(x):
            return -0.5 * x @ cov_inv @ x

        # --- f32 run ---
        warmup = blackjax.staged_adaptation(
            blackjax.nuts, logdensity_fn, metric="auto", max_grad_budget=80000
        )
        key = jax.random.key(100)
        results, _ = warmup.run(key, jnp.zeros(n_dims), num_steps=1600)
        imm = results.parameters["inverse_mass_matrix"]
        self.assertIsInstance(imm, LowRankInverseMassMatrix)
        self.assertTrue(
            bool(jnp.all(jnp.isfinite(imm.sigma))),
            "f32: sigma has non-finite values",
        )
        self.assertTrue(
            bool(jnp.any(jnp.abs(imm.U) > 1e-8)),
            "f32: controller never escalated (U=0); axis-aligned spike would do this,"
            " ensure u_dir is non-axis-aligned",
        )
        self.assertTrue(
            bool(jnp.all(imm.lam > 0)),
            "f32: lam is not positive definite (escalated rank-1 update must have lam>0)",
        )

        # --- x64 run: separate jax config context ---
        try:
            jax.config.update("jax_enable_x64", True)
            warmup64 = blackjax.staged_adaptation(
                blackjax.nuts, logdensity_fn, metric="auto", max_grad_budget=80000
            )
            key64 = jax.random.key(101)
            results64, _ = warmup64.run(key64, jnp.zeros(n_dims), num_steps=1600)
            imm64 = results64.parameters["inverse_mass_matrix"]
            self.assertIsInstance(imm64, LowRankInverseMassMatrix)
            self.assertTrue(
                bool(jnp.all(jnp.isfinite(imm64.sigma))),
                "x64: sigma has non-finite values",
            )
            self.assertTrue(
                bool(jnp.any(jnp.abs(imm64.U) > 1e-8)),
                "x64: controller never escalated (U=0)",
            )
            self.assertTrue(
                bool(jnp.all(imm64.lam > 0)),
                "x64: lam is not positive definite",
            )
        finally:
            jax.config.update("jax_enable_x64", False)

    def test_multi_chain_ill_conditioned_target_escalates(self):
        """The pooled schedule gives a window that can escalate, and one does.

        A rank-5 spike (d=50) is several sigma above the null edge, so an
        effective rank of 0 means no escalation-eligible window: check the
        ``_build_mc_window_schedule`` wiring and the budget deadline.
        """
        d, rank, lam_spike, M = 50, 5, 100.0, 8
        U, _ = jnp.linalg.qr(jax.random.normal(jax.random.key(0), (d, rank)))
        precision = jnp.eye(d) + (1.0 / lam_spike - 1.0) * (U @ U.T)
        warmup = _auto_warmup(
            lambda x: -0.5 * x @ precision @ x, max_grad_budget=50_000, n_chains=M
        )
        positions = jnp.zeros((M, d)).at[:, 0].set(jnp.linspace(-2.0, 2.0, M))
        results, _ = warmup.run(jax.random.key(42), positions)

        self.assertEqual(results.state.position.shape, (M, d))
        imm = results.parameters["inverse_mass_matrix"]
        self.assertIsInstance(imm, LowRankInverseMassMatrix)
        effective_rank = int(jnp.sum(jnp.abs(imm.lam - 1.0) > _LAM_NONTRIVIAL_TOL))
        self.assertGreater(effective_rank, 0, "no slow direction was deployed")

    def test_multi_chain_warmup_runs_in_x64(self):
        """The whole multi-chain warmup traces and stays finite in float64."""
        jax.config.update("jax_enable_x64", True)
        self.addCleanup(jax.config.update, "jax_enable_x64", False)
        d, lam_spike, M = 5, 25.0, 8
        u = jax.random.normal(jax.random.key(42), (d,))
        u = u / jnp.linalg.norm(u)
        precision = jnp.eye(d) - (lam_spike - 1.0) / lam_spike * jnp.outer(u, u)
        warmup = _auto_warmup(
            lambda x: -0.5 * x @ precision @ x, max_grad_budget=10_000, n_chains=M
        )
        results, _ = warmup.run(jax.random.key(300), jnp.zeros((M, d)))

        self.assertEqual(results.state.position.shape, (M, d))
        imm = results.parameters["inverse_mass_matrix"]
        self.assertIsInstance(imm, LowRankInverseMassMatrix)
        self.assertEqual(imm.sigma.shape, (d,))
        self.assertEqual(imm.sigma.dtype, jnp.float64)
        self.assertTrue(bool(jnp.all(jnp.isfinite(imm.sigma))), "non-finite sigma")
