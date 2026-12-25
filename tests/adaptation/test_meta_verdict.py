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
"""Tests for verdict extraction (:mod:`blackjax.adaptation.meta.verdict`).

Coverage:
- TestEffectiveRankHonesty: effective_rank vs nominal_rank reporting.
- TestExtractMultiChainVerdictNewFields: v2.1 diagnostic flags in multi-chain verdict.
- TestEvidenceSemantics: one-sided metric, equilibrium, and exploration evidence.
"""

import types

import jax.numpy as jnp

from blackjax.adaptation.base import AdaptationInfo
from blackjax.adaptation.meta import (
    build_meta_adaptation_core,
    build_multi_chain_meta_core,
    extract_meta_verdict,
    extract_multi_chain_verdict,
)
from blackjax.adaptation.meta._calibration import (
    _DETECTION_BRANCH_BETWEEN_MEANS,
    _DETECTION_BRANCH_POOLED_WITHIN,
)
from tests.fixtures import BlackJAXTest


class TestEffectiveRankHonesty(BlackJAXTest):
    """FIX 2: effective_rank reports the deployed rank; nominal_rank is in flags."""

    def test_over_counted_spectrum_reports_the_deployed_rank(self):
        """The rank selector counted 6 directions, the metric deploys only 2.

        Reproduces the over-count of high-d finite samples, where the noise
        floor pushes spurious eigenvalues above the fixed cutoff.
        """
        max_rank = 6
        state = build_meta_adaptation_core(50000, max_rank=max_rank).init(12)
        lam_deployed = jnp.array([3.5, 0.2] + [1.0] * (max_rank - 2), dtype=jnp.float32)
        state = state._replace(
            has_escalated=jnp.array(True, dtype=jnp.bool_),
            escalation_rank=jnp.array(max_rank, dtype=jnp.int32),
            inverse_mass_matrix=state.inverse_mass_matrix._replace(lam=lam_deployed),
        )
        verdict = extract_meta_verdict(
            state, max_grad_budget=50000, num_warmup_steps=2500
        )
        self.assertEqual(verdict.effective_rank, 2, "rank of the deployed lam")
        self.assertEqual(verdict.flags["nominal_rank"], 6, "rank before masking")
        self.assertEqual(verdict.route, "low_rank")


class TestExtractMultiChainVerdictNewFields(BlackJAXTest):
    """extract_multi_chain_verdict copies the controller's diagnostics to flags."""

    def test_diagnostics_are_copied_to_the_flags(self):
        state = build_multi_chain_meta_core(40000, n_chains=8).init(10)
        flags = extract_multi_chain_verdict(
            state, max_grad_budget=40000, num_warmup_steps=1000
        ).flags
        self.assertEqual(flags["detection_branch"], "none", "before any window")

        diagnostics = {"within_lam1": 3.0, "chain_consistency_psi": 0.5, "r1_top": 0.25}
        pooled_draws = jnp.zeros((8, 50, 10))
        flags = extract_multi_chain_verdict(
            state._replace(
                detection_branch=jnp.int32(_DETECTION_BRANCH_POOLED_WITHIN),
                chain_collinearity=jnp.float32(0.75),
                **{name: jnp.float32(value) for name, value in diagnostics.items()},
            ),
            max_grad_budget=40000,
            num_warmup_steps=1000,
            pooled_draws_by_window=pooled_draws,
        ).flags
        for name, value in diagnostics.items():
            self.assertEqual(flags[name], value, msg=name)
        self.assertEqual(flags["detection_branch"], "pooled_within")
        self.assertEqual(flags["chain_collinearity"], 0.75)
        self.assertEqual(flags["n_chains"], 8)
        self.assertIs(flags["pooled_draws_by_window"], pooled_draws)

    def test_wall_cost_discount_follows_the_deployed_metric(self):
        """The stored rank is that of the between-chain branch.

        It is 0 when the within-chain branch has selected the metric alone.
        """
        state = build_multi_chain_meta_core(40000, n_chains=8).init(10)
        metric = state.inverse_mass_matrix
        flags = extract_multi_chain_verdict(
            state._replace(
                has_escalated=jnp.bool_(True),
                detection_branch=jnp.int32(_DETECTION_BRANCH_POOLED_WITHIN),
                inverse_mass_matrix=metric._replace(lam=metric.lam.at[0].set(5.0)),
            ),
            max_grad_budget=40000,
            num_warmup_steps=1000,
        ).flags
        self.assertEqual(flags["nominal_rank"], 0)
        self.assertTrue(flags["wall_cost_discount"])


class TestBudget(BlackJAXTest):
    """Steps and gradients spent, in the units of the arguments."""

    def test_gradients_are_counted_from_the_info_of_the_run(self):
        kernel_info = types.SimpleNamespace(num_integration_steps=jnp.array([3, 7]))
        single = build_meta_adaptation_core(40000).init(10)
        multi = build_multi_chain_meta_core(40000, n_chains=8).init(10)
        for extract, state in (
            (extract_meta_verdict, single),
            (extract_multi_chain_verdict, multi),
        ):
            for info, expected in (
                (AdaptationInfo(None, kernel_info, None), 10),
                (kernel_info, 10),
                (AdaptationInfo(None, None, None), -1),
                (None, -1),
            ):
                verdict = extract(state, 40000, 1000, info)
                self.assertEqual(verdict.budget_used_grads, expected)

    def test_steps_of_a_multi_chain_warmup_are_per_chain(self):
        """The controller adds up the steps of all chains, ``run`` does not."""
        state = build_multi_chain_meta_core(40000, n_chains=8).init(10)
        state = state._replace(
            budget_used=jnp.int32(200 * 8), converged_at_step=jnp.int32(150 * 8)
        )
        verdict = extract_multi_chain_verdict(state, 40000, num_warmup_steps=1000)
        self.assertEqual(verdict.exit_reason, "warmup_complete")
        self.assertEqual(verdict.budget_used_steps, 200)
        self.assertEqual(verdict.budget_returned_steps, 850)


class TestEvidenceSemantics(BlackJAXTest):
    """Verdicts separate route history, observed disagreement, and exploration."""

    @staticmethod
    def _single_verdict(state):
        return extract_meta_verdict(state, max_grad_budget=40000, num_warmup_steps=1000)

    @staticmethod
    def _multi_verdict(state):
        return extract_multi_chain_verdict(
            state, max_grad_budget=40000, num_warmup_steps=1000
        )

    def test_single_chain_init_is_unassessed(self):
        state = build_meta_adaptation_core(40000).init(10)
        verdict = self._single_verdict(state)

        self.assertEqual(verdict.confidence, "low")
        self.assertEqual(verdict.flags["metric_route_status"], "unassessed")
        self.assertEqual(verdict.flags["metric_route_basis"], "none")
        self.assertEqual(verdict.flags["metric_scope"], "unassessed")
        self.assertEqual(verdict.flags["observed_ensemble_evidence"], "unassessed")
        self.assertEqual(verdict.flags["global_exploration"], "not_established")
        self.assertEqual(verdict.flags["handoff"], "none")
        self.assertEqual(
            verdict.flags["initialization_design"], "not_recorded_by_controller"
        )

    def test_single_chain_reparameterization_handoff_after_evidence(self):
        state = (
            build_meta_adaptation_core(40000)
            .init(10)
            ._replace(
                s_gap_curr=jnp.array(3.0, dtype=jnp.float32),
                r2_latest=jnp.array(0.1, dtype=jnp.float32),
            )
        )
        verdict = self._single_verdict(state)

        self.assertEqual(verdict.route, "reparam_suggested")
        self.assertEqual(verdict.flags["metric_route_status"], "not_selected")
        self.assertEqual(verdict.flags["metric_scope"], "unassessed")
        self.assertEqual(verdict.flags["handoff"], "reparameterize")
        self.assertEqual(verdict.flags["global_exploration"], "not_established")

    def test_single_chain_historical_escalation_supports_only_metric(self):
        state = (
            build_meta_adaptation_core(40000)
            .init(10)
            ._replace(
                has_escalated=jnp.array(True, dtype=jnp.bool_),
                escalation_rank=jnp.array(1, dtype=jnp.int32),
            )
        )
        verdict = self._single_verdict(state)

        self.assertEqual(verdict.confidence, "high")
        self.assertEqual(
            verdict.flags["confidence_scope"],
            "historical_route_selection_heuristic",
        )
        self.assertEqual(verdict.flags["metric_route_status"], "historical_gate_pass")
        self.assertEqual(verdict.flags["metric_route_basis"], "single_chain_spectrum")
        self.assertEqual(verdict.flags["metric_scope"], "route_conditional")
        self.assertEqual(verdict.flags["observed_ensemble_evidence"], "unassessed")
        self.assertEqual(verdict.flags["global_exploration"], "not_established")

    def test_multi_chain_init_is_unassessed_and_never_certified(self):
        state = build_multi_chain_meta_core(40000, n_chains=8).init(10)
        verdict = self._multi_verdict(state)

        self.assertEqual(verdict.confidence, "low")
        self.assertEqual(verdict.flags["metric_route_status"], "unassessed")
        self.assertEqual(verdict.flags["metric_scope"], "unassessed")
        self.assertEqual(verdict.flags["observed_ensemble_evidence"], "unassessed")
        self.assertEqual(verdict.flags["global_exploration"], "not_established")
        self.assertEqual(verdict.flags["mode_coverage"], "multi_chain_uncertified")
        self.assertEqual(verdict.flags["start_dispersion_adequacy"], "not_assessed")
        self.assertEqual(
            verdict.flags["initialization_design"], "not_recorded_by_controller"
        )

    def test_observed_disagreement_scopes_pooled_metric_to_within_chain(self):
        state = (
            build_multi_chain_meta_core(40000, n_chains=8)
            .init(10)
            ._replace(
                has_escalated=jnp.array(True, dtype=jnp.bool_),
                escalation_rank=jnp.array(1, dtype=jnp.int32),
                chain_collinearity=jnp.array(0.4, dtype=jnp.float32),
                unimodality_passed=jnp.array(True, dtype=jnp.bool_),
                unimodality_flag_count=jnp.array(1, dtype=jnp.int32),
                deferred_to_ensemble=jnp.array(True, dtype=jnp.bool_),
                detection_branch=jnp.array(
                    _DETECTION_BRANCH_POOLED_WITHIN, dtype=jnp.int32
                ),
            )
        )
        verdict = self._multi_verdict(state)

        self.assertEqual(verdict.route, "low_rank")
        self.assertEqual(verdict.confidence, "high")
        self.assertEqual(verdict.flags["metric_route_status"], "historical_gate_pass")
        self.assertEqual(verdict.flags["metric_route_basis"], "pooled_within")
        self.assertEqual(verdict.flags["metric_scope"], "within_chain_conditional")
        self.assertEqual(
            verdict.flags["observed_ensemble_evidence"],
            "persistent_disagreement_signal",
        )
        self.assertEqual(verdict.flags["global_exploration"], "not_established")
        self.assertEqual(verdict.flags["handoff"], "population")
        self.assertEqual(verdict.flags["mode_coverage"], "multi_chain_uncertified")

    def test_no_observed_disagreement_is_only_descriptive(self):
        state = (
            build_multi_chain_meta_core(40000, n_chains=8)
            .init(10)
            ._replace(
                has_escalated=jnp.array(True, dtype=jnp.bool_),
                escalation_rank=jnp.array(1, dtype=jnp.int32),
                chain_collinearity=jnp.array(0.9, dtype=jnp.float32),
                unimodality_passed=jnp.array(True, dtype=jnp.bool_),
                unimodality_flag_count=jnp.array(0, dtype=jnp.int32),
                deferred_to_ensemble=jnp.array(False, dtype=jnp.bool_),
                detection_branch=jnp.array(
                    _DETECTION_BRANCH_BETWEEN_MEANS, dtype=jnp.int32
                ),
            )
        )
        verdict = self._multi_verdict(state)

        self.assertEqual(verdict.flags["metric_route_status"], "historical_gate_pass")
        self.assertEqual(verdict.flags["metric_route_basis"], "between_means")
        self.assertEqual(verdict.flags["metric_scope"], "route_conditional")
        self.assertEqual(
            verdict.flags["observed_ensemble_evidence"],
            "no_disagreement_detected",
        )
        self.assertEqual(verdict.flags["global_exploration"], "not_established")
        self.assertEqual(verdict.flags["handoff"], "none")
        self.assertEqual(verdict.flags["mode_coverage"], "multi_chain_uncertified")

    def test_historical_between_route_can_coexist_with_later_defer(self):
        """A historical T-route selection does not constrain a later window."""
        state = (
            build_multi_chain_meta_core(40000, n_chains=8)
            .init(10)
            ._replace(
                has_escalated=jnp.array(True, dtype=jnp.bool_),
                escalation_rank=jnp.array(1, dtype=jnp.int32),
                chain_collinearity=jnp.array(0.9, dtype=jnp.float32),
                unimodality_passed=jnp.array(False, dtype=jnp.bool_),
                unimodality_flag_count=jnp.array(2, dtype=jnp.int32),
                deferred_to_ensemble=jnp.array(True, dtype=jnp.bool_),
                detection_branch=jnp.array(
                    _DETECTION_BRANCH_BETWEEN_MEANS, dtype=jnp.int32
                ),
            )
        )

        verdict = self._multi_verdict(state)

        self.assertEqual(verdict.flags["metric_route_basis"], "between_means")
        self.assertEqual(
            verdict.flags["observed_ensemble_evidence"],
            "persistent_disagreement_signal",
        )
        self.assertEqual(verdict.flags["handoff"], "population")
