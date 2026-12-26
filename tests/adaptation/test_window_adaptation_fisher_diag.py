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
"""Tests for the Fisher-diagonal metric estimator and routing from window_adaptation.

The Fisher-diagonal estimator produces the Fisher-divergence-minimising diagonal
scale of :cite:p:`seyboldt2026preconditioning`:
``inverse_mass_matrix = sqrt(Var[position] / Var[logdensity_grad])``.

Fisher-diagonal adaptation is available via
``staged_adaptation(metric="fisher_diag")``.  The ``window_adaptation`` shim
does not expose a ``diagonal_estimator`` kwarg; it routes only to Welford
recipes.

Recovery of a known variance, the zero-gradient window and the window reset are
tested on the production core in ``test_metric_recipes.py``; the estimator formula
in ``test_metric_estimators.py``.
"""

import jax.numpy as jnp
import numpy as np

import blackjax
import blackjax.adaptation.window_adaptation as _wa_module
from blackjax.adaptation.mass_matrix import (
    FisherMassMatrixAdaptationState,
    MassMatrixAdaptationState,
    mass_matrix_adaptation,
)
from tests.fixtures import BlackJAXTest, std_normal_logdensity

# ---------------------------------------------------------------------------
# (a) Default invariance: diagonal_estimator="welford" (explicit or implicit
#     default) must reproduce the pre-existing Welford path exactly.
# ---------------------------------------------------------------------------


class FisherDiagDefaultInvarianceTest(BlackJAXTest):
    def test_default_estimator_returns_plain_state_type(self):
        """With no diagonal_estimator kwarg, mass_matrix_adaptation returns
        the original 2-field MassMatrixAdaptationState -- not the new
        FisherMassMatrixAdaptationState -- i.e. the state's pytree structure is
        unchanged for existing callers."""
        init, _, _ = mass_matrix_adaptation(is_diagonal_matrix=True)
        state = init(3)
        self.assertIsInstance(state, MassMatrixAdaptationState)
        self.assertNotIsInstance(state, FisherMassMatrixAdaptationState)


# ---------------------------------------------------------------------------
# Construction-time validation
# ---------------------------------------------------------------------------


class FisherDiagValidationTest(BlackJAXTest):
    def test_invalid_estimator_name_raises(self):
        with self.assertRaisesRegex(ValueError, "diagonal_estimator must be"):
            mass_matrix_adaptation(diagonal_estimator="bogus")

    def test_fisher_requires_diagonal_matrix(self):
        with self.assertRaisesRegex(ValueError, "requires is_diagonal_matrix=True"):
            mass_matrix_adaptation(
                is_diagonal_matrix=False, diagonal_estimator="fisher"
            )

    def test_fisher_rejects_imm_shrinkage(self):
        with self.assertRaisesRegex(
            ValueError, "does not support imm_shrinkage_to_previous"
        ):
            mass_matrix_adaptation(
                diagonal_estimator="fisher", imm_shrinkage_to_previous=5.0
            )


# ---------------------------------------------------------------------------
# (d) End-to-end smoke: NUTS + staged_adaptation(metric="fisher_diag")
#     on a small correlated Gaussian.
# ---------------------------------------------------------------------------


class FisherDiagEndToEndSmokeTest(BlackJAXTest):
    def test_nuts_with_fisher_diag_on_correlated_gaussian(self):
        """2-D correlated Gaussian (var 4/1, rho=0.7 -- same control target
        as the low-rank adaptation tests).

        The Fisher-diagonal estimator converges to
            IMM[i] = sqrt(Var[x_i] / Var[∇log p_i])
        For X ~ N(0, cov) with precision = cov^{-1}:
            Var[x_i] = cov[i,i]
            Var[(precision @ x)[i]] = (precision @ cov @ precision)[i,i] = precision[i,i]
            → IMM[i] = sqrt(cov[i,i] / precision[i,i])

        For rho=0.7: cov=[[4, 1.4],[1.4, 1]], det=2.04,
        precision[0,0]=1/2.04≈0.490, precision[1,1]=4/2.04≈1.961.
        Analytic target: [sqrt(4/0.490), sqrt(1/1.961)] ≈ [2.857, 0.714].

        **Why not diag(cov)=[4,1]:** the Fisher estimator minimises the
        Fisher divergence between the true density and a Gaussian with the
        given diagonal metric, which is NOT the same as matching marginal
        variances. Asserting against diag(cov) is wrong and vacuous (the
        rtol=2.0 band covers [1,12] × [0.33, 3] -- too wide to catch
        severed gradient wires, inverted ratios, or read-after-reset).
        """
        rho = 0.7
        cov = jnp.array([[4.0, rho * 2.0], [rho * 2.0, 1.0]])
        precision = jnp.linalg.inv(cov)

        # Analytic Fisher-diagonal target: sqrt(diag(cov) / diag(precision)).
        # For symmetric precision matrix P: Var[Px]_i = (P cov P)[i,i] = P[i,i]
        # (since P·cov = I → P·cov·P = P), so the analytic target is below.
        analytic_imm = jnp.sqrt(jnp.diag(cov) / jnp.diag(precision))

        def logdensity_fn(x):
            return -0.5 * x @ precision @ x

        warmup = blackjax.staged_adaptation(
            blackjax.nuts, logdensity_fn, metric="fisher_diag"
        )
        (state, parameters), info = warmup.run(
            self.next_key(), jnp.zeros(2), num_steps=1_000
        )

        self.assertTrue(bool(jnp.all(jnp.isfinite(parameters["inverse_mass_matrix"]))))
        self.assertTrue(bool(jnp.all(parameters["inverse_mass_matrix"] > 0)))
        self.assertTrue(bool(jnp.isfinite(parameters["step_size"])))
        self.assertGreater(float(parameters["step_size"]), 0.0)

        # Assert against the correct analytic target with rtol=0.3.
        # This band is tight enough to catch: grads:=draws (gives [1,1]),
        # inverted ratio (gives [0.35,1.4]), and read-after-reset (gives a
        # clipped constant) — all of which lie outside [0.7×analytic, 1.3×analytic].
        np.testing.assert_allclose(
            np.asarray(parameters["inverse_mass_matrix"]),
            np.asarray(analytic_imm),
            rtol=0.3,
        )

        # The chain keeps moving under the published metric (last slow window on).
        self.assertTrue(bool(jnp.all(jnp.isfinite(state.position))))
        mean_acceptance = jnp.mean(info.info.acceptance_rate[-550:])
        self.assertGreater(float(mean_acceptance), 0.3)


# ---------------------------------------------------------------------------
# (e) Routing test: window_adaptation shim routes to welford_diag / welford_dense
# ---------------------------------------------------------------------------


class WindowAdaptationShimRoutingTest(BlackJAXTest):
    """Assert that window_adaptation routes to the correct Welford recipe.

    Patches the module-level ``lookup_recipe`` binding in
    ``blackjax.adaptation.window_adaptation`` (Variant 2 — from-import
    binding) to spy on the recipe name passed through.
    """

    def _capture_recipe_name(self, is_mass_matrix_diagonal: bool) -> str:
        captured: dict = {}
        original = _wa_module.lookup_recipe

        def spy(name):
            captured["name"] = name
            return original(name)

        _wa_module.lookup_recipe = spy
        try:
            blackjax.window_adaptation(
                blackjax.nuts,
                std_normal_logdensity,
                is_mass_matrix_diagonal=is_mass_matrix_diagonal,
            )
        finally:
            _wa_module.lookup_recipe = original
        return captured["name"]

    def test_diagonal_true_routes_to_welford_diag(self):
        self.assertEqual(self._capture_recipe_name(True), "welford_diag")

    def test_diagonal_false_routes_to_welford_dense(self):
        self.assertEqual(self._capture_recipe_name(False), "welford_dense")
