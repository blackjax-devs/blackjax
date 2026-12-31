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
"""Tests for :mod:`blackjax.adaptation.metric_recipes`.

Coverage:
- :class:`MetricRecipe` coupling-contract validation at construction time.
- :func:`lookup_recipe` registry access and error handling.
- :class:`MetricCore` init/update/final embeddable-core contract for all three
  slice-1 recipes (``welford_diag``, ``welford_dense``, ``fisher_diag``).
- State-type identities (``MassMatrixAdaptationState`` vs
  ``FisherMassMatrixAdaptationState``).
"""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import parameterized

from blackjax.adaptation.mass_matrix import (
    FisherMassMatrixAdaptationState,
    MassMatrixAdaptationState,
)
from blackjax.adaptation.metric_recipes import (
    REGISTRY,
    MetricCore,
    MetricRecipe,
    lookup_recipe,
)
from tests.fixtures import BlackJAXTest

# ---------------------------------------------------------------------------
# MetricRecipe coupling-contract validation
# ---------------------------------------------------------------------------


class MetricRecipeCouplingContractTest(BlackJAXTest):
    """Construction-time validation of the needs ⊆ provides and emits == repr
    coupling contract."""

    def test_needs_not_subset_of_provides_raises(self):
        """needs ⊄ provides must raise ValueError with a clear message."""
        with self.assertRaisesRegex(ValueError, "coupling violation"):
            MetricRecipe(
                representation="diag",
                estimator="welford",
                buffer="reset_window",
                support_gate=None,
                needs=frozenset(
                    {"positions", "gradients"}
                ),  # gradients NOT in provides
                provides=frozenset({"positions"}),
                emits="diag",
                provenance="test",
            )

    def test_emits_mismatches_representation_raises(self):
        """emits != representation must raise ValueError with a clear message."""
        with self.assertRaisesRegex(ValueError, "coupling violation"):
            MetricRecipe(
                representation="dense",
                estimator="welford",
                buffer="reset_window",
                support_gate=None,
                needs=frozenset({"positions"}),
                provides=frozenset({"positions"}),
                emits="diag",  # mismatch: declares dense but emits diag
                provenance="test",
            )

    def test_valid_recipe_constructs_without_error(self):
        """A fully-consistent recipe should not raise."""
        recipe = MetricRecipe(
            representation="diag",
            estimator="welford",
            buffer="reset_window",
            support_gate=None,
            needs=frozenset({"positions"}),
            provides=frozenset({"positions", "extra"}),  # superset is valid
            emits="diag",
            provenance="test provenance",
        )
        self.assertEqual(recipe.representation, "diag")
        self.assertEqual(recipe.estimator, "welford")

    def test_frozen_dataclass_is_immutable(self):
        """MetricRecipe is frozen; attribute assignment must raise."""
        recipe = REGISTRY["welford_diag"]
        with self.assertRaises((AttributeError, TypeError)):
            recipe.representation = "dense"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Registry lookup
# ---------------------------------------------------------------------------


class MetricRecipeRegistryTest(BlackJAXTest):
    """Registry access and error handling."""

    def test_unknown_name_raises_with_known_names(self):
        """lookup_recipe should raise ValueError and list known names."""
        with self.assertRaisesRegex(ValueError, "Unknown metric recipe"):
            lookup_recipe("bogus_recipe")

    def test_welford_diag_recipe_fields(self):
        recipe = lookup_recipe("welford_diag")
        self.assertEqual(recipe.representation, "diag")
        self.assertEqual(recipe.emits, "diag")
        self.assertEqual(recipe.estimator, "welford")
        self.assertIn("positions", recipe.needs)
        self.assertNotIn("gradients", recipe.needs)

    def test_welford_dense_recipe_fields(self):
        recipe = lookup_recipe("welford_dense")
        self.assertEqual(recipe.representation, "dense")
        self.assertEqual(recipe.emits, "dense")
        self.assertEqual(recipe.estimator, "welford")

    def test_fisher_diag_recipe_needs_gradients(self):
        recipe = lookup_recipe("fisher_diag")
        self.assertEqual(recipe.representation, "diag")
        self.assertIn("gradients", recipe.needs)
        self.assertIn("positions", recipe.needs)


class MetricCoreContractWelfordTest(BlackJAXTest):
    """welford_diag / welford_dense MetricCore: init/update/final contract."""

    n_dims = 3

    @parameterized.parameters("welford_diag", "welford_dense")
    def test_update_accumulates_positions_only(self, name):
        """The state starts at the identity; a gradient, if given, is ignored."""
        core = lookup_recipe(name).build_core()
        self.assertIsInstance(core, MetricCore)
        state = core.init(self.n_dims)
        self.assertIsInstance(state, MassMatrixAdaptationState)
        identity = np.ones(3) if name == "welford_diag" else np.eye(3)
        np.testing.assert_array_equal(state.inverse_mass_matrix, identity)

        position = jnp.arange(3.0)
        without = core.update(state, position, grad=None)
        with_grad = core.update(state, position, jnp.ones(3))
        self.assertIsInstance(without, MassMatrixAdaptationState)
        jax.tree.map(np.testing.assert_array_equal, with_grad, without)
        self.assertEqual(int(without.wc_state.sample_size), 1)
        np.testing.assert_array_equal(without.wc_state.mean, position)

    @parameterized.product(
        name=["welford_diag", "welford_dense"], shrinkage=[None, 20.0]
    )
    def test_final_is_the_regularized_covariance(self, name, shrinkage):
        """final() = (n cov + k previous + 5e-3 I) / (n + 5 + k), then a reset.

        ``None`` leaves out the shrinkage argument: the default k is 0 (Stan), so
        the seed metric must be gone after one window, however wrong it is.
        """
        n, k = 30, shrinkage or 0.0
        seed = jnp.array([[100.0, 7.0, 0.0], [7.0, 50.0, -3.0], [0.0, -3.0, 200.0]])
        mixing = jnp.array([[1.0, 0.0, 0.0], [0.9, 0.5, 0.0], [0.0, -1.0, 2.0]])
        draws = 1.0 + jax.random.normal(self.next_key(), (n, 3)) @ mixing.T
        cov, identity = np.cov(np.asarray(draws, np.float64).T), np.eye(3)
        if name == "welford_diag":
            seed, cov, identity = map(np.diag, (seed, cov, identity))

        kwargs = {} if shrinkage is None else {"imm_shrinkage_to_previous": shrinkage}
        core = lookup_recipe(name).build_core(
            initial_inverse_mass_matrix=seed, **kwargs
        )
        state = core.init(3)
        np.testing.assert_array_equal(state.inverse_mass_matrix, seed)
        state, _ = jax.lax.scan(
            lambda state, draw: (core.update(state, draw), None), state, draws
        )
        final_state = core.final(state)

        expected = (n * cov + k * seed + 5e-3 * identity) / (n + 5 + k)
        np.testing.assert_allclose(
            final_state.inverse_mass_matrix, expected, rtol=1e-5, atol=1e-5
        )
        for leaf in final_state.wc_state:
            np.testing.assert_array_equal(leaf, 0, err_msg="window was not reset")


class MetricCoreContractFisherDiagTest(BlackJAXTest):
    """fisher_diag MetricCore: init/update/final protocol contract."""

    recipe_name = "fisher_diag"
    n_dims = 3

    def _make_core(self, **kwargs):
        return lookup_recipe(self.recipe_name).build_core(**kwargs)

    def test_final_survives_zero_gradient_and_resets_window(self):
        """A window spent at a stationary point must not publish NaN or inf."""
        core = self._make_core()
        state = core.init(self.n_dims)
        self.assertIsInstance(state, FisherMassMatrixAdaptationState)
        for scale in (1.0, 2.0, 4.0):
            state = core.update(state, scale * jnp.ones(3), jnp.zeros(3))
        self.assertIsInstance(state, FisherMassMatrixAdaptationState)
        self.assertEqual(int(state.fisher_block.count), 3)
        final_state = core.final(state)
        self.assertIsInstance(final_state, FisherMassMatrixAdaptationState)
        imm = final_state.inverse_mass_matrix
        # Var[x] = 7/3 over the 1e-10 floor of Var[grad].
        np.testing.assert_allclose(imm, np.full(3, (7 / 3 * 1e10) ** 0.5), rtol=1e-5)
        for leaf in final_state.fisher_block:
            np.testing.assert_array_equal(leaf, 0.0, err_msg="window was not reset")

    def test_final_returns_finite_positive_imm(self):
        """After accumulating samples, final() gives finite+positive diagonal IMM.

        Catch-site: a var_x / var_g swap in the Fisher stitch would produce
        IMM_i = 1 / true_var_i instead of true_var_i.  The assert_allclose with
        rtol=1e-3 catches that swap, whereas a shape+sign check would not.
        """
        core = self._make_core()
        state = core.init(self.n_dims)

        # Anisotropic: true_var = [4, 1, 0.25].
        # Draws ~ N(0, true_var) => grad_i = -draw_i / true_var_i.
        # Fisher estimator: IMM_i = Var[draw_i] / Var[grad_i]
        #                          = true_var_i / (1 / true_var_i) = true_var_i.
        true_var = jnp.array([4.0, 1.0, 0.25])
        key = self.next_key()
        draws = jax.random.normal(key, (500, self.n_dims)) * jnp.sqrt(true_var)
        grads = -draws / true_var  # gradient of diagonal normal: -x / true_var

        def body(st, xs):
            pos, g = xs
            return core.update(st, pos, g), None

        state, _ = jax.lax.scan(body, state, (draws, grads))
        final_state = core.final(state)

        imm = final_state.inverse_mass_matrix
        self.assertEqual(imm.shape, (self.n_dims,))
        self.assertTrue(bool(jnp.all(jnp.isfinite(imm))))
        self.assertTrue(bool(jnp.all(imm > 0)))
        np.testing.assert_allclose(
            np.asarray(imm),
            np.asarray(true_var),
            rtol=1e-3,
            err_msg="Fisher IMM should equal true_var; a var_x/var_g swap would invert it",
        )


class MetricCoreOneDrawTest(BlackJAXTest):
    @parameterized.named_parameters((name, name) for name in sorted(REGISTRY))
    def test_window_of_one_draw_keeps_the_metric(self, name):
        """One draw has no variance; growing schedules can end such a window."""
        n_dims = 12
        kwargs = {"buffer_size": 8} if "low_rank" in name else {}
        core = lookup_recipe(name).build_core(**kwargs)

        @jax.jit
        def run(draw):
            before = core.init(n_dims)
            return before, core.final(core.update(before, draw, -draw))

        before, after = run(1.0 + jnp.arange(12.0))
        jax.tree.map(
            np.testing.assert_array_equal,
            after.inverse_mass_matrix,
            before.inverse_mass_matrix,
        )


class MetricCoreX64Test(BlackJAXTest):
    @parameterized.named_parameters((name, name) for name in sorted(REGISTRY))
    def test_state_is_a_valid_scan_carry(self, name):
        """Under x64, update() and final() must keep every dtype of init().

        ``lax.scan`` and ``lax.cond`` raise while tracing if they do not.
        """
        n_dims = 3  # below the max_rank of 10 of the low-rank recipes
        kwargs = {"buffer_size": 8} if "low_rank" in name else {}
        core = lookup_recipe(name).build_core(**kwargs)

        def step(state, xs):
            position, grad, is_window_end = xs
            state = core.update(state, position, grad)
            state = jax.lax.cond(is_window_end, core.final, lambda s: s, state)
            return state, None

        with jax.enable_x64():
            state = core.init(n_dims)
            positions = jnp.zeros((4, n_dims))
            xs = (positions, positions, jnp.zeros(4, dtype=bool))
            final_state, _ = jax.eval_shape(
                lambda state, xs: jax.lax.scan(step, state, xs), state, xs
            )
        for leaf in jax.tree.leaves(final_state.inverse_mass_matrix):
            self.assertEqual(leaf.dtype, np.float64)


class MetricCoreBuildCoreParamsTest(BlackJAXTest):
    """build_core() parameter checks."""

    def test_unsupported_arguments_raise(self):
        """An argument the estimator cannot honor must not be dropped."""
        shrinkage = {"imm_shrinkage_to_previous": 50.0}
        seed = {"initial_inverse_mass_matrix": jnp.ones(3)}
        for name, kwargs in (
            ("fisher_diag", shrinkage),
            ("fisher_low_rank", shrinkage),
            ("fisher_low_rank", seed),
            ("sample_cov_low_rank", shrinkage),
            ("sample_cov_low_rank", seed),
        ):
            with self.subTest(name=name, argument=next(iter(kwargs))):
                with self.assertRaisesRegex(ValueError, "not support"):
                    lookup_recipe(name).build_core(buffer_size=8, **kwargs)

    def test_fisher_diag_unknown_estimator_raises(self):
        """build_core should raise for an unknown estimator tag."""
        recipe = MetricRecipe(
            representation="diag",
            estimator="bogus_estimator",
            buffer="reset_window",
            support_gate=None,
            needs=frozenset({"positions"}),
            provides=frozenset({"positions"}),
            emits="diag",
            provenance="test",
        )
        with self.assertRaisesRegex(ValueError, "Unknown estimator tag"):
            recipe.build_core()
