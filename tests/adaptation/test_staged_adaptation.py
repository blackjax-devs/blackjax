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
"""Tests for :func:`blackjax.staged_adaptation` engine.

Coverage:
- Engine e2e smoke: NUTS + staged_adaptation on a small isotropic Gaussian;
  finite/positive step_size and inverse_mass_matrix for f32 and x64.
- Resolution of the metric and schedule arguments.
- ``StagedAdaptationState`` / ``WindowAdaptationState`` alias identity.
- :func:`build_schedule` re-export parity (same object from both modules).
- HMC, multinomial HMC and Barker through the engine.
- Step count and tree-depth cap of ``metric="auto"``.

The Welford shrinkage formula is tested in ``test_metric_recipes.py`` and the
Fisher path in ``test_window_adaptation_fisher_diag.py``.

Notes
-----
Per the implementation brief (TL adjustment D), this file does NOT include
bit-for-bit comparison of ``window_adaptation`` vs ``staged_adaptation``
outputs.  The shim parity guarantee is enforced by the existing adaptation
tests (``test_adaptation.py``, ``test_window_adaptation_fisher_diag.py``)
which now run through the shim path.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np

import blackjax
from blackjax.adaptation.metric_recipes import REGISTRY, lookup_recipe
from blackjax.adaptation.staged_adaptation import (
    StagedAdaptationState,
    _resolve_metric_and_schedule,
    build_schedule,
    staged_adaptation,
)
from blackjax.adaptation.window_adaptation import WindowAdaptationState
from blackjax.adaptation.window_adaptation import (
    build_schedule as window_build_schedule,
)
from tests.fixtures import BlackJAXTest, std_normal_logdensity

# ---------------------------------------------------------------------------
# Alias identity tests
# ---------------------------------------------------------------------------


class StagedAdaptationStateAliasTest(BlackJAXTest):
    """window_adaptation re-exports names that moved to staged_adaptation."""

    def test_class_identity(self):
        self.assertIs(WindowAdaptationState, StagedAdaptationState)

    def test_build_schedule_reexport_identity(self):
        self.assertIs(build_schedule, window_build_schedule)


class AutoMetricJitTest(BlackJAXTest):
    def test_auto_metric_warmup_matches_eager_under_jit(self):
        warmup = staged_adaptation(
            blackjax.nuts,
            lambda x: -0.5 * jnp.sum(x**2),
            metric="auto",
            max_grad_budget=4000,
        )
        key, position = jax.random.key(0), jnp.zeros(5)
        eager, _ = warmup.run(key, position, num_steps=128)
        compiled, _ = jax.jit(lambda k, x: warmup.run(k, x, num_steps=128))(
            key, position
        )
        for actual, expected in zip(
            jax.tree.leaves(compiled), jax.tree.leaves(eager), strict=True
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------------------
# Engine e2e smoke: metric argument paths
# ---------------------------------------------------------------------------


class StagedAdaptationMetricArgPathTest(BlackJAXTest):
    """Resolution and validation of the constructor arguments."""

    def test_metric_and_schedule_arguments_resolve(self):
        """A name, a recipe and a core all work, with or without a schedule."""

        def custom_schedule(num_steps):
            return build_schedule(num_steps)

        recipe = REGISTRY["welford_dense"]
        core = recipe.build_core()
        for metric in ("welford_dense", recipe, core):
            with self.subTest(type=type(metric).__name__):
                resolved, schedule_fn = _resolve_metric_and_schedule(metric, None, None)
                self.assertIs(schedule_fn, build_schedule)
                state = resolved.init(3)
                np.testing.assert_array_equal(state.inverse_mass_matrix, np.eye(3))
                if metric is core:
                    self.assertIs(resolved, core)
                _, schedule_fn = _resolve_metric_and_schedule(
                    metric, custom_schedule, None
                )
                self.assertIs(schedule_fn, custom_schedule)

    def test_invalid_metric_type_raises(self):
        """Passing a non-str/non-recipe/non-core metric type should raise TypeError."""

        def logdensity_fn(x):
            return std_normal_logdensity(x)

        with self.assertRaises(TypeError):
            staged_adaptation(blackjax.nuts, logdensity_fn, metric=42)

    def test_invalid_target_acceptance_rate_raises(self):
        """A target acceptance rate outside (0, 1) raises at construction."""

        def logdensity_fn(x):
            return std_normal_logdensity(x)

        for target in (0.0, 1.0, 1.5, -0.5, float("nan")):
            with self.assertRaisesRegex(
                ValueError, "target_acceptance_rate must be in"
            ):
                staged_adaptation(
                    blackjax.nuts, logdensity_fn, target_acceptance_rate=target
                )
            # window_adaptation delegates to staged_adaptation
            with self.assertRaisesRegex(
                ValueError, "target_acceptance_rate must be in"
            ):
                blackjax.window_adaptation(
                    blackjax.nuts, logdensity_fn, target_acceptance_rate=target
                )

    def test_invalid_initial_step_size_raises(self):
        """A non-positive or non-finite initial step size raises."""

        def logdensity_fn(x):
            return std_normal_logdensity(x)

        for step_size in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaisesRegex(
                ValueError, "initial_step_size must be positive"
            ):
                staged_adaptation(
                    blackjax.nuts, logdensity_fn, initial_step_size=step_size
                )

    def test_auto_metric_rejects_recipe_arguments(self):
        for kwargs in (
            {"imm_shrinkage_to_previous": 5.0},
            {"initial_inverse_mass_matrix": jnp.ones(3)},
        ):
            with self.assertRaisesRegex(ValueError, "not support"):
                staged_adaptation(
                    blackjax.nuts,
                    std_normal_logdensity,
                    metric="auto",
                    max_grad_budget=5000,
                    **kwargs,
                )

    def test_every_registered_metric_name_runs(self):
        """In 3 dimensions, below the ``max_rank=10`` of the low-rank recipes."""
        for name, recipe in REGISTRY.items():
            with self.subTest(name):
                warmup = staged_adaptation(
                    blackjax.nuts, std_normal_logdensity, metric=name
                )
                (_, parameters), _ = jax.eval_shape(
                    warmup.run, jax.random.key(0), jnp.zeros(3)
                )
                metric = parameters["inverse_mass_matrix"]
                if recipe.representation == "low_rank":
                    self.assertEqual(metric.U.shape, (3, recipe.max_rank))

    def test_unknown_string_metric_raises(self):
        """An unknown string metric name should raise ValueError."""

        def logdensity_fn(x):
            return std_normal_logdensity(x)

        with self.assertRaisesRegex(ValueError, "Unknown metric recipe"):
            staged_adaptation(blackjax.nuts, logdensity_fn, metric="bogus_recipe")


# ---------------------------------------------------------------------------
# Engine e2e: recipe coverage
# ---------------------------------------------------------------------------


class StagedAdaptationRecipeSmokeTest(BlackJAXTest):
    """Whole NUTS warmups with the Welford recipes on an isotropic Gaussian."""

    def _run(self, metric, num_steps):
        warmup = staged_adaptation(
            blackjax.nuts, std_normal_logdensity, metric=metric, initial_step_size=0.5
        )
        (_, params), info = warmup.run(
            self.next_key(), jnp.zeros(3), num_steps=num_steps
        )
        # In particular the warmup-only tree-depth cap must not appear here.
        self.assertEqual(set(params), {"step_size", "inverse_mass_matrix"})
        self.assertTrue(bool(jnp.isfinite(params["step_size"])))
        self.assertGreater(float(params["step_size"]), 0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(params["inverse_mass_matrix"]))))
        return params, info

    def test_welford_diag(self):
        params, info = self._run("welford_diag", num_steps=300)
        self.assertEqual(params["inverse_mass_matrix"].shape, (3,))
        self.assertTrue(bool(jnp.all(params["inverse_mass_matrix"] > 0)))

        # Only slow steps feed the estimator, and a window end empties it.
        sample_size = info.adaptation_state.imm_state.wc_state.sample_size
        expected, count = [], 0
        for is_slow, is_window_end in np.asarray(build_schedule(300)):
            count = 0 if is_window_end else count + is_slow
            expected.append(count)
        np.testing.assert_array_equal(sample_size, expected)

    def test_welford_dense(self):
        params, _ = self._run("welford_dense", num_steps=300)
        imm = params["inverse_mass_matrix"]
        self.assertEqual(imm.shape, (3, 3))
        self.assertTrue(bool(jnp.all(jnp.linalg.eigvalsh(imm) > 0)))

    def test_seed_reaches_core_and_kernel_at_first_step(self):
        """The kernel must use initial_inverse_mass_matrix from the first step."""
        seed = jnp.array([0.1, 1.0, 10.0])
        warmup = staged_adaptation(
            blackjax.nuts,
            std_normal_logdensity,
            metric="welford_diag",
            initial_inverse_mass_matrix=seed,
        )
        _, info = warmup.run(self.next_key(), jnp.zeros(3), num_steps=10)
        state = info.adaptation_state
        np.testing.assert_array_equal(state.inverse_mass_matrix[0], seed)
        np.testing.assert_array_equal(state.imm_state.inverse_mass_matrix[0], seed)


# ---------------------------------------------------------------------------
# Fold-in 4: real x64 e2e smoke (per-recipe, finite/positive only)
# ---------------------------------------------------------------------------


class StagedAdaptationX64SmokeTest(BlackJAXTest):
    """One recipe per core state type must stay finite/positive in x64 mode.

    All JAX operations — both the warmup run and the assertion comparisons —
    execute inside the ``jax.enable_x64()`` context manager.  Moving the
    assertions outside the context would trigger a UserWarning from float64
    dtype promotion against Python literals, which pytest.ini turns into an
    error.
    """

    def _smoke_recipe_x64(self, recipe_name, n_dims=3):
        """Run the given recipe in x64 mode and check finite/positive results.

        For diagonal recipes the IMM is a 1-D array of positive marginal
        variances — element-wise ``> 0`` is correct.  For the dense recipe the
        IMM is a full covariance matrix whose off-diagonal entries can be
        negative, so we only assert finiteness (not element-wise positivity).
        """
        recipe = lookup_recipe(recipe_name)
        is_diag = recipe.representation == "diag"

        with jax.enable_x64():
            warmup = staged_adaptation(
                blackjax.nuts,
                std_normal_logdensity,
                metric=recipe_name,
                initial_step_size=0.5,
            )
            (_, params), _ = warmup.run(
                self.next_key(),
                jnp.zeros(n_dims, dtype=jnp.float64),
                num_steps=300,
            )
            # Assertions inside the context: float64 dtype promotion is valid here.
            self.assertTrue(
                bool(jnp.isfinite(params["step_size"])),
                f"x64 {recipe_name}: step_size not finite",
            )
            self.assertGreater(
                float(params["step_size"]),
                0.0,
                f"x64 {recipe_name}: step_size not positive",
            )
            self.assertTrue(
                bool(jnp.all(jnp.isfinite(params["inverse_mass_matrix"]))),
                f"x64 {recipe_name}: inverse_mass_matrix has non-finite entries",
            )
            if is_diag:
                # Diagonal IMM: every element is a marginal variance — must be > 0.
                self.assertTrue(
                    bool(jnp.all(params["inverse_mass_matrix"] > 0)),
                    f"x64 {recipe_name}: diagonal IMM has non-positive entries",
                )

    def test_welford_dense_x64(self):
        self._smoke_recipe_x64("welford_dense")

    def test_fisher_diag_x64(self):
        self._smoke_recipe_x64("fisher_diag")


# ---------------------------------------------------------------------------
# Non-NUTS algorithm integration tests
# ---------------------------------------------------------------------------


class StagedAdaptationNonNUTSAlgorithmsTest(BlackJAXTest):
    """Warmup of the other HMC-family kernels through the public entry point."""

    def _run_warmup(self, algorithm, num_steps, **extra_parameters):
        warmup = staged_adaptation(
            algorithm,
            std_normal_logdensity,
            metric="welford_diag",
            initial_step_size=0.5,
            **extra_parameters,
        )
        (state, params), info = warmup.run(
            self.next_key(), jnp.zeros(5), num_steps=num_steps
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(state.position))))
        self.assertTrue(bool(jnp.isfinite(params["step_size"])))
        self.assertGreater(float(params["step_size"]), 0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(params["inverse_mass_matrix"]))))
        self.assertTrue(bool(jnp.all(params["inverse_mass_matrix"] > 0)))
        for name, value in extra_parameters.items():
            self.assertEqual(params[name], value, f"{name} is not returned")
        return params, info

    def test_hmc_forwards_num_integration_steps(self):
        params, info = self._run_warmup(blackjax.hmc, 300, num_integration_steps=8)
        np.testing.assert_array_equal(
            info.info.num_integration_steps, 8, err_msg="kernel got another value"
        )
        # The target variance is 1.
        self.assertGreaterEqual(float(params["inverse_mass_matrix"].min()), 0.3)
        self.assertLessEqual(float(params["inverse_mass_matrix"].max()), 3.0)

    def test_mhmc_multinomial_runs(self):
        self._run_warmup(blackjax.mhmc, 200, num_integration_steps=8)

    def test_barker_proposal_runs(self):
        self._run_warmup(blackjax.barker, 200)


class StagedAdaptationDivisorFixTest(BlackJAXTest):
    def test_num_steps_is_budget_over_integration_steps(self):
        """metric='auto' must divide the budget by the real cost of an HMC step,
        not by the NUTS-calibrated constant."""
        budget = 50_000
        for num_integration_steps in (5, 50):
            warmup = staged_adaptation(
                blackjax.hmc,
                std_normal_logdensity,
                metric="auto",
                max_grad_budget=budget,
                num_integration_steps=num_integration_steps,
            )
            _, info = jax.eval_shape(warmup.run, jax.random.key(0), jnp.zeros(5))
            self.assertEqual(
                info.adaptation_state.step_size.shape,
                (budget // num_integration_steps,),
            )


# ---------------------------------------------------------------------------
# Warmup-only treedepth cap tests (metric="auto" multi-chain path)
# ---------------------------------------------------------------------------


class WarmupTreedepthCapTest(BlackJAXTest):
    """The warmup-only max_num_doublings=5 cap applies during warmup and does not
    appear in the returned parameters dict.

    Rationale: the identity-metric first window with M dispersed inits produces
    very deep NUTS trees (identity IMM + dispersed chains => large leapfrog budget),
    burning warmup grads before the metric is known.  Capping at depth 5 during
    warmup only keeps the cost bounded while still allowing full-depth sampling
    after the metric is adapted.
    """

    def _make_ill_cond_logdensity(self, d: int = 20, lam_spike: float = 50.0):
        """Return a correlated Gaussian logdensity where deep trees occur at warmup."""
        key = jax.random.key(7)
        u_raw = jax.random.normal(key, (d,))
        u = u_raw / jnp.linalg.norm(u_raw)
        lam_inv = 1.0 / lam_spike
        prec = jnp.eye(d) + (lam_inv - 1.0) * jnp.outer(u, u)

        def logdensity_fn(x):
            return -0.5 * x @ prec @ x

        return logdensity_fn

    def test_warmup_info_reflects_capped_depth(self):
        """During warmup with metric='auto' and M chains, NUTS depth is capped at 5.

        Verifies that adaptation_info (num_integration_steps stacked over warmup)
        contains no entries exceeding 2**5 = 32 leapfrog steps.  Uses an
        ill-conditioned target and dispersed inits so un-capped runs would hit
        the default depth limit (2**10 = 1024 steps).
        """
        d = 20
        M = 8
        max_grad_budget = 20_000
        logdensity_fn = self._make_ill_cond_logdensity(d=d)

        def _info_fn(state, info, adapt_state):
            return info.num_integration_steps

        warmup = staged_adaptation(
            blackjax.nuts,
            logdensity_fn,
            metric="auto",
            max_grad_budget=max_grad_budget,
            n_chains=M,
            adaptation_info_fn=_info_fn,
        )
        positions = (
            jnp.zeros((M, d))
            .at[:, 0]
            .set(jnp.linspace(-5.0, 5.0, M, dtype=jnp.float32))
        )
        key = jax.random.key(42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            (_, nis_per_step) = warmup.run(key, positions)

        # max_num_doublings=5 cap: max leapfrogs per step = 2**5 = 32
        max_cap = 2**5
        nis_np = jnp.asarray(nis_per_step)
        # nis_per_step has shape (num_warmup_steps, M) — one per chain per step
        max_nis = int(nis_np.max())
        self.assertLessEqual(
            max_nis,
            max_cap,
            f"Warmup NUTS depth cap=5: all steps must use <= {max_cap} leapfrogs. "
            f"Got max={max_nis}. If the cap is not applied, expect ~1024 on "
            f"an ill-conditioned target with dispersed inits.",
        )

    def _traced_parameters(self, algorithm, **extra_parameters):
        """Parameters of a multi-chain warmup, traced but not compiled."""
        warmup = staged_adaptation(
            algorithm,
            std_normal_logdensity,
            metric="auto",
            max_grad_budget=10_000,
            n_chains=8,
            **extra_parameters,
        )
        parameters = {}

        def run(key, positions):
            results, _ = warmup.run(key, positions)
            parameters.update(results.parameters)
            return results.state

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            jax.eval_shape(run, jax.random.key(1), jnp.zeros((8, 5)))
        return parameters

    def test_cap_not_in_returned_parameters(self):
        """Sampling must use the user's tree depth, or the NUTS default."""
        self.assertNotIn("max_num_doublings", self._traced_parameters(blackjax.nuts))
        parameters = self._traced_parameters(blackjax.nuts, max_num_doublings=8)
        self.assertEqual(parameters["max_num_doublings"], 8)

    def test_hmc_auto_multichain_no_type_error(self):
        """The cap must not be passed to a kernel that does not accept it.

        Regression: hmc + auto + n_chains > 1 raised TypeError on the unknown
        ``max_num_doublings`` argument, while tracing.
        """
        parameters = self._traced_parameters(blackjax.hmc, num_integration_steps=8)
        self.assertNotIn("max_num_doublings", parameters)
