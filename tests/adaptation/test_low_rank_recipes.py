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
"""Tests for the low-rank MetricCore recipes.

Coverage:
- init/update/final contract of :func:`_build_fisher_low_rank_core` and
  :func:`_build_sample_cov_low_rank_core`.
- :func:`seed_low_rank_sigma_from_grad` gradient seeding logic.
- Registry entries ``"fisher_low_rank"`` and ``"sample_cov_low_rank"``.
- :func:`MetricRecipe.build_core` low-rank dispatch and buffer_size guard.
- :func:`staged_adaptation` ``initial_metric_state`` seam.
- Bit-identity: ``_compute_low_rank_metric`` moved to ``metric_estimators``
  is the same object as the backward-compat re-export from
  ``low_rank_adaptation``.
- :func:`window_adaptation_low_rank` shim: gradient_based_init seam, info bridge,
  and bit-exact parity of whole warmups (reset + accumulating) with frozen inline
  references on an anisotropic target (``recompute_every ∈ {1, 5, 25}``).
"""

from functools import partial

import chex
import jax
import jax.flatten_util as fu
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

import blackjax
import blackjax.mcmc as mcmc
from blackjax.adaptation.low_rank_adaptation import (
    LowRankAdaptationState,
    _accumulating_buffer_capacity,
    _default_low_rank_adaptation_info_fn,
    _engine_state_to_low_rank_adaptation_state,
    _make_low_rank_bridge_info_fn,
    window_adaptation_low_rank,
)
from blackjax.adaptation.low_rank_adaptation import _compute_low_rank_metric as lra_clrm
from blackjax.adaptation.metric_estimators import _compute_low_rank_metric
from blackjax.adaptation.metric_recipes import (
    LowRankMetricCoreState,
    MetricCore,
    MetricRecipe,
    _build_fisher_low_rank_accumulating_core,
    _build_fisher_low_rank_core,
    _build_sample_cov_low_rank_core,
    _shift_buffer_left,
    lookup_recipe,
    seed_low_rank_sigma_from_grad,
)
from blackjax.adaptation.staged_adaptation import (
    StagedAdaptationState,
    build_schedule,
    staged_adaptation,
)
from blackjax.adaptation.step_size import dual_averaging_adaptation
from blackjax.mcmc.metrics import LowRankInverseMassMatrix, gaussian_euclidean_low_rank
from tests.fixtures import BlackJAXTest, std_normal_logdensity

# ---------------------------------------------------------------------------
# Anisotropic parity target (shared by both parity gate classes)
# ---------------------------------------------------------------------------
# Variances [4, 1, 0.25, 0.0625, 0.015625] → std devs [2, 1, 0.5, 0.25, 0.125].
# Spans ~2.5 orders of magnitude so the fitted (sigma, U, lam) are genuinely
# non-identity and the parity gate is non-trivial.
_PARITY_SCALE = jnp.array([2.0, 1.0, 0.5, 0.25, 0.125])


def _aniso_logdensity(x):
    """Mildly anisotropic 5-d Gaussian used by both parity gate classes."""
    return std_normal_logdensity(x, scale=_PARITY_SCALE)


# ---------------------------------------------------------------------------
# Backward-compat object-identity test
# ---------------------------------------------------------------------------


class ComputeLowRankMetricMovedTest(BlackJAXTest):
    """_compute_low_rank_metric moved to metric_estimators; re-export is same object."""

    def test_backward_compat_import_is_same_object(self):
        """The re-export from low_rank_adaptation must be the same callable."""
        self.assertIs(_compute_low_rank_metric, lra_clrm)


# ---------------------------------------------------------------------------
# Core contracts
# ---------------------------------------------------------------------------


def _accumulate(core, state, draws, grads):
    """Feed every (draw, grad) row to ``core.update`` in one compiled scan."""

    def body(s, xs):
        return core.update(s, *xs), None

    return jax.lax.scan(body, state, (draws, grads))[0]


class LowRankMetricCoreTest(BlackJAXTest):
    """init/update/final contract of the two low-rank cores."""

    n_dims, max_rank, buffer_size = 7, 4, 30

    def _fisher_core(self):
        return _build_fisher_low_rank_core(
            buffer_size=self.buffer_size, max_rank=self.max_rank, gamma=1e-5, cutoff=2.0
        )

    def test_init_is_identity_metric_with_empty_buffers(self):
        d, k, B = self.n_dims, self.max_rank, self.buffer_size
        state = self._fisher_core().init(d)
        self.assertIsInstance(state.inverse_mass_matrix, LowRankInverseMassMatrix)
        expected = LowRankMetricCoreState(
            inverse_mass_matrix=LowRankInverseMassMatrix(
                sigma=np.ones(d), U=np.zeros((d, k)), lam=np.ones(k)
            ),
            mu_star=np.zeros(d),
            draws_buffer=np.zeros((B, d)),
            grads_buffer=np.zeros((B, d)),
            buffer_idx=0,
            background_split=0,
            recompute_counter=0,
        )
        jax.tree.map(np.testing.assert_array_equal, state, expected)

    def test_update_appends_position_and_gradient(self):
        core = self._fisher_core()
        draws = jax.random.normal(self.next_key(), (2, self.n_dims))
        grads = jax.random.normal(self.next_key(), (2, self.n_dims))
        state = _accumulate(core, core.init(self.n_dims), draws, grads)
        self.assertEqual(int(state.buffer_idx), 2)
        np.testing.assert_array_equal(state.draws_buffer[:2], draws)
        np.testing.assert_array_equal(state.grads_buffer[:2], grads)
        np.testing.assert_array_equal(state.draws_buffer[2:], 0.0)
        np.testing.assert_array_equal(state.grads_buffer[2:], 0.0)

    def test_final_publishes_metric_and_resets_window(self):
        """final() must publish the window's metric and mu*, then empty the buffer."""
        core = self._fisher_core()
        scales = jnp.ones(self.n_dims).at[0].set(5.0).at[1].set(0.1)
        noise = jax.random.normal(self.next_key(), (25, self.n_dims))
        draws, grads = 3.0 + noise * scales, -noise / scales
        state = _accumulate(core, core.init(self.n_dims), draws, grads)
        final_state = jax.jit(core.final)(state)

        imm = final_state.inverse_mass_matrix
        sigma = (np.var(draws, axis=0) / np.var(grads, axis=0)) ** 0.25
        np.testing.assert_allclose(imm.sigma, sigma, rtol=1e-4)
        np.testing.assert_allclose(
            final_state.mu_star,
            np.mean(draws, axis=0) + sigma**2 * np.mean(grads, axis=0),
            rtol=1e-4,
        )
        self.assertEqual(imm.U.shape, (self.n_dims, self.max_rank))
        self.assertEqual(imm.lam.shape, (self.max_rank,))
        self.assertTrue(np.all(np.isfinite(imm.U)) and np.all(np.isfinite(imm.lam)))

        self.assertEqual(int(final_state.buffer_idx), 0)
        np.testing.assert_array_equal(final_state.draws_buffer, 0.0)
        np.testing.assert_array_equal(final_state.grads_buffer, 0.0)

    def test_window_longer_than_the_buffer_uses_the_last_draws(self):
        """A wrapped buffer holds the last B draws, and must be averaged over B.

        Dividing by the length of the window instead shrinks both means. The
        accumulating core must also find the oldest rows, its background, in a
        buffer that no longer starts with them.
        """
        d, B = self.n_dims, self.buffer_size
        fisher = {"buffer_size": B, "max_rank": self.max_rank, "gamma": 1e-5}
        fisher["cutoff"] = 2.0
        accumulating = _build_fisher_low_rank_accumulating_core(
            recompute_every=10**9, **fisher
        )
        sample_cov = _build_sample_cov_low_rank_core(
            buffer_size=B, max_rank=self.max_rank
        )
        noise = jax.random.normal(self.next_key(), (45, d))
        draws, grads = 10.0 + 3.0 * noise, 1.0 - noise
        # (core, window lengths, draws the last metric must come from)
        for name, core, windows, n_used in (
            ("reset", self._fisher_core(), (45,), 30),
            ("sample_cov", sample_cov, (45,), 30),
            ("accumulating, background partly overwritten", accumulating, (20, 15), 15),
            ("accumulating, background gone", accumulating, (10, 35), 30),
        ):
            with self.subTest(name):
                state, start = core.init(d), 0
                final = jax.jit(core.final)
                for size in windows:
                    window = slice(start, start + size)
                    state = final(
                        _accumulate(core, state, draws[window], grads[window])
                    )
                    start += size
                x = np.asarray(draws[start - n_used : start], np.float64)
                g = np.asarray(grads[start - n_used : start], np.float64)
                if core is sample_cov:
                    sigma, mu_star = x.std(axis=0, ddof=1), np.zeros(d)
                else:
                    sigma = (x.var(axis=0) / g.var(axis=0)) ** 0.25
                    mu_star = x.mean(axis=0) + sigma**2 * g.mean(axis=0)
                imm = state.inverse_mass_matrix
                np.testing.assert_allclose(imm.sigma, sigma, rtol=1e-4)
                np.testing.assert_allclose(state.mu_star, mu_star, rtol=1e-4)

    def test_has_estimate_from_the_first_recompute_on(self):
        """Two draws are too few for the Fisher estimator.

        The accumulating core carries them over and recomputes inside a window.
        """
        d, B = self.n_dims, self.buffer_size
        fisher = {"buffer_size": B, "max_rank": self.max_rank, "gamma": 1e-5}
        accumulating = _build_fisher_low_rank_accumulating_core(cutoff=2.0, **fisher)
        sample_cov = _build_sample_cov_low_rank_core(
            buffer_size=B, max_rank=self.max_rank
        )
        draws = jax.random.normal(self.next_key(), (3, d))
        for name, core, expected in (
            ("reset", self._fisher_core(), [False, False, True, True]),
            ("accumulating", accumulating, [False, True, True, True]),
            ("sample_cov", sample_cov, [True, True, True, True]),
        ):
            with self.subTest(name):
                core = core._replace(
                    update=jax.jit(core.update), final=jax.jit(core.final)
                )
                state, found = core.init(d), []
                self.assertFalse(state.has_estimate)
                for size in (2, 2, 3, 1):
                    state = _accumulate(core, state, draws[:size], -draws[:size])
                    state = core.final(state)
                    found.append(bool(state.has_estimate))
                self.assertEqual(found, expected)

    def test_sample_cov_update_ignores_gradient(self):
        """The draws-only core must not store a gradient, and must accept None."""
        core = _build_sample_cov_low_rank_core(
            buffer_size=self.buffer_size, max_rank=self.max_rank
        )
        draws = jax.random.normal(self.next_key(), (2, self.n_dims))
        with_grads = _accumulate(core, core.init(self.n_dims), draws, 1.0 + draws)
        without = _accumulate(core, core.init(self.n_dims), draws, None)
        np.testing.assert_array_equal(with_grads.grads_buffer, 0.0)
        jax.tree.map(np.testing.assert_array_equal, with_grads, without)
        self.assertEqual(int(without.buffer_idx), 2)
        np.testing.assert_array_equal(without.draws_buffer[:2], draws)


class SeedLowRankSigmaFromGradTest(BlackJAXTest):
    """seed_low_rank_sigma_from_grad: gradient seeding logic."""

    def _seed(self, grad):
        core = _build_fisher_low_rank_core(
            buffer_size=10, max_rank=2, gamma=1e-5, cutoff=2.0
        )
        state = core.init(grad.shape[0])
        return state, seed_low_rank_sigma_from_grad(state, grad)

    def test_seeds_only_sigma_from_grad_magnitude(self):
        """sigma_i = 1/sqrt(|grad_i|), so M^-1 = 1/|grad|; the rest is untouched."""
        grad = jnp.array([0.25, 1.0, -4.0, 0.1, 0.01])
        state, seeded = self._seed(grad)
        sigma = seeded.inverse_mass_matrix.sigma
        np.testing.assert_allclose(sigma, np.abs(grad) ** -0.5, rtol=1e-5)
        restored = seeded._replace(
            inverse_mass_matrix=seeded.inverse_mass_matrix._replace(
                sigma=state.inverse_mass_matrix.sigma
            )
        )
        jax.tree.map(np.testing.assert_array_equal, restored, state)

    def test_near_zero_grad_falls_back_to_identity(self):
        """|grad| < 1e-10 must give sigma=1, not the 1e10 of the raw formula.

        A chain started at a stationary point (x=0 of any centred target) has an
        exactly zero gradient; a 1e10 scale makes the first trajectory diverge.
        """
        _, seeded = self._seed(jnp.array([0.5, 0.0, 1e-11, 1e-30, 1e30]))
        sigma = seeded.inverse_mass_matrix.sigma
        np.testing.assert_array_equal(sigma[1:4], 1.0)
        np.testing.assert_allclose(sigma[0], np.sqrt(2.0), rtol=1e-5)
        np.testing.assert_allclose(sigma[4], 1e-10, rtol=1e-5)


# ---------------------------------------------------------------------------
# Registry entries for new recipes
# ---------------------------------------------------------------------------


class LowRankRegistryTest(BlackJAXTest):
    """Registry entries for fisher_low_rank and sample_cov_low_rank."""

    def test_fisher_low_rank_defaults(self):
        """Registry defaults must match window_adaptation_low_rank defaults."""
        recipe = lookup_recipe("fisher_low_rank")
        self.assertEqual(recipe.max_rank, 10)
        self.assertAlmostEqual(recipe.gamma, 1e-5)
        self.assertAlmostEqual(recipe.cutoff, 2.0)
        self.assertEqual(recipe.representation, "low_rank")
        self.assertEqual(recipe.emits, "low_rank")
        self.assertIn("positions", recipe.needs)
        self.assertIn("gradients", recipe.needs)

    def test_sample_cov_low_rank_defaults(self):
        """sample_cov_low_rank defaults: max_rank=10, no gamma/cutoff."""
        recipe = lookup_recipe("sample_cov_low_rank")
        self.assertEqual(recipe.max_rank, 10)
        self.assertIsNone(recipe.gamma)
        self.assertIsNone(recipe.cutoff)
        self.assertIn("positions", recipe.needs)
        self.assertNotIn("gradients", recipe.needs)

    def test_build_core_requires_buffer_size_for_fisher_low_rank(self):
        """build_core without buffer_size must raise ValueError."""
        recipe = lookup_recipe("fisher_low_rank")
        with self.assertRaisesRegex(ValueError, "buffer_size"):
            recipe.build_core()

    def test_build_core_requires_buffer_size_for_sample_cov_low_rank(self):
        recipe = lookup_recipe("sample_cov_low_rank")
        with self.assertRaisesRegex(ValueError, "buffer_size"):
            recipe.build_core()

    def test_build_core_with_buffer_size_returns_metric_core(self):
        """build_core(buffer_size=N) must return a MetricCore."""
        for name in ("fisher_low_rank", "sample_cov_low_rank"):
            with self.subTest(name=name):
                recipe = lookup_recipe(name)
                core = recipe.build_core(buffer_size=50)
                self.assertIsInstance(core, MetricCore)

    def test_construction_low_rank_max_rank_none_raises(self):
        """MetricRecipe with representation='low_rank' and max_rank=None must
        raise ValueError at construction time (not deferred to build_core)."""
        with self.assertRaises(ValueError):
            MetricRecipe(
                representation="low_rank",
                estimator="sample_cov_low_rank",
                buffer="reset_window",
                support_gate=None,
                needs=frozenset({"positions"}),
                provides=frozenset({"positions"}),
                emits="low_rank",
                provenance="test — construction must raise",
                max_rank=None,
            )


# ---------------------------------------------------------------------------
# Estimator correctness: condition-number reduction invariant
# ---------------------------------------------------------------------------


def _reconstruct_imm_matrix(
    sigma: "np.ndarray", U: "np.ndarray", lam: "np.ndarray"
) -> "np.ndarray":
    """Reconstruct the d×d inverse mass matrix from (sigma, U, lam).

    M^{-1} = diag(sigma) @ (I + U @ diag(lam - 1) @ U^T) @ diag(sigma)

    This matches the formula in :class:`~blackjax.mcmc.metrics.LowRankInverseMassMatrix`.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    d = sigma.shape[0]
    low_rank = U @ np.diag(lam - 1.0) @ U.T
    return np.diag(sigma) @ (np.eye(d) + low_rank) @ np.diag(sigma)


class EstimatorCorrectnessInvariantTest(BlackJAXTest):
    """Basis-free condition-number-reduction invariant for low-rank estimators.

    For an ill-conditioned diagonal Gaussian target with covariance Σ, the
    fitted inverse mass matrix M^{-1} must satisfy:

        cond(M^{-1} Σ^{-1}) << cond(Σ^{-1})

    This is the standard HMC dynamics condition number: a good metric (M^{-1} ≈ Σ)
    makes M^{-1} Σ^{-1} ≈ I and the condition number ≈ 1.  The test is
    basis-free (no golden values; the comparison is relative to cond_before)
    and catches two bug classes:

    - Inversion-drop: without inverting the score covariance in the geometric
      mean, eigenvalues blow up to ~B/gamma ≈ 2e7, making cond_after >> cond_before.
    - Gamma-drop (gamma → 0): division by zero produces NaN lam values, caught
      by the finiteness assertion before the condition-number check.
    """

    _N_DIMS = 6
    # stds = [50, 1, 1, 1, 1, 0.1] → cond(Σ) = (50 / 0.1)^2 = 250 000
    _STDS = np.array([50.0, 1.0, 1.0, 1.0, 1.0, 0.1])
    _BUFFER_SIZE = 400

    def _fill_fisher_core(self, core):
        """Fill buffer with draws + gradients from the ill-conditioned diagonal target."""
        target_cov = np.diag(self._STDS**2)
        rng = np.random.default_rng(42)
        draws = rng.multivariate_normal(
            np.zeros(self._N_DIMS), target_cov, self._BUFFER_SIZE
        )
        # grad log p(x) = -x / stds^2 for N(0, diag(stds^2))
        grads = -draws / (self._STDS**2)[None, :]
        state = core.init(self._N_DIMS)

        def body(s, xs):
            return core.update(s, xs[0], xs[1]), None

        state, _ = jax.lax.scan(
            body,
            state,
            (jnp.array(draws), jnp.array(grads)),
        )
        return core.final(state)

    def _fill_sample_cov_core(self, core):
        """Fill buffer with draws from the ill-conditioned diagonal target."""
        target_cov = np.diag(self._STDS**2)
        rng = np.random.default_rng(42)
        draws = rng.multivariate_normal(
            np.zeros(self._N_DIMS), target_cov, self._BUFFER_SIZE
        )
        state = core.init(self._N_DIMS)

        def body(s, xs):
            return core.update(s, xs, None), None

        state, _ = jax.lax.scan(body, state, jnp.array(draws))
        return core.final(state)

    def _assert_cond_reduced(self, imm, label):
        """Assert all metric fields are finite and condition number is reduced."""
        self.assertTrue(
            bool(jnp.all(jnp.isfinite(imm.sigma))), f"{label}: sigma not finite"
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(imm.U))), f"{label}: U not finite")
        self.assertTrue(
            bool(jnp.all(jnp.isfinite(imm.lam))), f"{label}: lam not finite"
        )
        self.assertTrue(bool(jnp.all(imm.lam > 0)), f"{label}: lam not positive")
        target_cov = np.diag(self._STDS**2)
        cond_before = np.linalg.cond(target_cov)  # ≈ 250 000
        M_inv = _reconstruct_imm_matrix(
            np.asarray(imm.sigma), np.asarray(imm.U), np.asarray(imm.lam)
        )
        target_prec = np.linalg.inv(target_cov)
        cond_after = np.linalg.cond(M_inv @ target_prec)
        self.assertLess(
            cond_after,
            cond_before / 100,
            f"{label}: metric did not reduce condition number "
            f"(cond_before={round(cond_before)}, cond_after={round(cond_after, 1)})",
        )

    def test_fisher_low_rank_reduces_condition_number(self):
        """Fisher low-rank metric must significantly reduce the target's condition number.

        Uses x64 for stable SVD/QR (recommended for this estimator).
        """
        with jax.enable_x64():
            core = _build_fisher_low_rank_core(
                buffer_size=self._BUFFER_SIZE, max_rank=4, gamma=1e-5, cutoff=2.0
            )
            final_state = self._fill_fisher_core(core)
            self._assert_cond_reduced(
                final_state.inverse_mass_matrix, "fisher_low_rank"
            )

    def test_sample_cov_low_rank_reduces_condition_number(self):
        """Sample-cov low-rank metric must significantly reduce the target's condition number."""
        with jax.enable_x64():
            core = _build_sample_cov_low_rank_core(
                buffer_size=self._BUFFER_SIZE, max_rank=4
            )
            final_state = self._fill_sample_cov_core(core)
            self._assert_cond_reduced(
                final_state.inverse_mass_matrix, "sample_cov_low_rank"
            )
            # No optimal translation without gradients.
            np.testing.assert_array_equal(final_state.mu_star, 0.0)


# ---------------------------------------------------------------------------
# Integration: staged_adaptation with the sample_cov_low_rank core
# ---------------------------------------------------------------------------


class SampleCovLowRankStagedAdaptationTest(BlackJAXTest):
    def test_engine_adapts_metric_without_storing_gradients(self):
        n_dims, max_rank, num_steps = 4, 3, 100
        core = _build_sample_cov_low_rank_core(buffer_size=num_steps, max_rank=max_rank)
        wu = staged_adaptation(blackjax.nuts, std_normal_logdensity, metric=core)
        (state, params), info = wu.run(
            self.next_key(), jnp.zeros(n_dims), num_steps=num_steps
        )
        np.testing.assert_array_equal(info.adaptation_state.imm_state.grads_buffer, 0.0)
        imm = params["inverse_mass_matrix"]
        self.assertIsInstance(imm, LowRankInverseMassMatrix)
        self.assertEqual(state.position.shape, (n_dims,))
        self.assertEqual(imm.U.shape, (n_dims, max_rank))
        for leaf in jax.tree.leaves(imm):
            self.assertTrue(np.all(np.isfinite(leaf)), f"non-finite metric: {imm}")
        self.assertTrue(np.any(imm.U != 0.0), "no window metric was published")


# ---------------------------------------------------------------------------
# staged_adaptation initial_metric_state seam
# ---------------------------------------------------------------------------


class InitialMetricStateSeamTest(BlackJAXTest):
    """staged_adaptation initial_metric_state=... overrides core.init(n_dims)."""

    def test_seeded_state_reaches_core_and_kernel_at_first_step(self):
        n_dims = 4
        core = _build_fisher_low_rank_core(
            buffer_size=64, max_rank=4, gamma=1e-5, cutoff=2.0
        )
        seeded = seed_low_rank_sigma_from_grad(
            core.init(n_dims), jnp.arange(2.0, n_dims + 2.0)
        )
        wu = staged_adaptation(
            blackjax.nuts,
            std_normal_logdensity,
            metric=core,
            initial_metric_state=seeded,
        )
        _, info = wu.run(self.next_key(), jnp.zeros(n_dims), num_steps=10)
        # Ten steps are all fast, so step 0 still carries the seed.
        sigma = seeded.inverse_mass_matrix.sigma
        adaptation_state = info.adaptation_state
        np.testing.assert_array_equal(
            adaptation_state.imm_state.inverse_mass_matrix.sigma[0],
            sigma,
            err_msg="metric core state was not seeded",
        )
        np.testing.assert_array_equal(
            adaptation_state.inverse_mass_matrix.sigma[0],
            sigma,
            err_msg="the MCMC kernel does not see the seeded metric",
        )


# ---------------------------------------------------------------------------
# Engine-to-LowRankAdaptationState bridge
# ---------------------------------------------------------------------------


class LowRankBridgeFnTest(BlackJAXTest):
    """_engine_state_to_low_rank_adaptation_state and _make_low_rank_bridge_info_fn."""

    def _make_engine_state(self, n_dims=4, max_rank=3):
        da_init, _, _ = dual_averaging_adaptation(0.80)
        ss_state = da_init(0.5)
        imm = LowRankInverseMassMatrix(
            sigma=jnp.full(n_dims, 2.0),
            U=jnp.eye(n_dims, max_rank),
            lam=jnp.full(max_rank, 1.5),
        )
        imm_state = LowRankMetricCoreState(
            inverse_mass_matrix=imm,
            mu_star=jnp.full(n_dims, 0.1),
            draws_buffer=jnp.ones((16, n_dims)),
            grads_buffer=jnp.ones((16, n_dims)) * 0.5,
            buffer_idx=7,
            background_split=3,
            recompute_counter=2,
        )
        return StagedAdaptationState(
            ss_state=ss_state,
            imm_state=imm_state,
            step_size=0.5,
            inverse_mass_matrix=imm,
        )

    def test_bridge_maps_every_field(self):
        es = self._make_engine_state()
        imm, core_state = es.imm_state.inverse_mass_matrix, es.imm_state
        expected = LowRankAdaptationState(
            ss_state=es.ss_state,
            sigma=imm.sigma,
            mu_star=core_state.mu_star,
            U=imm.U,
            lam=imm.lam,
            step_size=es.step_size,
            draws_buffer=core_state.draws_buffer,
            grads_buffer=core_state.grads_buffer,
            buffer_idx=core_state.buffer_idx,
            background_split=core_state.background_split,
            recompute_counter=core_state.recompute_counter,
        )
        bridged = _engine_state_to_low_rank_adaptation_state(es)
        jax.tree.map(np.testing.assert_array_equal, bridged, expected)

    def test_bridge_info_fn_drops_buffers(self):
        """_make_low_rank_bridge_info_fn + _default_low_rank_adaptation_info_fn
        must drop draws_buffer/grads_buffer from the returned adaptation_state."""
        es = self._make_engine_state()
        # Dummy MCMC state and info objects.
        dummy_state = object()
        dummy_info = object()
        bridge_fn = _make_low_rank_bridge_info_fn(_default_low_rank_adaptation_info_fn)
        result = bridge_fn(dummy_state, dummy_info, es)
        self.assertIsNone(result.adaptation_state.draws_buffer)
        self.assertIsNone(result.adaptation_state.grads_buffer)
        # sigma and mu_star must still be present.
        self.assertIsNotNone(result.adaptation_state.sigma)
        self.assertIsNotNone(result.adaptation_state.mu_star)


# ---------------------------------------------------------------------------
# window_adaptation_low_rank shim — integration tests
# ---------------------------------------------------------------------------


class WindowAdaptationLowRankShimTest(BlackJAXTest):
    """Options of the window_adaptation_low_rank shim."""

    def test_gradient_based_init_seeds_sigma_at_first_step(self):
        """gradient_based_init=True must start from sigma = 1/sqrt(|grad|).

        The gradient at x=2 is -2.  At x=0 it is zero and the seed falls back to
        the identity, which cannot show whether the flag was honoured.
        """
        wu = window_adaptation_low_rank(
            blackjax.nuts, std_normal_logdensity, max_rank=4, gradient_based_init=True
        )
        _, info = wu.run(self.next_key(), jnp.full(5, 2.0), num_steps=10)
        np.testing.assert_allclose(
            info.adaptation_state.sigma[0], np.full(5, 2.0**-0.5), rtol=1e-6
        )

    def test_invalid_buffer_policy_raises(self):
        """Unknown buffer_policy must raise ValueError before run()."""
        with self.assertRaises(ValueError):
            window_adaptation_low_rank(
                blackjax.nuts, std_normal_logdensity, buffer_policy="invalid"
            )

    def test_invalid_recompute_every_raises(self):
        """recompute_every < 1 must raise ValueError."""
        with self.assertRaises(ValueError):
            window_adaptation_low_rank(
                blackjax.nuts, std_normal_logdensity, recompute_every=0
            )


# ---------------------------------------------------------------------------
# x64 end-to-end smoke tests (float-promotion path)
# ---------------------------------------------------------------------------


class LowRankX64SmokeTest(BlackJAXTest):
    """End-to-end smoke under x64 mode for both low-rank recipes.

    The float64-promotion path inside _compute_low_rank_metric is only
    exercised when jax_enable_x64 is True.  These tests verify the full
    window_adaptation_low_rank pipeline produces finite, positive metric
    components under x64.  The chain dtype follows core.init (float64
    under x64); we do not mix float32 chains with x64 (out of scope).
    """

    _N_DIMS = 5
    _NUM_STEPS = 200

    def test_x64_smoke_fisher_low_rank(self):
        """Full reset-path e2e under x64: all metric fields must be finite and positive."""
        with jax.enable_x64():
            wu = window_adaptation_low_rank(
                blackjax.nuts, std_normal_logdensity, max_rank=4
            )
            (_, params), _ = wu.run(
                self.next_key(),
                jnp.zeros(self._N_DIMS),
                num_steps=self._NUM_STEPS,
            )
            imm = params["inverse_mass_matrix"]
            self.assertTrue(
                bool(jnp.all(jnp.isfinite(imm.sigma))), "sigma not finite under x64"
            )
            self.assertTrue(
                bool(jnp.all(jnp.isfinite(imm.U))), "U not finite under x64"
            )
            self.assertTrue(
                bool(jnp.all(jnp.isfinite(imm.lam))), "lam not finite under x64"
            )
            self.assertTrue(
                bool(jnp.all(imm.sigma > 0)), "sigma not positive under x64"
            )
            self.assertTrue(bool(jnp.all(imm.lam > 0)), "lam not positive under x64")

    def test_x64_smoke_sample_cov_low_rank(self):
        """sample_cov_low_rank full e2e under x64: metric must be finite and positive."""
        with jax.enable_x64():
            num_steps = self._NUM_STEPS
            buffer_size = min(2 * max(num_steps // 5, 128), max(num_steps, 1))
            core = _build_sample_cov_low_rank_core(buffer_size=buffer_size, max_rank=4)
            wu = staged_adaptation(
                blackjax.nuts,
                std_normal_logdensity,
                metric=core,
            )
            (_, params), _ = wu.run(
                self.next_key(),
                jnp.zeros(self._N_DIMS),
                num_steps=num_steps,
            )
            imm = params["inverse_mass_matrix"]
            self.assertTrue(
                bool(jnp.all(jnp.isfinite(imm.sigma))), "sigma not finite under x64"
            )
            self.assertTrue(
                bool(jnp.all(jnp.isfinite(imm.lam))), "lam not finite under x64"
            )
            self.assertTrue(
                bool(jnp.all(imm.sigma > 0)), "sigma not positive under x64"
            )
            self.assertTrue(bool(jnp.all(imm.lam > 0)), "lam not positive under x64")


# ---------------------------------------------------------------------------
# Bit-exact parity: reset path via engine vs frozen reference scan loop
# ---------------------------------------------------------------------------


def _reference_run_reset(rng_key, position, num_steps, n_dims, logdensity_fn=None):
    """Frozen inline reset scan loop (verbatim copy of ``base(buffer_policy='reset')`` math).

    Bit-exact reference for :class:`WindowAdaptationLowRankResetParityTest`.
    Inline rather than importing ``base()`` so that this reference survives
    independently of the production code and cannot be silently changed.

    **Must NOT be modified** — this is the frozen pre-migration reference used by the parity gate.

    The reset path is the simpler of the two policies: at each window end,
    ``slow_final`` recomputes the metric from the current buffer and then
    hard-clears the buffer to zeros (``buffer_idx=0``).  No mid-window
    recomputes; no partial-forget.  The ``slow_update()`` engine fix
    (changing ``ws.inverse_mass_matrix`` → ``new_metric_st.inverse_mass_matrix``)
    is a no-op for the reset core because ``update()`` does not modify
    ``inverse_mass_matrix`` — so ``new_metric_st.inverse_mass_matrix`` equals
    the incoming ``ws.inverse_mass_matrix`` for every non-window-end step.
    """
    if logdensity_fn is None:
        logdensity_fn = _aniso_logdensity

    max_rank = 4
    gamma = 1e-5
    cutoff = 2.0
    initial_step_size = 1.0
    target_acceptance_rate = 0.80

    da_init, da_update, da_final = dual_averaging_adaptation(target_acceptance_rate)
    mcmc_kernel = blackjax.nuts.build_kernel(mcmc.integrators.velocity_verlet)
    schedule = build_schedule(num_steps)
    typical_window = max(num_steps // 5, 128)
    buffer_size = min(typical_window * 2, max(num_steps, 1))
    d = n_dims

    def fast_update(pos, grad, acc_rate, state):
        del pos, grad
        new_ss = da_update(state.ss_state, acc_rate)
        return LowRankAdaptationState(
            new_ss,
            state.sigma,
            state.mu_star,
            state.U,
            state.lam,
            jnp.exp(new_ss.log_step_size),
            state.draws_buffer,
            state.grads_buffer,
            state.buffer_idx,
            state.background_split,
            state.recompute_counter,
        )

    def slow_update(pos, grad, acc_rate, state):
        pos_flat, _ = fu.ravel_pytree(pos)
        grad_flat, _ = fu.ravel_pytree(grad)
        B = state.draws_buffer.shape[0]
        idx = state.buffer_idx % B
        new_draws = jax.lax.dynamic_update_slice(
            state.draws_buffer, pos_flat[None, :], (idx, 0)
        )
        new_grads = jax.lax.dynamic_update_slice(
            state.grads_buffer, grad_flat[None, :], (idx, 0)
        )
        new_ss = da_update(state.ss_state, acc_rate)
        return LowRankAdaptationState(
            new_ss,
            state.sigma,
            state.mu_star,
            state.U,
            state.lam,
            jnp.exp(new_ss.log_step_size),
            new_draws,
            new_grads,
            state.buffer_idx + 1,
            state.background_split,
            state.recompute_counter,  # inert under reset: always stays 0
        )

    def slow_final(state):
        """Window end: recompute metric from current buffer, then hard-clear."""
        sigma, mu_star, U, lam = _compute_low_rank_metric(
            state.draws_buffer,
            state.grads_buffer,
            state.buffer_idx,
            max_rank,
            gamma,
            cutoff,
        )
        new_ss = da_init(da_final(state.ss_state))
        B, d_ = state.draws_buffer.shape
        return LowRankAdaptationState(
            new_ss,
            sigma,
            mu_star,
            U,
            lam,
            jnp.exp(new_ss.log_step_size),
            jnp.zeros((B, d_)),
            jnp.zeros((B, d_)),
            0,
            0,
            0,
        )

    def one_step(carry, xs):
        _, rng_key_, adaptation_stage = xs
        state, adaptation_state = carry
        metric = gaussian_euclidean_low_rank(
            adaptation_state.sigma, adaptation_state.U, adaptation_state.lam
        )
        new_state, step_info = mcmc_kernel(
            rng_key_, state, logdensity_fn, adaptation_state.step_size, metric
        )
        stage = adaptation_stage[0]
        is_window_end = adaptation_stage[1].astype(bool)
        new_adapt = jax.lax.switch(
            stage,
            (fast_update, slow_update),
            new_state.position,
            new_state.logdensity_grad,
            step_info.acceptance_rate,
            adaptation_state,
        )
        new_adapt = jax.lax.cond(is_window_end, slow_final, lambda s: s, new_adapt)
        return (
            (new_state, new_adapt),
            _default_low_rank_adaptation_info_fn(new_state, step_info, new_adapt),
        )

    ss_state = da_init(initial_step_size)
    init_state = blackjax.nuts.init(position, logdensity_fn)
    init_adaptation_state = LowRankAdaptationState(
        ss_state,
        jnp.ones(d),
        jnp.zeros(d),
        jnp.zeros((d, max_rank)),
        jnp.ones(max_rank),
        initial_step_size,
        jnp.zeros((buffer_size, d)),
        jnp.zeros((buffer_size, d)),
        0,
        0,
        0,
    )
    keys = jax.random.split(rng_key, num_steps)
    # jitted to match the engine's dispatch (float reassociation)
    last_state, info = jax.jit(partial(jax.lax.scan, one_step))(
        (init_state, init_adaptation_state), (jnp.arange(num_steps), keys, schedule)
    )
    _, last_warmup_state, *_ = last_state
    step_size = jnp.exp(last_warmup_state.ss_state.log_step_size_avg)
    inverse_mass_matrix = LowRankInverseMassMatrix(
        sigma=last_warmup_state.sigma,
        U=last_warmup_state.U,
        lam=last_warmup_state.lam,
    )
    _, unravel = fu.ravel_pytree(position)
    mu_star_state = blackjax.nuts.init(
        unravel(last_warmup_state.mu_star), logdensity_fn
    )
    return (
        mu_star_state,
        {"step_size": step_size, "inverse_mass_matrix": inverse_mass_matrix},
        info,
    )


def _assert_same_warmup(engine, reference):
    """Final state, parameters and the whole per-step trace must be identical.

    Only ``recompute_counter`` is left out. The reference also resets it when a
    due recompute is skipped for having fewer than 3 draws; the engine does not.
    The steps at which the metric is recomputed are the same.
    """

    def without_counter(info):
        trace = info.adaptation_state._replace(recompute_counter=None)
        return info._replace(adaptation_state=trace)

    (state, params), info = engine
    ref_state, ref_params, ref_info = reference
    info, ref_info = without_counter(info), without_counter(ref_info)
    chex.assert_trees_all_equal(
        {"state": state, "parameters": params, "trace": info},
        {"state": ref_state, "parameters": ref_params, "trace": ref_info},
    )


class WindowAdaptationLowRankResetParityTest(BlackJAXTest):
    """Reset path via the engine == frozen inline reset reference.

    Uses the anisotropic parity target so the fitted (sigma, U, lam) are
    genuinely non-identity.
    """

    def test_reset_warmup_identical_to_reference(self):
        n_dims, num_steps = 5, 200
        # mu* is 0 here: start elsewhere to tell the two apart.
        key, pos = self.next_key(), jnp.ones(n_dims)
        wu = window_adaptation_low_rank(
            blackjax.nuts, _aniso_logdensity, max_rank=4, buffer_policy="reset"
        )
        engine = wu.run(key, pos, num_steps=num_steps)
        _assert_same_warmup(engine, _reference_run_reset(key, pos, num_steps, n_dims))

        (state, params), info = engine
        trace = info.adaptation_state
        for leaf in jax.tree.leaves(params):
            self.assertTrue(np.all(np.isfinite(leaf)), "non-finite parameters")
        np.testing.assert_array_equal(
            state.position,
            trace.mu_star[-1],
            err_msg="returned state must restart at mu*",
        )
        np.testing.assert_array_equal(
            trace.background_split, 0, err_msg="reset path must not keep background"
        )


# ---------------------------------------------------------------------------
# Bit-exact parity: accumulating path via engine vs frozen reference scan loop
# ---------------------------------------------------------------------------


def _reference_run_accumulating(
    rng_key, position, num_steps, n_dims, recompute_every=1
):
    """Frozen inline accumulating scan loop (verbatim copy of ``base(buffer_policy='accumulating')`` math).

    Bit-exact reference for :class:`WindowAdaptationLowRankAccumulatingParityTest`.
    Inline rather than importing ``base()`` so that this reference survives
    independently of the production code and cannot be silently changed.

    **Must NOT be modified** — this is the frozen pre-migration reference used by the parity gate.

    Bit-exact comparison works at ANY ``recompute_every`` value (default 1,
    matching nutpie's ``mass_matrix_update_freq=1``) after the engine fix that
    changed ``slow_update()`` to return ``new_metric_st.inverse_mass_matrix``
    instead of ``ws.inverse_mass_matrix``.  The engine now surfaces mid-window
    metric recomputes to MCMC immediately, matching ``slow_recompute_only()``
    in this reference.
    """
    max_rank = 4
    gamma = 1e-5
    cutoff = 2.0
    initial_step_size = 1.0
    target_acceptance_rate = 0.80

    da_init, da_update, da_final = dual_averaging_adaptation(target_acceptance_rate)
    mcmc_kernel = blackjax.nuts.build_kernel(mcmc.integrators.velocity_verlet)
    schedule = build_schedule(num_steps)
    buffer_size = max(_accumulating_buffer_capacity(schedule), 1)
    d = n_dims

    def fast_update(pos, grad, acc_rate, state):
        del pos, grad
        new_ss = da_update(state.ss_state, acc_rate)
        return LowRankAdaptationState(
            new_ss,
            state.sigma,
            state.mu_star,
            state.U,
            state.lam,
            jnp.exp(new_ss.log_step_size),
            state.draws_buffer,
            state.grads_buffer,
            state.buffer_idx,
            state.background_split,
            state.recompute_counter,
        )

    def slow_update(pos, grad, acc_rate, state):
        pos_flat, _ = fu.ravel_pytree(pos)
        grad_flat, _ = fu.ravel_pytree(grad)
        B = state.draws_buffer.shape[0]
        idx = state.buffer_idx % B
        new_draws = jax.lax.dynamic_update_slice(
            state.draws_buffer, pos_flat[None, :], (idx, 0)
        )
        new_grads = jax.lax.dynamic_update_slice(
            state.grads_buffer, grad_flat[None, :], (idx, 0)
        )
        new_ss = da_update(state.ss_state, acc_rate)
        return LowRankAdaptationState(
            new_ss,
            state.sigma,
            state.mu_star,
            state.U,
            state.lam,
            jnp.exp(new_ss.log_step_size),
            new_draws,
            new_grads,
            state.buffer_idx + 1,
            state.background_split,
            state.recompute_counter + 1,
        )

    def slow_switch(state):
        shift = state.background_split
        new_draws = _shift_buffer_left(state.draws_buffer, shift)
        new_grads = _shift_buffer_left(state.grads_buffer, shift)
        new_n_valid = state.buffer_idx - shift

        def _recompute():
            return _compute_low_rank_metric(
                new_draws, new_grads, new_n_valid, max_rank, gamma, cutoff
            )

        def _keep():
            return state.sigma, state.mu_star, state.U, state.lam

        sigma, mu_star, U, lam = jax.lax.cond(new_n_valid >= 3, _recompute, _keep)
        new_ss = da_init(da_final(state.ss_state))
        return LowRankAdaptationState(
            new_ss,
            sigma,
            mu_star,
            U,
            lam,
            jnp.exp(new_ss.log_step_size),
            new_draws,
            new_grads,
            new_n_valid,
            new_n_valid,
            0,
        )

    def slow_recompute_only(state):
        n = state.buffer_idx

        def _recompute():
            return _compute_low_rank_metric(
                state.draws_buffer, state.grads_buffer, n, max_rank, gamma, cutoff
            )

        def _keep():
            return state.sigma, state.mu_star, state.U, state.lam

        sigma, mu_star, U, lam = jax.lax.cond(n >= 3, _recompute, _keep)
        return LowRankAdaptationState(
            state.ss_state,
            sigma,
            mu_star,
            U,
            lam,
            state.step_size,
            state.draws_buffer,
            state.grads_buffer,
            state.buffer_idx,
            state.background_split,
            0,
        )

    def one_step(carry, xs):
        _, rng_key_, adaptation_stage = xs
        state, adaptation_state = carry
        metric = gaussian_euclidean_low_rank(
            adaptation_state.sigma, adaptation_state.U, adaptation_state.lam
        )
        new_state, step_info = mcmc_kernel(
            rng_key_, state, _aniso_logdensity, adaptation_state.step_size, metric
        )
        stage = adaptation_stage[0]
        is_window_end = adaptation_stage[1].astype(bool)
        new_adapt = jax.lax.switch(
            stage,
            (fast_update, slow_update),
            new_state.position,
            new_state.logdensity_grad,
            step_info.acceptance_rate,
            adaptation_state,
        )

        def _maybe_periodic_recompute(s):
            due = jnp.logical_and(
                stage == 1, s.recompute_counter % recompute_every == 0
            )
            return jax.lax.cond(due, slow_recompute_only, lambda x: x, s)

        new_adapt = jax.lax.cond(
            is_window_end, slow_switch, _maybe_periodic_recompute, new_adapt
        )
        return (
            (new_state, new_adapt),
            _default_low_rank_adaptation_info_fn(new_state, step_info, new_adapt),
        )

    ss_state = da_init(initial_step_size)
    init_state = blackjax.nuts.init(position, _aniso_logdensity)
    init_adaptation_state = LowRankAdaptationState(
        ss_state,
        jnp.ones(d),
        jnp.zeros(d),
        jnp.zeros((d, max_rank)),
        jnp.ones(max_rank),
        initial_step_size,
        jnp.zeros((buffer_size, d)),
        jnp.zeros((buffer_size, d)),
        0,
        0,
        0,
    )
    keys = jax.random.split(rng_key, num_steps)
    # jitted to match the engine's dispatch (float reassociation)
    last_state, info = jax.jit(partial(jax.lax.scan, one_step))(
        (init_state, init_adaptation_state), (jnp.arange(num_steps), keys, schedule)
    )
    _, last_warmup_state, *_ = last_state
    step_size = jnp.exp(last_warmup_state.ss_state.log_step_size_avg)
    inverse_mass_matrix = LowRankInverseMassMatrix(
        sigma=last_warmup_state.sigma,
        U=last_warmup_state.U,
        lam=last_warmup_state.lam,
    )
    _, unravel = fu.ravel_pytree(position)
    mu_star_state = blackjax.nuts.init(
        unravel(last_warmup_state.mu_star), _aniso_logdensity
    )
    return (
        mu_star_state,
        {"step_size": step_size, "inverse_mass_matrix": inverse_mass_matrix},
        info,
    )


class WindowAdaptationLowRankAccumulatingParityTest(BlackJAXTest):
    """Accumulating path via the engine == frozen reference scan loop.

    The 200-step Stan schedule has slow windows of 25 and 50 steps.  The three
    cadences exercise different combinations:

    * 1: a recompute at every slow step once the ``n >= 3`` guard passes.
    * 5: mid-window recomputes that also land on both window ends, where
      ``final()`` must overwrite the one done by ``update()``.
    * 25: one mid-window recompute, in window 2; the others land on window ends.

    Mid-window recomputes must reach the MCMC kernel at once
    (``slow_update()`` returns the core's metric, not the carried one).
    """

    def test_accumulating_warmup_identical_to_reference(self):
        n_dims, num_steps = 5, 200
        # mu* is 0 here: start elsewhere to tell the two apart.
        key, pos = self.next_key(), jnp.ones(n_dims)
        for recompute_every in (1, 5, 25):
            with self.subTest(recompute_every=recompute_every):
                wu = window_adaptation_low_rank(
                    blackjax.nuts,
                    _aniso_logdensity,
                    max_rank=4,
                    buffer_policy="accumulating",
                    recompute_every=recompute_every,
                )
                engine = wu.run(key, pos, num_steps=num_steps)
                reference = _reference_run_accumulating(
                    key, pos, num_steps, n_dims, recompute_every=recompute_every
                )
                _assert_same_warmup(engine, reference)

                (_, params), info = engine
                for leaf in jax.tree.leaves(params):
                    self.assertTrue(np.all(np.isfinite(leaf)), "non-finite parameters")
                self.assertTrue(
                    np.any(info.adaptation_state.background_split != 0),
                    "accumulating path never kept a background window",
                )


if __name__ == "__main__":
    absltest.main()
