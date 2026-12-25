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
"""Tests for low-rank mass matrix adaptation."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

import blackjax
from blackjax.adaptation.base import (
    get_filter_adapt_info_fn,
    return_all_adapt_info,
)
from blackjax.adaptation.low_rank_adaptation import (
    _accumulating_buffer_capacity,
    _compute_low_rank_metric,
    _spd_mean,
    build_growing_window_schedule,
)
from blackjax.adaptation.metric_recipes import (
    _build_fisher_low_rank_accumulating_core,
    _build_fisher_low_rank_core,
    _shift_buffer_left,
)
from blackjax.adaptation.window_adaptation import build_schedule
from blackjax.mcmc.metrics import LowRankInverseMassMatrix
from tests.fixtures import BlackJAXTest, std_normal_logdensity


@partial(jax.jit, static_argnames="max_rank")
def _metric(draws, grads, n, *, max_rank, gamma=1e-5, cutoff=2.0):
    """``_compute_low_rank_metric`` on the first ``n`` rows, compiled per shape."""
    return _compute_low_rank_metric(draws, grads, n, max_rank, gamma, cutoff)


@partial(jax.jit, static_argnames="max_rank")
def _dense_metric(draws, grads, n, *, max_rank, gamma=1e-5, cutoff=2.0):
    """Dense inverse mass matrix fitted to the first ``n`` rows."""
    sigma, _, U, lam = _compute_low_rank_metric(
        draws, grads, n, max_rank, gamma, cutoff
    )
    return _low_rank_inverse_mass_matrix(sigma, U, lam)


def _correlation(cov):
    scale = jnp.sqrt(jnp.diag(cov))
    return cov / jnp.outer(scale, scale)


def _gaussian_draws(key, cov, n):
    """Draws from N(0, cov) and their exact scores."""
    draws = jax.random.multivariate_normal(
        key, jnp.zeros(cov.shape[0]), cov, shape=(n,)
    )
    return draws, -draws @ jnp.linalg.inv(cov).T


def _low_rank_inverse_mass_matrix(sigma, U, lam):
    """Reconstruct the dense inverse mass matrix from the low-rank factors.

    ``M^{-1} = diag(sigma) (I + U (lam - I) U^T) diag(sigma)``, matching
    Eq. (10)-(11) of :cite:p:`seyboldt2026preconditioning` and the docstring
    of :func:`window_adaptation_low_rank`.
    """
    d = sigma.shape[0]
    return (
        jnp.diag(sigma) @ (jnp.eye(d) + U @ jnp.diag(lam - 1.0) @ U.T) @ jnp.diag(sigma)
    )


class SPDMeanTest(BlackJAXTest):
    def test_geometric_mean_laws(self):
        """_spd_mean obeys the defining laws of the SPD geometric mean A # B."""

        def make_spd(key):
            X = jax.random.normal(key, (4, 4))
            return X @ X.T + 4 * jnp.eye(4)

        A, B = map(make_spd, jax.random.split(self.next_key()))
        spd_mean = jax.jit(_spd_mean)
        G = spd_mean(A, B)
        np.testing.assert_allclose(G, G.T, atol=1e-5, err_msg="not symmetric")
        np.testing.assert_allclose(
            G, spd_mean(B, A), atol=1e-4, err_msg="not commutative"
        )
        self.assertGreater(float(jnp.min(jnp.linalg.eigvalsh(G))), 0.0)
        root = spd_mean(jnp.eye(4), A)
        np.testing.assert_allclose(root @ root, A, atol=1e-4, err_msg="I # A != A^1/2")
        np.testing.assert_allclose(spd_mean(A, A), A, atol=5e-5, err_msg="A # A != A")


class ComputeLowRankMetricTest(BlackJAXTest):
    """Tests for _compute_low_rank_metric on unrelated draws and gradients."""

    def _make_buffers(self, B, d):
        draws = jax.random.normal(self.next_key(), (B, d))
        return draws, jax.random.normal(self.next_key(), (B, d))

    def test_estimator_formulas(self):
        """sigma, mu*, orthonormal U and masked lam as Algorithm 1 defines them."""
        d, B, k, cutoff = 10, 60, 4, 2.0
        draws, grads = self._make_buffers(B, d)
        draws += 3.0  # keeps mu* away from 0, where rtol means nothing
        sigma, mu_star, U, lam = _metric(draws, grads, B, max_rank=k, gamma=1.0)
        # A shared n or n - 1 divisor cancels in the ratio.
        expected_sigma = (draws.var(axis=0) / grads.var(axis=0)) ** 0.25
        np.testing.assert_allclose(sigma, expected_sigma, rtol=1e-4)
        self.assertGreater(float(sigma.min()), 0.0)
        np.testing.assert_allclose(
            mu_star, draws.mean(0) + sigma**2 * grads.mean(0), rtol=1e-5
        )
        self.assertEqual(U.shape, (d, k))
        np.testing.assert_allclose(U.T @ U, jnp.eye(k), atol=1e-5)
        self.assertEqual(lam.shape, (k,))
        masked = lam == 1.0
        informative = (lam < 1.0 / cutoff) | (lam > cutoff)
        self.assertTrue(bool(jnp.all(informative | masked)), f"lam not masked: {lam}")

    def test_rank_above_dimension_is_padded(self):
        """With d < max_rank the extra slots must be inert: U=0 and lam=1."""
        d, B, k = 4, 30, 6
        draws, grads = self._make_buffers(B, d)
        _, _, U, lam = _metric(draws, grads, B, max_rank=k, gamma=1.0)
        self.assertEqual((U.shape, lam.shape), ((d, k), (k,)))
        np.testing.assert_allclose(U[:, :d].T @ U[:, :d], jnp.eye(d), atol=1e-5)
        np.testing.assert_array_equal(U[:, d:], 0.0)
        np.testing.assert_array_equal(lam[d:], 1.0)

    def test_rows_beyond_n_are_ignored(self):
        """Stale rows past ``n`` must not reach any output."""
        d, B, k, n = 8, 100, 3, 40
        draws, grads = self._make_buffers(B, d)
        kwargs = dict(max_rank=k, gamma=1.0)
        stale_draws = draws.at[n:].multiply(1e3)
        stale_grads = grads.at[n:].multiply(1e3)
        sigma, mu_star, _, _ = _metric(stale_draws, stale_grads, n, **kwargs)
        clean_sigma, clean_mu_star, _, _ = _metric(draws[:n], grads[:n], n, **kwargs)
        np.testing.assert_allclose(sigma, clean_sigma, rtol=1e-5)
        np.testing.assert_allclose(mu_star, clean_mu_star, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            _dense_metric(stale_draws, stale_grads, n, **kwargs),
            _dense_metric(draws[:n], grads[:n], n, **kwargs),
            atol=1e-4,
        )


class LowRankWindowAdaptationTest(BlackJAXTest):
    """Integration tests for window_adaptation_low_rank."""

    def test_mu_star_recovers_posterior_mean(self):
        """State position (= μ*) should be close to the true posterior mean after warmup.

        Also pins the output contract: ``inverse_mass_matrix`` is an array-only
        ``LowRankInverseMassMatrix`` (GH #916), not a closure-bearing ``Metric``.
        """
        d = 6
        true_mean = jnp.array([2.0, -1.0, 0.5, -0.5, 1.5, -2.0])
        logdensity_fn = lambda x: -0.5 * jnp.sum((x - true_mean) ** 2)
        warmup = blackjax.window_adaptation_low_rank(
            blackjax.nuts, logdensity_fn, max_rank=3
        )
        (state, params), _ = warmup.run(self.next_key(), jnp.zeros(d), num_steps=500)
        np.testing.assert_allclose(state.position, true_mean, atol=0.2)
        self.assertEqual(set(params), {"step_size", "inverse_mass_matrix"})
        self.assertGreater(float(params["step_size"]), 0.0)
        imm = params["inverse_mass_matrix"]
        self.assertIsInstance(imm, LowRankInverseMassMatrix)
        self.assertEqual(
            [leaf.shape for leaf in jax.tree.leaves(imm)], [(d,), (d, 3), (3,)]
        )

    @parameterized.product(
        buffer_policy=["reset", "accumulating"], gradient_based_init=[False, True]
    )
    def test_returned_state(self, buffer_policy, gradient_based_init):
        """The optimal translation mu*, or the last chain state without a window.

        No value tells the two cases apart: at unit scale the estimated sigma equals
        the initial one, also if that comes from the gradient, which is 1 at the
        start. mu* equals its initial value if the target is centered at zero.
        """
        means = jnp.array([[10.0, -10.0], [0.0, 0.0]])

        def run(mean, num_steps):
            warmup = blackjax.window_adaptation_low_rank(
                blackjax.hmc,
                lambda x: -0.5 * jnp.sum((x - mean) ** 2),
                max_rank=1,
                buffer_policy=buffer_policy,
                gradient_based_init=gradient_based_init,
                num_integration_steps=2,
            )
            (state, _), info = warmup.run(self.key, mean + 1.0, num_steps=num_steps)
            mu_star = info.adaptation_state.mu_star[-1]
            return state.position, info.state.position[-1], mu_star

        run = jax.jit(jax.vmap(run, (0, None)), static_argnums=1)

        start, last_position, mu_star = run(means, 40)
        np.testing.assert_array_equal(start, mu_star)
        np.testing.assert_allclose(start, means, atol=1e-4)
        self.assertTrue(np.all(start != last_position))

        # Below 20 steps no window ends.
        start, last_position, _ = run(means, 5)
        np.testing.assert_array_equal(start, last_position)

    def test_info_fn_may_drop_every_field(self):
        """The returned state must not be read from what the user kept."""
        warmup = blackjax.window_adaptation_low_rank(
            blackjax.nuts,
            std_normal_logdensity,
            max_rank=1,
            adaptation_info_fn=get_filter_adapt_info_fn(),
        )
        (state, _), info = jax.eval_shape(
            partial(warmup.run, num_steps=30), jax.random.key(0), jnp.zeros(3)
        )
        self.assertEqual(state.position.shape, (3,))
        self.assertEmpty(jax.tree.leaves(info))

    def test_rank_above_dimension(self):
        """The padded metric (max_rank > d) must drive a whole warmup."""
        d, max_rank = 8, 10
        warmup = blackjax.window_adaptation_low_rank(
            blackjax.nuts, std_normal_logdensity, max_rank=max_rank
        )
        (state, params), _ = warmup.run(self.next_key(), jnp.zeros(d), num_steps=200)
        self.assertEqual(params["inverse_mass_matrix"].U.shape, (d, max_rank))
        self.assertTrue(bool(jnp.all(jnp.isfinite(state.position))))
        self.assertGreater(float(params["step_size"]), 0.0)

    def test_multi_chain_vmap(self):
        """Warmup composes with ``jax.vmap`` over chains (GH #916 reproducer).

        Before the fix this raised ``TypeError: Output from batched function
        ... is not a valid JAX type`` because the returned ``Metric`` carried
        Python closures that vmap could not stack.
        """
        d = 8
        num_chains = 3
        logdensity_fn = lambda x: -0.5 * jnp.sum(x**2)

        warmup = blackjax.window_adaptation_low_rank(
            blackjax.hmc,
            logdensity_fn,
            num_integration_steps=5,
            max_rank=2,
        )

        chain_keys = jax.random.split(self.next_key(), num_chains)
        init_positions = jnp.tile(jnp.zeros(d)[None, :], (num_chains, 1))

        @jax.vmap
        def run_one(k, x):
            (state, params), _ = warmup.run(k, x, num_steps=150)
            return state, params

        states, params = run_one(chain_keys, init_positions)
        self.assertEqual(states.position.shape, (num_chains, d))

        imm = params["inverse_mass_matrix"]
        self.assertIsInstance(imm, LowRankInverseMassMatrix)
        # Each field carries an extra leading batch axis from vmap.
        self.assertEqual(imm.sigma.shape, (num_chains, d))
        self.assertEqual(imm.U.shape, (num_chains, d, 2))
        self.assertEqual(imm.lam.shape, (num_chains, 2))
        self.assertEqual(params["step_size"].shape, (num_chains,))

        # The per-chain payload is consumable by the kernel: pick chain 0,
        # build a NUTS kernel, and take one step (smoke test of the
        # default_metric dispatch on LowRankInverseMassMatrix).
        chain0_imm = jax.tree.map(lambda x: x[0], imm)
        chain0_state = jax.tree.map(lambda x: x[0], states)
        nuts = blackjax.nuts(
            logdensity_fn,
            step_size=float(params["step_size"][0]),
            inverse_mass_matrix=chain0_imm,
        )
        new_state, _info = nuts.step(self.next_key(), chain0_state)
        self.assertEqual(new_state.position.shape, (d,))


class LowRankCorrelationRecoveryTest(BlackJAXTest):
    """Regression tests for the missing score-covariance inversion.

    Finding: ``_spd_mean(C_x, C_a)`` in ``_compute_low_rank_metric`` omitted
    the matrix inversion of ``C_a`` (the regularized score/gradient
    covariance) required by Theorem 2.3 / Eq. (9) of
    :cite:p:`seyboldt2026preconditioning`. Cross-validated against nutpie's
    Rust reference implementation (``nuts-rs``
    ``src/transform/adapt/low_rank.rs``).

    Scores are exact, so recovery is exact up to rounding once the draws exceed
    d + 1 (Theorem 2.4): these are not Monte-Carlo-limited checks.
    """

    def test_pairwise_sign_and_magnitude_recovery(self):
        """Sign and size of a 2-d correlation (var 4/1), at full rank."""
        for rho in (0.7, -0.7, 0.9):
            cov = jnp.array([[4.0, rho * 2.0], [rho * 2.0, 1.0]])
            draws, grads = _gaussian_draws(self.next_key(), cov, 2_000)
            minv = _dense_metric(draws, grads, 2_000, max_rank=2)
            np.testing.assert_allclose(_correlation(minv)[0, 1], rho, atol=0.05)

    def test_star_topology_sign_recovery(self):
        """7-D hub-and-spoke topology, closer to a hierarchical funnel than a
        pair. Before the fix this was *stably* wrong-signed: true +0.30 came
        back as about -0.02 at max_rank=3-6."""
        d, rho = 7, 0.3
        cov = jnp.eye(d).at[0, 1:].set(rho).at[1:, 0].set(rho)
        draws, grads = _gaussian_draws(self.next_key(), cov, 2_000)
        for max_rank in (3, 6):
            minv = _dense_metric(draws, grads, 2_000, max_rank=max_rank)
            np.testing.assert_allclose(
                _correlation(minv)[0, 1:], rho, atol=0.1, err_msg=f"{max_rank=}"
            )

    def test_recovers_known_covariance(self):
        """M^{-1} == Sigma. ``cutoff=1.0`` turns masking off, keeping full rank."""
        d = 5
        A = jax.random.normal(self.next_key(), (d, d))
        cov = A @ A.T + d * jnp.eye(d)
        draws, grads = _gaussian_draws(self.next_key(), cov, 2_000)
        minv = _dense_metric(draws, grads, 2_000, max_rank=d, cutoff=1.0)
        np.testing.assert_allclose(minv, cov, rtol=0.1, atol=0.1)

    def test_top_eigenvector_direction_stable_across_seeds(self):
        """Before the fix a 2x2 correlated block gave an exactly degenerate
        spectrum, so the direction kept by ``max_rank=1`` was seed noise."""
        cov = jnp.array([[4.0, 1.4], [1.4, 1.0]])

        def implied_correlation(key):
            draws, grads = _gaussian_draws(key, cov, 2_000)
            return _correlation(_dense_metric(draws, grads, 2_000, max_rank=1))[0, 1]

        keys = jax.random.split(self.next_key(), 6)
        corrs = np.asarray(jax.jit(jax.vmap(implied_correlation))(keys))
        self.assertGreater(corrs.min(), 0.0, f"sign flipped across seeds: {corrs}")
        self.assertLess(np.std(corrs), 0.05, f"unstable across seeds: {corrs}")

    def test_low_rank_path_agrees_with_diagonal_in_1d(self):
        """In 1-d there is nothing beyond the diagonal: lam must be 1.

        ``cutoff=1.0`` returns the raw eigenvalue; the default cutoff would mask
        any value in [0.5, 2] to 1 and hide an error.
        """
        n = 500
        for var_x, var_g in [(4.0, 1.0), (0.1, 9.0), (25.0, 0.5)]:
            x = jax.random.normal(self.next_key(), (n, 1)) * var_x**0.5
            g = jax.random.normal(self.next_key(), (n, 1)) * var_g**0.5
            sigma, _, U, lam = _metric(x, g, n, max_rank=1, cutoff=1.0)
            np.testing.assert_allclose(lam, 1.0, atol=1e-3)
            np.testing.assert_allclose(
                _low_rank_inverse_mass_matrix(sigma, U, lam)[0], sigma**2, rtol=1e-3
            )

    def test_no_nan_inf_and_correct_sign_across_small_n(self):
        """The first slow windows hold few draws. With ``gamma=1e-5`` the sign
        and much of the size are recovered at n=4 already, in float32; the old
        ``gamma=1.0`` gave a correlation of about 0 there."""
        cov = jnp.array([[4.0, 1.4], [1.4, 1.0]])
        buffer_size = 200
        for n in (4, 10, 50, buffer_size):
            draws, grads = _gaussian_draws(self.next_key(), cov, buffer_size)
            outputs = _metric(draws, grads, n, max_rank=2)
            for name, value in zip(("sigma", "mu_star", "U", "lam"), outputs):
                self.assertTrue(
                    bool(jnp.all(jnp.isfinite(value))), f"n={n}: {name} = {value}"
                )
            corr = _correlation(_dense_metric(draws, grads, n, max_rank=2))[0, 1]
            self.assertGreater(float(corr), 0.3, f"n={n}: correlation not recovered")


class LowRankPDGuardTest(BlackJAXTest):
    """Regression tests for the PD guard and the float64 promotion.

    On an ill-conditioned target in float32, ``_compute_low_rank_metric``
    returned an indefinite metric (``min(lam) <= 0``) most of the time at the
    small, rank-deficient buffer sizes of an early warmup window. nuts-rs runs
    this pipeline in f64 and asserts strictly positive eigenvalues.
    """

    d, max_rank = 50, 10

    def _ill_conditioned_draws(self, basis_key, draw_keys, n):
        """N(0, cov) with log-spaced eigenvalues 1..1000 in a random basis."""
        Q, _ = jnp.linalg.qr(jax.random.normal(basis_key, (self.d, self.d)))
        cov = Q @ jnp.diag(jnp.logspace(0, 3, self.d)) @ Q.T
        cov = (cov + cov.T) / 2.0
        return jax.jit(jax.vmap(lambda key: _gaussian_draws(key, cov, n)))(draw_keys)

    def test_returns_pd_metric_at_float32_default_on_ill_conditioned_target(self):
        """Every cell of 5 seeds x 8 window lengths must be positive definite."""
        lengths = jnp.array([10, 15, 20, 22, 25, 30, 40, 45])
        draws, grads = self._ill_conditioned_draws(
            self.next_key(), jax.random.split(jax.random.key(0), 5), 45
        )
        self.assertEqual(draws.dtype, jnp.float32)

        def smallest_eigenvalues(draws, grads, n):
            sigma, _, U, lam = _metric(draws, grads, n, max_rank=self.max_rank)
            minv = _low_rank_inverse_mass_matrix(sigma, U, lam)
            return jnp.min(lam), jnp.min(jnp.linalg.eigvalsh(minv))

        over_lengths = jax.vmap(smallest_eigenvalues, in_axes=(None, None, 0))
        min_lam, min_eig = jax.jit(jax.vmap(over_lengths, in_axes=(0, 0, None)))(
            draws, grads, lengths
        )
        # NaN compares False, so a non-finite metric fails here too.
        self.assertTrue(np.all(min_lam > 0.0), f"non-PD metric, min(lam)={min_lam}")
        self.assertTrue(np.all(min_eig > 0.0), f"dense M^-1 not PD: {min_eig}")

    def test_x64_promotion_matches_native_float64_and_casts_back(self):
        """float32 inputs under x64 must be computed in float64, then cast back."""
        n = 12
        draws, grads = self._ill_conditioned_draws(
            self.next_key(), self.next_key()[None], n
        )
        draws32, grads32 = draws[0], grads[0]
        *_, lam_no_x64 = _metric(draws32, grads32, n, max_rank=self.max_rank)
        self.assertEqual(lam_no_x64.dtype, jnp.float32)
        with jax.enable_x64():
            *_, lam_promoted = _metric(draws32, grads32, n, max_rank=self.max_rank)
            *_, lam_native = _metric(
                draws32.astype(jnp.float64),
                grads32.astype(jnp.float64),
                n,
                max_rank=self.max_rank,
            )
        self.assertEqual(lam_promoted.dtype, jnp.float32, "result not cast back")
        self.assertEqual(lam_native.dtype, jnp.float64)
        np.testing.assert_allclose(
            np.asarray(lam_promoted), np.asarray(lam_native), rtol=1e-4
        )


class BuildGrowingWindowScheduleTest(BlackJAXTest):
    """Tests for build_growing_window_schedule -- the proportional-to-tune,
    geometrically-growing-window schedule that implements the window-sizing
    piece of nutpie's warmup (queue #9); see the function's docstring for
    the exact scope relative to nutpie's own online schedule."""

    def test_shape_and_total_length(self):
        for num_steps in (50, 200, 1000, 5000):
            schedule = build_growing_window_schedule(num_steps)
            self.assertEqual(schedule.shape, (num_steps, 2))

    def test_golden_default_window_sequence_at_5000(self):
        """Pin the exact window-size sequence for the DEFAULT constants at
        num_steps=5000, so a silent default-constant drift (e.g. growth
        1.5 -> something else) is caught rather than passing silently
        through the looser structural checks below. Verified independently
        against nuts-rs's own schedule constants (statistician parity
        review, 2026-07-03): 150 early windows of size 10 (early_end=1500),
        then main-phase windows growing 80->120->180->270->405->608, at
        which point nuts-rs's ``is_late`` rule fires (round-9 schedule-port
        audit fix): starting the next window (912) would end at
        3163+912=4075, and *that* window's own successor (1368) would then
        end at 5443, past ``final_buffer_start=4250`` -- so the 608-window
        never switches to a fresh 912-window; instead it keeps absorbing
        draws, unswitched, all the way to 4250 (912+175=1087 total), then
        750 fast (step-size-only) steps. Before the fix (naive
        ``min(current_size, remaining)`` truncation) this schedule instead
        emitted a separate, starved 175-draw final window -- see the
        superseded golden values in git history for this test."""
        schedule = build_growing_window_schedule(5000)
        window_end_indices = np.where(np.asarray(schedule[:, 1]) == 1)[0]
        window_sizes = np.diff(np.concatenate([[-1], window_end_indices])).tolist()
        expected = [10] * 150 + [80, 120, 180, 270, 405, 608, 1087]
        self.assertEqual(window_sizes, expected)
        n_fast = int((np.asarray(schedule[:, 0]) == 0).sum())
        self.assertEqual(n_fast, 750)

    def test_final_phase_is_fast_no_window_ends(self):
        """The final step_size_window fraction must be pure fast (stage 0)
        with no window-end recomputes, matching Stan's final-buffer
        semantics (recompute cadence is unchanged from the host machinery)."""
        num_steps = 2000
        schedule = build_growing_window_schedule(num_steps, step_size_window=0.15)
        final_start = num_steps - int(round(0.15 * num_steps))
        final_stage = schedule[final_start:, 0]
        final_is_end = schedule[final_start:, 1]
        self.assertTrue(bool(jnp.all(final_stage == 0)))
        self.assertTrue(bool(jnp.all(final_is_end == 0)))

    def test_no_purely_fast_initial_buffer(self):
        """Unlike Stan's schedule (which starts with a pure step-size-only
        buffer), nutpie adapts the mass matrix from the very first draw --
        this schedule's first entry must be the slow (mass-matrix adapting)
        stage, not fast."""
        schedule = build_growing_window_schedule(1000)
        self.assertEqual(int(schedule[0, 0]), 1)
        # Contrast: Stan's default schedule starts fast.
        stan_schedule = build_schedule(1000)
        self.assertEqual(int(stan_schedule[0, 0]), 0)

    def test_degenerate_small_num_steps_does_not_crash(self):
        for num_steps in (1, 5, 19, 20, 21):
            schedule = build_growing_window_schedule(num_steps)
            self.assertEqual(schedule.shape, (num_steps, 2))

    def test_custom_fractions(self):
        """Custom early_window/step_size_window fractions are respected."""
        num_steps = 1000
        schedule = build_growing_window_schedule(
            num_steps, early_window=0.5, step_size_window=0.2
        )
        final_start = num_steps - int(round(0.2 * num_steps))
        self.assertTrue(bool(jnp.all(schedule[final_start:, 0] == 0)))


class IsLateFinalWindowTest(BlackJAXTest):
    """Regression tests for the ``is_late`` fix (round-9 schedule-port audit).

    Before this fix, ``build_growing_window_schedule``'s main phase
    truncated its final window to ``min(current_size, remaining)``,
    manufacturing a final mass-matrix recompute window that could be far
    *smaller* than the schedule's own growth would otherwise reach -- as
    little as 45 draws (under ``d=50``) at ``num_steps=2000``, starving a
    rank-10 low-rank (or dense) metric fit and (per the audit) manufacturing
    a large fraction of the "continuous schedule breaks the low-rank
    estimator" A/B #8 negative. Porting nuts-rs's ``is_late`` look-ahead
    (``adapt_strategy.rs``: don't start a window whose own successor
    wouldn't fit before the step-size-only phase) instead lets the
    in-progress window absorb the remainder, giving a final window
    comparable in scale to Stan's own (much larger) final buffer.
    """

    def test_golden_final_window_sizes(self):
        """Exact final-window sizes at the three audited num_steps values,
        with the DEFAULT schedule constants -- locks in the fix's behaviour
        (regression-proof against a silent re-introduction of the naive
        truncation). Cross-checked by hand against nuts-rs's ``is_late``
        semantics in the round-9 schedule-port audit."""
        expected_final_window = {1000: 350, 2000: 450, 5000: 1087}
        for num_steps, expected in expected_final_window.items():
            schedule = build_growing_window_schedule(num_steps)
            window_end_indices = np.where(np.asarray(schedule[:, 1]) == 1)[0]
            window_sizes = np.diff(np.concatenate([[-1], window_end_indices]))
            self.assertEqual(
                int(window_sizes[-1]),
                expected,
                f"num_steps={num_steps}: final window size drifted",
            )


class LowRankGradientBasedInitTest(BlackJAXTest):
    def test_new_options_survive_zero_gradient_start(self):
        """gradient_based_init + growing schedule, started at the mode.

        At x=0 the gradient is exactly zero. Before the near-zero fallback the
        initial scale was 1e10 in every dimension: the first trajectories
        diverged, the chain froze for a whole window and the next metric
        collapsed to the opposite extreme.
        """
        d = 10
        warmup = blackjax.window_adaptation_low_rank(
            blackjax.nuts,
            std_normal_logdensity,
            max_rank=3,
            gradient_based_init=True,
            schedule_fn=build_growing_window_schedule,
        )
        (state, params), info = warmup.run(self.next_key(), jnp.zeros(d), num_steps=150)
        self.assertTrue(bool(jnp.all(jnp.isfinite(state.position))))
        self.assertGreater(float(params["step_size"]), 0.0)
        # At every step: later windows can recover and hide a bad start.
        sigma = info.adaptation_state.sigma
        self.assertGreater(float(sigma.min()), 1e-8, "sigma collapsed")
        self.assertLess(float(sigma.max()), 1e8, "sigma exploded")
        # The growing schedule accumulates from the first step and ends a window
        # every 10; Stan's would still be in its fast phase.
        np.testing.assert_array_equal(
            info.adaptation_state.buffer_idx[:11],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1],
            err_msg="schedule_fn was ignored",
        )


def _run_core_schedule(core, schedule, draws, grads, d):
    """Drive a MetricCore through a concrete (stage, is_window_end) schedule.

    Calls ``core.update`` at every step (regardless of stage) and
    ``core.final`` at each window-end marker.  The returned trace is a
    stacked ``LowRankMetricCoreState`` — access ``trace.buffer_idx``,
    ``trace.background_split``, ``trace.inverse_mass_matrix.sigma``, etc.

    Note: calling ``update`` on fast-stage steps (stage=0) is a no-op for the
    buffer tests here because all test schedules used by
    ``AccumulatingBufferPolicyTest`` contain only stage-1 (slow) steps, or the
    assertions only read the trace at positions that precede any fast steps.
    """
    state0 = core.init(d)

    def step(state, xs):
        _stage, is_end, pos, grad = xs
        new_state = core.update(state, pos, grad)
        new_state = jax.lax.cond(is_end, core.final, lambda s: s, new_state)
        return new_state, new_state

    xs = (schedule[:, 0], schedule[:, 1].astype(bool), draws, grads)
    final_state, trace = jax.lax.scan(step, state0, xs)
    return final_state, trace


def _run_accumulating_core_schedule(
    schedule, draws, grads, max_rank, d, recompute_every=1
):
    """Drive ``_build_fisher_low_rank_accumulating_core`` through a schedule.

    Buffer capacity is derived from ``_accumulating_buffer_capacity`` (same
    calculation used by ``window_adaptation_low_rank``).
    """
    buffer_size = max(_accumulating_buffer_capacity(schedule), 1)
    core = _build_fisher_low_rank_accumulating_core(
        buffer_size=buffer_size,
        max_rank=max_rank,
        gamma=1e-5,
        cutoff=2.0,
        recompute_every=recompute_every,
    )
    return _run_core_schedule(core, schedule, draws, grads, d)


def _run_reset_core_schedule(schedule, draws, grads, max_rank, d):
    """Drive ``_build_fisher_low_rank_core`` (reset policy) through a schedule."""
    num_steps = schedule.shape[0]
    typical_window = max(num_steps // 5, 128)
    buffer_size = min(typical_window * 2, max(num_steps, 1))
    core = _build_fisher_low_rank_core(
        buffer_size=buffer_size,
        max_rank=max_rank,
        gamma=1e-5,
        cutoff=2.0,
    )
    return _run_core_schedule(core, schedule, draws, grads, d)


class ShiftBufferLeftTest(BlackJAXTest):
    """Unit tests for _shift_buffer_left, the traced-shift-safe partial-forget
    pop used by the accumulating buffer policy."""

    def test_traced_shift_matches_python_shift(self):
        """shift may be a traced integer (as it is inside jax.lax.scan)."""
        buf = jax.random.normal(self.next_key(), (12, 2))
        for shift in (0, 1, 5, 11, 12):
            expected = jnp.concatenate([buf[shift:], jnp.zeros((shift, 2))], axis=0)
            got = jax.jit(_shift_buffer_left)(buf, jnp.array(shift))
            np.testing.assert_allclose(np.asarray(got), np.asarray(expected))


class AccumulatingBufferCapacityTest(BlackJAXTest):
    """Unit tests for _accumulating_buffer_capacity."""

    def test_matches_hand_computed_pair_sums(self):
        schedule = build_growing_window_schedule(5000)
        window_end_idx = np.where(np.asarray(schedule[:, 1]) == 1)[0]
        window_sizes = np.diff(np.concatenate([[-1], window_end_idx]))
        expected = max(
            window_sizes[i] + window_sizes[i - 1] for i in range(1, len(window_sizes))
        )
        self.assertEqual(_accumulating_buffer_capacity(schedule), int(expected))

    def test_single_window_returns_its_own_size(self):
        # A degenerate schedule with exactly one window-end marker.
        schedule = jnp.array([(1, False)] * 4 + [(1, True)])
        self.assertEqual(_accumulating_buffer_capacity(schedule), 5)

    def test_no_window_ends_returns_one(self):
        schedule = jnp.array([(0, False)] * 10)
        self.assertEqual(_accumulating_buffer_capacity(schedule), 1)


class AccumulatingBufferPolicyTest(BlackJAXTest):
    """Tests for buffer_policy="accumulating" -- the nutpie-faithful
    partial-forget buffer port. See the fisher-2x2 design doc's "G2 verdict"
    (2026-07-04): under buffer_policy="reset", the final metric recompute of
    any growing-window schedule is starved to the truncation-remainder final
    window (e.g. 45 draws at d=50, n_warmup=2000) -- structurally smaller
    than Stan's at every budget, making schedule-axis attribution a
    directionally-biased false negative. This class checks the fix.
    """

    def test_switch_pops_only_the_prior_windows_worth_of_draws(self):
        """Hand-computed window-switch trace against three windows of
        sizes (10, 10, 20), reproducing nuts-rs's switch() exactly (fresh
        receipt: src/transform/adapt/low_rank.rs -- pop background_split
        oldest rows, then background_split := post-pop buffer length):

        window 1 (size 10, background_split starts at 0): pop 0 -> buffer_idx=10, background_split=10
        window 2 (size 10): pop 10 (drop window 1 entirely) -> buffer_idx=10, background_split=10
        window 3 (size 20): pop 10 (drop window 2) -> buffer_idx=20, background_split=20

        i.e. right before each switch the buffer holds prior_window + this_window
        (peaks at 10+10=20 and 10+20=30), and right after, only this_window survives
        as the new background -- a rolling 2-window accumulator, not the "reset"
        policy's always-just-this-window-alone.
        """
        d = 3
        schedule = jnp.array(
            [(1, False)] * 9
            + [(1, True)]
            + [(1, False)] * 9
            + [(1, True)]
            + [(1, False)] * 19
            + [(1, True)]
        )
        num_steps = schedule.shape[0]
        key = self.next_key()
        draws = jax.random.normal(key, (num_steps, d))
        grads = -draws
        final_state, trace = _run_accumulating_core_schedule(
            schedule,
            draws,
            grads,
            max_rank=1,
            d=d,
            recompute_every=10**9,
        )
        buffer_idx = np.asarray(trace.buffer_idx)
        background_split = np.asarray(trace.background_split)
        # Index 9 = end of window 1, index 19 = end of window 2, index 39 = end of window 3.
        self.assertEqual((buffer_idx[9], background_split[9]), (10, 10))
        self.assertEqual((buffer_idx[19], background_split[19]), (10, 10))
        self.assertEqual((buffer_idx[39], background_split[39]), (20, 20))

    def test_effective_support_far_exceeds_final_window_at_nw2000(self):
        """The G2-verdict scenario: n_warmup=2000, growing schedule.
        Only the buffer counters are read, so d and max_rank are minimal.
        The "reset" policy's final metric recompute uses only the final
        window's own draws; "accumulating" uses that window's draws *plus*
        the entire previous window, kept as background.

        Finding (round-9 schedule-port audit / ``is_late`` fix): this test
        originally pinned "accumulating support far exceeds (>5x) reset
        support" against the PRE-FIX schedule, where the naive
        ``min(current_size, remaining)`` truncation starved "reset"'s final
        window to 45 draws (< d=50) while "accumulating" recovered to 450.
        The ``is_late`` schedule fix removes that starvation for BOTH buffer
        policies (schedule generation is buffer-policy-agnostic) -- "reset"
        now also gets the large, well-supported final window (450 at
        nw=2000), so the *dramatic* 10x gap this test used to assert is
        gone. What remains, and is still real, is "accumulating"'s modest
        structural advantage (it additionally retains the FULL previous
        window as background, not just its own): 450+270=720 vs reset's
        450, a robust ~1.6x, not "far exceeds"."""
        d = 2
        num_steps = 2000
        schedule = build_growing_window_schedule(num_steps)
        window_end_idx = np.where(np.asarray(schedule[:, 1]) == 1)[0]
        window_sizes = np.diff(np.concatenate([[-1], window_end_idx]))
        final_window_size = int(window_sizes[-1])
        previous_window_size = int(window_sizes[-2])
        last_switch_idx = int(window_end_idx[-1])

        key = self.next_key()
        draws = jax.random.normal(key, (num_steps, d))
        grads = -draws

        _, trace_reset = _run_reset_core_schedule(
            schedule, draws, grads, max_rank=1, d=d
        )
        _, trace_acc = _run_accumulating_core_schedule(
            schedule,
            draws,
            grads,
            max_rank=1,
            d=d,
            recompute_every=10**9,
        )
        # n used by the recompute at the final switch = buffer_idx the step
        # *before* the switch (post-append, pre-reset/pre-pop) + 1 (this
        # step's own append, which fires in the same update() call as the
        # switch/final handling).
        n_reset = int(np.asarray(trace_reset.buffer_idx)[last_switch_idx - 1]) + 1
        n_acc = int(np.asarray(trace_acc.buffer_idx)[last_switch_idx - 1]) + 1

        self.assertEqual(n_reset, final_window_size)
        self.assertEqual(n_acc, final_window_size + previous_window_size)
        # "accumulating" still gives strictly more support than "reset"
        # (it additionally retains the prior window as background), but --
        # post is_late-fix -- both are now well-supported (>> d=50), so the
        # advantage is a modest multiple, not the pre-fix "far exceeds".
        self.assertGreater(n_acc, n_reset)
        self.assertLess(n_acc, 3 * n_reset)

    def test_recovered_metric_less_degenerate_with_accumulating_support(self):
        """Downstream consequence of the support difference above: at
        d=50, max_rank=10, n=45 is a materially worse (higher
        relative-Frobenius-error) recovery of a known rank-10-plus-diagonal
        covariance than n=450 -- the exact failure mode the design doc's G2
        verdict names ("subspace selection...can pick a garbage direction
        and collapse a specific coordinate's eigenvalue"). Re-verified
        across 6 seeds during development: n=45-level error stably
        0.41-0.46, n=450-level stably 0.20-0.21 -- a robust ~2x gap, not
        seed noise.

        Note (post ``is_late``-fix): n=45/n=450 are called directly against
        ``_compute_low_rank_metric`` (bypassing the schedule), so this
        illustrative characterization of the starvation mechanism is
        unaffected by the schedule fix -- but n=45 is no longer what
        n_warmup=2000's "reset" policy actually produces post-fix (see
        ``test_effective_support_far_exceeds_final_window_at_nw2000``
        above); it's retained here as the pre-fix magnitude that motivated
        the fix, not a live schedule output."""
        d, rank = 50, 10
        key1, key2, key3 = jax.random.split(self.next_key(), 3)
        Q, _ = jnp.linalg.qr(jax.random.normal(key1, (d, rank)))
        lam_true = jax.random.uniform(key2, (rank,), minval=5.0, maxval=15.0)
        cov = jnp.eye(d) + Q @ jnp.diag(lam_true) @ Q.T
        draws, grads = _gaussian_draws(key3, cov, 450)

        def relative_error(n):
            minv = _dense_metric(draws, grads, n, max_rank=rank)
            return float(jnp.linalg.norm(minv - cov) / jnp.linalg.norm(cov))

        err_reset_level = relative_error(45)
        err_accumulating_level = relative_error(450)
        self.assertGreater(err_reset_level, 0.3)
        self.assertLess(err_accumulating_level, 0.3)
        self.assertLess(err_accumulating_level, 0.7 * err_reset_level)

    def test_recompute_every_default_updates_metric_mid_window(self):
        """recompute_every=1 (default, faithful): the metric must change
        between two consecutive non-window-end slow steps, not just at
        window ends -- the "continuous recompute cadence" delta."""
        d = 6
        schedule = jnp.array([(1, False)] * 20)  # one long window, no switches
        key1, key2 = jax.random.split(self.next_key())
        # Independent draws/grads (not grads = -draws or any other fixed
        # linear map of draws): a fixed linear relationship makes
        # Var[x]/Var[g] an exact algebraic invariant of the data (identically
        # 1 for *any* n, and the whole downstream Sigma collapses to the
        # identity exactly) -- a degenerate construction under which sigma
        # never legitimately changes with n, so a passing diff-based
        # assertion would only reflect eigendecomposition floating-point
        # noise, not the recompute cadence actually being exercised.
        draws = jax.random.normal(key1, (20, d)) * jnp.arange(1, 21)[:, None]
        grads = jax.random.normal(key2, (20, d)) * 3.0
        _, trace = _run_accumulating_core_schedule(
            schedule, draws, grads, max_rank=2, d=d, recompute_every=1
        )
        sigmas = np.asarray(trace.inverse_mass_matrix.sigma)
        # sigma must differ across at least one consecutive pair once n>=3.
        diffs = np.abs(np.diff(sigmas[2:], axis=0)).sum(axis=1)
        self.assertTrue(bool(np.any(diffs > 1e-4)))

    def test_recompute_every_large_freezes_metric_mid_window(self):
        """A large recompute_every (opt-in performance knob): the metric
        must NOT change between switches -- only the forced switch-time
        recompute fires."""
        d = 6
        schedule = jnp.array([(1, False)] * 19 + [(1, True)])
        key1, key2 = jax.random.split(self.next_key())
        # Independent (not deterministically related) draws/grads: this is a
        # mechanical test of the *cadence* seam, not a physical target, so
        # deliberately avoid grads = -draws (or any fixed linear map) here --
        # that makes Var[x]/Var[g] an exact algebraic invariant of the data
        # (identically 1 for *any* n), which would pass/fail regardless of
        # whether a recompute actually fired.
        draws = jax.random.normal(key1, (20, d))
        grads = jax.random.normal(key2, (20, d)) * 3.0
        _, trace = _run_accumulating_core_schedule(
            schedule,
            draws,
            grads,
            max_rank=2,
            d=d,
            recompute_every=10**9,
        )
        sigmas = np.asarray(trace.inverse_mass_matrix.sigma)
        # Before the final switch (index 19), sigma must be constant.
        np.testing.assert_allclose(sigmas[:19], np.tile(sigmas[0], (19, 1)))

    def test_accumulating_warmup_accepts_jit(self):
        """A static schedule built at trace time can size the warmup buffer."""
        warmup = blackjax.window_adaptation_low_rank(
            blackjax.nuts,
            lambda x: -0.5 * jnp.sum(x**2),
            max_rank=2,
            buffer_policy="accumulating",
            schedule_fn=build_growing_window_schedule,
        )
        key, position = jax.random.key(0), jnp.zeros(5)
        eager, _ = warmup.run(key, position, num_steps=128)
        run = jax.jit(lambda k, x: warmup.run(k, x, num_steps=128))
        compiled, _ = run(key, position)
        state, params = compiled
        self.assertTrue(bool(jnp.all(jnp.isfinite(state.position))))
        self.assertGreater(float(params["step_size"]), 0.0)
        for actual, expected in zip(
            jax.tree.leaves(compiled), jax.tree.leaves(eager), strict=True
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)


class LowRankAdaptationInfoOOMFixTest(BlackJAXTest):
    """Regression tests for the per-step trace of the raw draw/gradient buffers.

    With ``return_all_adapt_info`` as the default ``adaptation_info_fn``,
    ``jax.lax.scan`` stacked ``draws_buffer`` and ``grads_buffer`` per step. At
    d=503 with a 4100-row buffer over 5000 steps each is 41,246,000,000 bytes:
    the exact size of the reported failed allocation. ``eval_shape`` checks that
    very configuration without allocating it.
    """

    d, num_steps = 503, 5000
    buffer_bytes = 5000 * 4100 * 503 * 4

    def _trace_shapes(self, buffer_policy, **kwargs):
        warmup = blackjax.window_adaptation_low_rank(
            blackjax.nuts,
            std_normal_logdensity,
            max_rank=2,
            buffer_policy=buffer_policy,
            **kwargs,
        )
        _, info = jax.eval_shape(
            partial(warmup.run, num_steps=self.num_steps),
            jax.random.key(0),
            jnp.zeros(self.d),
        )
        return info

    def test_default_info_fn_drops_raw_buffers(self):
        for buffer_policy in ("reset", "accumulating"):
            with self.subTest(buffer_policy=buffer_policy):
                info = self._trace_shapes(buffer_policy)
                trace = info.adaptation_state
                self.assertIsNone(trace.draws_buffer)
                self.assertIsNone(trace.grads_buffer)
                # Every other field is still recorded at every step.
                others = trace._replace(draws_buffer=0, grads_buffer=0)
                self.assertNotIn(None, others)
                for leaf in jax.tree.leaves(trace):
                    self.assertEqual(leaf.shape[0], self.num_steps)
                total = sum(
                    leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(info)
                )
                self.assertLess(total, self.buffer_bytes / 100)

    def test_explicit_return_all_adapt_info_still_available(self):
        """Callers who ask for the raw buffers must still get them."""
        trace = self._trace_shapes(
            "accumulating", adaptation_info_fn=return_all_adapt_info
        ).adaptation_state
        for buffer in (trace.draws_buffer, trace.grads_buffer):
            self.assertEqual(buffer.size * buffer.dtype.itemsize, self.buffer_bytes)


if __name__ == "__main__":
    absltest.main()
