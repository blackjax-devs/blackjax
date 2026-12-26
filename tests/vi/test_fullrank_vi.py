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
import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
import optax
from absl.testing import absltest
from scipy.stats import multivariate_normal

import blackjax
from blackjax.util import run_inference_algorithm
from blackjax.vi.fullrank_vi import (
    FRVIState,
    RenyiAlpha,
    generate_fullrank_logdensity,
    init,
    step,
)
from tests.fixtures import BlackJAXTest, std_normal_logdensity


class FRVIUnitTest(BlackJAXTest):
    """Unit tests for the full-rank VI building blocks."""

    def setUp(self):
        super().setUp()
        self.optimizer = optax.adam(1e-2)
        self.position = {"a": jnp.ones(3), "b": jnp.ones(2)}

    def test_init_zero_mean_and_identity_covariance(self):
        """init sets mu and the d(d+1)/2 Cholesky parameters to zero."""
        state = init(self.position, self.optimizer)
        chex.assert_trees_all_equal(state.mu, {"a": jnp.zeros(3), "b": jnp.zeros(2)})
        np.testing.assert_array_equal(state.chol_params, np.zeros(5 * 6 // 2))

    def test_step_and_sample_keep_position_structure(self):
        """A jitted step gives a finite ELBO; samples add one leading axis."""
        algo = blackjax.fullrank_vi(std_normal_logdensity, self.optimizer, 5)
        state = algo.init(self.position)
        new_state, info = jax.jit(algo.step)(self.next_key(), state)
        self.assertIsInstance(new_state, FRVIState)
        assert jnp.isfinite(info.elbo)
        chex.assert_trees_all_equal_shapes(new_state, state)

        samples = algo.sample(self.next_key(), new_state, 10)
        self.assertEqual(samples["a"].shape, (10, 3))
        self.assertEqual(samples["b"].shape, (10, 2))

    def test_generate_fullrank_logdensity(self):
        """The parameters are the log-diagonal, then the rows below the diagonal."""
        mu = {"a": jnp.array([1.0, -2.0]), "b": jnp.array([0.5])}
        chol_params = jnp.array([0.3, -1.0, 0.5, 0.4, -0.6, 0.2])
        chol = np.array(
            [
                [np.exp(0.3), 0.0, 0.0],
                [0.4, np.exp(-1.0), 0.0],
                [-0.6, 0.2, np.exp(0.5)],
            ]
        )
        x = {"a": jnp.array([0.2, -1.5]), "b": jnp.array([2.0])}
        expected = multivariate_normal.logpdf(
            [0.2, -1.5, 2.0], [1.0, -2.0, 0.5], chol @ chol.T
        )
        actual = generate_fullrank_logdensity(mu, chol_params)(x)
        self.assertEqual(actual.shape, ())
        np.testing.assert_allclose(actual, expected, rtol=1e-5)

    def test_float32_position_stays_float32_under_x64(self):
        algo = blackjax.fullrank_vi(std_normal_logdensity, self.optimizer, 5)

        def run():
            key = jax.random.key(0)
            state, _ = algo.step(key, algo.init(jnp.ones(3, jnp.float32)))
            return state.mu, state.chol_params, algo.sample(key, state, 10)

        with jax.enable_x64():
            for array in jax.eval_shape(run):
                self.assertEqual(array.dtype, jnp.float32)

    def test_renyi_objective_through_top_level_api(self):
        """FRVI works with RenyiAlpha(alpha=0.5) when STL is off."""
        algo = blackjax.fullrank_vi(
            std_normal_logdensity,
            self.optimizer,
            20,
            objective=RenyiAlpha(alpha=0.5),
            stl_estimator=False,
        )
        _, info = jax.jit(algo.step)(self.next_key(), algo.init(jnp.zeros(2)))
        assert jnp.isfinite(info.elbo)

    def test_elbo_is_a_lower_bound_of_the_log_evidence(self):
        """The target integrates to exp(-100). At the start q is N(0, s^2) with
        log s = 0.0, so the ELBO is -100 + log s - (s^2 - 1) / 2."""
        algo = blackjax.fullrank_vi(
            lambda x: stats.norm.logpdf(x).sum() - 100.0, self.optimizer, 1000
        )
        _, info = jax.jit(algo.step)(self.next_key(), algo.init(jnp.zeros(1)))
        log_s = 0.0
        expected = -100.0 + log_s - (np.exp(2 * log_s) - 1) / 2
        np.testing.assert_allclose(info.elbo, expected, atol=0.2)

    def test_renyi_with_stl_raises(self):
        """FRVI should reject STL for RenyiAlpha(alpha != 1)."""
        position = jnp.zeros(2)
        state = init(position, self.optimizer)

        with self.assertRaises(ValueError):
            step(
                self.next_key(),
                state,
                std_normal_logdensity,
                self.optimizer,
                objective=RenyiAlpha(alpha=0.5),
                stl_estimator=True,
            )


class FRVITest(BlackJAXTest):
    """Integration tests for the full-rank VI top-level API."""

    def fit(self, logdensity_fn, initial_position, num_steps, num_samples):
        frvi = blackjax.fullrank_vi(logdensity_fn, optax.adam(1e-2), num_samples)
        state, _ = run_inference_algorithm(
            self.next_key(),
            frvi,
            num_steps=num_steps,
            initial_state=frvi.init(initial_position),
            transform=lambda state, info: None,
        )
        return state

    def test_recover_diagonal_posterior(self):
        """Full-rank VI should recover an independent Gaussian posterior."""
        ground_truth = [
            # loc, scale
            (2, 4),
            (3, 5),
        ]

        def logdensity_fn(x):
            logpdf = stats.norm.logpdf(x["x_1"], *ground_truth[0]) + stats.norm.logpdf(
                x["x_2"], *ground_truth[1]
            )
            return jnp.sum(logpdf)

        state = self.fit(
            logdensity_fn,
            {"x_1": 0.0, "x_2": 0.0},
            num_steps=15_000,
            num_samples=100,
        )

        loc_1, loc_2 = state.mu["x_1"], state.mu["x_2"]
        # Diagonal entries: chol_params[0] = log(scale_1), chol_params[1] = log(scale_2)
        scale_1 = jnp.exp(state.chol_params[0])
        scale_2 = jnp.exp(state.chol_params[1])
        self.assertAlmostEqual(loc_1, ground_truth[0][0], delta=0.1)
        self.assertAlmostEqual(scale_1, ground_truth[0][1], delta=0.1)
        self.assertAlmostEqual(loc_2, ground_truth[1][0], delta=0.1)
        self.assertAlmostEqual(scale_2, ground_truth[1][1], delta=0.1)

    def test_recover_correlated_posterior(self):
        """Full-rank VI should capture off-diagonal covariance structure.

        Target: 2D Gaussian with mean [1, 2] and correlation 0.8.
        This test exercises the off-diagonal Cholesky entries — the key
        feature that distinguishes full-rank from mean-field VI.
        """
        # Covariance: [[1, 0.8], [0.8, 1]]  (std=1, correlation=0.8)
        target_mean = jnp.array([1.0, 2.0])
        target_cov = jnp.array([[1.0, 0.8], [0.8, 1.0]])
        target_prec = jnp.linalg.inv(target_cov)

        def logdensity_fn(x):
            diff = x - target_mean
            return -0.5 * diff @ target_prec @ diff

        state = self.fit(logdensity_fn, jnp.zeros(2), num_steps=10_000, num_samples=50)

        # Recover mean
        np.testing.assert_allclose(state.mu, target_mean, atol=0.1)

        # Recover Cholesky factor of covariance.
        # Target Cholesky L s.t. L L^T = [[1, 0.8], [0.8, 1]]:
        #   L[0,0] = 1.0, L[1,0] = 0.8, L[1,1] = sqrt(1 - 0.64) = 0.6
        # chol_params: [log(L[0,0]), log(L[1,1]), L[1,0]] = [0, log(0.6), 0.8]
        l00 = jnp.exp(state.chol_params[0])  # should be ~1.0
        l11 = jnp.exp(state.chol_params[1])  # should be ~0.6
        l10 = state.chol_params[2]  # should be ~0.8

        self.assertAlmostEqual(float(l00), 1.0, delta=0.1)
        self.assertAlmostEqual(float(l11), 0.6, delta=0.1)
        self.assertAlmostEqual(float(l10), 0.8, delta=0.1)


if __name__ == "__main__":
    absltest.main()
