import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
import optax
from absl.testing import absltest
from scipy.stats import norm

import blackjax
from blackjax.util import run_inference_algorithm
from blackjax.vi._gaussian_vi import _objective_value_from_log_ratio
from blackjax.vi.meanfield_vi import (
    MFVIState,
    RenyiAlpha,
    generate_meanfield_logdensity,
    init,
    step,
)
from tests.fixtures import BlackJAXTest, std_normal_logdensity


class MFVIUnitTest(BlackJAXTest):
    """Unit tests for the meanfield VI building blocks."""

    def setUp(self):
        super().setUp()
        self.optimizer = optax.adam(1e-2)
        self.position = {"a": jnp.ones(3), "b": jnp.ones(2)}

    def test_init_zero_mean_and_rho_minus_two(self):
        """init sets mu to 0 and rho to -2, with the structure of the position."""
        state = init(self.position, self.optimizer)
        zeros = {"a": jnp.zeros(3), "b": jnp.zeros(2)}
        chex.assert_trees_all_equal(state.mu, zeros)
        chex.assert_trees_all_equal(state.rho, jax.tree.map(lambda x: x - 2.0, zeros))

    def test_step_and_sample_keep_position_structure(self):
        """A jitted step gives a finite ELBO; samples add one leading axis."""
        algo = blackjax.meanfield_vi(std_normal_logdensity, self.optimizer, 5)
        state = algo.init(self.position)
        new_state, info = jax.jit(algo.step)(self.next_key(), state)
        self.assertIsInstance(new_state, MFVIState)
        assert jnp.isfinite(info.elbo)
        chex.assert_trees_all_equal_shapes(new_state, state)

        samples = algo.sample(self.next_key(), new_state, 10)
        self.assertEqual(samples["a"].shape, (10, 3))
        self.assertEqual(samples["b"].shape, (10, 2))

    def test_generate_meanfield_logdensity(self):
        """The log-density is the sum of independent normal log-densities."""
        mu = {"a": jnp.array([1.0, -2.0]), "b": jnp.array(0.5)}
        rho = {"a": jnp.array([0.3, -1.0]), "b": jnp.array(0.7)}
        x = {"a": jnp.array([0.2, -1.5]), "b": jnp.array(2.0)}
        expected = sum(
            norm.logpdf(x[name], mu[name], np.exp(rho[name])).sum() for name in mu
        )
        actual = generate_meanfield_logdensity(mu, rho)(x)
        self.assertEqual(actual.shape, ())
        np.testing.assert_allclose(actual, expected, rtol=1e-5)

    def test_float32_position_stays_float32_under_x64(self):
        algo = blackjax.meanfield_vi(std_normal_logdensity, self.optimizer, 5)

        def run():
            key = jax.random.key(0)
            state, _ = algo.step(key, algo.init(jnp.ones(3, jnp.float32)))
            return state.mu, state.rho, algo.sample(key, state, 10)

        with jax.enable_x64():
            for array in jax.eval_shape(run):
                self.assertEqual(array.dtype, jnp.float32)

    def test_renyi_objective_through_top_level_api(self):
        """MFVI works with RenyiAlpha(alpha=0.5) when STL is off."""
        algo = blackjax.meanfield_vi(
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
        log s = -2.0, so the ELBO is -100 + log s - (s^2 - 1) / 2."""
        algo = blackjax.meanfield_vi(
            lambda x: stats.norm.logpdf(x).sum() - 100.0, self.optimizer, 1000
        )
        _, info = jax.jit(algo.step)(self.next_key(), algo.init(jnp.zeros(1)))
        log_s = -2.0
        expected = -100.0 + log_s - (np.exp(2 * log_s) - 1) / 2
        np.testing.assert_allclose(info.elbo, expected, atol=0.2)

    def test_renyi_with_stl_raises(self):
        """MFVI should raise error STL for RenyiAlpha(alpha != 1)."""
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

    def test_objective_value_renyi(self):
        """The Renyi loss is ``log mean((q / p)^(alpha - 1)) / (alpha - 1)``."""
        log_ratio = jnp.array([1.0, 2.0, 3.0])
        ratio = np.exp([1.0, 2.0, 3.0])
        for alpha, expected in (
            (0.5, -2.0 * np.log(np.mean(1.0 / np.sqrt(ratio)))),
            (2.0, np.log(np.mean(ratio))),
            (1.0 - 1e-4, -1e4 * np.log(np.mean(ratio**-1e-4))),
            (1.0, 2.0),  # the KL objective, i.e. the mean log-ratio
        ):
            value = _objective_value_from_log_ratio(log_ratio, RenyiAlpha(alpha=alpha))
            np.testing.assert_allclose(
                value, expected, rtol=1e-6, err_msg=f"alpha={alpha}"
            )

        # exp overflows for one sample, or underflows for all of them.
        for large, expected in (([0, 0, 200], 200 - np.log(3)), ([-1000] * 3, -1000)):
            value = _objective_value_from_log_ratio(
                jnp.array(large, dtype=float), RenyiAlpha(alpha=2.0)
            )
            np.testing.assert_allclose(value, expected, rtol=1e-6)

    def test_renyi_float16_gradient_near_kl(self):
        """Equal log ratios give their common value and equal sample weights."""
        objective = RenyiAlpha(alpha=0.99998)

        def loss(x):
            return _objective_value_from_log_ratio(x, objective)

        x = jnp.full(3, 30000.0, dtype=jnp.float16)
        value, grad = jax.jit(jax.value_and_grad(loss))(x)
        self.assertEqual(value.dtype, x.dtype)
        np.testing.assert_array_equal(value, 30000.0)
        np.testing.assert_array_equal(grad, np.full(3, 1 / 3, dtype=np.float16))

    def test_objective_value_invalid_objective_raises(self):
        """Unsupported objective types should raise TypeError."""
        log_ratio = jnp.array([1.0, 2.0, 3.0])

        with self.assertRaises(TypeError):
            _objective_value_from_log_ratio(log_ratio, object())


class MFVITest(BlackJAXTest):
    def test_recover_posterior(self):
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

        mfvi = blackjax.meanfield_vi(logdensity_fn, optax.sgd(1e-2), 100)
        state, _ = run_inference_algorithm(
            self.next_key(),
            mfvi,
            num_steps=15_000,
            initial_state=mfvi.init({"x_1": 0.0, "x_2": 0.0}),
            transform=lambda state, info: None,
        )

        loc_1, loc_2 = state.mu["x_1"], state.mu["x_2"]
        scale = jax.tree.map(jnp.exp, state.rho)
        scale_1, scale_2 = scale["x_1"], scale["x_2"]
        self.assertAlmostEqual(loc_1, ground_truth[0][0], delta=0.01)
        self.assertAlmostEqual(scale_1, ground_truth[0][1], delta=0.01)
        self.assertAlmostEqual(loc_2, ground_truth[1][0], delta=0.01)
        self.assertAlmostEqual(scale_2, ground_truth[1][1], delta=0.01)


if __name__ == "__main__":
    absltest.main()
