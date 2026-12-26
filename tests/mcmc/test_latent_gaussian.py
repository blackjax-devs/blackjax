import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
from absl.testing import absltest, parameterized
from jax.flatten_util import ravel_pytree
from scipy import stats as scipy_stats

import blackjax
from blackjax.mcmc.marginal_latent_gaussian import svd_from_covariance
from blackjax.util import run_inference_algorithm


def _expected_mean_and_cov(prior_mean, prior_cov, obs, obs_cov):
    S = obs_cov + prior_cov
    gain = prior_cov @ np.linalg.inv(S)
    mean = prior_mean + gain @ (obs - prior_mean)
    cov = prior_cov - gain @ prior_cov
    return mean, cov


class MarginalLatentGaussianTest(chex.TestCase):
    @parameterized.parameters(
        (0.5, [1.5, -0.2, 0.3]), (2.0, [-0.8, 0.6, 1.9]), (20.0, [0.1, -1.4, -0.5])
    )
    def test_step_matches_dense_proposal_and_metropolis_ratio(self, delta, x):
        """Compare one step with the algorithm written with dense matrices.

        The target is exp(f(x)) N(x; m, C). With A = (C^-1 + 2 / delta I)^-1 and g
        the gradient of f plus C^-1 m, the proposal is Gaussian with mean
        A (2 x / delta + g) and covariance A + 2 / delta A^2.
        """
        self.enterContext(jax.enable_x64())
        C = np.array([[2.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 0.5]])
        m = np.array([0.4, -0.7, 1.1])
        x = np.array(x)

        sampler = blackjax.mgrad_gaussian(
            lambda x: -jnp.sum(jnp.log(jnp.cosh(2 * x))),
            covariance=jnp.asarray(C),
            mean=jnp.asarray(m),
            step_size=delta,
        )

        @jax.jit
        @jax.vmap
        def one_step(key):
            state, info = sampler.step(key, sampler.init(jnp.asarray(x)))
            return state, info, sampler.init(info.proposal.position)

        state, info, expected_proposal = one_step(
            jax.random.split(jax.random.key(0), 20_000)
        )
        y = np.asarray(info.proposal.position)

        precision = np.linalg.inv(C)
        A = np.linalg.inv(precision + 2 / delta * np.eye(3))
        proposal_cov = A + 2 / delta * A @ A

        def log_target(x):
            prior = scipy_stats.multivariate_normal.logpdf(x, m, C)
            return prior - np.sum(np.log(np.cosh(2 * x)), axis=-1)

        def proposal_mean(x):
            gradient = -2 * np.tanh(2 * x) + precision @ m
            return (2 / delta * x + gradient) @ A

        def log_proposal(destination, origin):
            displacement = destination - proposal_mean(origin)
            return scipy_stats.multivariate_normal.logpdf(
                displacement, cov=proposal_cov
            )

        # The whitened proposals are standard normal; the bounds are 5 standard errors.
        whitened = np.linalg.solve(
            np.linalg.cholesky(proposal_cov), (y - proposal_mean(x)).T
        )
        standard_error = 1 / np.sqrt(len(y))
        np.testing.assert_allclose(
            whitened.mean(axis=1), 0, atol=5 * standard_error, err_msg="proposal mean"
        )
        np.testing.assert_allclose(
            np.cov(whitened),
            np.eye(3),
            atol=5 * np.sqrt(2) * standard_error,
            err_msg="proposal covariance",
        )

        log_ratio = log_target(y) - log_target(x) + log_proposal(x, y)
        expected_rate = np.exp(np.minimum(0, log_ratio - log_proposal(y, x)))
        self.assertLess(expected_rate.min(), 0.9)
        np.testing.assert_allclose(info.acceptance_rate, expected_rate, atol=1e-8)
        np.testing.assert_allclose(
            np.mean(info.is_accepted), expected_rate.mean(), atol=2.5 * standard_error
        )

        # The proposed state caches what a fresh one at the same position holds.
        chex.assert_trees_all_close(info.proposal, expected_proposal, atol=1e-10)
        accepted = np.asarray(info.is_accepted)[:, None]
        np.testing.assert_array_equal(state.position, np.where(accepted, y, x))

    @parameterized.named_parameters(
        ("array_position_zero_mean", False, False),
        ("pytree_position_prior_mean", True, True),
    )
    def test_gaussian_statistics(self, use_mean, tree_input):
        key = jax.random.key(1234)
        key1, key2, key3, key4, key5 = jax.random.split(key, 5)

        D = 4
        C = jax.random.normal(key1, (D, D**2))
        C = C @ C.T
        prior_mean = jax.random.normal(key2, (D,)) if use_mean else jnp.zeros(D)
        R = jax.random.normal(key3, (D, D**2))
        R = R @ R.T
        obs = jax.random.normal(key4, (D,))

        if tree_input:
            to_position = lambda x: {"a": x[: D // 2], "b": x[D // 2 :]}
        else:
            to_position = lambda x: x

        sampler = blackjax.mgrad_gaussian(
            lambda x: stats.multivariate_normal.logpdf(ravel_pytree(x)[0], obs, R),
            covariance=C,
            mean=to_position(prior_mean) if use_mean else None,
            step_size=10.0,
        )

        # 500_000 draws after a warmup of 500 steps per chain.
        def run_chain(rng_key):
            _, positions = run_inference_algorithm(
                rng_key,
                sampler,
                num_steps=5_500,
                initial_position=to_position(jnp.zeros(D)),
                transform=lambda state, info: ravel_pytree(state.position)[0],
            )
            return positions[500:]

        positions = jax.jit(jax.vmap(run_chain))(jax.random.split(key5, 100))
        positions = np.asarray(positions).reshape(-1, D)

        expected_mean, expected_cov = _expected_mean_and_cov(prior_mean, C, obs, R)
        chex.assert_trees_all_close(
            np.mean(positions, 0), expected_mean, atol=1e-1, rtol=1e-2
        )
        chex.assert_trees_all_close(
            np.cov(positions, rowvar=False), expected_cov, atol=1e-1, rtol=1e-1
        )

    def test_prior_mean_with_the_svd_of_the_covariance(self):
        """The covariance and its decomposition define the same model."""
        C = jnp.array([[2.0, 0.6], [0.6, 1.0]])
        states = [
            blackjax.mgrad_gaussian(
                lambda x: -0.25 * jnp.sum(x**4), mean=jnp.array([1.0, -3.0]), **prior
            ).init(jnp.array([0.5, 2.0]))
            for prior in ({"covariance": C}, {"cov_svd": svd_from_covariance(C)})
        ]
        chex.assert_trees_all_close(*states, rtol=1e-5)


if __name__ == "__main__":
    absltest.main()
