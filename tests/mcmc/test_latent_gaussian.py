import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
from absl.testing import absltest, parameterized
from jax.flatten_util import ravel_pytree

import blackjax
from blackjax.util import run_inference_algorithm


def _expected_mean_and_cov(prior_mean, prior_cov, obs, obs_cov):
    S = obs_cov + prior_cov
    gain = prior_cov @ np.linalg.inv(S)
    mean = prior_mean + gain @ (obs - prior_mean)
    cov = prior_cov - gain @ prior_cov
    return mean, cov


class MarginalLatentGaussianTest(chex.TestCase):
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


if __name__ == "__main__":
    absltest.main()
