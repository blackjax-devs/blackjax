"""Tests for the multi-path Pathfinder algorithm."""

import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
from absl.testing import absltest

import blackjax
from blackjax.vi.multipathfinder import MultipathfinderState
from tests.fixtures import BlackJAXTest, std_normal_logdensity


class MultipathfinderTest(BlackJAXTest):
    def test_recover_posterior(self):
        """Multi-path Pathfinder should estimate a Gaussian posterior."""
        ndim = 2
        true_mean = jnp.array([1.0, -1.0])
        true_cov = jnp.array([[1.0, 0.3], [0.3, 2.0]])

        def logdensity_fn(x):
            return stats.multivariate_normal.logpdf(x, true_mean, true_cov)

        n_paths = 4
        key_init, key_run, key_sample = jax.random.split(self.next_key(), 3)
        initial_positions = jax.random.normal(key_init, (n_paths, ndim))

        algo = blackjax.multipathfinder(logdensity_fn)
        init = jax.jit(lambda key, x: algo.init(key, x, num_samples=1000))
        state, _ = init(key_run, initial_positions)

        # State should have one PathfinderState per path.
        assert state.path_states.position.shape == (n_paths, ndim)

        # samples, logp, logq should have shape (n_paths, num_samples, ...).
        assert state.samples.shape == (n_paths, 1000, ndim)
        assert state.logp.shape == (n_paths, 1000)
        assert state.logq.shape == (n_paths, 1000)
        expected_logp = jax.vmap(jax.vmap(logdensity_fn))(state.samples)
        np.testing.assert_allclose(state.logp, expected_logp, rtol=1e-4)

        # Draw samples and check that the mean is close to true_mean.
        samples = algo.sample(key_sample, state, 2000)
        np.testing.assert_allclose(samples.mean(0), true_mean, atol=0.2)

        # The algorithm is one-shot: a step returns the state unchanged.
        new_state, info = algo.step(key_sample, state)
        assert new_state is state, "step changed the state"
        assert info is None

    def test_sample_follows_importance_weights(self):
        """Draws come from the pool of all paths, in proportion to ``p / q``.

        A draw where the target is NaN is never returned, and changes no other weight.
        """
        path_of_draw = jnp.broadcast_to(jnp.arange(3.0)[:, None], (3, 20))
        # Path 1 holds all the mass, as its approximation is far too thin there.
        logq = jnp.array([20.0, -20.0, 0.0])[:, None] * jnp.ones((3, 20))
        state = MultipathfinderState(
            path_states=None,
            samples={"path": path_of_draw, "column": jnp.tile(jnp.arange(20), (3, 1))},
            logp=(logq - 100.0 + 30.0 * (path_of_draw == 1)).at[1, 0].set(jnp.nan),
            logq=logq,
        )
        algo = blackjax.multipathfinder(std_normal_logdensity)
        samples = algo.sample(self.next_key(), state, 200)
        np.testing.assert_array_equal(samples["path"], np.ones(200))
        # Its 19 valid draws have equal weights, so that all of them show up.
        assert len(np.unique(samples["column"])) > 10
        assert 0 not in np.asarray(samples["column"])


if __name__ == "__main__":
    absltest.main()
