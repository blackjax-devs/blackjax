import chex
import jax
import numpy as np
import pytest
from absl.testing import parameterized
from jax import numpy as jnp

from blackjax.mcmc.random_walk import normal


class TestNormalProposalDistribution(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = jax.random.key(20250120)

    def _check_mean_and_std(self, sigma, position, expected_std):
        """The move has mean zero and the given std on each axis."""
        keys = jax.random.split(self.key, 40_000)
        samples = jax.vmap(normal(sigma=sigma), (0, None))(keys, position)
        np.testing.assert_allclose(np.mean(samples, axis=0), 0.0, atol=1e-1)
        np.testing.assert_allclose(
            np.std(samples, axis=0), expected_std, rtol=1e-2, atol=1e-1
        )

    @parameterized.parameters([10.0, 15000.0])
    def test_normal_univariate(self, initial_position):
        """
        Move samples are generated in the univariate case,
        with std following sigma, and independently of the position.
        """
        self._check_mean_and_std(jnp.array([1.0]), jnp.array([initial_position]), [1.0])

    def test_normal_multivariate(self):
        self._check_mean_and_std(
            jnp.array([1.0, 2.0]), jnp.array([10.0, 20.0]), [1.0, 2.0]
        )

    def test_normal_multivariate_full_sigma(self):
        self._check_mean_and_std(
            jnp.array([[1.0, 0.0], [0.0, 2.0]]), jnp.array([10.0, 20.0]), [1.0, 2.0]
        )

    def test_normal_wrong_sigma(self):
        with pytest.raises(ValueError):
            normal(sigma=jnp.array([[[1.0, 2.0]]]))
