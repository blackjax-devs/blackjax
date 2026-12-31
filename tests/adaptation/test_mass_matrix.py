"""Test the welford adaptation algorithm."""

import jax
import numpy as np
from absl.testing import absltest, parameterized

from blackjax.adaptation.mass_matrix import mass_matrix_adaptation


class MassMatrixAdaptationTest(parameterized.TestCase):
    @parameterized.parameters((1, True), (1, False), (3, True), (3, False))
    def test_welford_adaptation(self, n_dim, is_mass_matrix_diagonal):
        num_samples = 3_000

        # Generate samples from a multivariate normal distribution whose
        # covariance matrix we are going to try to recover.
        np.random.seed(0)
        mu = np.random.randn(n_dim)
        a = np.random.randn(n_dim, n_dim)
        cov = np.matmul(a.T, a)
        samples = np.random.multivariate_normal(mu, cov, num_samples)

        init, update, final = mass_matrix_adaptation(is_mass_matrix_diagonal)

        @jax.jit
        def run_adaptation(samples):
            mm_state, _ = jax.lax.scan(
                lambda state, sample: (update(state, sample), None),
                init(n_dim),
                samples,
            )
            return final(mm_state).inverse_mass_matrix

        expected = np.diagonal(cov) if is_mass_matrix_diagonal else cov
        estimated = run_adaptation(samples)
        self.assertEqual(estimated.shape, expected.shape)
        np.testing.assert_allclose(estimated, expected, rtol=1e-1)


if __name__ == "__main__":
    absltest.main()
