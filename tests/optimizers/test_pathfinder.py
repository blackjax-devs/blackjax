"""Test the pathfinder algorithm."""

import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
from absl.testing import absltest

import blackjax
from blackjax.optimizers.lbfgs import bfgs_sample, lbfgs_inverse_hessian_factors
from tests.fixtures import normal_mean_model


class PathfinderTest(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = jax.random.key(1)

    def test_recover_posterior(self):
        """Test if pathfinder is able to estimate well enough the posterior of a
        normal-normal conjugate model"""
        key_observed, key_pathfinder = jax.random.split(self.key)
        true_cov = jnp.array([[1.0, 0.5], [0.5, 2.0]])
        logdensity, posterior_mean, posterior_cov = normal_mean_model(
            key_observed, jnp.arange(2.0), true_cov, 100
        )

        pathfinder = blackjax.pathfinder(logdensity)
        state, _ = jax.jit(pathfinder.init)(key_pathfinder, jnp.ones(2))
        draws, log_q = pathfinder.sample(key_pathfinder, state, 1000)
        log_p = stats.multivariate_normal.logpdf(draws, posterior_mean, posterior_cov)

        kl = (log_q - log_p).mean()
        self.assertAlmostEqual(kl, 0.0, delta=0.1)

    def test_float32_position_stays_float32_under_x64(self):
        pathfinder = blackjax.pathfinder(lambda x: -0.5 * jnp.sum(x**2))

        def run():
            state, _ = pathfinder.init(self.key, jnp.ones(2, jnp.float32), 5)
            return state, pathfinder.sample(self.key, state, 5)

        with jax.enable_x64():
            for array in jax.tree.leaves(jax.eval_shape(run)):
                self.assertEqual(array.dtype, jnp.float32)

    def test_bfgs_sample_logdet_finite_large_n(self):
        """Regression pin for the -inf logdet overflow (issue #1007).

        The old formula ``jnp.log(jnp.prod(alpha))`` overflows to inf for large N
        (``2.0 ** 3000`` exceeds any IEEE 754 float range).  The PR replaces it with
        ``jnp.sum(jnp.log(alpha))`` which is numerically stable.

        Setting beta=0 / gamma=0 isolates the logdet term so only the
        sum(log(alpha)) path is exercised.  Asserts the returned logdensity is finite.
        """
        N = 3000
        alpha = 2.0 * jnp.ones(N)
        # beta=0 / gamma=0: only the logdet = sum(log(alpha)) term is non-trivial.
        beta = jnp.zeros((N, 2))
        gamma = jnp.zeros((2, 2))
        position = jnp.zeros(N)
        grad_position = jnp.zeros(N)

        _phi, logq = bfgs_sample(
            jax.random.key(0), 1, position, grad_position, alpha, beta, gamma
        )
        self.assertTrue(jnp.all(jnp.isfinite(logq)))

    def test_bfgs_sample_mu_reassociation(self):
        """Regression pin for the mu re-association (issue #1007).

        The PR rewrites the O(N²) form:
            position + diag(alpha) @ grad + beta @ gamma @ beta.T @ grad
        as the memory-efficient factored form:
            position + alpha * grad + beta @ (gamma @ (beta.T @ grad))

        Exercises the bfgs_sample code path by reproducing the internal noise
        tensor with the same key, subtracting it from the samples to recover the
        deterministic mu, then comparing to the dense reference.
        Z = S satisfies the curvature condition s^T z = ||s||^2 > 0, guaranteeing
        valid L-BFGS inverse-Hessian factors and a positive-definite Cholesky target.
        """
        with jax.enable_x64():
            N, J = 50, 5

            k0, k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(42), 6)
            alpha = jnp.abs(jax.random.normal(k0, (N,))) + 0.5
            S = jax.random.normal(k1, (N, J))
            Z = S  # curvature condition: s^T z = ||s||^2 > 0
            beta, gamma = lbfgs_inverse_hessian_factors(S, Z, alpha)
            position = jax.random.normal(k3, (N,))
            grad_position = jax.random.normal(k4, (N,))

            num_samples = 4
            phi, _ = bfgs_sample(
                k5, num_samples, position, grad_position, alpha, beta, gamma
            )

            # Reproduce the noise term with the same key to recover mu from phi.
            u = jax.random.normal(k5, (num_samples,) + (N, 1))
            Q, R = jnp.linalg.qr(beta / jnp.sqrt(alpha)[:, None], mode="reduced")
            Id = jnp.identity(R.shape[0])
            L = jnp.linalg.cholesky(Id + R @ gamma @ R.T)
            noise = jnp.sqrt(alpha)[:, None] * (Q @ (L - Id) @ (Q.T @ u) + u)
            mu_from_phi = phi - noise[..., 0]  # (num_samples, N)

            # Dense reference: the pre-PR formula using the O(N²) diag(alpha) intermediate.
            mu_ref = (
                position
                + jnp.diag(alpha) @ grad_position
                + beta @ gamma @ beta.T @ grad_position
            )
            np.testing.assert_allclose(
                mu_from_phi,
                jnp.broadcast_to(mu_ref, (num_samples, N)),
                rtol=1e-10,
                atol=1e-10,
            )


if __name__ == "__main__":
    absltest.main()
