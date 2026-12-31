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
"""Tests for the Laplace-approximated marginal log-density."""

import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
import scipy.integrate
import scipy.stats
from absl.testing import absltest

from blackjax.mcmc.laplace_marginal import laplace_marginal_factory
from tests.fixtures import BlackJAXTest, gaussian_latent_model


class LaplaceMarginalGaussianTest(BlackJAXTest):
    """The Laplace approximation is exact when the latent posterior is Gaussian."""

    def setUp(self):
        super().setUp()
        self.n = 4
        self.y = jax.random.normal(self.next_key(), (self.n,))
        self.theta_init = jnp.zeros(self.n)
        self.log_joint, self.exact_log_marginal = gaussian_latent_model(self.y)

    def test_value_gradient_and_mode_match_exact_gaussian(self):
        """Also checks that new values of phi do not trace the model again."""
        num_calls = 0

        def log_joint(theta, phi):
            nonlocal num_calls
            num_calls += 1
            return self.log_joint(theta, phi)

        laplace = laplace_marginal_factory(log_joint, self.theta_init, maxiter=200)
        value_and_grad = jax.jit(jax.value_and_grad(laplace, has_aux=True))
        exact_value_and_grad = jax.jit(jax.value_and_grad(self.exact_log_marginal))
        value_and_grad(jnp.array(0.0))
        num_calls_first = num_calls

        for log_sigma in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            phi = jnp.array(log_sigma)
            (value, theta_star), grad = value_and_grad(phi)
            exact_value, exact_grad = exact_value_and_grad(phi)
            msg = f"phi={log_sigma}"
            np.testing.assert_allclose(
                value, exact_value, rtol=1e-4, atol=1e-4, err_msg=f"value, {msg}"
            )
            np.testing.assert_allclose(
                grad, exact_grad, rtol=1e-3, atol=1e-3, err_msg=f"gradient, {msg}"
            )
            np.testing.assert_allclose(
                theta_star,
                jax.nn.sigmoid(2.0 * phi) * self.y,
                atol=1e-4,
                err_msg=f"theta_star, {msg}",
            )
        self.assertEqual(num_calls, num_calls_first, "the model was traced again")

    def test_gradient_for_vector_phi_and_pytree_theta(self):
        """phi = (log_sigma, mu) moves the prior's scale and its location."""

        def log_joint(theta, phi):
            theta = jnp.concatenate([theta["a"], theta["b"]])
            log_prior = stats.norm.logpdf(theta, phi[1], jnp.exp(phi[0])).sum()
            return log_prior + stats.norm.logpdf(self.y, theta, 1.0).sum()

        def exact_log_marginal(phi):
            scale = jnp.sqrt(jnp.exp(2.0 * phi[0]) + 1.0)
            return stats.norm.logpdf(self.y, phi[1], scale).sum()

        theta_init = {"a": jnp.zeros(1), "b": jnp.zeros(self.n - 1)}
        laplace = laplace_marginal_factory(log_joint, theta_init, maxiter=200)
        phi = jnp.array([0.3, 0.5])
        (value, theta_star), grad = jax.jit(jax.value_and_grad(laplace, has_aux=True))(
            phi
        )
        exact_value, exact_grad = jax.value_and_grad(exact_log_marginal)(phi)
        np.testing.assert_allclose(value, exact_value, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(grad, exact_grad, rtol=1e-3, atol=1e-3)

        shrinkage = jax.nn.sigmoid(2.0 * phi[0])
        mode = phi[1] + shrinkage * (self.y - phi[1])
        np.testing.assert_allclose(theta_star["a"], mode[:1], atol=1e-3)
        np.testing.assert_allclose(theta_star["b"], mode[1:], atol=1e-3)

    def test_sample_theta_matches_exact_posterior(self):
        """theta given phi and y is N(s * y, s) with s = sigma^2 / (sigma^2 + 1)."""
        laplace = laplace_marginal_factory(self.log_joint, self.theta_init, maxiter=200)
        phi = jnp.array(0.0)
        theta_star = jax.jit(laplace.solve_theta)(phi)
        np.testing.assert_allclose(theta_star, 0.5 * self.y, atol=1e-4)

        keys = jax.random.split(self.next_key(), 30_000)
        samples = jax.jit(jax.vmap(laplace.sample_theta, (0, None, None)))(
            keys, phi, theta_star
        )
        np.testing.assert_allclose(jnp.mean(samples, axis=0), 0.5 * self.y, atol=0.05)
        np.testing.assert_allclose(jnp.var(samples, axis=0), 0.5, rtol=0.05)


class LaplaceAdjointAnalyticalTest(BlackJAXTest):
    """Validates JAX AD gradient against the adjoint formula from Algorithm 2 of
    Margossian et al. (2020), using a Poisson-LogNormal model where the derivation
    can be carried out in closed form.

    Model:  K(phi) = exp(phi) * I
        phi                              hyperparameter (scalar)
        theta | phi ~ N(0, exp(phi)*I)   latent, n-vector
        y_i | theta ~ Poisson(exp(theta_i))

    Because K is a scaled identity and the Poisson observations are conditionally
    independent, every matrix in the adjoint is diagonal.

    Analytical gradient (derived from the total derivative of log p̂):

        d/dphi log p̂ = partial_phi - 1/2 * d(log det H)/dphi

    where:
        k            = exp(phi)                             K = k * I
        a            = K^{-1} theta* = theta* / k
        W            = diag(exp(theta*))                    Poisson W_ii = exp(theta_i*)
        H            = K^{-1} + W = diag(1/k + W_i)         neg-Hessian of log joint
        d3_i         = -exp(theta_i*)                       Poisson third derivative
        partial_phi  = -n/2 + ||theta*||^2 / (2k)           direct phi-deriv of log prior
        dtheta*/dphi = H^{-1} a   (IFT: positive sign)      implicit function theorem
        dH/dphi      = -1/k + W * dtheta*/dphi              chain rule through H
        d_logdet     = tr(H^{-1} dH/dphi)                   = sum(H_inv * dH_diag)

    The s2 term from Algorithm 2 enters through d_logdet:
        s2 = -1/2 * diag(H^{-1}) * d3 = 1/2 * H_inv * W
        -1/2 * sum(W * H_inv^2 * a) = sum(s2 * H_inv * a)

    This confirms that JAX's custom_root + slogdet approach correctly captures the
    third-order information that Algorithm 2's manual adjoint was designed for.
    """

    def _analytical_gradient(self, phi, theta_star):
        """Closed-form adjoint gradient for the Poisson-LogNormal LGM.

        Implements the total derivative d/dphi log p̂ accounting for the implicit
        dependence theta*(phi) via the IFT.
        """
        k = jnp.exp(phi)  # K = k * I
        n = theta_star.shape[0]

        a = theta_star / k  # K^{-1} theta*
        W = jnp.exp(theta_star)  # Poisson: W_ii = exp(theta_i*)
        H_inv = 1.0 / (1.0 / k + W)  # (K^{-1} + W)^{-1} diagonal

        # IFT: differentiating the optimality condition wrt phi gives
        #   -(1/k + W_i) * dtheta_i*/dphi + theta_i*/k = 0
        # => dtheta_i*/dphi = a_i / H_ii = H_inv_i * a_i  (positive)
        dtheta_dphi = H_inv * a

        # Total derivative of H = K^{-1} + W wrt phi:
        #   dK^{-1}/dphi = -1/k * I
        #   dW/dphi = diag(W) * dtheta*/dphi  [chain rule; d3_i = -W_i enters here]
        dH_diag = -1.0 / k + W * dtheta_dphi  # = -1/k + W * H_inv * a

        # Direct phi-derivative of log p(theta*|phi) at fixed theta*:
        #   log p = -n/2 * log(2pi*k) - ||theta*||^2/(2k)
        partial_phi = -n / 2.0 + jnp.sum(theta_star**2) / (2.0 * k)

        # d/dphi log det H = tr(H^{-1} dH/dphi)
        d_logdet = jnp.sum(H_inv * dH_diag)

        return partial_phi - 0.5 * d_logdet

    def test_jax_grad_matches_analytical_adjoint(self):
        """JAX AD gradient (custom_root + slogdet VJP) matches closed-form adjoint.

        Tests multiple phi values to confirm the match is not coincidental.
        """
        # Upper bound capped at 5 to keep Poisson rates moderate: large y pushes
        # exp(theta*) high, ill-conditioning the Hessian in float32 and causing
        # gradient errors above atol=1e-2.
        n = 6
        y = jax.random.randint(self.next_key(), (n,), 1, 5).astype(jnp.float32)

        def log_joint(theta, phi):
            # K(phi) = exp(phi) * I  =>  theta ~ N(0, exp(phi)*I)
            log_prior = stats.norm.logpdf(theta, 0.0, jnp.exp(0.5 * phi)).sum()
            return log_prior + stats.poisson.logpmf(y, jnp.exp(theta)).sum()

        laplace = laplace_marginal_factory(log_joint, jnp.zeros(n), maxiter=500)
        value_and_grad = jax.jit(jax.value_and_grad(laplace, has_aux=True))
        for phi_val in [-1.0, 0.0, 0.5, 1.0]:
            phi = jnp.array(phi_val)
            (_, theta_star), jax_grad = value_and_grad(phi)
            # Tolerance is set by float32 L-BFGS convergence, not by the formula.
            np.testing.assert_allclose(
                float(jax_grad),
                float(self._analytical_gradient(phi, theta_star)),
                rtol=1e-2,
                atol=1e-2,
                err_msg=f"phi={phi_val}",
            )


class LaplacePoissonQuadratureTest(BlackJAXTest):
    """Gold-standard value test: log-marginal matches 1D numerical quadrature.

    Mirrors Stan's ``aki_ex_test.cpp``, which validates the Laplace marginal
    against ``integrate_1d`` for a scalar-theta Poisson-LogNormal model.
    Scalar theta makes the exact marginal tractable by quadrature, giving an
    model-agnostic ground truth that requires no closed-form derivation.

    Model:
        phi                ~ (hyperparameter under test)
        theta | phi        ~ N(0, exp(phi/2))   [scalar latent, variance = exp(phi)]
        y_i   | theta      ~ Poisson(exp(theta))
    """

    def test_log_marginal_value_matches_quadrature(self):
        """Laplace log-marginal matches 1D quadrature within atol=0.1 nats.

        atol=0.1 matches the ~5% relative tolerance used in Stan's aki_ex_test.
        The Laplace approximation is accurate here because the posterior
        p(theta | phi, y) is unimodal and well-concentrated for these y values.
        """
        y = np.array([3.0, 1.0, 4.0, 1.0, 5.0])

        def log_joint(theta, phi):
            log_prior = stats.norm.logpdf(theta, 0.0, jnp.exp(0.5 * phi))
            return log_prior + stats.poisson.logpmf(y, jnp.exp(theta)).sum()

        def joint_density(theta, phi):
            log_prior = scipy.stats.norm.logpdf(theta, 0.0, np.exp(0.5 * phi))
            log_lik = scipy.stats.poisson.logpmf(y, np.exp(theta)).sum()
            return np.exp(log_prior + log_lik)

        laplace = laplace_marginal_factory(log_joint, jnp.array(0.0), maxiter=500)
        log_marginal = jax.jit(laplace.log_marginal)
        for phi in [-1.0, 0.0, 0.5, 1.0]:
            approx, _ = log_marginal(jnp.array(phi))
            exact, _ = scipy.integrate.quad(
                joint_density, -15.0, 15.0, args=(phi,), limit=200
            )
            np.testing.assert_allclose(
                float(approx), np.log(exact), atol=0.1, err_msg=f"phi={phi}"
            )


if __name__ == "__main__":
    absltest.main()
