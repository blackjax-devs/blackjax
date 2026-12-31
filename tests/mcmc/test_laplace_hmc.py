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
"""Tests for the Laplace-HMC samplers (laplace_hmc and laplace_mhmc)."""

import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
import scipy.stats
from absl.testing import absltest

import blackjax
from blackjax.mcmc.laplace_hmc import LaplaceHMCState
from blackjax.mcmc.laplace_marginal import LaplaceHMCInfo, laplace_marginal_factory
from blackjax.util import run_inference_algorithm
from tests.fixtures import BlackJAXTest, gaussian_latent_model


class LaplaceHMCTest(BlackJAXTest):
    """State, info and L-BFGS diagnostics of a single transition."""

    def setUp(self):
        super().setUp()
        self.n = 4
        self.y = jax.random.normal(self.next_key(), (self.n,))
        self.log_joint, self.exact_log_marginal = gaussian_latent_model(self.y)
        self.kwargs = dict(
            theta_init=jnp.zeros(self.n),
            step_size=0.1,
            inverse_mass_matrix=jnp.ones(1),
            num_integration_steps=3,
            maxiter=200,
        )

    def state_with_stale_theta(self, phi):
        """The exact state at ``phi``, except for ``theta_star = 0``.

        A step must replace ``theta_star``. The solver is also accurate from
        there, while from a point close to the mode its relative tolerance on
        the objective stops it early.
        """
        value, grad = jax.value_and_grad(self.exact_log_marginal)(phi)
        return LaplaceHMCState(phi, value, grad, jnp.zeros(self.n))

    def assert_state_matches_exact_marginal(self, state):
        """The model is Gaussian, so marginal, gradient and mode are known."""
        self.assertIsInstance(state, LaplaceHMCState)
        value, grad = jax.value_and_grad(self.exact_log_marginal)(state.position)
        np.testing.assert_allclose(
            state.logdensity, value, rtol=1e-4, atol=1e-4, err_msg="log marginal"
        )
        np.testing.assert_allclose(
            state.logdensity_grad, grad, rtol=1e-3, atol=1e-3, err_msg="gradient"
        )
        shrinkage = jax.nn.sigmoid(2.0 * state.position)
        np.testing.assert_allclose(
            state.theta_star, shrinkage * self.y, atol=1e-4, err_msg="theta_star"
        )

    def test_init_and_step_match_exact_marginal(self):
        """The cached values stay consistent with the position across a step."""
        num_calls = 0

        def log_joint(theta, phi):
            nonlocal num_calls
            num_calls += 1
            return self.log_joint(theta, phi)

        sampler = blackjax.laplace_hmc(log_joint, **self.kwargs)
        state = jax.jit(sampler.init)(jnp.array(0.5))
        self.assert_state_matches_exact_marginal(state)

        step = jax.jit(sampler.step)
        state = self.state_with_stale_theta(state.position)
        new_state, info = step(self.next_key(), state)
        self.assert_state_matches_exact_marginal(new_state)

        self.assertIsInstance(info, LaplaceHMCInfo)
        self.assertEqual(int(info.num_integration_steps), 3)
        self.assertFalse(bool(info.is_divergent))
        self.assertTrue(jnp.isfinite(info.energy))
        self.assertBetween(float(info.acceptance_rate), 0.0, 1.0)
        # Diagnostics of an inner solve that converged within its budget.
        self.assertFalse(bool(info.lbfgs_hit_maxiter))
        self.assertGreater(int(info.lbfgs_iter_num), 0)
        self.assertBetween(float(info.lbfgs_error), 0.0, 1e-3)

        num_calls_first_step = num_calls
        step(self.next_key(), new_state)
        self.assertEqual(num_calls, num_calls_first_step, "the step was traced again")

    def test_hit_maxiter_fires_with_maxiter_1(self):
        """Regression test for #925: an exhausted inner solve must be reported.

        With ``maxiter=30`` the solver used to stop at its budget silently.
        ``maxiter=1`` makes that deterministic, and ``phi=3`` puts the mode far
        from the zero initial guess.
        """
        kwargs = self.kwargs | dict(maxiter=1, step_size=0.01, num_integration_steps=2)
        sampler = blackjax.laplace_hmc(self.log_joint, **kwargs)
        state = self.state_with_stale_theta(jnp.array(3.0))
        _, info = jax.jit(sampler.step)(self.next_key(), state)
        self.assertTrue(
            bool(info.lbfgs_hit_maxiter),
            "Expected lbfgs_hit_maxiter=True with maxiter=1, "
            f"got iter_num={int(info.lbfgs_iter_num)}",
        )

    def test_mhmc_alias_uses_multinomial_proposal(self):
        """``laplace_mhmc`` makes the same step as ``mhmc`` on the exact marginal."""
        sampler = blackjax.laplace_mhmc(self.log_joint, **self.kwargs)
        state = self.state_with_stale_theta(jnp.array(0.0))
        key = self.next_key()
        new_state, info = jax.jit(sampler.step)(key, state)
        self.assert_state_matches_exact_marginal(new_state)
        self.assertIsInstance(info, LaplaceHMCInfo)
        self.assertFalse(bool(info.lbfgs_hit_maxiter))
        # The multinomial proposal has no rejection step.
        self.assertTrue(bool(info.is_accepted))

        exact = blackjax.mhmc(
            self.exact_log_marginal,
            step_size=self.kwargs["step_size"],
            inverse_mass_matrix=self.kwargs["inverse_mass_matrix"],
            num_integration_steps=self.kwargs["num_integration_steps"],
        )
        exact_state, exact_info = jax.jit(exact.step)(key, exact.init(jnp.array(0.0)))
        np.testing.assert_allclose(
            new_state.position, exact_state.position, atol=1e-4, err_msg="position"
        )
        np.testing.assert_allclose(
            info.acceptance_rate, exact_info.acceptance_rate, atol=1e-4
        )


def funnel_log_joint(theta, phi, y):
    """phi ~ N(0, 3^2), theta_i ~ N(0, exp(phi)^2), y_i ~ N(theta_i, 1)."""
    return (
        stats.norm.logpdf(phi, 0.0, 3.0)
        + stats.norm.logpdf(theta, 0.0, jnp.exp(phi)).sum()
        + stats.norm.logpdf(y, theta, 1.0).sum()
    )


def funnel_posterior_moments(y):
    """Exact mean and std of phi, and of theta pooled over its components.

    Integrating theta out gives y_i ~ N(0, exp(2 phi) + 1), which leaves a
    one-dimensional integral over phi. Given phi, theta_i is normal with mean
    s * y_i and variance s, where s = exp(2 phi) / (exp(2 phi) + 1).
    """
    y = np.asarray(y, dtype=np.float64)
    phi = np.linspace(-30.0, 30.0, 60_001)
    variance = np.exp(2.0 * phi) + 1.0
    log_density = scipy.stats.norm.logpdf(phi, 0.0, 3.0) + (
        scipy.stats.norm.logpdf(y[:, None], 0.0, np.sqrt(variance)).sum(axis=0)
    )
    weights = np.exp(log_density - log_density.max())
    weights /= weights.sum()

    phi_mean = weights @ phi
    phi_std = np.sqrt(weights @ (phi - phi_mean) ** 2)
    s = np.exp(2.0 * phi) / variance
    theta_mean = (weights @ s) * y.mean()
    theta_second_moment = weights @ s + (weights @ s**2) * np.mean(y**2)
    theta_std = np.sqrt(theta_second_moment - theta_mean**2)
    return phi_mean, phi_std, theta_mean, theta_std


def run_funnel(rng_key, y, num_warmup=1_000, num_samples=10_000):
    """Sample phi with laplace_hmc, then theta from its Laplace conditional."""
    log_joint = lambda theta, phi: funnel_log_joint(theta, phi, y)
    maxiter = 30  # the solver always scans over its whole budget
    sampler = blackjax.laplace_hmc(
        log_joint,
        jnp.zeros_like(y),
        step_size=0.3,
        inverse_mass_matrix=jnp.ones(1),
        num_integration_steps=5,
        maxiter=maxiter,
    )
    laplace = laplace_marginal_factory(log_joint, jnp.zeros_like(y), maxiter=maxiter)
    chain_key, theta_key = jax.random.split(rng_key)
    _, (phi, theta_star) = run_inference_algorithm(
        chain_key,
        sampler,
        num_warmup + num_samples,
        initial_position=jnp.array(0.0),
        transform=lambda state, info: (state.position, state.theta_star),
    )
    phi, theta_star = phi[num_warmup:], theta_star[num_warmup:]
    theta = jax.vmap(laplace.sample_theta)(
        jax.random.split(theta_key, num_samples), phi, theta_star
    )
    return phi, theta


class LaplaceHMCFunnelTest(BlackJAXTest):
    """End-to-end sampling of a hierarchical model with funnel geometry."""

    def test_posterior_matches_quadrature(self):
        """phi and theta moments agree with the exact posterior.

        The Laplace approximation is exact for this model, so the only error is
        Monte Carlo error.
        """
        n = 10
        theta_true = jax.random.normal(self.next_key(), (n,)) * jnp.exp(0.5)
        y = theta_true + jax.random.normal(self.next_key(), (n,))

        phi, theta = jax.jit(run_funnel)(self.next_key(), y)
        phi_mean, phi_std, theta_mean, theta_std = funnel_posterior_moments(y)

        np.testing.assert_allclose(
            jnp.mean(phi), phi_mean, atol=0.15, err_msg="phi mean"
        )
        np.testing.assert_allclose(jnp.std(phi), phi_std, rtol=0.4, err_msg="phi std")
        np.testing.assert_allclose(
            jnp.mean(theta), theta_mean, atol=0.2, err_msg="theta mean"
        )
        np.testing.assert_allclose(
            jnp.std(theta), theta_std, rtol=0.3, err_msg="theta std"
        )


if __name__ == "__main__":
    absltest.main()
