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
"""Tests for laplace_dhmc and laplace_dmhmc."""

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

import blackjax
from blackjax.mcmc.laplace_dynamic_hmc import LaplaceDynamicHMCState
from blackjax.mcmc.laplace_marginal import LaplaceHMCInfo
from tests.fixtures import BlackJAXTest, gaussian_latent_model


class LaplaceDynamicHMCTest(BlackJAXTest):
    def setUp(self):
        super().setUp()
        self.n = 4
        self.y = jax.random.normal(self.next_key(), (self.n,))
        self.log_joint, self.exact_log_marginal = gaussian_latent_model(self.y)
        self.kwargs = dict(
            theta_init=jnp.zeros(self.n),
            step_size=0.03,
            inverse_mass_matrix=jnp.ones(1),
            maxiter=200,
        )

    def assert_state_matches_exact_marginal(self, state):
        """The model is Gaussian, so marginal, gradient and mode are known."""
        self.assertIsInstance(state, LaplaceDynamicHMCState)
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
        """The cached values stay consistent, and the step-count key advances."""
        num_calls = 0

        def log_joint(theta, phi):
            nonlocal num_calls
            num_calls += 1
            return self.log_joint(theta, phi)

        sampler = blackjax.laplace_dhmc(log_joint, **self.kwargs)
        init_key = self.next_key()
        state = jax.jit(sampler.init)(jnp.array(0.5), init_key)
        self.assert_state_matches_exact_marginal(state)
        self.assertTrue(jnp.array_equal(state.random_generator_arg, init_key))

        # A step must replace theta_star. The solver is also accurate from 0, while
        # near the mode its relative tolerance on the objective stops it early.
        state = state._replace(theta_star=jnp.zeros(self.n))
        step = jax.jit(sampler.step)
        new_state, info = step(self.next_key(), state)
        self.assert_state_matches_exact_marginal(new_state)
        self.assertFalse(
            jnp.array_equal(new_state.random_generator_arg, state.random_generator_arg),
            "random_generator_arg did not advance",
        )

        self.assertIsInstance(info, LaplaceHMCInfo)
        self.assertEqual(
            int(info.num_integration_steps),
            int(jax.random.randint(init_key, (), 1, 10)),
            "the number of steps is not drawn from random_generator_arg",
        )
        self.assertFalse(bool(info.is_divergent))
        self.assertBetween(float(info.acceptance_rate), 0.0, 1.0)
        self.assertFalse(bool(info.lbfgs_hit_maxiter))
        self.assertBetween(float(info.lbfgs_error), 0.0, 1e-3)

        num_calls_first_step = num_calls
        step(self.next_key(), new_state)
        self.assertEqual(num_calls, num_calls_first_step, "the step was traced again")

    def test_dmhmc_alias_uses_multinomial_proposal(self):
        """``laplace_dmhmc`` makes the same step as ``dmhmc`` on the exact marginal."""
        exact = blackjax.dmhmc(
            self.exact_log_marginal,
            step_size=self.kwargs["step_size"],
            inverse_mass_matrix=self.kwargs["inverse_mass_matrix"],
        )
        exact_state = exact.init(jnp.array(0.0), self.next_key())
        state = LaplaceDynamicHMCState(
            exact_state.position,
            exact_state.logdensity,
            exact_state.logdensity_grad,
            jnp.zeros(self.n),  # stale, the step must replace it
            exact_state.random_generator_arg,
        )
        key = self.next_key()
        sampler = blackjax.laplace_dmhmc(self.log_joint, **self.kwargs)
        new_state, info = jax.jit(sampler.step)(key, state)
        exact_state, exact_info = jax.jit(exact.step)(key, exact_state)

        self.assert_state_matches_exact_marginal(new_state)
        # The multinomial proposal has no rejection step.
        self.assertTrue(bool(info.is_accepted))
        np.testing.assert_allclose(
            new_state.position, exact_state.position, atol=1e-4, err_msg="position"
        )
        np.testing.assert_allclose(
            info.acceptance_rate, exact_info.acceptance_rate, atol=1e-4
        )


if __name__ == "__main__":
    absltest.main()
