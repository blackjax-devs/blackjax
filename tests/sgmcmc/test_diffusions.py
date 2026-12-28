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
"""Unit tests for sgmcmc diffusion solvers."""

import chex
import jax
import jax.numpy as jnp
from absl.testing import absltest

import blackjax.sgmcmc.diffusions as diffusions
from blackjax.util import generate_gaussian_noise
from tests.fixtures import BlackJAXTest

STEP_SIZE, TEMPERATURE = 0.1, 2.0
ALPHA, BETA = 0.3, 0.2


class DiffusionTest(BlackJAXTest):
    """Every solver takes one Euler step of its diffusion equation."""

    def setUp(self):
        super().setUp()
        self.key = self.next_key()
        self.position = {"a": jnp.array([1.0, -2.0]), "b": jnp.array(3.0)}
        self.momentum = {"a": jnp.array([0.5, 1.5]), "b": jnp.array(-2.0)}
        self.grad = {"a": jnp.array([-1.0, 4.0]), "b": jnp.array(0.5)}
        self.noise = generate_gaussian_noise(self.key, self.position)
        # Variance of the momentum noise of SGHMC and SGNHT (Ma et al., 2015).
        self.momentum_noise_scale = (
            STEP_SIZE * TEMPERATURE * (2 * ALPHA - STEP_SIZE * TEMPERATURE * BETA)
        ) ** 0.5

    def test_overdamped_langevin(self):
        step = jax.jit(diffusions.overdamped_langevin())
        actual = step(self.key, self.position, self.grad, STEP_SIZE, TEMPERATURE)
        expected = jax.tree.map(
            lambda x, g, n: (
                x + STEP_SIZE * g + (2 * TEMPERATURE * STEP_SIZE) ** 0.5 * n
            ),
            self.position,
            self.grad,
            self.noise,
        )
        chex.assert_trees_all_close(actual, expected, rtol=1e-5, atol=1e-6)

    def expected_underdamped(self, friction):
        momentum = jax.tree.map(
            lambda p, g, n: (
                p
                - STEP_SIZE * friction * p
                + STEP_SIZE * g
                + self.momentum_noise_scale * n
            ),
            self.momentum,
            self.grad,
            self.noise,
        )
        # The position moves with the new momentum, which keeps the energy bounded.
        position = jax.tree.map(lambda x, p: x + STEP_SIZE * p, self.position, momentum)
        return position, momentum

    def test_sghmc(self):
        step = jax.jit(diffusions.sghmc(ALPHA, BETA))
        actual = step(
            self.key, self.position, self.momentum, self.grad, STEP_SIZE, TEMPERATURE
        )
        expected = self.expected_underdamped(friction=ALPHA)
        chex.assert_trees_all_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_sgnht(self):
        """The thermostat xi replaces the friction and follows the kinetic energy."""
        xi = 0.7
        step = jax.jit(diffusions.sgnht(ALPHA, BETA))
        actual = step(
            self.key,
            self.position,
            self.momentum,
            xi,
            self.grad,
            STEP_SIZE,
            TEMPERATURE,
        )
        position, momentum = self.expected_underdamped(friction=xi)
        mean_square = (jnp.sum(momentum["a"] ** 2) + momentum["b"] ** 2) / 3
        expected_xi = xi + STEP_SIZE * (mean_square - TEMPERATURE)
        chex.assert_trees_all_close(
            actual, (position, momentum, expected_xi), rtol=1e-5, atol=1e-6
        )


if __name__ == "__main__":
    absltest.main()
