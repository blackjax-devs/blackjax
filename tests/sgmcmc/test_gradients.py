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
"""Unit tests for SGMCMC gradient estimators."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

import blackjax.sgmcmc.gradients as gradients

DATA_SIZE = 100


def _logprior_fn(position):
    """Standard normal prior log-density."""
    return -0.5 * sum(jnp.sum(x**2) for x in jax.tree.leaves(position))


def _loglikelihood_fn(position, x):
    """Gaussian likelihood: log p(x | theta) = -0.5*(x - theta)^2."""
    theta = jnp.append(position["w"], position["b"])
    return -0.5 * jnp.sum((x - theta) ** 2)


class GradientEstimatorsTest(chex.TestCase):
    """The estimators have closed forms for a Gaussian model."""

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(0)
        self.data = rng.normal(size=(DATA_SIZE, 3)) + np.array([1.0, -2.0, 3.0])
        self.minibatch = self.data[:10]
        self.theta = np.array([0.5, -1.0, 2.0])
        self.position = {"w": jnp.array([0.5, -1.0]), "b": jnp.array(2.0)}
        self.grad_estimator = gradients.grad_estimator(
            _logprior_fn, _loglikelihood_fn, DATA_SIZE
        )

    def assert_gradient(self, actual, minibatch):
        expected = -self.theta + DATA_SIZE * (minibatch.mean(0) - self.theta)
        chex.assert_trees_all_close(
            actual, {"w": expected[:2], "b": expected[2]}, rtol=1e-5
        )

    def test_logdensity_estimator(self):
        """The mean log-likelihood of the minibatch is scaled by the data size."""
        estimator = jax.jit(
            gradients.logdensity_estimator(_logprior_fn, _loglikelihood_fn, DATA_SIZE)
        )
        loglikelihoods = -0.5 * np.sum((self.minibatch - self.theta) ** 2, axis=1)
        expected = -0.5 * np.sum(self.theta**2) + DATA_SIZE * loglikelihoods.mean()
        actual = estimator(self.position, self.minibatch)
        self.assertEqual(actual.shape, ())
        np.testing.assert_allclose(actual, expected, rtol=1e-5)

    def test_grad_estimator(self):
        actual = jax.jit(self.grad_estimator)(self.position, self.minibatch)
        self.assert_gradient(actual, self.minibatch)

    def test_control_variates(self):
        """The gradient is linear here, so control variates recover the full-data
        gradient from any minibatch and any centering position."""
        centering_position = {"w": jnp.zeros(2), "b": jnp.array(-1.0)}
        estimator = gradients.control_variates(
            self.grad_estimator, centering_position, self.data
        )
        actual = jax.jit(estimator)(self.position, self.minibatch)
        self.assert_gradient(actual, self.data)


if __name__ == "__main__":
    absltest.main()
