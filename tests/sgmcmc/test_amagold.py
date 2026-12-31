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
"""Tests for AMAGOLD (Zhang, Cooper and De Sa, 2020, Algorithm 2)."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import parameterized

import blackjax
from blackjax.sgmcmc.amagold import AMAGOLDState
from tests.fixtures import BlackJAXTest, std_normal_logdensity


def _normal_gradient(position, batch):
    return jax.grad(std_normal_logdensity)(position)


class AMAGOLDTest(BlackJAXTest):
    def test_full_batch_hmc_limit(self):
        """Without friction the accumulator equals the drop in kinetic energy."""
        kernel = blackjax.amagold.build_kernel()

        def transition(x, p):
            state = AMAGOLDState(x, std_normal_logdensity(x), p)
            return kernel(
                self.next_key(),
                state,
                std_normal_logdensity,
                _normal_gradient,
                lambda key: None,
                step_size=1.0,
                num_integration_steps=2,
                friction=0.0,
                momentum_variance=2.0,
            )

        # Midpoints 1/2 and 5/4 give momenta 3/2 and 1/4, respectively.
        state, info = transition(jnp.array(0.0), jnp.array(2.0))
        self.assertTrue(info.is_accepted)
        np.testing.assert_allclose(state.position, 21 / 16)
        np.testing.assert_allclose(state.momentum, 0.25)
        np.testing.assert_allclose(state.logdensity, -0.5 * (21 / 16) ** 2)

        # Reverse the trajectory so that the acceptance probability is below 1.
        _, reverse = transition(state.position, -state.momentum)
        delta_h = 2.0**2 / 4 - (0.5 * (21 / 16) ** 2 + 0.25**2 / 4)
        np.testing.assert_allclose(reverse.acceptance_rate, np.exp(-delta_h), rtol=1e-6)

    @parameterized.parameters(-jnp.inf, jnp.nan, jnp.inf)
    def test_rejection_reverses_initial_momentum(self, invalid):
        def logdensity(x):
            return jnp.where(x == 0, 0.0, invalid)

        state = AMAGOLDState(jnp.array(0.0), jnp.array(0.0), jnp.array(2.0))
        result, info = blackjax.amagold.build_kernel()(
            self.next_key(),
            state,
            logdensity,
            _normal_gradient,
            lambda key: None,
            step_size=0.5,
            num_integration_steps=1,
            friction=0.0,
        )
        self.assertFalse(info.is_accepted)
        self.assertEqual(info.acceptance_rate, 0.0)
        self.assertEqual(result.position, state.position)
        self.assertEqual(result.logdensity, state.logdensity)
        self.assertEqual(result.momentum, -state.momentum)

    def test_jit_and_pytree_position(self):
        """Trace the full density once inside step, regardless of trajectory length."""
        chex.clear_trace_counter()

        @chex.assert_max_traces(n=1)
        def logdensity(x):
            return std_normal_logdensity(x)

        sampler = blackjax.amagold(
            logdensity, _normal_gradient, lambda key: None, step_size=0.2
        )
        position = {"a": jnp.array(0.0), "b": (jnp.ones(3),)}
        state = sampler.init(position)
        step = jax.jit(sampler.step)
        for _ in range(2):
            result, _ = step(self.next_key(), state)
            chex.assert_trees_all_equal_shapes_and_dtypes(state, result)
            np.testing.assert_allclose(
                result.logdensity, std_normal_logdensity(result.position), atol=1e-6
            )
            state = result

    @parameterized.parameters(True, False)
    def test_minibatch_gaussian_posterior(self, refresh):
        """A unit normal prior and four observations with unit noise."""
        data = jnp.array([-0.5, 0.5, 1.5, 2.5])

        def prior(x):
            return -0.5 * x**2

        def likelihood(x, y):
            return -0.5 * (x - y) ** 2

        def logdensity(x):
            return prior(x) + likelihood(x, data).sum()

        sampler = blackjax.amagold(
            logdensity,
            blackjax.sgmcmc.grad_estimator(prior, likelihood, data.size),
            lambda key: jax.random.choice(key, data, (2,)),
            step_size=0.18,
            num_integration_steps=4,
            friction=0.45,
            momentum_variance=2.0,
            resample_momentum=refresh,
        )

        def transition(state, key):
            state, info = sampler.step(key, state)
            return state, (state.position, info.is_accepted)

        initial = sampler.init(jnp.array(0.0), self.next_key())
        keys = jax.random.split(self.next_key(), 9000)
        _, (positions, accepted) = jax.lax.scan(transition, initial, keys)
        samples = positions[1000:]
        self.assertBetween(float(accepted.mean()), 0.4, 0.9)
        np.testing.assert_allclose(samples.mean(), 4 / 5, atol=0.065)
        np.testing.assert_allclose(samples.std(), np.sqrt(1 / 5), atol=0.045)

    def test_persistent_momentum_requires_key(self):
        sampler = blackjax.amagold(
            std_normal_logdensity,
            _normal_gradient,
            lambda key: None,
            step_size=0.2,
            resample_momentum=False,
        )
        with self.assertRaisesRegex(ValueError, "rng_key"):
            sampler.init(jnp.zeros(2))

    @parameterized.parameters(
        ("num_integration_steps", 0),
        ("step_size", 0.0),
        ("momentum_variance", 0.0),
        ("friction", -0.1),
        ("friction", jnp.array([0.1])),
        ("friction", jnp.array(-0.2)),
        ("step_size", jnp.array(0.0)),
        ("step_size", float("nan")),
        ("momentum_variance", float("inf")),
        ("num_integration_steps", 2.25),
    )
    def test_invalid_parameter(self, parameter, value):
        parameters = {"step_size": 0.2, parameter: value}
        with self.assertRaisesRegex(ValueError, parameter):
            blackjax.amagold(
                std_normal_logdensity, _normal_gradient, lambda key: None, **parameters
            )

    @parameterized.parameters(True, False)
    def test_mixed_precision_vmapped_chains(self, refresh):
        """A lower-precision density and strongly typed tuning scalars are valid."""
        with jax.enable_x64():
            sampler = blackjax.amagold(
                lambda x: std_normal_logdensity(x).astype(jnp.float32),
                _normal_gradient,
                lambda key: None,
                step_size=jnp.float64(0.1),
                momentum_variance=jnp.float64(2.0),
                resample_momentum=refresh,
            )
            starts = {"a": jnp.ones((4, 2), jnp.float32), "b": jnp.ones(4, jnp.float64)}
            state = jax.vmap(sampler.init)(starts, jax.random.split(self.next_key(), 4))
            keys = jax.random.split(self.next_key(), 4)
            result, info = jax.jit(jax.vmap(sampler.step))(keys, state)
            chex.assert_trees_all_equal_shapes_and_dtypes(state, result)
            chex.assert_tree_all_finite((result, info))
            self.assertEqual(info.is_accepted.shape, (4,))

    def test_step_size_can_be_traced(self):
        @jax.jit
        def transition(key, h):
            sampler = blackjax.amagold(
                std_normal_logdensity, _normal_gradient, lambda key: None, step_size=h
            )
            return sampler.step(key, sampler.init(jnp.ones(2)))

        chex.assert_tree_all_finite(transition(self.next_key(), 0.1))
