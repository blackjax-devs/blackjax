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
"""Unit tests for MALA (and the underlying overdamped Langevin diffusion)."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

import blackjax
import blackjax.mcmc.diffusions as diffusions
import blackjax.mcmc.mala as mala
from blackjax.util import generate_gaussian_noise
from tests.fixtures import BlackJAXTest, std_normal_logdensity


class OverdampedLangevinMCMCTest(BlackJAXTest):
    """Tests for blackjax.mcmc.diffusions.overdamped_langevin."""

    def test_step_is_euler_maruyama(self):
        """x' = x + eps * grad + sqrt(2 * eps) * noise, on a PyTree position."""
        step_size = 0.3
        position = {"x": jnp.array([1.0, -2.0]), "y": jnp.array([0.5, 0.0, 3.0])}
        logdensity_and_grad = jax.value_and_grad(std_normal_logdensity)
        state = diffusions.DiffusionState(position, *logdensity_and_grad(position))
        key = self.next_key()

        step = jax.jit(diffusions.overdamped_langevin(logdensity_and_grad))
        new_state = step(key, state, step_size)

        self.assertIsInstance(new_state, diffusions.DiffusionState)
        noise = generate_gaussian_noise(key, position)
        # The gradient of the standard normal log density is -x.
        expected_position = jax.tree.map(
            lambda x, n: x - step_size * x + np.sqrt(2 * step_size) * n, position, noise
        )
        chex.assert_trees_all_close(new_state.position, expected_position, atol=1e-5)
        chex.assert_trees_all_close(
            new_state.logdensity,
            std_normal_logdensity(new_state.position),
            atol=1e-5,
            rtol=1e-5,
        )
        chex.assert_trees_all_close(
            new_state.logdensity_grad,
            jax.tree.map(jnp.negative, new_state.position),
            atol=1e-5,
        )


class MALATest(BlackJAXTest):
    """Tests for the MALA kernel."""

    def test_step_keeps_state_consistent(self):
        """The cached log density and gradient belong to the returned position."""
        position = {"a": jnp.array([1.0, 2.0]), "b": jnp.array([0.0, -1.0, 0.5])}
        algorithm = blackjax.mala(std_normal_logdensity, step_size=0.1)
        state = algorithm.init(position)
        keys = jax.random.split(self.next_key(), 32)
        new_states, info = jax.jit(jax.vmap(algorithm.step, (0, None)))(keys, state)

        self.assertIsInstance(new_states, mala.MALAState)
        self.assertIsInstance(info, mala.MALAInfo)
        self.assertTrue(
            jnp.all((info.acceptance_rate >= 0) & (info.acceptance_rate <= 1))
        )
        np.testing.assert_array_equal(
            jnp.any(new_states.position["a"] != position["a"], axis=1), info.is_accepted
        )
        self.assertTrue(jnp.any(info.is_accepted))
        chex.assert_trees_all_equal(state.position, position)
        for name, s in {"init": state, "step": new_states}.items():
            logdensity_fn = std_normal_logdensity
            if name == "step":
                logdensity_fn = jax.vmap(logdensity_fn)
            np.testing.assert_allclose(
                s.logdensity,
                logdensity_fn(s.position),
                rtol=1e-5,
                err_msg=f"{name}: log density",
            )
            chex.assert_trees_all_close(
                s.logdensity_grad,
                jax.tree.map(jnp.negative, s.position),
                atol=1e-5,
                custom_message=f"{name}: gradient",
            )

    def test_step_size_controls_acceptance(self):
        """Large steps are mostly rejected and tiny steps almost always accepted."""
        kernel = mala.build_kernel()
        state = mala.init(jnp.zeros(2), std_normal_logdensity)

        @jax.jit
        def mean_acceptance(rng_key, step_size):
            def one_step(state, key):
                state, info = kernel(key, state, std_normal_logdensity, step_size)
                return state, info.is_accepted

            _, accepted = jax.lax.scan(one_step, state, jax.random.split(rng_key, 200))
            return jnp.mean(accepted)

        self.assertLess(float(mean_acceptance(self.next_key(), 10.0)), 0.5)
        self.assertGreater(float(mean_acceptance(self.next_key(), 1e-5)), 0.9)


if __name__ == "__main__":
    absltest.main()
