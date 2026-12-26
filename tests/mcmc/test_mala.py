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
import scipy.stats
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

    def test_acceptance_rate_is_metropolis_hastings_ratio(self):
        """The target is exp(-sum(x^4 / 4 + x^2 / 2)), with gradient -x^3 - x."""
        self.enterContext(jax.enable_x64())
        kernel = mala.build_kernel()
        logdensity_fn = lambda x: -jnp.sum(x["a"] ** 4 / 4 + x["a"] ** 2 / 2)
        x = np.array([1.2, -0.4])
        state = mala.init({"a": jnp.asarray(x)}, logdensity_fn)

        @jax.jit
        def steps(keys, step_size):
            step = lambda key: kernel(key, state, logdensity_fn, step_size)
            return jax.vmap(step)(keys)

        def log_target(x):
            return -np.sum(x**4 / 4 + x**2 / 2, axis=-1)

        def log_proposal(destination, origin, step_size):
            mean = origin + step_size * (-(origin**3) - origin)
            return np.sum(
                scipy.stats.norm.logpdf(destination, mean, np.sqrt(2 * step_size)),
                axis=-1,
            )

        lowest_rate = 1.0
        for step_size in (0.02, 0.1, 0.4):
            msg = f"step_size={step_size}"
            new_state, info = steps(
                jax.random.split(self.next_key(), 10_000), step_size
            )
            rate = np.asarray(info.acceptance_rate)
            accepted = np.asarray(info.is_accepted)
            # Only an accepted proposal is returned.
            y = np.asarray(new_state.position["a"])[accepted]
            log_ratio = (
                log_target(y)
                - log_target(x)
                + log_proposal(x, y, step_size)
                - log_proposal(y, x, step_size)
            )
            expected = np.exp(np.minimum(0, log_ratio))
            lowest_rate = min(lowest_rate, expected.min())
            np.testing.assert_allclose(rate[accepted], expected, atol=1e-8, err_msg=msg)
            np.testing.assert_allclose(
                accepted.mean(), rate.mean(), atol=2.5 / np.sqrt(len(rate)), err_msg=msg
            )
        self.assertLess(lowest_rate, 0.5)  # not all proposals were easy to accept


if __name__ == "__main__":
    absltest.main()
