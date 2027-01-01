# Copyright 2024- The Blackjax Authors.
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
"""Multi-device tests for blackjax.eca and LAPS.

Requires XLA_FLAGS="--xla_force_host_platform_device_count=2" to be set in
the environment before JAX is imported (handled automatically by the
test_multidevice CI job).  Tests are skipped when fewer than 2 devices are
available so the file is safe to run locally without the flag.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from blackjax.adaptation.laps import laps as run_laps
from blackjax.diagnostics import splitR
from blackjax.eca import ensemble_execute_fn, run_eca


class ECAMultiDeviceTest(absltest.TestCase):
    def setUp(self):
        super().setUp()
        if jax.device_count() < 2:
            self.skipTest(f"Requires >=2 devices, got {jax.device_count()}.")
        self.mesh = Mesh(jax.devices()[:2], "chains")

    def test_args_as_sharded_array_does_not_raise(self):
        """Regression test for blackjax-devs/blackjax#932.

        Mirrors the exact call pattern in laps_burn_in.py: a first
        ensemble_execute_fn call produces a sharded equipartition array;
        a sign-flip derives `signs`; that sharded array is then passed as
        `args` to a second call.  On main before the fix this raised
        NotImplementedError on >1 devices because args was captured in the
        shard_map closure instead of being passed as a tracked argument.
        """
        num_chains = 4

        def first_step(key, x, args):
            del args
            return x + 1.0, None

        rng_key = jax.random.PRNGKey(0)
        key1, key2 = jax.random.split(rng_key)

        initial_state, equipartition = ensemble_execute_fn(
            first_step,
            key1,
            num_chains,
            self.mesh,
            summary_statistics_fn=lambda y: jnp.mean(y),
        )

        # Without args and x, every chain starts from zero.
        np.testing.assert_allclose(initial_state, jnp.ones(num_chains))
        np.testing.assert_allclose(equipartition, 1.0)

        # Derive signs from equipartition output, mirroring laps_burn_in.py.
        signs = jnp.where(equipartition < 2.0, jnp.array(-1.0), jnp.array(1.0))

        # signs must be a NamedSharding array — that is the trigger for #932.
        self.assertIsInstance(signs, jax.Array)
        self.assertIsInstance(signs.sharding, NamedSharding)

        def second_step(key, x, args):
            return x * args, None

        final_state, _ = ensemble_execute_fn(
            second_step,
            key2,
            num_chains,
            self.mesh,
            x=initial_state,
            args=signs,
        )

        np.testing.assert_allclose(final_state, -jnp.ones(num_chains))

    def test_laps_end_to_end_two_devices(self):
        """Regression: laps() must complete on a 2-device mesh without the #932 crash,
        also with superchains and the information of all chains.

        The bug path: laps_burn_in passes a sharded `signs` array as `args` to a
        second ensemble_execute_fn call.  Before the fix that raised NotImplementedError.
        """

        def logdensity(x):
            return -0.5 * jnp.sum(x**2)

        _, _, _, final_state = run_laps(
            logdensity_fn=logdensity,
            sample_init=lambda key: jax.random.normal(key, shape=(2,)),
            ndims=2,
            num_steps1=20,
            num_steps2=20,
            num_chains=4,  # 4 chains across 2 devices → 2 per device
            mesh=self.mesh,
            rng_key=jax.random.key(0),
            early_stop=False,
            diagonal_preconditioning=True,
            integrator_coefficients=None,
            steps_per_sample=5,
            r_end=0.5,
            diagnostics=False,
            superchain_size=2,
            all_chains_info=lambda x: x,
        )

        self.assertEqual(final_state.position.shape, (4, 2))
        self.assertTrue(jnp.all(jnp.isfinite(final_state.position)))

    def test_run_eca_early_stop(self):
        """The loop ends when while_cond is false, and the history is cut there."""

        class Adaptation:
            initial_state = 0.0

            def __init__(self, limit):
                self.limit = limit

            def summary_statistics_fn(self, state, info, key):
                del info, key
                return state

            def update(self, adaptation_state, mean):
                return adaptation_state + 1.0, {"mean": mean}

            def while_cond(self, info, counter):
                del counter
                return info["mean"] < self.limit

        def kernel(key, state, adaptation_state):
            del key, adaptation_state
            return state + 1.0, None

        num_chains = 4
        start = jax.device_put(
            jnp.arange(num_chains, dtype=float),  # the mean is 1.5
            NamedSharding(self.mesh, PartitionSpec("chains")),
        )
        # With the limit 2.5 the condition is false after the first step already.
        for limit, early_stop, num_steps in (
            (4.5, True, 3),
            (2.5, True, 1),
            (4.5, False, 5),
        ):
            state, adaptation_state, history = run_eca(
                jax.random.key(20270101),
                start,
                kernel,
                Adaptation(limit),
                num_steps=5,
                num_chains=num_chains,
                mesh=self.mesh,
                early_stop=early_stop,
            )
            np.testing.assert_allclose(state, np.arange(num_chains) + num_steps)
            self.assertEqual(float(adaptation_state), num_steps)
            np.testing.assert_allclose(
                history["mean"], 1.5 + np.arange(1, num_steps + 1)
            )

    def test_run_eca_stores_values_of_all_chains(self):
        """Superchains and ``all_chains_info`` need the chains of every device."""

        class State(NamedTuple):
            position: jax.Array

        class Adaptation:
            initial_state = 0.0

            def summary_statistics_fn(self, state, info, key):
                del info, key
                return state.position

            def update(self, adaptation_state, mean):
                return adaptation_state, {"mean": mean}

        def kernel(key, state, adaptation_state):
            del adaptation_state
            return State(state.position + jax.random.normal(key, (2,))), None

        num_chains, num_steps = 8, 3
        for num_devices in (1, 2):
            with self.subTest(num_devices=num_devices):
                mesh = Mesh(jax.devices()[:num_devices], "chains")
                start = jax.device_put(
                    jnp.zeros((num_chains, 2)),
                    NamedSharding(mesh, PartitionSpec("chains")),
                )
                state, _, history = run_eca(
                    jax.random.key(0),
                    State(start),
                    kernel,
                    Adaptation(),
                    num_steps=num_steps,
                    num_chains=num_chains,
                    mesh=mesh,
                    superchain_size=2,
                    all_chains_info=lambda x: 2 * x,
                )
                positions = history["all_chains_info"] / 2
                self.assertEqual(positions.shape, (num_steps, num_chains, 2))
                np.testing.assert_allclose(positions[-1], state.position)
                np.testing.assert_allclose(
                    positions.mean(axis=1), history["mean"], rtol=1e-4, atol=1e-5
                )
                excess = splitR(np.asarray(state.position), num_chains, 2) ** 2 - 1
                np.testing.assert_allclose(
                    [history["R_avg"][-1], history["R_max"][-1]],
                    [excess.mean(), excess.max()],
                    rtol=1e-4,
                )

    def test_chains_of_a_superchain_share_their_key(self):
        """Legacy keys carry a trailing axis that must not be repeated."""
        for make_key in (jax.random.key, jax.random.PRNGKey):
            with self.subTest(make_key.__name__):
                draws, _ = ensemble_execute_fn(
                    lambda key, x, args: (jax.random.normal(key), None),
                    make_key(0),
                    num_chains=8,
                    mesh=self.mesh,
                    superchain_size=2,
                )
                np.testing.assert_array_equal(draws[::2], draws[1::2])
                self.assertLen(np.unique(draws), 4)


if __name__ == "__main__":
    absltest.main()
