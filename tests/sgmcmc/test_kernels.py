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
"""Unit tests for SGMCMC kernel modules (SGLD, SGHMC, SGNHT, CSGLD)."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

import blackjax.sgmcmc.csgld as csgld
import blackjax.sgmcmc.diffusions as diffusions
import blackjax.sgmcmc.sghmc as sghmc
import blackjax.sgmcmc.sgld as sgld
import blackjax.sgmcmc.sgnht as sgnht
from tests.fixtures import BlackJAXTest

MINIBATCH = jnp.zeros(1)  # unused dummy minibatch


def _unit_gradient(position, minibatch):
    return jax.tree.map(jnp.ones_like, position)


def _zero_gradient(position, minibatch):
    return jax.tree.map(jnp.zeros_like, position)


def _std_normal_logdensity(position, minibatch):
    return -0.5 * jnp.sum(position**2)


def _std_normal_gradient(position, minibatch):
    return -position


class SGLDKernelTest(BlackJAXTest):
    def test_kernel_is_one_langevin_step(self):
        """The kernel passes the estimated gradient and the temperature on."""
        key, position = self.next_key(), jnp.array([1.0, -2.0, 0.5])
        actual = sgld.build_kernel()(
            key, position, _std_normal_gradient, MINIBATCH, 1e-2, 3.0
        )
        expected = diffusions.overdamped_langevin()(
            key, position, -position, 1e-2, temperature=3.0
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-6)


class SGHMCKernelTest(BlackJAXTest):
    def test_kernel_integrates_the_gradient(self):
        """At zero temperature and friction the trajectory is deterministic.

        The momentum starts at 0 and gains ``step_size`` per step, so after 5 steps
        the position moved by ``step_size**2 * (1 + 2 + 3 + 4 + 5)``.
        """
        position = jnp.array([1.0, -2.0, 0.5])
        new_position = sghmc.build_kernel(alpha=0.0)(
            self.next_key(), position, _unit_gradient, MINIBATCH, 0.1, 5, 0.0
        )
        np.testing.assert_allclose(new_position, position + 0.15, rtol=1e-5)

    def test_long_trajectory_keeps_the_energy(self):
        """A frictionless oscillator keeps its amplitude."""
        position = jnp.array([1.0, -2.0, 0.5])
        new_position = sghmc.build_kernel(alpha=0.0)(
            self.next_key(), position, _std_normal_gradient, MINIBATCH, 0.1, 1000, 0.0
        )
        # Eigenvalues exp(+-i w) of one step, with cos(w) = 1 - step_size**2 / 2.
        w = np.arccos(1 - 0.1**2 / 2)
        expected = np.cos(1000.5 * w) / np.cos(0.5 * w) * position
        np.testing.assert_allclose(new_position, expected, atol=1e-3)

    def test_momentum_refresh_scales_with_temperature(self):
        """One step moves by step_size * momentum, with momentum ~ N(0, temperature)."""
        position = jnp.zeros(1000)

        def momentum(temperature):
            new_position = sghmc.build_kernel()(
                jax.random.key(0),
                position,
                _zero_gradient,
                MINIBATCH,
                0.1,
                1,
                temperature,
            )
            return new_position / 0.1

        # The ratios below hold for a zero momentum too. The standard error is 0.02.
        np.testing.assert_allclose(jnp.std(momentum(1.0)), 1.0, atol=0.1)
        for temperature in (0.25, 4.0):
            np.testing.assert_allclose(
                momentum(temperature), temperature**0.5 * momentum(1.0), rtol=1e-5
            )


class SGNHTKernelTest(BlackJAXTest):
    def test_kernel_is_one_thermostat_step(self):
        """The kernel passes the gradient, alpha, xi and the temperature on."""
        key = self.next_key()
        state = sgnht.init(jnp.array([1.0, -2.0]), self.next_key(), xi=0.7)
        actual = sgnht.build_kernel(0.3)(
            key, state, _std_normal_gradient, MINIBATCH, 1e-2, 3.0
        )
        expected = diffusions.sgnht(0.3)(
            key, state.position, state.momentum, 0.7, -state.position, 1e-2, 3.0
        )
        chex.assert_trees_all_close(tuple(actual), expected, rtol=1e-6)

    def test_top_level_api_init_xi(self):
        """An explicit init_xi is used as is; alpha is only the default."""
        position = jnp.zeros(4)
        algo = sgnht.as_top_level_api(_unit_gradient, alpha=0.01)

        state = algo.init(position, self.next_key())
        np.testing.assert_allclose(state.xi, 0.01)

        # A zero thermostat is a valid choice, not a request for the default.
        state = algo.init(position, self.next_key(), 0.0)
        np.testing.assert_allclose(state.xi, 0.0)

        # init_xi can be an array, e.g. one thermostat per chain under vmap.
        keys = jax.random.split(self.next_key(), 3)
        init_xi = jnp.array([0.0, 0.5, 2.0])
        states = jax.vmap(algo.init, in_axes=(None, 0, 0))(position, keys, init_xi)
        np.testing.assert_allclose(states.xi, init_xi)


class CSGLDKernelTest(BlackJAXTest):
    """Tests for the Contour SGLD kernel."""

    def setUp(self):
        super().setUp()
        self.num_partitions = 16
        self.energy_gap = 10.0

    def test_energy_pdf_update(self):
        """The visited bin gains the mass the others lose, so the total stays 1."""
        state = csgld.init(jnp.full(4, 5.0), self.num_partitions)
        energy_pdf = np.asarray(state.energy_pdf)
        np.testing.assert_allclose(energy_pdf.sum(), 1.0, rtol=1e-6)

        kernel = csgld.build_kernel(self.num_partitions, self.energy_gap)
        # A negligible step keeps the energy at 50, i.e. in bin 50 / 10 + 1.
        new_state = kernel(
            self.next_key(),
            state,
            lambda position, minibatch: -50.0,
            _zero_gradient,
            MINIBATCH,
            1e-12,
            step_size_stoch=0.5,
        )
        self.assertEqual(new_state.energy_idx, 6)
        expected = energy_pdf + 0.5 * energy_pdf[6] * (np.eye(16)[6] - energy_pdf)
        np.testing.assert_allclose(new_state.energy_pdf, expected, rtol=1e-5)
        np.testing.assert_allclose(new_state.energy_pdf.sum(), 1.0, rtol=1e-6)

    def test_zero_energy_pdf_entries_stay_finite(self):
        """Underflowed zero entries in energy_pdf must not produce inf/NaN."""
        position = jnp.array([2.0])
        key = self.next_key()
        kernel = csgld.build_kernel(4, self.energy_gap)

        # Adjacent bin underflowed to zero with zeta=1
        energy_pdf = jnp.array([0.0, 0.0, 0.0, 1.0], dtype=jnp.float32)
        new_state = kernel(
            key,
            csgld.ContourSGLDState(position, energy_pdf, 3),
            _std_normal_logdensity,
            _std_normal_gradient,
            MINIBATCH,
            0.01,
            step_size_stoch=1e-2,
            zeta=1.0,
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(new_state.position))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(new_state.energy_pdf))))
        self.assertTrue(bool(jnp.all(new_state.energy_pdf > 0)))

        # Both bins zero with zeta=0 must still match SGLD exactly
        expected = sgld.build_kernel()(
            key, position, _std_normal_gradient, MINIBATCH, 0.01
        )
        zero_both_pdf = jnp.array([0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        new_state_z0 = kernel(
            key,
            csgld.ContourSGLDState(position, zero_both_pdf, 3),
            _std_normal_logdensity,
            _std_normal_gradient,
            MINIBATCH,
            0.01,
            step_size_stoch=1e-2,
            zeta=0.0,
        )
        np.testing.assert_allclose(new_state_z0.position, expected, rtol=1e-6)

    def test_empty_bin_recovers_when_visited(self):
        """A bin that underflowed to zero grows again while the chain is in it."""
        kernel = csgld.build_kernel(4, energy_gap=1.0)
        # A zero gradient and a negligible step keep the chain in bin 2.
        position = jnp.array([1.8])
        state = csgld.ContourSGLDState(position, jnp.array([0.0, 1.0, 0.0, 0.0]), 2)

        def step(state, key):
            state = kernel(
                key,
                state,
                lambda x, _: -0.5 * jnp.sum(x**2),
                lambda x, _: jnp.zeros_like(x),
                MINIBATCH,
                1e-12,
                step_size_stoch=0.5,
            )
            return state, state.energy_idx

        keys = jax.random.split(self.next_key(), 2000)
        state, visited = jax.lax.scan(step, state, keys)
        np.testing.assert_array_equal(visited, 2)
        self.assertGreater(float(state.energy_pdf[2]), 0.9)

    @parameterized.parameters(
        (jnp.float32, False), (jnp.float32, True), (jnp.float64, True)
    )
    def test_rarely_visited_bin_underflow_stays_finite(self, dtype, use_x64):
        """The chain stays finite when rarely visited bins decay to the floor."""
        logdensity = lambda x, _: -0.5 * jnp.sum(x**2)
        gradient = lambda x, _: -x
        kernel = csgld.build_kernel(num_partitions=50, energy_gap=0.25)

        def run_chain(key, zeta):
            def step(state, key):
                state = kernel(
                    key,
                    state,
                    logdensity,
                    gradient,
                    0.0,
                    1e-2,
                    step_size_stoch=0.5,
                    zeta=zeta,
                )
                return state, state.position[0]

            state = csgld.init(jnp.zeros(1, dtype), 50)
            return jax.lax.scan(step, state, jax.random.split(key, 5000))

        with jax.enable_x64(use_x64):
            keys = jax.random.split(jax.random.key(3), 8)
            for zeta in (1.0, 0.0):
                state, positions = jax.vmap(run_chain, (0, None))(keys, zeta)
                self.assertTrue(np.all(np.isfinite(np.asarray(positions))))
                self.assertTrue(np.all(np.asarray(state.energy_pdf) > 0))

    def test_lowest_bin_reduces_to_sgld(self):
        """In bin 1 the gradient multiplier is 1, whatever ``energy_pdf[0]``."""
        position = jnp.array([2.0])
        key = self.next_key()
        expected = sgld.build_kernel()(
            key, position, _std_normal_gradient, MINIBATCH, 0.01
        )
        for first_entry in (0.4, 1e-20, 0.0):
            energy_pdf = jnp.array([first_entry, 0.3, 0.2, 0.1])
            new_state = csgld.build_kernel(4, self.energy_gap)(
                key,
                csgld.ContourSGLDState(position, energy_pdf, 1),
                _std_normal_logdensity,
                _std_normal_gradient,
                MINIBATCH,
                0.01,
            )
            np.testing.assert_allclose(new_state.position, expected, rtol=1e-6)

    def test_zeta_zero_reduces_to_sgld(self):
        """With zeta=0 the histogram does not bend the gradient; with zeta=1 it does."""
        key, position = self.next_key(), jnp.array([1.0, -2.0])
        # The neighbouring bins 15 and 14 of the initial histogram differ.
        state = csgld.init(position, self.num_partitions)
        kernel = csgld.build_kernel(self.num_partitions, energy_gap=0.1)
        expected = sgld.build_kernel()(
            key, position, _std_normal_gradient, MINIBATCH, 0.01
        )

        def step(zeta):
            return kernel(
                key,
                state,
                _std_normal_logdensity,
                _std_normal_gradient,
                MINIBATCH,
                0.01,
                zeta=zeta,
            ).position

        np.testing.assert_allclose(step(0.0), expected, rtol=1e-6)
        assert np.all(np.abs(step(1.0) - expected) > 1e-3), "zeta has no effect"


class SGMCMCTopLevelAPITest(BlackJAXTest):
    """The kernels leave the structure and dtype of the position unchanged."""

    @parameterized.product(
        name=["sgld", "sghmc", "sgnht", "csgld"],
        dtype_and_x64=[(jnp.float32, True), (jnp.float64, True), (jnp.float16, False)],
    )
    def test_scan_keeps_position_structure_and_dtype(self, name, dtype_and_x64):
        dtype, use_x64 = dtype_and_x64
        logdensity = lambda x, _: (
            -0.5 * sum(jnp.sum(leaf**2) for leaf in jax.tree.leaves(x))
        )
        gradient = lambda x, _: jax.tree.map(jnp.negative, x)

        with jax.enable_x64(use_x64):
            position = {"a": jnp.ones(3, dtype), "b": jnp.ones((), dtype)}
            if name == "csgld":
                algorithm = csgld.as_top_level_api(
                    logdensity, gradient, num_partitions=10, energy_gap=0.5
                )
                step_sizes = (1e-2, 1e-2)
            else:
                module = {"sgld": sgld, "sghmc": sghmc, "sgnht": sgnht}[name]
                algorithm = module.as_top_level_api(gradient)
                step_sizes = (1e-2,)

            def step(state, key):
                return algorithm.step(key, state, MINIBATCH, *step_sizes), None

            init_key, step_key = jax.random.split(jax.random.key(0))
            state = (
                algorithm.init(position, init_key)
                if name == "sgnht"
                else (algorithm.init(position))
            )
            state, _ = jax.lax.scan(step, state, jax.random.split(step_key, 5))

        final_position = state.position if name in ("sgnht", "csgld") else state
        chex.assert_trees_all_equal_shapes_and_dtypes(final_position, position)
        chex.assert_tree_all_finite(final_position)


if __name__ == "__main__":
    absltest.main()
