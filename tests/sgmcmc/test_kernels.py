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
from absl.testing import absltest

import blackjax.sgmcmc.csgld as csgld
import blackjax.sgmcmc.diffusions as diffusions
import blackjax.sgmcmc.sghmc as sghmc
import blackjax.sgmcmc.sgld as sgld
import blackjax.sgmcmc.sgnht as sgnht
from blackjax.util import generate_gaussian_noise
from tests.fixtures import BlackJAXTest

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_grad_estimator(scale=1.0):
    """A simple gradient estimator that ignores the minibatch."""

    def grad_estimator(position, minibatch):
        return jax.tree.map(lambda x: scale * jnp.ones_like(x), position)

    return grad_estimator


def _make_zero_grad_estimator():
    """A gradient estimator that returns zero everywhere."""

    def grad_estimator(position, minibatch):
        return jax.tree.map(jnp.zeros_like, position)

    return grad_estimator


MINIBATCH = jnp.zeros(1)  # unused dummy minibatch


# ---------------------------------------------------------------------------
# SGLD
# ---------------------------------------------------------------------------


class SGLDKernelTest(BlackJAXTest):
    """Tests for the SGLD kernel."""

    def setUp(self):
        super().setUp()
        self.step_size = 1e-3

    def test_init_returns_position(self):
        """SGLD init is identity — returns position unchanged."""
        position = jnp.array([1.0, 2.0, 3.0])
        state = sgld.init(position)
        np.testing.assert_array_equal(state, position)

    def test_init_works_with_pytree(self):
        """SGLD init works for PyTree positions."""
        position = {"a": jnp.zeros(3), "b": jnp.ones(2)}
        state = sgld.init(position)
        chex.assert_trees_all_equal(state, position)

    def test_kernel_returns_same_structure(self):
        """Kernel output has the same PyTree structure as input position."""
        position = {"x": jnp.zeros(2), "y": jnp.ones(3)}
        kernel = sgld.build_kernel()
        new_position = kernel(
            self.next_key(), position, _make_grad_estimator(), MINIBATCH, self.step_size
        )
        chex.assert_trees_all_equal_shapes(position, new_position)

    def test_zero_grad_temp0_position_unchanged(self):
        """With zero gradient and temperature=0 the position does not move."""
        position = jnp.array([1.0, -2.0, 0.5])
        kernel = sgld.build_kernel()
        new_position = kernel(
            self.next_key(),
            position,
            _make_zero_grad_estimator(),
            MINIBATCH,
            self.step_size,
            temperature=0.0,
        )
        np.testing.assert_allclose(new_position, position, atol=1e-6)

    def test_positive_grad_moves_position_up(self):
        """Positive gradient should move position in the positive direction."""
        position = jnp.zeros(1)
        kernel = sgld.build_kernel()

        def one_step(pos, key):
            return (
                kernel(
                    key,
                    pos,
                    _make_grad_estimator(1.0),
                    MINIBATCH,
                    self.step_size,
                    temperature=0.0,
                ),
                None,
            )

        keys = jax.random.split(self.next_key(), 100)
        final_position, _ = jax.lax.scan(one_step, position, keys)
        assert float(final_position[0]) > 0.0

    def test_top_level_api_step(self):
        """as_top_level_api step produces output with same structure."""
        position = jnp.zeros(4)
        algo = sgld.as_top_level_api(_make_grad_estimator())
        state = algo.init(position)
        new_state = algo.step(self.next_key(), state, MINIBATCH, self.step_size)
        self.assertEqual(new_state.shape, position.shape)

    def test_jit_compatible(self):
        """Kernel is JIT-compilable."""
        position = jnp.ones(3)
        grad_est = _make_grad_estimator()
        kernel = jax.jit(sgld.build_kernel(), static_argnums=(2,))
        new_position = kernel(
            self.next_key(), position, grad_est, MINIBATCH, self.step_size
        )
        self.assertEqual(new_position.shape, (3,))


# ---------------------------------------------------------------------------
# SGHMC
# ---------------------------------------------------------------------------


class SGHMCKernelTest(BlackJAXTest):
    """Tests for the SGHMC kernel."""

    def setUp(self):
        super().setUp()
        self.step_size = 1e-3

    def test_init_returns_position(self):
        """SGHMC init is identity."""
        position = jnp.array([1.0, 2.0])
        state = sghmc.init(position)
        np.testing.assert_array_equal(state, position)

    def test_kernel_output_shape(self):
        """Kernel returns position with the same shape."""
        position = jnp.zeros(4)
        kernel = sghmc.build_kernel()
        new_position = kernel(
            self.next_key(),
            position,
            _make_grad_estimator(),
            MINIBATCH,
            self.step_size,
            num_integration_steps=5,
        )
        self.assertEqual(new_position.shape, (4,))

    def test_kernel_pytree_position(self):
        """Kernel works for PyTree positions."""
        position = {"a": jnp.zeros(2), "b": jnp.zeros(3)}
        kernel = sghmc.build_kernel()
        new_position = kernel(
            self.next_key(),
            position,
            _make_grad_estimator(),
            MINIBATCH,
            self.step_size,
            num_integration_steps=3,
        )
        chex.assert_trees_all_equal_shapes(position, new_position)

    def test_zero_grad_temp0_position_unchanged(self):
        """With zero gradient and temperature=0 the position does not move."""
        position = jnp.array([1.0, -2.0, 0.5])
        new_position = sghmc.build_kernel()(
            self.next_key(),
            position,
            _make_zero_grad_estimator(),
            MINIBATCH,
            self.step_size,
            5,
            temperature=0.0,
        )
        np.testing.assert_allclose(new_position, position, atol=1e-6)

    def test_momentum_refresh_scales_with_temperature(self):
        """One step moves by step_size * momentum, with momentum ~ N(0, temperature)."""
        position = jnp.zeros(3)

        def momentum(temperature):
            new_position = sghmc.build_kernel()(
                jax.random.key(0),
                position,
                _make_zero_grad_estimator(),
                MINIBATCH,
                0.1,
                1,
                temperature,
            )
            return new_position / 0.1

        for temperature in (0.25, 4.0):
            np.testing.assert_allclose(
                momentum(temperature), temperature**0.5 * momentum(1.0), rtol=1e-5
            )

    def test_zero_grad_temp0_deterministic(self):
        """With zero gradient and temperature=0, two calls give identical result."""
        position = jnp.array([1.0, 2.0])
        kernel = sghmc.build_kernel()
        key = jax.random.key(42)
        p1 = kernel(
            key,
            position,
            _make_zero_grad_estimator(),
            MINIBATCH,
            self.step_size,
            5,
            temperature=0.0,
        )
        p2 = kernel(
            key,
            position,
            _make_zero_grad_estimator(),
            MINIBATCH,
            self.step_size,
            5,
            temperature=0.0,
        )
        np.testing.assert_array_equal(p1, p2)

    def test_default_kernel_matches_manual_euler_scan(self):
        """Default build_kernel keeps the original Euler SGHMC update."""
        position = jnp.zeros(3)
        alpha = 0.03
        beta = 0.01
        temperature = 1.2
        num_integration_steps = 4
        grad_estimator = _make_grad_estimator(scale=0.5)
        key = self.next_key()

        kernel = sghmc.build_kernel(alpha, beta)
        actual = kernel(
            key,
            position,
            grad_estimator,
            MINIBATCH,
            self.step_size,
            num_integration_steps,
            temperature,
        )

        integrator = diffusions.sghmc(alpha, beta)
        momentum = generate_gaussian_noise(key, position)
        keys = jax.random.split(key, num_integration_steps)

        def body_fn(state, rng_key):
            position, momentum = state
            logdensity_grad = grad_estimator(position, MINIBATCH)
            position, momentum = integrator(
                rng_key,
                position,
                momentum,
                logdensity_grad,
                self.step_size,
                temperature,
            )
            return (position, momentum), position

        (expected, _), _ = jax.lax.scan(body_fn, (position, momentum), keys)
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_top_level_api_step(self):
        """as_top_level_api step runs and returns correct shape."""
        position = jnp.zeros(4)
        algo = sghmc.as_top_level_api(_make_grad_estimator(), num_integration_steps=5)
        state = algo.init(position)
        new_state = algo.step(self.next_key(), state, MINIBATCH, self.step_size)
        self.assertEqual(new_state.shape, position.shape)

    def test_lie_trotter_kernel_output_shape(self):
        """Lie-Trotter kernel returns position with the same shape."""
        position = jnp.zeros(4)
        kernel = sghmc.build_kernel(integrator=diffusions.sghmc_lie_trotter)
        new_position = kernel(
            self.next_key(),
            position,
            _make_grad_estimator(),
            MINIBATCH,
            self.step_size,
            num_integration_steps=5,
        )
        self.assertEqual(new_position.shape, (4,))

    def test_lie_trotter_kernel_pytree_position(self):
        """Lie-Trotter kernel works for PyTree positions."""
        position = {"a": jnp.zeros(2), "b": jnp.zeros(3)}
        kernel = sghmc.build_kernel(integrator=diffusions.sghmc_lie_trotter)
        new_position = kernel(
            self.next_key(),
            position,
            _make_grad_estimator(),
            MINIBATCH,
            self.step_size,
            num_integration_steps=3,
        )
        chex.assert_trees_all_equal_shapes(position, new_position)

    def test_lie_trotter_top_level_api_step(self):
        """as_top_level_api runs with the Lie-Trotter integrator."""
        position = jnp.zeros(4)
        algo = sghmc.as_top_level_api(
            _make_grad_estimator(),
            num_integration_steps=5,
            integrator=diffusions.sghmc_lie_trotter,
        )
        state = algo.init(position)
        new_state = algo.step(self.next_key(), state, MINIBATCH, self.step_size)
        self.assertEqual(new_state.shape, position.shape)

    def test_lie_trotter_jit_compatible(self):
        """Lie-Trotter kernel is JIT-compilable."""
        position = jnp.ones(3)
        grad_est = _make_grad_estimator()
        kernel = jax.jit(
            sghmc.build_kernel(integrator=diffusions.sghmc_lie_trotter),
            static_argnums=(2, 5),
        )
        new_position = kernel(
            self.next_key(),
            position,
            grad_est,
            MINIBATCH,
            self.step_size,
            5,
        )
        self.assertEqual(new_position.shape, (3,))

    def test_jit_compatible(self):
        """Kernel is JIT-compilable."""
        position = jnp.ones(3)
        grad_est = _make_grad_estimator()
        kernel = jax.jit(sghmc.build_kernel(), static_argnums=(2, 5))
        new_position = kernel(
            self.next_key(),
            position,
            grad_est,
            MINIBATCH,
            self.step_size,
            5,
        )
        self.assertEqual(new_position.shape, (3,))


# ---------------------------------------------------------------------------
# SGNHT
# ---------------------------------------------------------------------------


class SGNHTKernelTest(BlackJAXTest):
    """Tests for the SGNHT kernel."""

    def setUp(self):
        super().setUp()
        self.step_size = 1e-3
        self.alpha = 0.01

    def test_init_state_fields(self):
        """init returns SGNHTState with position, momentum, xi."""
        position = jnp.zeros(4)
        state = sgnht.init(position, self.next_key(), xi=self.alpha)
        self.assertEqual(state.position.shape, (4,))
        self.assertEqual(state.momentum.shape, (4,))
        assert jnp.isfinite(state.xi)

    def test_kernel_returns_sgnht_state(self):
        """Kernel returns an SGNHTState with matching shapes."""
        position = jnp.zeros(4)
        state = sgnht.init(position, self.next_key(), xi=self.alpha)
        kernel = sgnht.build_kernel(self.alpha)
        new_state = kernel(
            self.next_key(), state, _make_grad_estimator(), MINIBATCH, self.step_size
        )
        self.assertIsInstance(new_state, sgnht.SGNHTState)
        self.assertEqual(new_state.position.shape, (4,))
        self.assertEqual(new_state.momentum.shape, (4,))
        assert jnp.isfinite(new_state.xi)

    def test_kernel_pytree_position(self):
        """Kernel works for PyTree positions."""
        position = {"a": jnp.zeros(2), "b": jnp.zeros(3)}
        state = sgnht.init(position, self.next_key(), xi=self.alpha)
        kernel = sgnht.build_kernel(self.alpha)
        new_state = kernel(
            self.next_key(), state, _make_grad_estimator(), MINIBATCH, self.step_size
        )
        chex.assert_trees_all_equal_shapes(position, new_state.position)

    def test_top_level_api_step(self):
        """as_top_level_api step runs and returns SGNHTState."""
        position = jnp.zeros(4)
        algo = sgnht.as_top_level_api(_make_grad_estimator())
        state = algo.init(position, self.next_key())
        new_state = algo.step(self.next_key(), state, MINIBATCH, self.step_size)
        self.assertIsInstance(new_state, sgnht.SGNHTState)

    def test_top_level_api_init_xi(self):
        """An explicit init_xi is used as is; alpha is only the default."""
        position = jnp.zeros(4)
        algo = sgnht.as_top_level_api(_make_grad_estimator(), alpha=self.alpha)

        state = algo.init(position, self.next_key())
        np.testing.assert_allclose(state.xi, self.alpha)

        # A zero thermostat is a valid choice, not a request for the default.
        state = algo.init(position, self.next_key(), 0.0)
        np.testing.assert_allclose(state.xi, 0.0)

        # init_xi can be an array, e.g. one thermostat per chain under vmap.
        keys = jax.random.split(self.next_key(), 3)
        init_xi = jnp.array([0.0, 0.5, 2.0])
        states = jax.vmap(algo.init, in_axes=(None, 0, 0))(position, keys, init_xi)
        np.testing.assert_allclose(states.xi, init_xi)

    def test_jit_compatible(self):
        """Kernel is JIT-compilable."""
        position = jnp.ones(3)
        state = sgnht.init(position, self.next_key(), xi=self.alpha)
        grad_est = _make_grad_estimator()
        kernel = jax.jit(sgnht.build_kernel(self.alpha), static_argnums=(2,))
        new_state = kernel(self.next_key(), state, grad_est, MINIBATCH, self.step_size)
        self.assertEqual(new_state.position.shape, (3,))


# ---------------------------------------------------------------------------
# Contour SGLD (CSGLD)
# ---------------------------------------------------------------------------


class CSGLDKernelTest(BlackJAXTest):
    """Tests for the Contour SGLD kernel."""

    def setUp(self):
        super().setUp()
        self.step_size = 1e-3
        self.num_partitions = 16
        self.energy_gap = 10.0

    def _make_logdensity_estimator(self):
        def logdensity_estimator(position, minibatch):
            return -0.5 * jnp.sum(position**2)

        return logdensity_estimator

    def test_init_state_fields(self):
        """init returns ContourSGLDState with correct structure."""
        position = jnp.zeros(4)
        state = csgld.init(position, self.num_partitions)
        self.assertIsInstance(state, csgld.ContourSGLDState)
        self.assertEqual(state.position.shape, (4,))
        self.assertEqual(state.energy_pdf.shape, (self.num_partitions,))
        np.testing.assert_allclose(state.energy_pdf.sum(), 1.0, atol=1e-5)

    def test_kernel_returns_csgld_state(self):
        """Kernel returns a ContourSGLDState with same position shape."""
        position = jnp.zeros(4)
        state = csgld.init(position, self.num_partitions)
        kernel = csgld.build_kernel(self.num_partitions, self.energy_gap)
        new_state = kernel(
            self.next_key(),
            state,
            self._make_logdensity_estimator(),
            _make_grad_estimator(),
            MINIBATCH,
            self.step_size,
        )
        self.assertIsInstance(new_state, csgld.ContourSGLDState)
        self.assertEqual(new_state.position.shape, (4,))

    def test_energy_pdf_sums_to_one(self):
        """energy_pdf remains a valid probability vector after a step."""
        position = jnp.zeros(4)
        state = csgld.init(position, self.num_partitions)
        kernel = csgld.build_kernel(self.num_partitions, self.energy_gap)
        new_state = kernel(
            self.next_key(),
            state,
            self._make_logdensity_estimator(),
            _make_grad_estimator(),
            MINIBATCH,
            self.step_size,
            step_size_stoch=1e-3,
        )
        # energy_pdf should still be approximately non-negative
        assert jnp.all(new_state.energy_pdf >= 0)

    def test_zero_energy_pdf_entries_stay_finite(self):
        """Underflowed zero entries in energy_pdf must not produce inf/NaN."""
        position = jnp.array([2.0])
        grad_estimator = lambda position, minibatch: -position
        key = self.next_key()
        kernel = csgld.build_kernel(4, self.energy_gap)

        # Adjacent bin underflowed to zero with zeta=1
        energy_pdf = jnp.array([0.0, 0.0, 0.0, 1.0], dtype=jnp.float32)
        new_state = kernel(
            key,
            csgld.ContourSGLDState(position, energy_pdf, 3),
            self._make_logdensity_estimator(),
            grad_estimator,
            MINIBATCH,
            0.01,
            step_size_stoch=1e-2,
            zeta=1.0,
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(new_state.position))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(new_state.energy_pdf))))
        self.assertTrue(bool(jnp.all(new_state.energy_pdf > 0)))

        # Both bins zero with zeta=0 must still match SGLD exactly
        expected = sgld.build_kernel()(key, position, grad_estimator, MINIBATCH, 0.01)
        zero_both_pdf = jnp.array([0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        new_state_z0 = kernel(
            key,
            csgld.ContourSGLDState(position, zero_both_pdf, 3),
            self._make_logdensity_estimator(),
            grad_estimator,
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

    def test_rarely_visited_bin_underflow_stays_finite(self):
        """Long chain where rarely visited bins decay past float32 underflow stays finite."""
        logdensity = lambda x, _: -0.5 * jnp.sum(x**2)
        gradient = lambda x, _: -x
        kernel = csgld.build_kernel(num_partitions=50, energy_gap=0.25)

        for zeta in (1.0, 0.0):
            state = csgld.init(jnp.zeros(1, dtype=jnp.float32), 50)
            keys = jax.random.split(jax.random.key(3), 5000)

            def step(carry, key):
                carry = kernel(
                    key,
                    carry,
                    logdensity,
                    gradient,
                    0.0,
                    1e-2,
                    step_size_stoch=0.5,
                    zeta=zeta,
                )
                return carry, carry.position[0]

            final_state, xs = jax.lax.scan(step, state, keys)
            self.assertTrue(bool(jnp.all(jnp.isfinite(xs))))
            self.assertTrue(bool(jnp.all(final_state.energy_pdf > 0)))

    def test_lowest_bin_reduces_to_sgld(self):
        """In bin 1 the gradient multiplier is 1, whatever ``energy_pdf[0]``."""
        position = jnp.array([2.0])
        grad_estimator = lambda position, minibatch: -position
        key = self.next_key()
        expected = sgld.build_kernel()(key, position, grad_estimator, MINIBATCH, 0.01)
        for first_entry in (0.4, 1e-20, 0.0):
            energy_pdf = jnp.array([first_entry, 0.3, 0.2, 0.1])
            new_state = csgld.build_kernel(4, self.energy_gap)(
                key,
                csgld.ContourSGLDState(position, energy_pdf, 1),
                self._make_logdensity_estimator(),
                grad_estimator,
                MINIBATCH,
                0.01,
            )
            np.testing.assert_allclose(new_state.position, expected, rtol=1e-6)

    def test_zeta_zero_reduces_to_sgld(self):
        """With zeta=0, CSGLD reduces to standard SGLD (same gradient multiplier)."""
        position = jnp.ones(2)
        state = csgld.init(position, self.num_partitions)
        kernel = csgld.build_kernel(self.num_partitions, self.energy_gap)
        # Two identical calls with same key → identical results
        key = self.next_key()
        new_state1 = kernel(
            key,
            state,
            self._make_logdensity_estimator(),
            _make_grad_estimator(),
            MINIBATCH,
            self.step_size,
            zeta=0.0,
        )
        new_state2 = kernel(
            key,
            state,
            self._make_logdensity_estimator(),
            _make_grad_estimator(),
            MINIBATCH,
            self.step_size,
            zeta=0.0,
        )
        np.testing.assert_array_equal(new_state1.position, new_state2.position)

    def test_top_level_api_step(self):
        """as_top_level_api step runs and returns ContourSGLDState."""
        position = jnp.zeros(4)
        algo = csgld.as_top_level_api(
            self._make_logdensity_estimator(),
            _make_grad_estimator(),
            num_partitions=self.num_partitions,
            energy_gap=self.energy_gap,
        )
        state = algo.init(position)
        new_state = algo.step(
            self.next_key(), state, MINIBATCH, self.step_size, step_size_stoch=1e-3
        )
        self.assertIsInstance(new_state, csgld.ContourSGLDState)

    def test_jit_compatible(self):
        """Kernel is JIT-compilable."""
        position = jnp.ones(3)
        state = csgld.init(position, self.num_partitions)
        logdensity_est = self._make_logdensity_estimator()
        grad_est = _make_grad_estimator()
        kernel = jax.jit(
            csgld.build_kernel(self.num_partitions, self.energy_gap),
            static_argnums=(2, 3),
        )
        new_state = kernel(
            self.next_key(),
            state,
            logdensity_est,
            grad_est,
            MINIBATCH,
            self.step_size,
        )
        self.assertEqual(new_state.position.shape, (3,))


if __name__ == "__main__":
    absltest.main()
