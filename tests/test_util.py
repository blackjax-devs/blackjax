from functools import partial

import chex
import numpy as np
from absl.testing import absltest, parameterized
from jax import jit, tree
from jax import numpy as jnp
from jax import random as jr

import blackjax
from blackjax.base import SamplingAlgorithm
from blackjax.diagnostics import psis_weights
from blackjax.mcmc.integrators import isokinetic_mclachlan
from blackjax.util import (
    generate_gaussian_noise,
    run_inference_algorithm,
    store_only_expectation_values,
    thin_algorithm,
    thin_kernel,
)
from tests.fixtures import std_normal_logdensity


def _noisy_step(rng_key, state, scale=1.0, *, shift=0.0):
    """A cheap kernel whose state depends on every key, in order."""
    noise = jr.normal(rng_key, state.shape)
    return 0.5 * state + scale * noise + shift, {"noise": noise}


def _noisy_init(position, rng_key=None):
    """Random too, so that the tests see which key it receives."""
    return position + jr.normal(rng_key, position.shape)


_NOISY_ALGORITHM = SamplingAlgorithm(_noisy_init, _noisy_step)


def _loop(rng_key, state, num_steps, step=_noisy_step):
    """Reference for a scan of ``step``: the states and the noise of every step."""
    states, noise = [], []
    for key in jr.split(rng_key, num_steps):
        state, info = step(key, state)
        states.append(state)
        noise.append(info["noise"])
    return jnp.stack(states), jnp.stack(noise)


class RunInferenceAlgorithmTest(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = jr.key(42)
        self.position = jnp.array([1.0, -1.0])

    def test_initial_state(self):
        """The run scans over split keys and stacks what ``transform`` returns."""
        final_state, history = run_inference_algorithm(
            self.key,
            _NOISY_ALGORITHM,
            num_steps=4,
            initial_state=self.position,
            transform=lambda state, info: (2 * state, info["noise"]),
        )
        states, noise = _loop(self.key, self.position, 4)
        np.testing.assert_allclose(final_state, states[-1], rtol=1e-6)
        chex.assert_trees_all_close(history, (2 * states, noise), rtol=1e-6)

    def test_initial_position(self):
        """A position goes through ``init`` with its own key."""
        run_key, init_key = jr.split(self.key)
        expected = run_inference_algorithm(
            run_key,
            _NOISY_ALGORITHM,
            num_steps=2,
            initial_state=_NOISY_ALGORITHM.init(self.position, init_key),
        )
        actual = run_inference_algorithm(
            self.key, _NOISY_ALGORITHM, num_steps=2, initial_position=self.position
        )
        chex.assert_trees_all_close(actual, expected, rtol=1e-6)

    def test_needs_exactly_one_starting_point(self):
        run = partial(run_inference_algorithm, self.key, _NOISY_ALGORITHM, 1)
        with self.assertRaisesRegex(ValueError, "Either"):
            run()
        with self.assertRaisesRegex(ValueError, "Only one"):
            run(initial_state=self.position, initial_position=self.position)

    def test_streaming(self):
        """The streamed average of a run is the average of its states."""
        streaming, transform = store_only_expectation_values(
            _NOISY_ALGORITHM,
            state_transform=lambda x: x**2,
            incremental_value_transform=lambda x: 3 * x,
        )
        _, (averages, info) = run_inference_algorithm(
            self.key,
            streaming,
            num_steps=4,
            initial_state=streaming.init(self.position),
            transform=transform,
        )
        states, noise = _loop(self.key, self.position, 4)
        expected = 3 * jnp.cumsum(states**2, axis=0) / jnp.arange(1, 5)[:, None]
        np.testing.assert_allclose(averages, expected, rtol=1e-5)
        np.testing.assert_allclose(info["noise"], noise, rtol=1e-6)

    @parameterized.product(burn_in=[0, 1, 3, 5], initial_value=[0.0, 3.0])
    def test_streaming_with_burn_in(self, burn_in, initial_value):
        algorithm = SamplingAlgorithm(
            lambda value: value, lambda key, value: (value + 1, None)
        )
        streaming, transform = store_only_expectation_values(
            algorithm,
            state_transform=lambda value: {"value": value, "square": value**2},
            burn_in=burn_in,
        )
        state = streaming.init(jnp.array(initial_value))
        step = jit(streaming.step)
        for index in range(1, 7):
            state, info = step(jr.fold_in(self.key, index), state)
            average, _ = transform(state, info)
            kept = initial_value + np.arange(burn_in + 1, index + 1, dtype=float)
            expected = {
                "value": kept.mean() if kept.size else 0.0,
                "square": (kept**2).mean() if kept.size else 0.0,
            }
            chex.assert_trees_all_close(average, expected, rtol=1e-6, atol=1e-6)


class ThinningTest(chex.TestCase):
    """A thinned step is ``thinning`` steps with split keys, and one state."""

    def setUp(self):
        super().setUp()
        self.key = jr.key(42)
        self.state = jnp.array([1.0, -1.0])

    def test_thin_algorithm(self):
        thinned = thin_algorithm(
            _NOISY_ALGORITHM, thinning=3, info_transform=lambda info: info["noise"] * 2
        )
        self.assertIs(thinned.init, _NOISY_ALGORITHM.init)
        state, info = jit(thinned.step)(self.key, self.state)
        states, noise = _loop(self.key, self.state, 3)
        np.testing.assert_allclose(state, states[-1], rtol=1e-6)
        np.testing.assert_allclose(info, 2 * noise, rtol=1e-6)

    def test_thin_kernel(self):
        """Extra arguments reach the kernel at every step."""
        thinned = thin_kernel(
            _noisy_step, thinning=3, info_transform=lambda info: info["noise"] * 2
        )
        state, info = jit(thinned)(self.key, self.state, 0.3, shift=0.7)
        step = partial(_noisy_step, scale=0.3, shift=0.7)
        states, noise = _loop(self.key, self.state, 3, step)
        np.testing.assert_allclose(state, states[-1], rtol=1e-6)
        np.testing.assert_allclose(info, 2 * noise, rtol=1e-6)

    def test_thin_kernel_in_mclmc_tuning(self):
        """The MCLMC tuner accepts a thinned kernel with aggregated info."""
        init_key, tune_key = jr.split(self.key)
        state = blackjax.mcmc.mclmc.init(self.state, std_normal_logdensity, init_key)
        kernel = thin_kernel(
            blackjax.mcmc.mclmc.build_kernel(integrator=isokinetic_mclachlan),
            thinning=4,
            info_transform=lambda info: tree.map(lambda x: (x**2).mean() ** 0.5, info),
        )
        _, config, _ = blackjax.mclmc_find_L_and_step_size(
            mclmc_kernel=kernel,
            logdensity_fn=std_normal_logdensity,
            num_steps=100,
            state=state,
            rng_key=tune_key,
        )
        chex.assert_tree_all_finite(config)
        assert config.L > 0 and config.step_size > 0


class PSISWeightsTest(chex.TestCase):
    """Tests for the pure-JAX psis_weights utility."""

    def setUp(self):
        super().setUp()
        # Multiples of 2**-10, so that shifting them is exact.
        self.log_ratios = jnp.round(jr.normal(jr.key(5), (1000,)) * 1024) / 1024
        self.psis_weights = jit(psis_weights)

    def test_weights_are_normalized_and_shift_invariant(self):
        """The weights sum to 1, whatever the normalizing constant of the ratios."""
        log_w, k = self.psis_weights(self.log_ratios)
        self.assertEqual(log_w.shape, self.log_ratios.shape)
        self.assertEqual(k.shape, ())
        np.testing.assert_allclose(jnp.exp(log_w).sum(), 1.0, atol=1e-5)

        # exp(128) overflows in float32.
        shifted_log_w, shifted_k = self.psis_weights(self.log_ratios + 128.0)
        np.testing.assert_allclose(shifted_log_w, log_w, atol=1e-5)
        np.testing.assert_allclose(shifted_k, k, atol=1e-5)

    def test_uniform_ratios_give_uniform_weights(self):
        """When p == q (all log-ratios zero) weights should be uniform."""
        log_w, k = self.psis_weights(jnp.zeros(1000))
        self.assertEqual(k, 0.0)
        np.testing.assert_allclose(log_w, np.full(1000, -np.log(1000)), atol=1e-5)

    def test_pareto_k_orders_tails(self):
        """k is at most 0.5 for near-uniform ratios and positive for a Pareto tail."""
        _, k_light = self.psis_weights(0.1 * self.log_ratios)
        self.assertLessEqual(float(k_light), 0.5)

        u = jr.uniform(jr.key(4), (1000,), minval=1e-4, maxval=1.0)
        # log-Pareto(alpha=2), true tail index k=0.5
        _, k_heavy = self.psis_weights(jnp.log(u ** (-0.5)))
        self.assertGreater(float(k_heavy), 0.0)

    def test_too_few_samples_returns_inf_k(self):
        """k=inf signals that the tail is too small for a reliable GPD fit."""
        # n=20 gives M = min(max(int(3*sqrt(20)),5), 4) = 4 < 5 → degenerate.
        log_ratios = jr.normal(jr.key(7), (20,))
        _, k = psis_weights(log_ratios)
        self.assertTrue(jnp.isinf(k))

    def test_r_eff_increases_tail_size(self):
        """A smaller r_eff fits a larger tail, so more weights are smoothed."""
        # Heavy enough for k >= 1/3, below which the weights are not smoothed.
        log_ratios = 4.0 * self.log_ratios
        raw = log_ratios - jnp.max(log_ratios)
        num_smoothed = []
        for r_eff in (1.0, 0.25):
            log_w, k = jit(partial(psis_weights, r_eff=r_eff))(log_ratios)
            self.assertGreater(float(k), 1 / 3)
            # Smoothing replaces the tail by quantiles above the threshold.
            steps = jnp.diff(log_w[jnp.argsort(raw)])
            assert jnp.all(steps > -1e-4), "smoothing changed the order of the weights"
            # The unsmoothed weights keep their ratios to one another.
            offset = log_w - raw
            changed = jnp.abs(offset - jnp.median(offset)) > 1e-3
            num_smoothed.append(int(changed.sum()))
        # The tail holds 3 * sqrt(n / r_eff) weights: 94 and 189.
        self.assertLessEqual(num_smoothed[0], 94)
        self.assertGreater(num_smoothed[1], 94)


class GaussianNoiseDtypeTest(chex.TestCase):
    """The noise must keep the dtype of the position it is drawn for."""

    @parameterized.parameters(jnp.float16, jnp.bfloat16)
    def test_noise_keeps_position_dtype(self, dtype):
        position = {"a": jnp.ones(3, dtype), "b": jnp.zeros((), dtype)}
        noise = generate_gaussian_noise(jr.key(0), position)
        for leaf in tree.leaves(noise):
            self.assertEqual(leaf.dtype, dtype)

    @parameterized.parameters(jnp.float16, jnp.bfloat16)
    def test_mala_step_keeps_position_dtype(self, dtype):
        mala = blackjax.mala(lambda x: -0.5 * jnp.sum(x**2), 0.1)
        state = mala.init(jnp.ones(3, dtype))
        new_state, _ = jit(mala.step)(jr.key(1), state)
        self.assertEqual(new_state.position.dtype, dtype)


if __name__ == "__main__":
    absltest.main()
