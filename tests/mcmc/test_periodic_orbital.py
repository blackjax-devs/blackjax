"""Tests for the periodic orbital kernel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import blackjax

PERIOD = 10


def _run(logdensity_fn, num_steps):
    algorithm = blackjax.orbital_hmc(
        logdensity_fn,
        step_size=0.3,
        inverse_mass_matrix=jnp.ones(2),
        period=PERIOD,
    )

    def one_step(state, key):
        state, _ = algorithm.step(key, state)
        return state, (state.positions, state.weights)

    keys = jax.random.split(jax.random.key(0), num_steps)
    return jax.lax.scan(one_step, algorithm.init(jnp.ones(2)), keys)[1]


def _standard_normal(x):
    return -0.5 * jnp.sum(x**2)


@pytest.mark.parametrize("log_constant", [-1024.0, 1024.0])
def test_weights_do_not_depend_on_normalizing_constant(log_constant):
    """exp(logdensity) under/overflows here, but the normalized weights must not."""
    _, expected = _run(_standard_normal, 1)
    _, weights = _run(lambda x: _standard_normal(x) + log_constant, 1)

    np.testing.assert_allclose(weights, expected, rtol=1e-3)
    np.testing.assert_allclose(jnp.sum(weights), 1.0, rtol=1e-5)


def test_samples_target_with_small_density():
    positions, weights = _run(lambda x: _standard_normal(x) - 1024.0, 10_000)

    mean = jnp.einsum("ij,ijk->k", weights, positions) / len(weights)
    second_moment = jnp.einsum("ij,ijk->k", weights, positions**2) / len(weights)
    np.testing.assert_allclose(mean, 0.0, atol=0.06)
    np.testing.assert_allclose(second_moment, 1.0, atol=0.08)
