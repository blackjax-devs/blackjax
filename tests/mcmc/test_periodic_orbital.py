"""Tests for the periodic orbital kernel."""

import jax
import jax.numpy as jnp
import numpy as np

import blackjax

PERIOD = 10


def _run(log_constant, num_steps):
    """Orbits for a standard normal target with a shifted log density."""
    algorithm = blackjax.orbital_hmc(
        lambda x: -0.5 * jnp.sum(x**2) + log_constant,
        step_size=0.3,
        inverse_mass_matrix=jnp.ones(2),
        period=PERIOD,
    )

    def one_step(state, key):
        state, _ = algorithm.step(key, state)
        return state, (state.positions, state.weights)

    keys = jax.random.split(jax.random.key(0), num_steps)
    return jax.lax.scan(one_step, algorithm.init(jnp.ones(2)), keys)[1]


def test_weights_do_not_depend_on_normalizing_constant():
    """exp(logdensity) under/overflows here, but the normalized weights must not."""
    run = jax.jit(lambda log_constant: _run(log_constant, 1)[1])
    expected = run(0.0)
    for log_constant in (-1024.0, 1024.0):
        weights = run(log_constant)
        msg = f"log_constant={log_constant}"
        np.testing.assert_allclose(weights, expected, rtol=1e-3, err_msg=msg)
        np.testing.assert_allclose(jnp.sum(weights), 1.0, rtol=1e-5, err_msg=msg)


def test_samples_target_with_small_density():
    positions, weights = _run(-1024.0, 10_000)

    mean = jnp.einsum("ij,ijk->k", weights, positions) / len(weights)
    second_moment = jnp.einsum("ij,ijk->k", weights, positions**2) / len(weights)
    np.testing.assert_allclose(mean, 0.0, atol=0.06)
    np.testing.assert_allclose(second_moment, 1.0, atol=0.08)
