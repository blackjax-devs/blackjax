"""Invariants every public MCMC kernel must satisfy, checked across the registry.

One regression test per kernel only finds the bug class where someone
already looked. These tests state each invariant once for all kernels.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.fixtures import (
    MCMC_ALGORITHMS,
    MCMC_DIM,
    MCMC_NEEDS_RNG_KEY,
    make_mcmc_algorithm,
    std_normal_logdensity,
)


def _init(name, logdensity_fn=std_normal_logdensity, dtype=None):
    """An algorithm and its initial state, from a fixed key and start."""
    algorithm = make_mcmc_algorithm(name, logdensity_fn, dtype)
    position = jnp.ones(MCMC_DIM, dtype=dtype)
    if name in MCMC_NEEDS_RNG_KEY:
        return algorithm, algorithm.init(position, jax.random.key(1))
    return algorithm, algorithm.init(position)


def _run(name, logdensity_fn=std_normal_logdensity, dtype=None):
    """Positions visited by ten steps of the algorithm."""
    algorithm, state = _init(name, logdensity_fn, dtype)

    def one_step(state, key):
        state, _ = algorithm.step(key, state)
        return state, state.position

    return jax.lax.scan(one_step, state, jax.random.split(jax.random.key(0), 10))[1]


@pytest.mark.parametrize("name", MCMC_ALGORITHMS)
class TestMCMCNumericalInvariants:
    def test_chain_ignores_normalizing_constant(self, name):
        """``exp(logdensity)`` under/overflows here; the chain must not notice."""

        @jax.jit
        def run(log_constant):
            return _run(name, lambda x: std_normal_logdensity(x) + log_constant)

        expected = run(0.0)
        for log_constant in (-1e3, 1e3):
            np.testing.assert_allclose(
                run(log_constant),
                expected,
                rtol=1e-2,
                atol=1e-2,
                err_msg=f"{name}, log_constant={log_constant}",
            )

    def test_step_computes_no_nan(self, name):
        """Catches NaN that a later ``jnp.where`` masks (and whose gradient leaks).

        The steps stay un-jitted: ``debug_nans`` only checks the outputs of a
        compiled function, so it would miss a masked NaN inside a jitted step.
        """
        with jax.debug_nans(True):
            algorithm, state = _init(name)
            for key in jax.random.split(jax.random.key(0), 3):
                state, _ = algorithm.step(key, state)
                assert jnp.all(jnp.isfinite(state.position))

    def test_step_keeps_position_dtype(self, name):
        """A float32 chain stays float32 when x64 is enabled."""
        with jax.enable_x64():
            positions = jax.eval_shape(lambda: _run(name, dtype=jnp.float32))
        assert positions.dtype == jnp.float32
