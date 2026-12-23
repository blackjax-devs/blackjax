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

_NUM_STEPS = 3


def _run(name, logdensity_fn=std_normal_logdensity, dtype=None):
    """Positions visited by ``_NUM_STEPS`` steps from a fixed key and start."""
    algorithm = make_mcmc_algorithm(name, logdensity_fn, dtype)
    init_key, *step_keys = jax.random.split(jax.random.key(0), _NUM_STEPS + 1)
    position = jnp.ones(MCMC_DIM, dtype=dtype)
    if name in MCMC_NEEDS_RNG_KEY:
        state = algorithm.init(position, init_key)
    else:
        state = algorithm.init(position)
    positions = []
    for key in step_keys:
        state, _ = algorithm.step(key, state)
        positions.append(state.position)
    return jnp.stack(positions)


@pytest.mark.parametrize("name", MCMC_ALGORITHMS)
class TestMCMCNumericalInvariants:
    @pytest.mark.parametrize("log_constant", [-1e3, 1e3])
    def test_chain_ignores_normalizing_constant(self, name, log_constant):
        """``exp(logdensity)`` under/overflows here; the chain must not notice."""
        expected = _run(name)
        shifted = _run(name, lambda x: std_normal_logdensity(x) + log_constant)
        np.testing.assert_allclose(shifted, expected, rtol=1e-2, atol=1e-2)

    def test_step_computes_no_nan(self, name):
        """Catches NaN that a later ``jnp.where`` masks (and whose gradient leaks)."""
        with jax.debug_nans(True):
            positions = _run(name)
        assert jnp.all(jnp.isfinite(positions))

    def test_step_keeps_position_dtype(self, name):
        """A float32 chain stays float32 when x64 is enabled."""
        with jax.enable_x64():
            positions = _run(name, dtype=jnp.float32)
        assert positions.dtype == jnp.float32
