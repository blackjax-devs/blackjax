"""Invariants every public MCMC kernel must satisfy, checked across the registry.

One regression test per kernel only finds the bug class where someone
already looked. These tests state each invariant once for all kernels.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import blackjax
from blackjax.mcmc.laplace_marginal import laplace_marginal_factory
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
        """A float32 chain stays float32 when x64 is enabled, also with float64 data."""
        for dtype in (jnp.float32, jnp.float64):
            logdensity_fn = lambda x: std_normal_logdensity(x).astype(dtype)
            with jax.enable_x64():
                positions = jax.eval_shape(
                    lambda: _run(name, logdensity_fn, dtype=jnp.float32)
                )
            assert positions.dtype == jnp.float32, f"log density in {dtype.__name__}"


@pytest.mark.parametrize("name", ["orbital_hmc", "mgrad_gaussian"])
def test_unregistered_algorithm_keeps_state_dtype(name):
    """``lax.scan`` raises if a step changes the dtype of any field."""
    ones = jnp.ones(MCMC_DIM, jnp.float32)
    algorithm = {
        "orbital_hmc": lambda: blackjax.orbital_hmc(
            std_normal_logdensity, 0.1, ones, period=4
        ),
        "mgrad_gaussian": lambda: blackjax.mgrad_gaussian(
            std_normal_logdensity, covariance=jnp.diag(ones)
        ),
    }

    def run():
        sampler = algorithm[name]()
        keys = jax.random.split(jax.random.key(0), 3)
        step = lambda state, key: (sampler.step(key, state)[0], None)
        return jax.lax.scan(step, sampler.init(ones), keys)[0]

    with jax.enable_x64():
        state = jax.eval_shape(run)
    floats = [x.dtype for x in jax.tree.leaves(state) if x.dtype.kind == "f"]
    assert set(floats) == {np.dtype("float32")}


def test_laplace_sample_theta_keeps_dtype():
    def run():
        theta = jnp.zeros(3, jnp.float32)
        laplace = laplace_marginal_factory(
            lambda theta, phi: std_normal_logdensity(theta) + phi, theta
        )
        phi = jnp.zeros((), jnp.float32)
        return laplace.sample_theta(jax.random.key(0), phi, theta)

    with jax.enable_x64():
        assert jax.eval_shape(run).dtype == jnp.float32
