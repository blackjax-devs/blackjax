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
"""Test that every public sampler's top-level API conforms to the declared
protocols in ``blackjax.base``.

The ``InitFn`` protocol is ``(position, rng_key=None) -> State`` and
``UpdateFn`` is ``(rng_key, state) -> (State, Info)``.  These tests verify
that each algorithm can be called through the ``SamplingAlgorithm`` interface
without errors.
"""

import inspect

import jax
import jax.numpy as jnp
import pytest

from blackjax.base import InitFn, SamplingAlgorithm
from tests.fixtures import MCMC_ALGORITHMS, MCMC_NEEDS_RNG_KEY, make_mcmc_algorithm

_POSITION = jnp.ones(2)


def test_init_protocol_default_matches_hmc_init():
    protocol_default = inspect.signature(InitFn.__call__).parameters["rng_key"].default
    hmc_default = (
        inspect.signature(make_mcmc_algorithm("hmc").init).parameters["rng_key"].default
    )

    assert protocol_default is hmc_default is None


@pytest.mark.parametrize("name", MCMC_ALGORITHMS)
class TestSamplingAlgorithmProtocol:
    """Verify that each MCMC algorithm's top-level API produces a valid
    SamplingAlgorithm and conforms to InitFn / UpdateFn protocols."""

    def test_returns_sampling_algorithm(self, name):
        """The factory should return a SamplingAlgorithm NamedTuple."""
        alg = make_mcmc_algorithm(name)
        if alg is None:
            pytest.skip(f"{name} not covered by generic factory")
        assert isinstance(alg, SamplingAlgorithm), (
            f"{name} factory did not return a SamplingAlgorithm"
        )

    def test_init_step_roundtrip(self, name):
        """init -> step should execute without error and return (state, info)."""
        alg = make_mcmc_algorithm(name)
        if alg is None:
            pytest.skip(f"{name} not covered by generic factory")

        init_key, step_key = jax.random.split(jax.random.key(0))
        if name in MCMC_NEEDS_RNG_KEY:
            state = alg.init(_POSITION, init_key)
        else:
            state = alg.init(_POSITION)

        new_state, info = alg.step(step_key, state)
        assert new_state is not None
        assert info is not None

    def test_init_fn_first_param_is_position(self, name):
        """The init function's first parameter should be named 'position'."""
        alg = make_mcmc_algorithm(name)
        if alg is None:
            pytest.skip(f"{name} not covered by generic factory")

        sig = inspect.signature(alg.init)
        params = list(sig.parameters.keys())
        assert len(params) >= 1, f"{name}.init has no parameters"
        assert params[0] == "position", (
            f"{name}.init first param is '{params[0]}', expected 'position'"
        )

    def test_step_fn_first_two_params(self, name):
        """The step function should accept (rng_key, state) as first two params."""
        alg = make_mcmc_algorithm(name)
        if alg is None:
            pytest.skip(f"{name} not covered by generic factory")

        sig = inspect.signature(alg.step)
        params = list(sig.parameters.keys())
        assert len(params) >= 2, f"{name}.step has fewer than 2 parameters"
        assert params[0] == "rng_key", (
            f"{name}.step first param is '{params[0]}', expected 'rng_key'"
        )
        assert params[1] == "state", (
            f"{name}.step second param is '{params[1]}', expected 'state'"
        )
