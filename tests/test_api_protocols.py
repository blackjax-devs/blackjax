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
``UpdateFn`` is ``(rng_key, state) -> (State, Info)``.  These tests check the
signatures; ``test_numerical_invariants.py`` runs ``init`` and ``step`` of the
same algorithms.
"""

import inspect
import sys
from unittest import mock

import pytest

from blackjax.base import InitFn, SamplingAlgorithm
from tests.fixtures import MCMC_ALGORITHMS, make_mcmc_algorithm


@pytest.mark.parametrize(
    "name",
    [
        "adaptation.meta_adaptation",
        "mcmc.gist",
        "mcmc.gist_step_size",
        "mcmc.gist_trajectory_length",
    ],
)
def test_moved_module_warns_at_the_line_that_imports_it(name):
    """Python shows a DeprecationWarning only if it points at the user's code."""
    with mock.patch.dict(sys.modules):
        sys.modules.pop(f"blackjax.{name}", None)
        with pytest.warns(DeprecationWarning, match="import from blackjax") as record:
            exec(compile(f"import blackjax.{name}", __file__, "exec"), {})
    assert [warning.filename for warning in record] == [__file__]


def test_init_protocol_default_matches_hmc_init():
    protocol_default = inspect.signature(InitFn.__call__).parameters["rng_key"].default
    hmc_default = (
        inspect.signature(make_mcmc_algorithm("hmc").init).parameters["rng_key"].default
    )

    assert protocol_default is hmc_default is None


@pytest.mark.parametrize("name", MCMC_ALGORITHMS)
def test_sampling_algorithm_protocol(name):
    """The factory returns a ``SamplingAlgorithm`` with the declared signatures."""
    algorithm = make_mcmc_algorithm(name)
    assert isinstance(algorithm, SamplingAlgorithm), (
        f"{name} factory did not return a SamplingAlgorithm"
    )

    init_params = list(inspect.signature(algorithm.init).parameters)
    assert init_params[:1] == ["position"], (
        f"{name}.init parameters are {init_params}, expected 'position' first"
    )
    step_params = list(inspect.signature(algorithm.step).parameters)
    assert step_params[:2] == ["rng_key", "state"], (
        f"{name}.step parameters are {step_params}, expected 'rng_key', 'state' first"
    )
