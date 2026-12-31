# Copyright 2024- The Blackjax Authors.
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
"""Tests for pathfinder_adaptation's num_chains, n_paths, and imm_estimator kwargs.

Each adaptation run compiles L-BFGS, the importance weights and a sampling loop,
so there is one run per code path. The runs start away from the mode: at the mode
the gradient is zero and L-BFGS has nothing to do.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import blackjax
from blackjax.adaptation.pathfinder_adaptation import _psis_weighted_mixture_covariance
from blackjax.vi.multipathfinder import MultipathfinderState
from blackjax.vi.pathfinder import PathfinderState
from tests.fixtures import std_normal_logdensity

DIM = 3
START = jnp.array([1.0, -1.0, 2.0])


def _run(position=START, logdensity_fn=std_normal_logdensity, num_steps=5, **kwargs):
    warmup = blackjax.pathfinder_adaptation(
        blackjax.hmc, logdensity_fn, num_integration_steps=2, **kwargs
    )
    (state, parameters), _ = warmup.run(jax.random.key(3), position, num_steps)
    return state, parameters


def _assert_symmetric_positive_definite(matrix):
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-5)
    # A failed JAX Cholesky factorization returns NaN; it does not raise.
    assert jnp.all(jnp.isfinite(jnp.linalg.cholesky(matrix))), matrix


def test_single_chain_single_path():
    """The default arguments give the original API: one step size, no Pareto k."""
    state, parameters = _run()
    assert state.position.shape == (DIM,)
    assert parameters["step_size"].shape == ()
    assert parameters["step_size"] > 0
    assert parameters["inverse_mass_matrix"].shape == (DIM, DIM)
    assert parameters["num_integration_steps"] == 2
    assert "_pathfinder_psis_pareto_k" not in parameters


def test_multichain_single_path():
    """One fit, several chains: a step size per chain and one shared metric.

    A chain starts at its draw from the fit, or at START if the draw is outside the
    support. Half of the draws are, so with 16 chains both kinds occur for nearly
    every key. The steps are tiny, so the chains stay close to where they started.
    """

    def logdensity_fn(x):
        return jnp.where(x[0] > 0, std_normal_logdensity(x), -jnp.inf)

    state, parameters = _run(
        logdensity_fn=logdensity_fn, num_chains=16, n_paths=1, initial_step_size=1e-6
    )
    assert jnp.all(jnp.isfinite(state.logdensity))
    is_at_start = jnp.all(jnp.abs(state.position - START) < 0.01, axis=1)
    assert 0 < jnp.sum(is_at_start) < 16
    assert state.position.shape == (16, DIM)
    assert parameters["step_size"].shape == (16,)
    assert jnp.all(parameters["step_size"] > 0)
    assert parameters["inverse_mass_matrix"].shape == (DIM, DIM)
    assert "_pathfinder_psis_pareto_k" not in parameters


def test_single_path_does_not_start_at_nan():
    """A chain that starts at a NaN log density rejects every proposal.

    The target is NaN everywhere but at START, so the chain must stay there.
    """

    def logdensity_fn(x):
        return jnp.where(jnp.all(x == START), std_normal_logdensity(x), jnp.nan)

    state, _ = _run(logdensity_fn=logdensity_fn, num_steps=1)
    np.testing.assert_array_equal(state.position, START)


@pytest.mark.parametrize("imm_estimator", ["lbfgs_psis_mixture", "psis_empirical"])
def test_single_chain_multipath_metric(imm_estimator):
    """The metric is a covariance matrix of the right size for this target."""
    state, parameters = _run(
        n_paths=4,
        num_samples_per_path=100,
        psis_imm_n_samples=200,
        imm_estimator=imm_estimator,
    )
    assert state.position.shape == (DIM,)
    assert parameters["step_size"].shape == ()
    assert parameters["step_size"] > 0
    assert parameters["_pathfinder_psis_pareto_k"].shape == ()

    imm = parameters["inverse_mass_matrix"]
    assert imm.shape == (DIM, DIM)
    _assert_symmetric_positive_definite(imm)
    # Within sqrt(5) of the truth, so the two estimators are within 5 of each other.
    ratio = jnp.trace(imm) / DIM
    assert 5**-0.5 < ratio < 5**0.5, f"trace is {ratio} times the target's"


def test_empirical_metric_of_a_one_dimensional_target():
    """Regression test: the metric was a scalar, which the kernel rejects."""
    _, parameters = jax.eval_shape(
        lambda: _run(position=START[:1], n_paths=2, imm_estimator="psis_empirical")
    )
    assert parameters["inverse_mass_matrix"].shape == (1, 1)


def test_multichain_multipath_with_a_pytree_position():
    """A dict position works, and n_paths defaults to num_chains.

    Regression test: the mixture covariance assumed that the path positions were
    one flat array, and failed on a dict.
    """
    state, parameters = _run(
        position={"x": START},
        logdensity_fn=lambda position: std_normal_logdensity(position["x"]),
        num_steps=30,
        num_chains=4,
        num_samples_per_path=30,
    )
    assert parameters["step_size"].shape == (4,)
    assert jnp.all(parameters["step_size"] > 0)
    assert parameters["inverse_mass_matrix"].shape == (DIM, DIM)
    assert "_pathfinder_psis_pareto_k" in parameters, "n_paths did not default to 4"
    assert state.position["x"].shape == (4, DIM)
    np.testing.assert_allclose(state.position["x"].mean(axis=0), 0.0, atol=2.0)


@pytest.mark.parametrize("weights", [[0.05, 0.25, 0.3, 0.4], [0.4, 0.6]])
def test_mixture_covariance_follows_the_law_of_total_variance(weights):
    """Two weighted normals, and the case of one path, against the formula."""
    num_samples = 2
    n_paths = len(weights) // num_samples
    rng = np.random.default_rng(0)
    iterates = rng.normal(size=(n_paths, DIM))
    alpha = rng.uniform(0.5, 2.0, size=(n_paths, DIM))
    beta = rng.normal(size=(n_paths, DIM, 2))
    gamma = np.broadcast_to(np.diag([0.5, 0.2]), (n_paths, 2, 2))
    grads = rng.normal(size=(n_paths, DIM))

    def split(x):
        return {"a": jnp.asarray(x[:, :1]), "b": jnp.asarray(x[:, 1:])}

    path_states = PathfinderState(
        elbo=jnp.zeros(n_paths),
        position=split(iterates),
        grad_position=split(grads),
        alpha=jnp.asarray(alpha),
        beta=jnp.asarray(beta),
        gamma=jnp.asarray(gamma),
    )
    logp = jnp.zeros((n_paths, num_samples))
    state = MultipathfinderState(path_states, samples=None, logp=logp, logq=logp)

    actual = _psis_weighted_mixture_covariance(state, jnp.log(jnp.array(weights)))

    path_weights = np.reshape(weights, (n_paths, num_samples)).sum(axis=1)
    covariances = [np.diag(a) + b @ g @ b.T for a, b, g in zip(alpha, beta, gamma)]
    # The normal of a path is centered one Newton step away from its iterate.
    means = np.stack([x - c @ g for x, c, g in zip(iterates, covariances, grads)])
    second_moment = sum(
        w * (covariance + np.outer(mean, mean))
        for w, covariance, mean in zip(path_weights, covariances, means)
    )
    mean = path_weights @ means
    np.testing.assert_allclose(
        actual, second_moment - np.outer(mean, mean), rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize(
    "name, value",
    [("num_chains", 0), ("num_chains", -1), ("n_paths", 0), ("n_paths", -2)],
)
def test_counts_below_one_raise(name, value):
    with pytest.raises(ValueError, match=name):
        blackjax.pathfinder_adaptation(
            blackjax.hmc, std_normal_logdensity, **{name: value}
        )


def test_unknown_imm_estimator_raises():
    with pytest.raises(ValueError, match="lbfgs_psis_mixtrue"):
        blackjax.pathfinder_adaptation(
            blackjax.hmc,
            std_normal_logdensity,
            n_paths=2,
            imm_estimator="lbfgs_psis_mixtrue",
        )


def test_imm_estimator_warns_on_single_path():
    """Passing imm_estimator='psis_empirical' on single-path dispatch raises UserWarning."""
    with pytest.warns(UserWarning, match="imm_estimator"):
        blackjax.pathfinder_adaptation(
            blackjax.hmc,
            std_normal_logdensity,
            num_chains=1,
            n_paths=1,
            imm_estimator="psis_empirical",
        )
