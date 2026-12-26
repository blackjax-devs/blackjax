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
"""Tests for the single-path Pathfinder algorithm."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from jax.extend import core

import blackjax
from blackjax.vi.pathfinder import PathfinderState, approximate, sample
from tests.fixtures import BlackJAXTest, std_normal_logdensity

_MAXITER = 10


@functools.cache
def _std_normal_fit():
    """One fit of a standard normal from a PyTree position, shared across tests."""
    algo = blackjax.pathfinder(std_normal_logdensity)
    position = {"w": jnp.ones(2), "b": jnp.ones(1)}
    init = jax.jit(lambda k, x: algo.init(k, x, num_samples=20, maxiter=_MAXITER))
    state, info = init(jax.random.key(0), position)
    return algo, position, state, info


def _unit_covariance_state(mean):
    """State at the origin whose approximation is exactly ``N(mean, I)``."""
    return PathfinderState(
        elbo=jnp.zeros(()),
        position=jnp.zeros_like(mean),
        grad_position=-mean,
        alpha=jnp.ones_like(mean),
        beta=jnp.zeros((mean.size, 2)),
        gamma=jnp.zeros((2, 2)),
    )


class PathfinderApproximateTest(BlackJAXTest):
    """Tests for the `approximate` function."""

    def test_batched_elbo_matches_vectorized_path(self):
        """Chunking both maps preserves the optimization path and PRNG keys."""
        position = {"x": jnp.array([1.5, -0.7])}

        def logdensity(x):
            return -jnp.sum(x["x"] ** 2 / 2 + x["x"] ** 4 / 20)

        def run(batch_size):
            return jax.jit(
                lambda k, x: approximate(
                    k,
                    logdensity,
                    x,
                    num_samples=7,
                    batch_size=batch_size,
                    maxiter=4,
                    maxcor=3,
                )
            )(key, position)

        key = self.next_key()
        expected, actual = run(0), run(2)
        for reference, result in zip(
            jax.tree.leaves(expected), jax.tree.leaves(actual)
        ):
            np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-6)

    def test_both_elbo_axes_are_chunked_through_top_level_api(self):
        """Both maps add scans, and the top-level init forwards batch_size."""

        def count_scans(value):
            if isinstance(value, core.Jaxpr):
                return sum(
                    (eq.primitive.name == "scan") + count_scans(eq.params)
                    for eq in value.eqns
                )
            if isinstance(value, core.ClosedJaxpr):
                return count_scans(value.jaxpr)
            if isinstance(value, dict):
                return sum(count_scans(x) for x in value.values())
            if isinstance(value, (tuple, list)):
                return sum(count_scans(x) for x in value)
            return 0

        key = self.next_key()
        position = jnp.array([1.5, -0.7])
        algo = blackjax.pathfinder(std_normal_logdensity)
        kwargs = dict(num_samples=6, maxiter=3, maxcor=3)
        default = jax.make_jaxpr(lambda k, x: algo.init(k, x, **kwargs))(key, position)
        chunked = jax.make_jaxpr(lambda k, x: algo.init(k, x, batch_size=2, **kwargs))(
            key, position
        )
        # The optimizer has its own scans in both graphs. Each chunked ELBO
        # axis must add a scan beyond those, so dropping either map fails.
        self.assertEqual(count_scans(chunked), count_scans(default) + 2)

    def test_state_and_path_have_the_position_structure(self):
        """The best state and the full path are finite, on a PyTree position."""
        _, position, state, info = _std_normal_fit()
        self.assertIsInstance(state, PathfinderState)
        self.assertIsInstance(info.path, PathfinderState)
        assert jnp.isfinite(state.elbo), f"ELBO is not finite: {state.elbo}"
        self.assertEqual(info.path.elbo.shape, (_MAXITER + 1,))
        for name, leaf in position.items():
            self.assertEqual(state.position[name].shape, leaf.shape)
            self.assertEqual(
                info.path.position[name].shape, (_MAXITER + 1, *leaf.shape)
            )

    def test_entries_after_convergence_are_ignored(self):
        """The padding after the last iterate has an ELBO of minus infinity."""
        elbo = _std_normal_fit()[-1].path.elbo
        num_valid = int(jnp.sum(jnp.isfinite(elbo)))
        assert 1 < num_valid < _MAXITER
        assert jnp.all(jnp.isfinite(elbo[:num_valid]))
        assert jnp.all(elbo[num_valid:] == -jnp.inf)

    def test_initial_elbo_for_unit_covariance_gaussian(self):
        """The first approximation is exact when the inverse Hessian is identity."""
        mean = jnp.array([2.0, -1.0])
        initial_position = jnp.zeros_like(mean)

        def logdensity(x):
            return jnp.sum(jax.scipy.stats.norm.logpdf(x, loc=mean))

        _, info = jax.jit(
            lambda k, x: approximate(k, logdensity, x, num_samples=8, maxiter=4)
        )(self.next_key(), initial_position)
        np.testing.assert_array_equal(info.path.position[0], initial_position)
        np.testing.assert_allclose(info.path.elbo[0], 0.0, atol=1e-5)

    def test_last_iterate_can_be_selected(self):
        """The last L-BFGS iterate competes with the rest of the path."""
        scale = jnp.array([1.0, 0.3])
        maxiter = 3

        def logdensity(x):
            return jnp.sum(jax.scipy.stats.norm.logpdf(x, scale=scale))

        state, info = jax.jit(
            lambda k, x: approximate(k, logdensity, x, maxiter=maxiter)
        )(self.next_key(), jnp.array([2.0, 1.5]))
        elbo = info.path.elbo
        assert jnp.all(jnp.isfinite(elbo))
        self.assertEqual(int(jnp.argmax(elbo)), maxiter)
        np.testing.assert_array_equal(state.position, info.path.position[-1])


class PathfinderSampleTest(BlackJAXTest):
    """Tests for the `sample` function."""

    def test_samples_have_the_position_structure(self):
        """`num_samples` sets the leading axis; `()` gives one sample without it."""
        algo, position, state, _ = _std_normal_fit()
        for num_samples, batch in ((50, (50,)), ((), ())):
            samples, logq = algo.sample(self.next_key(), state, num_samples)
            for name, leaf in position.items():
                self.assertEqual(samples[name].shape, (*batch, *leaf.shape))
                assert jnp.all(jnp.isfinite(samples[name]))
            self.assertEqual(logq.shape, batch)
            assert jnp.all(jnp.isfinite(logq))

    def test_sample_log_density_at_nonstationary_position(self):
        """Sampling from an off-mode iterate uses the exact Gaussian center."""
        mean = jnp.array([2.0, -1.0])
        state = _unit_covariance_state(mean)
        samples, logq = jax.jit(lambda key: sample(key, state, 8))(self.next_key())
        expected = jnp.sum(jax.scipy.stats.norm.logpdf(samples, loc=mean), axis=-1)
        np.testing.assert_allclose(logq, expected, rtol=1e-5, atol=1e-5)


class PathfinderTopLevelAPITest(BlackJAXTest):
    """Tests for the top-level API (via blackjax.pathfinder)."""

    def test_step_is_noop(self):
        """Pathfinder step is a no-op (returns the same state)."""
        state = _unit_covariance_state(jnp.ones(2))
        algo = blackjax.pathfinder(std_normal_logdensity)
        new_state, info = algo.step(self.next_key(), state)
        assert new_state is state, "step changed the state"
        assert info.path is state


if __name__ == "__main__":
    absltest.main()
