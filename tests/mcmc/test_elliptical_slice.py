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
"""Unit tests for the Elliptical Slice Sampling kernel."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest

import blackjax
from blackjax.mcmc.elliptical_slice import (
    EllipSliceInfo,
    EllipSliceState,
    build_kernel,
    ellipsis,
    init,
)
from tests.fixtures import BlackJAXTest, std_normal_logdensity


def jit_step(kernel, loglik_fn):
    return jax.jit(lambda key, state: kernel(key, state, loglik_fn))


class EllipsisTest(BlackJAXTest):
    """Tests for the ellipsis helper function."""

    def test_quarter_turns(self):
        """theta = 0 keeps the point, and pi / 2 swaps it with the momentum."""
        position = jnp.array([1.0, 2.0])
        momentum = jnp.array([-3.0, 5.0])
        mean = jnp.array([0.5, -0.5])
        for theta, expected_position, expected_momentum in (
            (0.0, position, momentum),
            (jnp.pi / 2, momentum, 2 * mean - position),
            (jnp.pi, 2 * mean - position, 2 * mean - momentum),
        ):
            p, m = ellipsis(position, momentum, theta=theta, mean=mean)
            msg = f"theta={theta}"
            np.testing.assert_allclose(p, expected_position, atol=1e-5, err_msg=msg)
            np.testing.assert_allclose(m, expected_momentum, atol=1e-5, err_msg=msg)

    def test_preserves_norm(self):
        """The L2 norm of (position - mean, momentum - mean) is preserved."""
        position = jnp.array([3.0, 1.0])
        momentum = jnp.array([-1.0, 2.0])
        mean = jnp.array([0.5, 0.5])
        theta = 1.23
        p, m = ellipsis(position, momentum, theta=theta, mean=mean)
        original_norm = jnp.sqrt(
            jnp.sum((position - mean) ** 2) + jnp.sum((momentum - mean) ** 2)
        )
        new_norm = jnp.sqrt(jnp.sum((p - mean) ** 2) + jnp.sum((m - mean) ** 2))
        np.testing.assert_allclose(float(new_norm), float(original_norm), atol=1e-5)


class EllipSliceKernelTest(BlackJAXTest):
    """Tests for the elliptical slice kernel."""

    def test_step_keeps_logdensity_consistent(self):
        """Diagonal covariance and a PyTree position."""
        position = {"x": jnp.array([1.0, -1.0]), "y": jnp.array([0.5, 2.0])}
        cov = jnp.array([1.0, 4.0, 0.25, 9.0])
        mean = jnp.array([0.0, 1.0, -1.0, 2.0])
        state = init(position, std_normal_logdensity)
        self.assertIsInstance(state, EllipSliceState)
        chex.assert_trees_all_equal(state.position, position)
        np.testing.assert_allclose(state.logdensity, std_normal_logdensity(position))

        step = jit_step(build_kernel(cov, mean), std_normal_logdensity)
        new_state, info = step(self.next_key(), state)
        self.assertIsInstance(new_state, EllipSliceState)
        self.assertIsInstance(info, EllipSliceInfo)
        chex.assert_trees_all_equal_shapes(new_state.position, position)
        self.assertFalse(jnp.array_equal(new_state.position["x"], position["x"]))
        np.testing.assert_allclose(
            float(new_state.logdensity),
            float(std_normal_logdensity(new_state.position)),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_flat_likelihood_accepts_first_draw_from_the_prior_ellipse(self):
        """With a flat likelihood the first point of the ellipse is accepted.

        Turning the ellipse back by theta recovers the momentum that was drawn,
        which must follow the prior N(mean, cov), here with a dense covariance.
        """
        mean = jnp.array([1.0, -2.0])
        cov = jnp.array([[2.0, 1.2], [1.2, 1.0]])
        algo = blackjax.elliptical_slice(lambda x: 0.0 * x[0], mean=mean, cov=cov)
        state = algo.init(jnp.array([3.0, 0.0]))

        def draw_momentum(key):
            new_state, info = algo.step(key, state)
            position, momentum = ellipsis(
                new_state.position, info.momentum, -info.theta, mean
            )
            return position, momentum, info.subiter

        keys = jax.random.split(self.next_key(), 20_000)
        position, momentum, subiter = jax.jit(jax.vmap(draw_momentum))(keys)

        np.testing.assert_array_equal(subiter, 1)
        np.testing.assert_allclose(
            position,
            jnp.broadcast_to(state.position, position.shape),
            atol=1e-4,
            err_msg="the new point is not on the ellipse through the old one",
        )
        np.testing.assert_allclose(jnp.mean(momentum, axis=0), mean, atol=0.1)
        np.testing.assert_allclose(jnp.cov(momentum.T), cov, atol=0.15)

    def test_wrong_cov_dim_raises(self):
        """build_kernel raises ValueError for 3-d cov_matrix."""
        with pytest.raises(ValueError, match="wrong number of dimensions"):
            build_kernel(jnp.ones((2, 2, 2)), jnp.zeros(2))

    def test_nan_likelihood_is_rejected(self):
        """A proposal with a NaN log-likelihood is outside the slice."""

        # NaN for x < 0; with the N(0, 1) prior the posterior is x^2 exp(-x^2 / 2)
        # on x > 0, whose mean is 2 * sqrt(2 / pi).
        def loglik_fn(x):
            return 2 * jnp.log(x[0])

        algo = blackjax.elliptical_slice(loglik_fn, mean=jnp.zeros(1), cov=jnp.ones(1))

        def one_step(state, key):
            state, _ = algo.step(key, state)
            return state, state

        def run_chain(key):
            state = algo.init(jnp.ones(1))
            return jax.lax.scan(one_step, state, jax.random.split(key, 500))[1]

        states = jax.jit(jax.vmap(run_chain))(jax.random.split(self.next_key(), 100))

        assert jnp.all(jnp.isfinite(states.logdensity))
        assert jnp.all(states.position > 0)
        np.testing.assert_allclose(
            jnp.mean(states.position[:, 50:]), 2 * np.sqrt(2 / np.pi), atol=0.05
        )

    def test_nan_likelihood_terminates_from_non_finite_state(self):
        """With only NaN proposals, a step from a non-finite state still ends."""

        def loglik_fn(x):
            return jnp.nan * x[0]

        step = jit_step(build_kernel(jnp.ones(1), jnp.zeros(1)), loglik_fn)
        for logdensity in (jnp.nan, -jnp.inf):
            state = EllipSliceState(jnp.ones(1), jnp.array(logdensity))
            _, info = step(self.next_key(), state)
            self.assertEqual(int(info.subiter), 1, f"logdensity={logdensity}")

    def test_proposal_on_the_slice_is_accepted(self):
        """``logy`` often rounds to the log-likelihood when that is large.

        A proposal with that same value is then on the slice. If it were rejected, a
        step from a maximum of the likelihood would never end. Here it would end
        near the current position, after many iterations.
        """

        def loglik_fn(x):
            return jnp.where(jnp.abs(x[0] - 1.0) < 1e-3, 1.001e6, 1e6)

        kernel = build_kernel(jnp.ones(1), jnp.zeros(1))
        state = EllipSliceState(jnp.ones(1), jnp.array(1e6))
        keys = jax.random.split(self.next_key(), 1000)
        _, info = jax.vmap(jit_step(kernel, loglik_fn), (0, None))(keys, state)
        np.testing.assert_array_equal(info.subiter, 1)

    def test_step_ends_when_no_proposal_is_accepted(self):
        """The chain stays in place if the bracket closes on the current position."""
        kernel = build_kernel(jnp.ones(1), jnp.zeros(1))
        step = jax.jit(
            lambda key, state, value: kernel(key, state, lambda x: value + 0.0 * x[0])
        )
        for logdensity, value in ((0.0, -1e6), (0.0, -jnp.inf), (-jnp.inf, -jnp.inf)):
            state = EllipSliceState(jnp.ones(1), jnp.array(logdensity))
            new_state, _ = step(self.next_key(), state, value)
            np.testing.assert_array_equal(new_state.position, state.position)
            np.testing.assert_array_equal(new_state.logdensity, state.logdensity)

    def test_invalid_covariance_terminates_with_nan(self):
        """If every proposal is NaN the step ends and returns the NaN."""
        kernel = build_kernel(jnp.array([1.0, -1e-8]), jnp.zeros(2))
        state = init(jnp.ones(2), std_normal_logdensity)
        new_state, _ = jit_step(kernel, std_normal_logdensity)(self.next_key(), state)
        assert jnp.isnan(new_state.logdensity)


if __name__ == "__main__":
    absltest.main()
