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
"""Tests for the No-Underrun Sampler (NURS)."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

import blackjax
from blackjax.mcmc.nurs import SliceState, build_kernel, init
from tests.fixtures import BlackJAXTest

# Two halves of an extension can only stop on their own from four doublings on.
THRESHOLD, MAX_DOUBLINGS = 0.3, 4
# Masses on the points of a lattice of spacing one, with a hole, and none outside. On
# this target a stopping rule that skips the halves, or that compares the larger endpoint
# instead of their sum, moves a probability by more than 0.08.
MASSES = np.array([0.1, 0.0, 0.1, 2.0, 0.2, 0.2, 0.1, 0.2, 2.0, 0.5, 0.5, 0.05])


def stops(masses):
    """The No-Underrun condition; an orbit without mass never stops."""
    total = masses.sum()
    return total > 0 and masses[0] + masses[-1] <= THRESHOLD * total


def any_half_stops(masses):
    """The condition for the orbit or anything obtained from it by halving."""
    if len(masses) < 2:
        return False
    left, right = np.split(masses, 2)
    return stops(masses) or any_half_stops(left) or any_half_stops(right)


def transition_probabilities(start, selection):
    """One row of the transition matrix, and the mean orbit size.

    Lists the orbit of every sequence of directions (Bou-Rabee et al. 2025, Section 2).
    """
    width = 2**MAX_DOUBLINGS
    padded = np.pad(MASSES, width)
    row, mean_size = np.zeros_like(padded), 0.0
    for directions in itertools.product([False, True], repeat=MAX_DOUBLINGS):
        low, high = start + width, start + width + 1
        for go_right in directions:
            size = high - low
            extension = slice(high, high + size) if go_right else slice(low - size, low)
            if any_half_stops(padded[extension]):
                break
            low, high = min(low, extension.start), max(high, extension.stop)
            if stops(padded[low:high]):
                break
        orbit = np.zeros_like(padded)
        orbit[low:high] = padded[low:high]
        if selection == "categorical":
            chosen = orbit / orbit.sum()
        else:
            # Draw another point, then accept it by Metropolis-Hastings.
            here = orbit[start + width]
            others = orbit.sum() - here
            chosen = np.zeros_like(orbit)
            if others > 0:
                acceptance = np.minimum(1, others / (orbit.sum() - orbit))
                chosen = orbit / others * acceptance
            chosen[start + width] = 0
            chosen[start + width] = 1 - chosen.sum()
        row += chosen / 2**MAX_DOUBLINGS
        mean_size += (high - low) / 2**MAX_DOUBLINGS
    return row[width:-width], mean_size


class NURSTest(BlackJAXTest):
    @parameterized.parameters(("metropolized", True), ("categorical", False))
    def test_kernel_matches_the_transition_matrix(self, selection, vectorize_doublings):
        """One step from every point, against an independent enumeration."""
        num_draws = 10_000
        log_masses = jnp.log(MASSES)

        def logdensity_fn(x):
            i = jnp.round(x).astype(int)
            is_inside = (i >= 0) & (i < len(MASSES))
            return jnp.where(
                is_inside, log_masses[i.clip(0, len(MASSES) - 1)], -jnp.inf
            )

        def lattice_proposal(rng_key, position, logdensity_fn):
            return lambda t: (init(position + t, logdensity_fn), True)

        kernel = build_kernel(
            MAX_DOUBLINGS, THRESHOLD, selection, vectorize_doublings, jitter=0.0
        )

        @jax.jit
        def one_step(keys, start):
            state = init(start, logdensity_fn)
            step = lambda key: kernel(key, state, logdensity_fn, lattice_proposal, 1.0)
            return jax.vmap(step)(keys)

        for start in np.flatnonzero(MASSES):
            keys = jax.random.split(self.next_key(), num_draws)
            state, info = one_step(keys, float(start))
            end = np.round(state.position).astype(int)
            expected, expected_size = transition_probabilities(start, selection)

            frequencies = np.bincount(end, minlength=len(MASSES)) / num_draws
            standard_errors = np.sqrt(expected * (1 - expected) / num_draws)
            np.testing.assert_array_equal(frequencies[expected == 0], 0)
            np.testing.assert_array_less(
                np.abs(frequencies - expected), 5.5 * standard_errors + 5 / num_draws
            )
            np.testing.assert_allclose(state.logdensity, log_masses[end], rtol=1e-6)
            # The sizes are at most 16, so the standard error of the mean is below 0.08.
            np.testing.assert_allclose(info.orbit_size.mean(), expected_size, atol=0.4)
            if selection == "metropolized":
                np.testing.assert_array_equal(info.is_accepted, end != start)

    def test_exact_draws_stay_exact(self):
        """On a pytree, with a log density that is NaN outside the support."""

        def logdensity_fn(position):
            # Independent Gamma(2, 1) variables
            return sum(jnp.sum(jnp.log(x) - x) for x in position.values())

        sampler = blackjax.nurs(logdensity_fn, step_size=1.5)
        num_chains, num_steps = 4000, 10
        draws = jax.random.gamma(self.next_key(), 2.0, (num_chains, 2))

        @jax.jit
        def run(positions, keys):
            def one_step(states, key):
                keys = jax.random.split(key, num_chains)
                return jax.vmap(sampler.step)(keys, states)

            return jax.lax.scan(one_step, jax.vmap(sampler.init)(positions), keys)

        final, info = run(
            {"a": draws[:, 0], "b": draws[:, 1:]},
            jax.random.split(self.next_key(), num_steps),
        )

        x = np.column_stack([final.position["a"], final.position["b"]])
        # Standard errors: 0.022 on a mean, 0.07 on a variance, 0.032 on the covariance.
        np.testing.assert_allclose(x.mean(axis=0), 2.0, atol=0.12)
        np.testing.assert_allclose(np.cov(x.T), 2 * np.eye(2), atol=0.4)
        # A NaN at one point of the orbit must not cancel the move: the rate is then 0.2.
        self.assertGreater(info.is_accepted.mean(), 0.6)
        # The spacing is uniform on (1 -+ jitter) * step_size.
        self.assertBetween(info.step_size.min(), 0.75, 0.77)
        self.assertBetween(info.step_size.max(), 2.23, 2.25)

    def test_invalid_parameters(self):
        for parameters in (
            {"max_doublings": -1},
            {"threshold": -1e-3},
            {"selection": "unknown"},
            {"jitter": 1.0},
        ):
            with self.assertRaisesRegex(ValueError, next(iter(parameters))):
                build_kernel(**parameters)
            # Nested NURS passes its parameters on.
            with self.assertRaisesRegex(ValueError, next(iter(parameters))):
                blackjax.nnurs(jnp.sum, jnp.sum, num_inner_steps=1, **parameters)

        sampler = blackjax.nurs(jnp.sum, step_size=jnp.ones(2))
        state = SliceState(jnp.zeros(2), jnp.zeros(()))
        with self.assertRaisesRegex(ValueError, "step_size must be a scalar"):
            jax.eval_shape(sampler.step, self.key, state)


if __name__ == "__main__":
    absltest.main()
