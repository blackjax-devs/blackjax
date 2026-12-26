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
"""Tests for the unified Slice sampling family."""

import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as st
import numpy as np
from absl.testing import absltest, parameterized

import blackjax
from blackjax.mcmc.slice import (
    SliceInfo,
    SliceState,
    _doubling_accept,
    _shrink,
    build_coordinate_kernel,
    build_kernel,
    coordinate_proposal,
    coordinate_slice,
    direction_proposal,
    doubling,
    fixed_order,
    init,
    random_order,
    sample_direction,
    stepping_out,
)


def std_normal(x):
    return st.norm.logpdf(x).sum()


def run_chain(algo, position, key, n):
    state = algo.init(position)

    def body(s, k):
        s, info = algo.step(k, s)
        return s, (s.position, info.is_accepted)

    _, (positions, accepted) = jax.lax.scan(body, state, jax.random.split(key, n))
    return positions, np.asarray(accepted)


INTERVALS = [doubling, stepping_out]  # interval procedures are passed as callables


class SliceInitTest(chex.TestCase):
    def test_init_stores_pytree_position_and_logdensity(self):
        logp = lambda p: std_normal(p["a"]) + std_normal(p["b"])
        position = {"a": jnp.array([1.0, 2.0]), "b": jnp.array([3.0, 0.0, -1.0])}
        state = init(position, logp)
        self.assertIsInstance(state, SliceState)
        chex.assert_trees_all_equal(state.position, position)
        np.testing.assert_allclose(float(state.logdensity), float(logp(position)))


# Slices are unions of open intervals (low, high). The current point is t = 0.
EVERYWHERE = [(-np.inf, np.inf)] * 3
THREE_PIECES = [(-6.0, -5.0), (-0.8, 0.9), (2.2, 3.4)]


def in_pieces(t, pieces):
    return any(low < t < high for low, high in pieces)


def neal_stepping_out(in_slice, width, max_expansions, u, j):
    """Neal (2003) Fig. 3 for given draws: u in [0, 1), j in 0..m-1."""
    left = -width * u
    right = left + width
    k = max_expansions - 1 - j
    num_expansions = 0
    while j > 0 and in_slice(left):
        left, j, num_expansions = left - width, j - 1, num_expansions + 1
    while k > 0 and in_slice(right):
        right, k, num_expansions = right + width, k - 1, num_expansions + 1
    return left, right, num_expansions


def neal_doubling(in_slice, width, max_expansions, u, left_doubles):
    """Neal (2003) Fig. 4 for given draws: u in [0, 1) and one side per doubling."""
    left = -width * u
    right = left + width
    num_expansions = 0
    while num_expansions < max_expansions and (in_slice(left) or in_slice(right)):
        if left_doubles[num_expansions]:
            left -= right - left
        else:
            right += right - left
        num_expansions += 1
    return left, right, num_expansions


def neal_accept(in_slice, width, t, left, right):
    """Neal (2003) Fig. 6: would doubling from t also have reached the bracket?"""
    differs = False
    while right - left > 1.1 * width:
        middle = (left + right) / 2
        if (0 < middle and t >= middle) or (0 >= middle and t < middle):
            differs = True
        if t < middle:
            right = middle
        else:
            left = middle
        if differs and not in_slice(left) and not in_slice(right):
            return False
    return True


class IntervalProcedureTest(chex.TestCase):
    """The interval finders follow the figures of Neal (2003) draw by draw.

    In a slice without ends the budget is used up, and the bracket then shows
    which random numbers were drawn. The same keys must give, in a slice with
    ends, the bracket that Neal's algorithm finds from those numbers.
    """

    width = 0.7
    max_expansions = 5

    def run_interval(self, interval):
        """Brackets, and acceptance of random points in them, for both slices."""
        # In float32 the recovered draws are too coarse next to the end of a slice.
        self.enterContext(jax.enable_x64())
        fractions = np.random.default_rng(0).uniform(size=8)

        @jax.jit
        def run(keys, pieces):
            def in_slice(t):
                return jnp.any((pieces[:, 0] < t) & (t < pieces[:, 1]))

            def one(key):
                left, right, num_expansions, accept_fn = interval(
                    key, in_slice, self.width, self.max_expansions
                )
                t = left + fractions * (right - left)
                return left, right, num_expansions, t, jax.vmap(accept_fn)(t)

            return jax.vmap(one)(keys)

        keys = jax.random.split(jax.random.key(0), 4000)
        return [
            [np.asarray(x).astype(float) for x in run(keys, jnp.array(pieces))]
            for pieces in (EVERYWHERE, THREE_PIECES)
        ]

    def assert_uniform(self, draws, num_values):
        """Integer draws take each of ``num_values`` values equally often."""
        p = 1 / num_values
        frequencies = np.bincount(draws.astype(int), minlength=num_values) / len(draws)
        self.assertLen(frequencies, num_values)
        np.testing.assert_allclose(
            frequencies, p, atol=5 * np.sqrt(p * (1 - p) / len(draws))
        )

    def assert_brackets_equal(self, actual, expected):
        left, right, num_expansions = np.array(expected, dtype=float).T
        np.testing.assert_array_equal(actual[2], num_expansions, "expansions")
        np.testing.assert_allclose(actual[0], left, atol=1e-10, err_msg="left end")
        np.testing.assert_allclose(actual[1], right, atol=1e-10, err_msg="right end")

    def test_stepping_out_matches_neal_fig_3(self):
        everywhere, pieces = self.run_interval(stepping_out)

        left, right, num_expansions, _, accepted = everywhere
        np.testing.assert_array_equal(num_expansions, self.max_expansions - 1)
        np.testing.assert_allclose(
            right - left, self.width * self.max_expansions, rtol=1e-5
        )
        # left = -width * (u + j), with j steps of the budget on the left side.
        j, u = np.divmod(-left / self.width, 1.0)
        self.assert_uniform(j, self.max_expansions)
        self.assert_uniform(np.floor(4 * u), 4)

        in_slice = lambda t: in_pieces(t, THREE_PIECES)
        expected = [
            neal_stepping_out(in_slice, self.width, self.max_expansions, *draws)
            for draws in zip(u, j)
        ]
        self.assert_brackets_equal(pieces, expected)
        # Stepping out needs no acceptance test.
        self.assertTrue(np.all(accepted) and np.all(pieces[4]))

    def test_doubling_matches_neal_fig_4_and_6(self):
        everywhere, pieces = self.run_interval(doubling)

        left, right, num_expansions, _, _ = everywhere
        np.testing.assert_array_equal(num_expansions, self.max_expansions)
        np.testing.assert_allclose(
            right - left, self.width * 2**self.max_expansions, rtol=1e-5
        )
        # left = -width * (u + code), where bit i of the code is set if doubling i
        # extended the left side.
        code, u = np.divmod(-left / self.width, 1.0)
        self.assert_uniform(code, 2**self.max_expansions)
        self.assert_uniform(np.floor(4 * u), 4)

        in_slice = lambda t: in_pieces(t, THREE_PIECES)
        left_doubles = (code.astype(int)[:, None] >> np.arange(self.max_expansions)) & 1
        expected = [
            neal_doubling(in_slice, self.width, self.max_expansions, *draws)
            for draws in zip(u, left_doubles)
        ]
        self.assert_brackets_equal(pieces, expected)

        left, right, _, points, accepted = pieces
        expected = [
            [neal_accept(in_slice, self.width, t, *ends) for t in ts]
            for ts, ends in zip(points, zip(left, right))
        ]
        self.assertBetween(np.mean(expected), 0.1, 0.9)  # both outcomes occur
        np.testing.assert_array_equal(accepted, expected)

    def test_doubling_acceptance_on_midpoints(self):
        """A point, or the current point 0, can lie exactly on a midpoint."""
        width = 0.5
        brackets = [(-2.0, 2.0), (-1.0, 3.0), (-3.0, 1.0), (-4.0, 0.0), (0.0, 4.0)]
        cases = [(t, *ends) for ends in brackets for t in np.arange(*ends, 0.25)]
        pieces = jnp.array(THREE_PIECES)
        in_slice = lambda t: jnp.any((pieces[:, 0] < t) & (t < pieces[:, 1]))

        accepted = jax.jit(
            jax.vmap(lambda t, a, b: _doubling_accept(in_slice, t, a, b, width))
        )(*jnp.array(cases).T)
        expected = [
            neal_accept(lambda t: in_pieces(t, THREE_PIECES), width, *case)
            for case in cases
        ]
        self.assertBetween(np.mean(expected), 0.1, 0.9)  # both outcomes occur
        np.testing.assert_array_equal(accepted, expected)

    def test_stepping_out_evaluates_each_end_once_under_vmap(self):
        """Under vmap each stepping-out step must evaluate the log-density once.

        JAX re-evaluates a batched ``while_loop`` predicate inside the loop body
        to select which elements to update. If ``in_slice`` is called in the
        condition, every expansion then costs two evaluations, and in float32
        the two copies can round differently near the slice level, so the loop
        may never terminate. With the test carried in the loop state, a bracket
        costs one evaluation per expansion plus one per starting end point.
        """
        calls = []

        def in_slice(t):
            jax.debug.callback(lambda _: calls.append(1), t)
            return jnp.abs(t) < 3.0

        step = jax.jit(jax.vmap(lambda k: stepping_out(k, in_slice, 1.0, 10)[:3]))
        for seed in range(5):
            calls.clear()
            _, _, num_expansions = step(jax.random.split(jax.random.key(seed), 1))
            jax.effects_barrier()
            self.assertEqual(len(calls), int(num_expansions[0]) + 2)


class ShrinkageTest(chex.TestCase):
    """Neal (2003) Fig. 5, and which points count as part of the slice."""

    def test_bracket_shrinks_to_each_rejected_point(self):
        """Without an acceptable point the budget is used up and nothing moves.

        Every point must be uniform on the bracket that is left after the
        earlier ones: each rejected point replaces the end on its side of 0.
        """
        self.enterContext(jax.enable_x64())
        num_runs, max_shrinkage = 400, 6
        start_left, start_right = -3.0, 5.0
        current = SliceState(jnp.array(0.0), jnp.array(-1.0))
        points = []

        def slice_fn(t):
            jax.debug.callback(lambda t: points.append(float(t)), t, ordered=True)
            return SliceState(t, jnp.array(-2.0)), True

        def run(key):
            return _shrink(
                key,
                slice_fn,
                current.logdensity,
                lambda t: True,
                jnp.array(start_left),
                jnp.array(start_right),
                current,
                max_shrinkage,
            )

        keys = jax.random.split(jax.random.key(0), num_runs)
        state, num_shrink, is_accepted = jax.jit(lambda keys: jax.lax.map(run, keys))(
            keys
        )
        jax.effects_barrier()

        np.testing.assert_array_equal(num_shrink, max_shrinkage)
        self.assertFalse(np.any(is_accepted))
        np.testing.assert_array_equal(state.position, current.position)
        np.testing.assert_array_equal(state.logdensity, current.logdensity)

        self.assertLen(points, num_runs * max_shrinkage)
        fractions = []
        for ts in np.reshape(points, (num_runs, max_shrinkage)):
            left, right = start_left, start_right
            for t in ts:
                fractions.append((t - left) / (right - left))
                left, right = (t, right) if t < 0 else (left, t)
        self.assertBetween(min(fractions), 0.0, 1.0, "a point left of the bracket")
        self.assertBetween(max(fractions), 0.0, 1.0, "a point right of the bracket")
        counts = np.histogram(fractions, bins=8, range=(0, 1))[0]
        p, n = 1 / 8, len(fractions)
        np.testing.assert_allclose(counts / n, p, atol=5 * np.sqrt(p * (1 - p) / n))

    def test_only_valid_points_above_the_level_are_in_the_slice(self):
        """The support is |t| < 1, valid points are t < 0.5."""
        probes = jnp.array([0.2, 0.7, -2.0, 2.0])

        def slice_fn(t):
            logdensity = jnp.where(jnp.abs(t) < 1, 0.0, -jnp.inf)
            return SliceState(t, logdensity), t < 0.5

        def interval(rng_key, in_slice, width, max_expansions):
            # Reports the slice membership of the probes as the expansion count.
            del rng_key, width, max_expansions
            left, right = jnp.array(-4.0), jnp.array(4.0)
            return left, right, jax.vmap(in_slice)(probes), lambda t: jnp.asarray(True)

        kernel = build_kernel(interval=interval)
        state = SliceState(jnp.array(0.0), jnp.array(0.0))
        step = lambda key: kernel(key, state, None, lambda *_: slice_fn)
        new_state, info = jax.jit(jax.vmap(step))(
            jax.random.split(jax.random.key(0), 1000)
        )
        np.testing.assert_array_equal(
            info.num_expansions,
            np.broadcast_to([True, False, False, False], (1000, 4)),
        )
        self.assertTrue(np.all(info.is_accepted))
        position = np.asarray(new_state.position)
        self.assertGreater(position.min(), -1.0, "a point below the level was accepted")
        self.assertLess(position.max(), 0.5, "an invalid point was accepted")

    @parameterized.parameters(*INTERVALS)
    def test_point_exactly_on_the_level_is_in_the_slice(self, interval):
        """The level often rounds to the current log density when that is large.

        On a flat density every point then lies exactly on the level.
        """
        algo = blackjax.slice_sampling(
            lambda x: 1e6 + 0.0 * x[0], interval=interval, max_expansions=3
        )
        state = algo.init(jnp.zeros(1))
        _, info = jax.jit(jax.vmap(algo.step, (0, None)))(
            jax.random.split(jax.random.key(0), 1000), state
        )
        expected = 3 if interval is doubling else 2
        np.testing.assert_array_equal(info.num_expansions, expected)
        self.assertTrue(np.all(info.is_accepted))


class SingleStepTest(chex.TestCase):
    def check_step(self, step, dim):
        state = init(jnp.zeros(dim), std_normal)
        new_state, info = jax.jit(step)(jax.random.key(0), state)
        self.assertIsInstance(new_state, SliceState)
        self.assertIsInstance(info, SliceInfo)
        self.assertEqual(new_state.position.shape, (dim,))
        self.assertTrue(np.all(new_state.position != state.position))
        np.testing.assert_allclose(
            float(new_state.logdensity),
            float(std_normal(new_state.position)),
            atol=1e-6,
        )
        return info

    def test_multivariate_step(self):
        kernel = build_kernel()
        info = self.check_step(
            lambda key, state: kernel(key, state, std_normal, direction_proposal()), 3
        )
        # A single multivariate move: the bracket is a scalar t-offset.
        self.assertEqual(info.bracket_left.shape, ())

    def test_coordinate_step(self):
        kernel = build_coordinate_kernel()
        info = self.check_step(lambda key, state: kernel(key, state, std_normal), 4)
        self.assertEqual(info.bracket_left.shape, (4,))

    def test_per_dimension_widths(self):
        """Each coordinate gets its own width, whatever order visits them.

        Without expansions the bracket keeps its initial width. The moments
        cannot show a mix-up, since the sampler is valid for any width.
        """
        widths = jnp.array([0.5, 2.0, 5.0])
        kernel = build_coordinate_kernel(
            initial_widths=widths,
            max_expansions=0,
            coordinate_order=lambda rng_key, d: jnp.array([2, 0, 1]),
        )
        state = init(jnp.zeros(3), std_normal)
        _, info = jax.jit(lambda key: kernel(key, state, std_normal))(jax.random.key(0))
        np.testing.assert_allclose(
            info.bracket_right - info.bracket_left, widths, rtol=1e-5
        )


class DirectionProposalTest(chex.TestCase):
    """``scale`` (scalar / vector / dense) shapes a unit-norm random direction."""

    @parameterized.parameters(
        (2.5,),  # scalar (isotropic)
        (np.array([0.5, 2.0, 1.0]),),  # vector (per-coordinate / diagonal)
        (np.array([[2.0, 0.5, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 1.5]]),),  # dense
    )
    def test_direction_is_unit_norm(self, scale):
        d = sample_direction(jax.random.key(0), jnp.zeros(3), jnp.asarray(scale))
        np.testing.assert_allclose(float(jnp.linalg.norm(d)), 1.0, atol=1e-6)

    def test_vector_scale_biases_direction(self):
        # A large scale on one axis tilts the direction toward that axis.
        scale = jnp.array([10.0, 0.1])
        keys = jax.random.split(jax.random.key(1), 400)
        ds = jax.vmap(lambda k: sample_direction(k, jnp.zeros(2), scale))(keys)
        mean_abs = jnp.mean(jnp.abs(ds), axis=0)
        self.assertGreater(float(mean_abs[0]), float(mean_abs[1]))


class CoordinateProposalTest(chex.TestCase):
    """The default coordinate proposal is a unit step along a single axis."""

    def test_axis_move(self):
        pos = jnp.array([1.0, 2.0, 3.0])
        slice_fn = coordinate_proposal(jax.random.key(0), pos, std_normal, 1)
        at0, valid0 = slice_fn(0.0)
        np.testing.assert_allclose(at0.position, pos)  # t=0 is the current point
        self.assertTrue(bool(valid0))
        moved, _ = slice_fn(0.5)
        np.testing.assert_allclose(moved.position, jnp.array([1.0, 2.5, 3.0]))
        np.testing.assert_allclose(
            float(moved.logdensity), float(std_normal(moved.position)), atol=1e-6
        )


class MomentRecoveryTest(chex.TestCase):
    """Statistical correctness: every sampler/interval recovers known moments."""

    @parameterized.parameters(*INTERVALS)
    def test_multivariate_isotropic_std_normal(self, interval):
        algo = blackjax.slice_sampling(std_normal, interval=interval)
        pos, acc = run_chain(algo, jnp.zeros(3), jax.random.key(1), 5000)
        s = np.asarray(pos[2500:])
        np.testing.assert_allclose(s.mean(), 0.0, atol=0.1)
        np.testing.assert_allclose(s.std(), 1.0, rtol=0.12)
        self.assertTrue(acc.all())

    @parameterized.parameters((doubling, random_order), (stepping_out, fixed_order))
    def test_coordinate_std_normal(self, interval, order):
        algo = coordinate_slice(std_normal, interval=interval, coordinate_order=order)
        pos, acc = run_chain(algo, jnp.zeros(3), jax.random.key(1), 4000)
        s = np.asarray(pos[2000:])
        np.testing.assert_allclose(s.mean(), 0.0, atol=0.1)
        np.testing.assert_allclose(s.std(), 1.0, rtol=0.12)
        self.assertTrue(acc.all())

    def test_multivariate_correlated_gaussian(self):
        Sigma = jnp.array([[2.0, 1.2], [1.2, 1.0]])
        Sinv = jnp.linalg.inv(Sigma)
        logp = lambda x: -0.5 * x @ Sinv @ x
        # Precondition the direction with a dense scale (Cholesky factor of Sigma).
        scale = jnp.linalg.cholesky(Sigma)
        algo = blackjax.slice_sampling(
            logp, proposal_generator=direction_proposal(scale)
        )
        pos, _ = run_chain(algo, jnp.zeros(2), jax.random.key(2), 6000)
        emp = np.cov(np.asarray(pos[3000:]), rowvar=False)
        np.testing.assert_allclose(emp, np.asarray(Sigma), atol=0.45)

    @parameterized.parameters(*INTERVALS)
    def test_multivariate_skewed_exponential(self, interval):
        # Asymmetric 2D target: independent Exp(1) per axis (support the
        # positive quadrant, marginal skew +2). Unlike a 1D target, this drives
        # shrinkage along *random* hit-and-run directions through a skewed
        # density; a reversed direction mirrors it -- invisible on the symmetric
        # Gaussians above, but it flips the sign of the recovered per-axis skew.
        logp = lambda x: st.expon.logpdf(x).sum()
        algo = blackjax.slice_sampling(logp, interval=interval)
        pos, acc = run_chain(algo, jnp.ones(2), jax.random.key(7), 8000)
        s = np.asarray(pos[4000:])
        self.assertTrue((s > 0).all())
        np.testing.assert_allclose(s.mean(axis=0), 1.0, atol=0.2)
        np.testing.assert_allclose(s.std(axis=0), 1.0, rtol=0.2)
        skew = np.mean(((s - s.mean(0)) / s.std(0)) ** 3, axis=0)
        self.assertTrue((skew > 1.0).all())  # right-skewed per axis, not mirrored
        self.assertGreater(acc.mean(), 0.99)


class ConstraintTest(chex.TestCase):
    """Constrained slice: a half-normal via a proposal override, both samplers."""

    def _check_halfnormal(self, algo):
        pos, acc = run_chain(algo, jnp.array([1.0]), jax.random.key(4), 5000)
        s = np.asarray(pos[2500:])
        self.assertTrue((s > 0).all())
        np.testing.assert_allclose(s.mean(), np.sqrt(2 / np.pi), atol=0.08)
        self.assertGreater(acc.mean(), 0.99)

    def test_multivariate_constrained(self):
        # Constraints are added by *overriding the proposal* (the NSS hook), not
        # by built-in machinery: gate is_valid in a custom slice_fn (here x > 0).
        def proposal(rng_key, position, logdensity_fn):
            base = direction_proposal()(rng_key, position, logdensity_fn)

            def slice_fn(t):
                state, is_valid = base(t)
                return state, is_valid & jnp.all(state.position > 0)

            return slice_fn

        self._check_halfnormal(
            blackjax.slice_sampling(std_normal, proposal_generator=proposal)
        )

    def test_coordinate_constrained(self):
        # Same mechanism as the multivariate case: override the per-axis proposal
        # (axis_proposal) and gate is_valid -- no built-in constraint kwarg.
        def proposal(rng_key, position, logdensity_fn, i):
            base = coordinate_proposal(rng_key, position, logdensity_fn, i)

            def slice_fn(t):
                state, is_valid = base(t)
                return state, is_valid & jnp.all(state.position > 0)

            return slice_fn

        self._check_halfnormal(coordinate_slice(std_normal, axis_proposal=proposal))


class PyTreeTest(chex.TestCase):
    def _logp(self, p):
        return st.norm.logpdf(p["a"]).sum() + st.norm.logpdf(p["b"] - 2.0).sum()

    def test_multivariate_pytree(self):
        position = {"a": jnp.zeros(2), "b": jnp.zeros(1)}
        algo = blackjax.slice_sampling(self._logp)
        pos, _ = run_chain(algo, position, jax.random.key(5), 4000)
        np.testing.assert_allclose(np.asarray(pos["a"])[2000:].mean(), 0.0, atol=0.12)
        np.testing.assert_allclose(np.asarray(pos["b"])[2000:].mean(), 2.0, atol=0.12)

    def test_coordinate_pytree(self):
        position = {"a": jnp.zeros(2), "b": jnp.zeros(1)}
        algo = coordinate_slice(self._logp)
        pos, _ = run_chain(algo, position, jax.random.key(5), 4000)
        np.testing.assert_allclose(np.asarray(pos["b"])[2000:].mean(), 2.0, atol=0.12)


class TopLevelAPITest(chex.TestCase):
    def test_top_level_is_multivariate(self):
        # blackjax.slice_sampling is the multivariate slice sampler, and passes
        # its width on: without expansions the bracket keeps that width.
        algo = blackjax.slice_sampling(
            std_normal,
            proposal_generator=direction_proposal(jnp.eye(2)),
            width=2.0,
            max_expansions=0,
        )
        state = algo.init(jnp.zeros(2))
        _, info = jax.jit(algo.step)(jax.random.key(8), state)
        self.assertIsInstance(info, SliceInfo)
        self.assertEqual(info.bracket_left.shape, ())
        np.testing.assert_allclose(
            info.bracket_right - info.bracket_left, 2.0, rtol=1e-5
        )


if __name__ == "__main__":
    absltest.main()
