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
from scipy import stats as scipy_stats

import blackjax
from blackjax.mcmc.slice import (
    NURSInfo,
    SliceInfo,
    SliceState,
    _sub_orbit_stops,
    build_coordinate_kernel,
    build_kernel,
    build_nurs_kernel,
    coordinate_proposal,
    coordinate_slice,
    direction_proposal,
    doubling,
    fixed_order,
    init,
    nurs,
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
    def test_init_stores_position_and_logdensity(self):
        position = jnp.array([1.0, 2.0, 3.0])
        state = init(position, std_normal)
        np.testing.assert_allclose(state.position, position)
        np.testing.assert_allclose(float(state.logdensity), float(std_normal(position)))

    def test_init_pytree(self):
        logp = lambda p: std_normal(p["a"]) + std_normal(p["b"])
        position = {"a": jnp.ones(2), "b": jnp.zeros(3)}
        state = init(position, logp)
        self.assertIsInstance(state, SliceState)
        chex.assert_trees_all_equal_shapes(state.position, position)


class IntervalProcedureTest(chex.TestCase):
    """The interval finders must bracket the slice and contain the origin (x0)."""

    @parameterized.parameters(*INTERVALS)
    def test_brackets_contain_origin_and_slice(self, interval):
        in_slice = lambda t: jnp.abs(t) < 3.0  # x0 at t=0 is inside
        left, right, num_expansions, _ = interval(
            jax.random.key(0), in_slice, width=1.0, max_expansions=10
        )
        self.assertLessEqual(float(left), 0.0)
        self.assertGreaterEqual(float(right), 0.0)
        self.assertGreater(int(num_expansions), 0)  # the bracket expanded
        # At least one end exits the slice -- not necessarily both: doubling
        # extends one random side per step and stepping-out splits its budget
        # across the sides, so only their union is guaranteed to span the slice.
        self.assertTrue(float(left) < -3.0 or float(right) > 3.0)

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


class SingleStepTest(chex.TestCase):
    @parameterized.parameters(*INTERVALS)
    def test_multivariate_step_shapes(self, interval):
        kernel = build_kernel(interval=interval)
        state = init(jnp.zeros(3), std_normal)
        new_state, info = kernel(
            jax.random.key(0), state, std_normal, direction_proposal(), 1.0
        )
        self.assertIsInstance(new_state, SliceState)
        self.assertIsInstance(info, SliceInfo)
        self.assertEqual(new_state.position.shape, (3,))
        np.testing.assert_allclose(
            float(new_state.logdensity),
            float(std_normal(new_state.position)),
            atol=1e-6,
        )

    @parameterized.parameters(*INTERVALS)
    def test_coordinate_step_shapes(self, interval):
        kernel = build_coordinate_kernel(interval=interval)
        state = init(jnp.zeros(4), std_normal)
        new_state, info = kernel(jax.random.key(0), state, std_normal)
        self.assertEqual(new_state.position.shape, (4,))
        chex.assert_trees_all_equal_shapes(info.bracket_left, new_state.position)

    def test_jit(self):
        algo = blackjax.slice_sampling(std_normal)
        state = algo.init(jnp.zeros(3))
        ns, _ = jax.jit(algo.step)(jax.random.key(0), state)
        self.assertEqual(ns.position.shape, (3,))


class DirectionProposalTest(chex.TestCase):
    """``scale`` (scalar / vector / dense) shapes a unit-norm random direction."""

    @parameterized.parameters(
        (1.0,),  # scalar (isotropic, the default)
        (2.5,),  # scalar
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

    @parameterized.parameters(*INTERVALS)
    def test_coordinate_std_normal(self, interval):
        algo = coordinate_slice(std_normal, interval=interval)
        pos, acc = run_chain(algo, jnp.zeros(3), jax.random.key(1), 4000)
        s = np.asarray(pos[2000:])
        np.testing.assert_allclose(s.mean(), 0.0, atol=0.1)
        np.testing.assert_allclose(s.std(), 1.0, rtol=0.12)
        self.assertTrue(acc.all())

    @parameterized.parameters(*INTERVALS)
    def test_multivariate_correlated_gaussian(self, interval):
        Sigma = jnp.array([[2.0, 1.2], [1.2, 1.0]])
        Sinv = jnp.linalg.inv(Sigma)
        logp = lambda x: -0.5 * x @ Sinv @ x
        # Precondition the direction with a dense scale (Cholesky factor of Sigma).
        scale = jnp.linalg.cholesky(Sigma)
        algo = blackjax.slice_sampling(
            logp, proposal_generator=direction_proposal(scale), interval=interval
        )
        pos, _ = run_chain(algo, jnp.zeros(2), jax.random.key(2), 6000)
        emp = np.cov(np.asarray(pos[3000:]), rowvar=False)
        np.testing.assert_allclose(emp, np.asarray(Sigma), atol=0.45)

    def test_nonzero_mean(self):
        logp = lambda x: st.norm.logpdf(x - 3.0).sum()
        algo = blackjax.slice_sampling(logp)
        pos, _ = run_chain(algo, jnp.full(2, 3.0), jax.random.key(3), 4000)
        np.testing.assert_allclose(np.asarray(pos[2000:]).mean(), 3.0, atol=0.12)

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


class CoordinateOrderTest(chex.TestCase):
    @parameterized.parameters(random_order, fixed_order)
    def test_order_procedures_recover_moments(self, order):
        algo = coordinate_slice(std_normal, coordinate_order=order)
        pos, _ = run_chain(algo, jnp.zeros(3), jax.random.key(6), 4000)
        np.testing.assert_allclose(np.asarray(pos[2000:]).mean(), 0.0, atol=0.1)

    def test_per_dimension_widths(self):
        algo = coordinate_slice(std_normal, initial_widths=jnp.array([0.5, 2.0, 5.0]))
        pos, _ = run_chain(algo, jnp.zeros(3), jax.random.key(6), 4000)
        np.testing.assert_allclose(np.asarray(pos[2000:]).std(), 1.0, rtol=0.15)


class TopLevelAPITest(chex.TestCase):
    def test_top_level_is_multivariate(self):
        # blackjax.slice_sampling is the multivariate slice sampler.
        algo = blackjax.slice_sampling(
            std_normal, proposal_generator=direction_proposal(jnp.eye(2)), width=2.0
        )
        state = algo.init(jnp.zeros(2))
        _, info = algo.step(jax.random.key(8), state)
        self.assertIsInstance(info, SliceInfo)
        # A single multivariate move: the bracket is a scalar t-offset.
        self.assertEqual(np.asarray(info.bracket_left).ndim, 0)

    def test_default_is_isotropic_multivariate(self):
        # No cov -> isotropic multivariate slice; recovers a standard normal.
        algo = blackjax.slice_sampling(std_normal)
        pos, _ = run_chain(algo, jnp.zeros(2), jax.random.key(7), 3000)
        np.testing.assert_allclose(np.asarray(pos[1500:]).mean(), 0.0, atol=0.15)


class NURSTest(chex.TestCase):
    """Unit and statistical tests for the No-Underrun Sampler (NURS)."""

    def test_sub_orbit_stops_ignores_zero_mass_exterior(self):
        log_eps = jnp.asarray(jnp.log(1e-3), dtype=jnp.float32)
        # All-exterior sub-orbit (-inf everywhere) must NOT trigger a stop.
        all_ext = jnp.array([-jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf], dtype=jnp.float32)
        self.assertFalse(bool(_sub_orbit_stops(all_ext, log_eps)))
        # Positive-mass interior with exterior endpoints MUST trigger a stop.
        bracketed = jnp.array([-jnp.inf, 0.0, 0.0, -jnp.inf], dtype=jnp.float32)
        self.assertTrue(bool(_sub_orbit_stops(bracketed, log_eps)))
        # Half-interior with one interior endpoint must NOT stop for small eps.
        half_in = jnp.array([0.0, 0.0, -jnp.inf, -jnp.inf], dtype=jnp.float32)
        self.assertFalse(bool(_sub_orbit_stops(half_in, log_eps)))

    def test_step_shapes_dtype_and_jit_traces(self):
        algo = blackjax.nurs(std_normal, step_size=1.0, max_doublings=3)
        state = algo.init(jnp.zeros(3, dtype=jnp.float32))

        @jax.jit
        @chex.assert_max_traces(n=2)
        def step_fn(k, s):
            return algo.step(k, s)

        for i in range(4):
            state, info = step_fn(jax.random.key(i), state)
            self.assertIsInstance(info, NURSInfo)
            self.assertEqual(state.position.shape, (3,))
            self.assertEqual(state.position.dtype, jnp.float32)
            self.assertEqual(state.logdensity.dtype, jnp.float32)
            self.assertGreaterEqual(int(info.orbit_size), 1)
            self.assertLessEqual(int(info.orbit_size), 8)
            self.assertGreaterEqual(int(info.num_doublings), 1)
            self.assertLessEqual(int(info.num_doublings), 3)

    def test_validation_and_zero_doublings(self):
        with self.assertRaises(ValueError):
            build_nurs_kernel(max_doublings=-1)
        with self.assertRaises(ValueError):
            build_nurs_kernel(threshold=-1e-3)
        with self.assertRaises(ValueError):
            build_nurs_kernel(selection="unknown")
        with self.assertRaises(ValueError):
            vec_algo = nurs(std_normal, step_size=jnp.ones(7))
            vec_algo.step(jax.random.key(0), vec_algo.init(jnp.zeros(7)))

        algo = nurs(std_normal, max_doublings=0)
        state = algo.init(jnp.ones(2))
        new_state, info = algo.step(jax.random.key(0), state)
        np.testing.assert_allclose(new_state.position, state.position)
        self.assertFalse(bool(info.is_accepted))
        self.assertEqual(int(info.orbit_size), 1)
        self.assertEqual(int(info.num_doublings), 0)

    def test_jitter_bounds_realized_spacing(self):
        for bad in (-0.1, 1.0):
            with self.assertRaises(ValueError):
                build_nurs_kernel(jitter=bad)
        keys = jax.random.split(jax.random.key(0), 200)
        for jitter in (0.0, 0.2):
            algo = nurs(std_normal, step_size=2.0, jitter=jitter)
            state = algo.init(jnp.zeros(2))
            _, info = jax.vmap(algo.step, in_axes=(0, None))(keys, state)
            h = np.asarray(info.step_size)
            self.assertTrue(np.all(np.abs(h - 2.0) <= 2.0 * jitter + 1e-6))
            self.assertEqual(bool(h.std() > 0), jitter > 0)

    def test_threshold_zero_disables_early_stopping(self):
        # Compact support [-0.1, 0.1] where endpoints are -inf: threshold=0.0
        # must still run all max_doublings without early stopping.
        def compact_proposal(rng_key, position, logdensity_fn):
            base = direction_proposal()(rng_key, position, logdensity_fn)

            def slice_fn(t):
                cand, is_valid = base(t)
                return cand, is_valid & jnp.all(jnp.abs(cand.position) < 0.1)

            return slice_fn

        algo = blackjax.nurs(
            std_normal,
            step_size=1.0,
            max_doublings=3,
            threshold=0.0,
            proposal_generator=compact_proposal,
        )
        state = algo.init(jnp.zeros(2))
        _, info = algo.step(jax.random.key(0), state)
        self.assertEqual(int(info.num_doublings), 3)
        self.assertEqual(int(info.orbit_size), 8)

    @parameterized.parameters(False, True)
    def test_mixed_precision_and_vmap_and_custom_state(self, vectorize_doublings):
        # Mixed precision: bfloat16 position + float32 logdensity under lax.scan
        def logp_f32(x):
            return st.norm.logpdf(x.astype(jnp.float32)).sum()

        algo = blackjax.nurs(
            logp_f32,
            step_size=1.0,
            max_doublings=2,
            vectorize_doublings=vectorize_doublings,
        )
        init_pos = jnp.zeros(2, dtype=jnp.bfloat16)
        state = algo.init(init_pos)
        self.assertEqual(state.position.dtype, jnp.bfloat16)
        self.assertEqual(state.logdensity.dtype, jnp.float32)

        keys = jax.random.split(jax.random.key(21), 4)
        final_state, _ = jax.jit(
            lambda s: jax.lax.scan(lambda c, k: algo.step(k, c), s, keys)
        )(state)
        self.assertEqual(final_state.position.dtype, jnp.bfloat16)
        self.assertEqual(final_state.logdensity.dtype, jnp.float32)

        # vmap over multiple chains
        batch_pos = jax.random.normal(jax.random.key(22), (8, 2), dtype=jnp.float32)
        batch_states = jax.vmap(algo.init)(batch_pos)
        batch_keys = jax.random.split(jax.random.key(23), 8)
        new_batch, batch_info = jax.jit(jax.vmap(algo.step))(batch_keys, batch_states)
        chex.assert_shape(new_batch.position, (8, 2))
        chex.assert_shape(batch_info.orbit_size, (8,))

    @parameterized.parameters("metropolized", "categorical")
    def test_neg_inf_current_state_recovers_without_nan(self, selection):
        algo = blackjax.nurs(
            std_normal, step_size=1.0, max_doublings=3, selection=selection
        )
        # Artificially start with logdensity = -inf; valid orbit points should
        # be accepted cleanly without NaN.
        state = SliceState(
            position=jnp.zeros(2, dtype=jnp.float32),
            logdensity=jnp.asarray(-jnp.inf, dtype=jnp.float32),
        )
        new_state, info = algo.step(jax.random.key(29), state)
        self.assertTrue(bool(info.is_accepted))
        self.assertTrue(bool(jnp.isfinite(new_state.logdensity)))
        self.assertTrue(bool(jnp.all(jnp.isfinite(new_state.position))))

    def test_vectorized_matches_iterative_exactly(self):
        algo_iter = blackjax.nurs(
            std_normal, step_size=1.0, max_doublings=3, vectorize_doublings=False
        )
        algo_vec = blackjax.nurs(
            std_normal, step_size=1.0, max_doublings=3, vectorize_doublings=True
        )
        state = algo_iter.init(jnp.array([0.3, -0.7], dtype=jnp.float32))
        for seed in range(10):
            key = jax.random.key(seed)
            s_iter, i_iter = algo_iter.step(key, state)
            s_vec, i_vec = algo_vec.step(key, state)
            np.testing.assert_allclose(s_iter.position, s_vec.position, atol=1e-6)
            np.testing.assert_allclose(s_iter.logdensity, s_vec.logdensity, atol=1e-6)
            self.assertEqual(bool(i_iter.is_accepted), bool(i_vec.is_accepted))
            self.assertEqual(int(i_iter.orbit_size), int(i_vec.orbit_size))
            self.assertEqual(int(i_iter.num_doublings), int(i_vec.num_doublings))

    def test_all_invalid_proposal_stays_put_without_nan(self):
        def always_invalid(rng_key, position, logdensity_fn):
            base = direction_proposal()(rng_key, position, logdensity_fn)

            def slice_fn(t):
                cand, _ = base(t)
                return cand, jnp.asarray(False)

            return slice_fn

        algo = blackjax.nurs(std_normal, proposal_generator=always_invalid)
        state = algo.init(jnp.array([1.0, -1.0], dtype=jnp.float32))
        new_state, info = algo.step(jax.random.key(0), state)
        np.testing.assert_allclose(new_state.position, state.position)
        self.assertTrue(bool(jnp.isfinite(new_state.logdensity)))
        self.assertFalse(bool(info.is_accepted))

    @parameterized.parameters(
        ("metropolized", 0.5), ("categorical", 0.5), ("metropolized", 0.0)
    )
    def test_invariance_from_exact_draws(self, selection, jitter):
        # Chains started exactly from N(0, 1) must stay N(0, 1). With jitter 0.5
        # the settings make the sub-orbit stopping check fire on ~5% of steps (it
        # never fires at the defaults), so deleting it fails this test with
        # p ~ 1e-7.
        algo = blackjax.nurs(
            std_normal,
            step_size=0.5,
            max_doublings=5,
            threshold=0.2,
            selection=selection,
            jitter=jitter,
        )
        n = 20_000
        init_key, run_key = jax.random.split(jax.random.key(0))
        states = jax.vmap(algo.init)(jax.random.normal(init_key, (n, 1)))

        def body(s, k):
            return jax.vmap(algo.step)(jax.random.split(k, n), s)[0], None

        final, _ = jax.jit(
            lambda s: jax.lax.scan(body, s, jax.random.split(run_key, 5))
        )(states)
        pvalue = scipy_stats.kstest(np.asarray(final.position[:, 0]), "norm").pvalue
        self.assertGreater(pvalue, 1e-3)

    @parameterized.parameters(
        ("metropolized", False),
        ("metropolized", True),
        ("categorical", False),
    )
    def test_correlated_gaussian_moments(self, selection, vectorize_doublings):
        mean = jnp.array([1.5, -0.5])
        cov = jnp.array([[1.0, 0.7], [0.7, 1.0]])
        prec = jnp.linalg.inv(cov)

        def logp(x):
            d = x - mean
            return -0.5 * jnp.dot(d, prec @ d)

        algo = blackjax.nurs(
            logp,
            step_size=1.0,
            max_doublings=3,
            selection=selection,
            vectorize_doublings=vectorize_doublings,
        )
        pos, accepted = run_chain(algo, jnp.zeros(2), jax.random.key(11), 6000)
        samples = np.asarray(pos[1500:])
        np.testing.assert_allclose(samples.mean(axis=0), np.asarray(mean), atol=0.12)
        np.testing.assert_allclose(np.cov(samples.T), np.asarray(cov), atol=0.22)
        self.assertGreater(float(accepted.mean()), 0.5)

    def test_constrained_halfnormal_and_boundary_non_freezing(self):
        def proposal(rng_key, position, logdensity_fn):
            base = direction_proposal()(rng_key, position, logdensity_fn)

            def slice_fn(t):
                cand, is_valid = base(t)
                return cand, is_valid & jnp.all(cand.position > 0.0)

            return slice_fn

        algo = blackjax.nurs(
            std_normal,
            step_size=1.0,
            max_doublings=3,
            proposal_generator=proposal,
            vectorize_doublings=True,
        )
        # Start very close to the hard boundary x = 0 to verify boundary walkers
        # do not freeze when an extension lands in the exterior.
        pos, accepted = run_chain(
            algo, jnp.array([1e-3, 1e-3]), jax.random.key(13), 5000
        )
        samples = np.asarray(pos[1500:])
        self.assertTrue(np.all(samples > 0.0))
        self.assertGreater(float(accepted.mean()), 0.45)
        expected_mean = np.sqrt(2.0 / np.pi)
        expected_var = 1.0 - 2.0 / np.pi
        np.testing.assert_allclose(samples.mean(axis=0), expected_mean, atol=0.1)
        np.testing.assert_allclose(samples.var(axis=0), expected_var, atol=0.1)

    def test_pytree_position(self):
        def logp(p):
            return st.norm.logpdf(p["a"]).sum() + st.norm.logpdf(p["b"] - 2.0).sum()

        algo = blackjax.nurs(logp, step_size=1.0, max_doublings=3)
        pos, _ = run_chain(
            algo, {"a": jnp.zeros(2), "b": jnp.zeros(1)}, jax.random.key(17), 4000
        )
        np.testing.assert_allclose(np.asarray(pos["a"])[1500:].mean(), 0.0, atol=0.12)
        np.testing.assert_allclose(np.asarray(pos["b"])[1500:].mean(), 2.0, atol=0.12)


if __name__ == "__main__":
    absltest.main()
