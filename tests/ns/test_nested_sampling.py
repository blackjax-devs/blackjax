"""Test the Nested Sampling algorithms"""

import collections
import functools

import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
from absl.testing import absltest, parameterized
from scipy.stats import norm

from blackjax.mcmc import random_walk
from blackjax.mcmc.slice import SliceInfo, fixed_order
from blackjax.ns import adaptive, base, from_mcmc, integrator, nnurs, nss, utils

# Particles in each mock or short run that is post-processed: one size for all, so
# that they share the operations compiled for it.
NUM_PARTICLES = 60


def gaussian_logprior(x):
    """Standard normal prior"""
    return stats.norm.logpdf(x).sum()


def gaussian_loglikelihood(x):
    """Gaussian likelihood with offset"""
    return stats.norm.logpdf(x - 1.0).sum()


class TestReplacementBirthContour(parameterized.TestCase):
    @parameterized.parameters((False, 2, 1), (True, 2, 1), (False, 6, 3))
    def test_replacement_birth_contour(self, accepted, num_live, num_delete):
        """A replacement is born at the contour even if every move rejects."""
        particles = base.StateWithLogLikelihood(
            position=jnp.arange(num_live, dtype=float)[:, None],
            logdensity=jnp.zeros(num_live),
            loglikelihood=jnp.arange(num_live, dtype=float),
            loglikelihood_birth=jnp.full(num_live, -jnp.inf),
        )

        def constrained_step(key, particle, loglikelihood_0):
            del key
            if accepted:
                particle = particle._replace(loglikelihood_birth=loglikelihood_0)
            return particle, jnp.asarray(accepted)

        update = from_mcmc.update_with_mcmc_take_last(constrained_step, 2, num_delete)
        kernel = base.build_kernel(
            functools.partial(base.delete_fn, num_delete=num_delete), update
        )
        state, dead = jax.jit(kernel)(jax.random.key(0), base.NSState(particles))
        expected_births = jnp.concatenate(
            (
                jnp.full(num_delete, float(num_delete - 1)),
                jnp.full(num_live - num_delete, -jnp.inf),
            )
        )
        chex.assert_trees_all_equal(
            state.particles.loglikelihood_birth, expected_births
        )
        chex.assert_trees_all_equal(
            dead.particles.loglikelihood, jnp.arange(num_delete, dtype=float)
        )
        final = utils.finalise(state, [dead], update_info=False)
        expected_counts = [2, 2, 1] if num_delete == 1 else [6, 5, 4, 6, 5, 4, 3, 2, 1]
        chex.assert_trees_all_equal(
            utils.compute_num_live(final), jnp.array(expected_counts, dtype=float)
        )

    def test_slice_replacement_birth_contour(self):
        """The real slice path stamps births when shrinkage is exhausted."""
        algorithm = nss.as_top_level_api(
            lambda x: -(x**2).sum(),
            lambda x: x.sum(),
            num_inner_steps=2,
            num_delete=3,
            max_steps=0,
            max_shrinkage=0,
            update_strategy=from_mcmc.update_with_mcmc_take_last,
        )
        state = algorithm.init(jnp.arange(6, dtype=float)[:, None], jax.random.key(0))
        state = state._replace(
            particles=state.particles._replace(
                loglikelihood_birth=jnp.full(6, -jnp.inf)
            )
        )
        state, info = jax.jit(algorithm.step)(jax.random.key(1), state)
        chex.assert_trees_all_equal(
            state.particles.loglikelihood_birth,
            jnp.array([2.0, 2.0, 2.0, -jnp.inf, -jnp.inf, -jnp.inf]),
        )
        final = utils.finalise(state, [info], update_info=False)
        chex.assert_trees_all_equal(
            utils.compute_num_live(final),
            jnp.array([6.0, 5.0, 4.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]),
        )


def make_init_state_fn(logprior_fn, loglikelihood_fn):
    """Helper to create init_state_fn from logprior and loglikelihood functions."""
    return functools.partial(
        base.init_state_strategy,
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
    )


def make_mock_nsinfo(positions, loglikelihood, loglikelihood_birth, logdensity):
    """Helper to create NSInfo with correct structure."""
    particles = base.StateWithLogLikelihood(
        position=positions,
        logdensity=logdensity,
        loglikelihood=loglikelihood,
        loglikelihood_birth=loglikelihood_birth,
    )
    return base.NSInfo(particles=particles, update_info={})


def build_rw_nested_sampler(
    logprior_fn, loglikelihood_fn, num_inner_steps, num_delete=1, scale=0.3
):
    """Nested sampling with a generic random-walk inner kernel.

    Wraps blackjax's additive random-walk kernel through
    ``from_mcmc.reject_constrained_step`` (the propose-then-reject path for any
    MCMC kernel): the RW proposal samples the prior and the likelihood contour is
    enforced by the constrained step. The per-axis proposal std is adapted from
    the live-point spread each NS step. Returns ``(init_fn, step_kernel)``.
    """
    init_state_fn = make_init_state_fn(logprior_fn, loglikelihood_fn)
    rw_kernel = random_walk.build_additive_step()

    def mcmc_init_fn(position, logdensity_fn):
        return random_walk.init(position, logdensity_fn)

    def mcmc_step_fn(rng_key, state, logdensity_fn, sigma):
        return rw_kernel(rng_key, state, logdensity_fn, random_walk.normal(sigma))

    constrained_step = from_mcmc.reject_constrained_step(
        init_state_fn, logprior_fn, mcmc_init_fn, mcmc_step_fn
    )

    def live_sigma(rng_key, state, info, params=None):
        return {"sigma": scale * jnp.std(state.particles.position, axis=0)}

    kernel = from_mcmc.build_kernel(
        constrained_step, num_inner_steps, live_sigma, num_delete
    )

    def init_fn(positions):
        return adaptive.init(
            positions,
            init_state_fn=jax.vmap(init_state_fn),
            update_inner_kernel_params_fn=live_sigma,
        )

    return init_fn, kernel


@functools.lru_cache(maxsize=1)
def _short_ns_run():
    """A short hit-and-run NS chain, run once and cached, so that the tests of the
    integrator and of the post-processing share a single (compiled) run.
    Returns the list of states, the initial one first, and the list of infos."""
    num_steps, num_delete = 12, 2
    algo = nss.as_top_level_api(
        gaussian_logprior,
        gaussian_loglikelihood,
        num_inner_steps=5,
        num_delete=num_delete,
    )
    num_live = NUM_PARTICLES - num_steps * num_delete
    states = [algo.init(jax.random.normal(jax.random.key(0), (num_live, 2)))]
    step = jax.jit(algo.step)
    dead = []
    for i in range(num_steps):
        state, info = step(jax.random.key(i + 1), states[-1])
        states.append(state)
        dead.append(info)
    return states, dead


class NestedSamplingTest(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = jax.random.key(42)

    def test_base_ns_init(self):
        """Test basic NS initialization"""
        key = jax.random.key(123)
        num_live = 50

        # Generate initial particles
        positions = jax.random.normal(key, (num_live,))

        # Initialize NS state using the correct API
        init_state_fn = jax.vmap(
            make_init_state_fn(gaussian_logprior, gaussian_loglikelihood)
        )
        state = base.init(positions, init_state_fn)

        # Check state structure - particles is now a StateWithLogLikelihood
        chex.assert_shape(state.particles.position, (num_live,))
        chex.assert_shape(state.particles.loglikelihood, (num_live,))
        chex.assert_shape(state.particles.logdensity, (num_live,))
        chex.assert_shape(state.particles.loglikelihood_birth, (num_live,))

        # Check that loglikelihood and logprior are properly computed
        expected_loglik = jax.vmap(gaussian_loglikelihood)(positions)
        expected_logprior = jax.vmap(gaussian_logprior)(positions)

        chex.assert_trees_all_close(state.particles.loglikelihood, expected_loglik)
        chex.assert_trees_all_close(state.particles.logdensity, expected_logprior)

    def test_delete_fn(self):
        """Test particle deletion function"""
        key = jax.random.key(456)
        num_live = 20
        num_delete = 3

        positions = jax.random.normal(key, (num_live,))
        init_state_fn = jax.vmap(
            make_init_state_fn(gaussian_logprior, gaussian_loglikelihood)
        )
        state = base.init(positions, init_state_fn)

        dead_idx, target_idx = base.delete_fn(state, num_delete)

        # Check correct number of deletions
        chex.assert_shape(dead_idx, (num_delete,))
        chex.assert_shape(target_idx, (num_delete,))

        # Check that worst particles are selected
        worst_loglik = jnp.sort(state.particles.loglikelihood)[:num_delete]
        selected_loglik = state.particles.loglikelihood[dead_idx]
        chex.assert_trees_all_close(jnp.sort(selected_loglik), worst_loglik)


class AdaptiveNestedSamplingTest(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = jax.random.key(42)

    def test_adaptive_init(self):
        """Test adaptive NS initialization"""
        key = jax.random.key(123)
        num_live = 30

        positions = jax.random.normal(key, (num_live,))

        def mock_update_params_fn(rng_key, state, info, current_params):
            return {"test_param": 1.0}

        init_state_fn = jax.vmap(
            make_init_state_fn(gaussian_logprior, gaussian_loglikelihood)
        )
        state = adaptive.init(
            positions,
            init_state_fn,
            update_inner_kernel_params_fn=mock_update_params_fn,
        )

        # Check that inner kernel params were set
        self.assertEqual(state.inner_kernel_params["test_param"], 1.0)


class NestedSliceSamplingTest(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = jax.random.key(42)

    def test_nss_direction_functions(self):
        """NSS direction: covariance-shaped, scaled to Mahalanobis norm 2."""
        key = jax.random.key(456)
        cov = jnp.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.5]])

        direction = nss.sample_direction_from_covariance(key, jnp.zeros(3), cov)

        chex.assert_shape(direction, (3,))
        mahalanobis = jnp.sqrt(direction @ jnp.linalg.inv(cov) @ direction)
        self.assertAlmostEqual(float(mahalanobis), 2.0, places=4)

    def test_covariance_proposal(self):
        """The factored NSS proposal: covariance step, likelihood-gated is_valid."""
        init_state_fn = make_init_state_fn(gaussian_logprior, gaussian_loglikelihood)
        position = jnp.array([1.0, 0.0, 0.0])
        loglik = gaussian_loglikelihood(position)

        # Threshold below the current likelihood: the current point (t=0) passes.
        gen = nss.covariance_proposal(init_state_fn, loglik - 1.0, jnp.eye(3))
        state0, valid0 = gen(self.key, position, None)(0.0)
        chex.assert_trees_all_close(state0.position, position)
        self.assertAlmostEqual(float(state0.loglikelihood), float(loglik), places=5)
        self.assertTrue(bool(valid0))

        # Threshold above it: the same point is gated out (is_valid is False).
        gen_high = nss.covariance_proposal(init_state_fn, loglik + 1.0, jnp.eye(3))
        _, valid_high = gen_high(self.key, position, None)(0.0)
        self.assertFalse(bool(valid_high))

        # The scale multiplies the direction.
        gen_scaled = nss.covariance_proposal(
            init_state_fn, loglik - 1.0, jnp.eye(3), scale=0.25
        )
        moved, scaled = (
            g(self.key, position, None)(1.0)[0].position for g in (gen, gen_scaled)
        )
        np.testing.assert_allclose(scaled - position, (moved - position) / 4, atol=1e-6)

    def test_proposals_keep_the_dtype_of_the_position(self):
        """The slice coordinate has the dtype of the log density, here a wider one."""
        init_state_fn = make_init_state_fn(gaussian_logprior, gaussian_loglikelihood)
        with jax.enable_x64():
            position, t = jnp.ones(3, jnp.float32), jnp.ones((), jnp.float64)
            for generator in (
                nss.covariance_proposal(
                    init_state_fn, 0.0, jnp.eye(3, dtype=jnp.float32)
                ),
                nss.coordinate_proposal(init_state_fn, 0.0, 1, jnp.float32(0.5)),
            ):
                moved, _ = jax.eval_shape(generator(self.key, position, None), t)
                self.assertEqual(moved.position.dtype, jnp.float32)

    def test_adaptive_covariance_factor(self):
        """The scale follows the tracked statistic, within its bounds."""
        target, gain, max_log_step, log_scale_bounds = 0.7, 0.5, 0.8, (-0.2, 1.0)
        make = functools.partial(
            nss.adaptive_covariance_factor,
            gain=gain,
            initial_scale=1.5,
            log_scale_bounds=log_scale_bounds,
            max_log_step=max_log_step,
        )
        positions = jax.random.normal(self.key, (30, 2))
        state = base.NSState(base.StateWithLogLikelihood(positions, 0.0, 0.0, 0.0))
        # Means 0.7 (the target), 1.2, 100 (step limit) and 0 (lower bound)
        means = np.array([0.7, 1.2, 100.0, 0.0])
        num_expansions = means[:, None] + np.array([-0.1, 0.1]) * (means[:, None] > 0)

        @jax.jit
        def scales(num_expansions, scale):
            def update(num_expansions, target):
                info = SliceInfo(None, num_expansions, None, None, None)
                params = {"covariance_factor": None, "scale": scale}
                return make(target)(None, state, base.NSInfo(None, info), params)

            return jax.vmap(lambda n: update(n, target)["scale"])(num_expansions), (
                update(num_expansions, None)["scale"]
            )

        adapted, fixed = scales(num_expansions, 1.1)
        steps = np.clip(gain * (means - target), -max_log_step, max_log_step)
        expected = np.exp(np.clip(np.log(1.1) + steps, *log_scale_bounds))
        np.testing.assert_allclose(adapted, expected, rtol=1e-5)
        np.testing.assert_allclose(fixed, 1.1, rtol=1e-6)

        initial = make(target)(None, state, None, {})
        np.testing.assert_allclose(initial["scale"], 1.5, rtol=1e-6)
        factor = initial["covariance_factor"]
        np.testing.assert_allclose(
            factor @ factor.T, np.cov(positions, rowvar=False, ddof=0), rtol=1e-4
        )
        info = base.NSInfo(None, SliceInfo(None, None, None, None, None))
        with self.assertRaisesRegex(ValueError, "no field 'is_moved'"):
            make(target, "is_moved")(None, state, info, initial)

        for name, value in {
            "target": -1.0,
            "gain": -0.1,
            "initial_scale": 0.0,
            "log_scale_bounds": (1.0, -1.0),
            "max_log_step": -0.5,
        }.items():
            with self.assertRaisesRegex(ValueError, name):
                nss.adaptive_covariance_factor(**{name: value})

    @parameterized.named_parameters(
        (
            "nss",
            nss.as_top_level_api,
            {"proposal": nss.covariance_proposal},
            {"cov": 2.0 * np.eye(2)},
        ),
        (
            "swig",
            nss.swig_as_top_level_api,
            {"proposal": nss.coordinate_proposal, "coordinate_order": fixed_order},
            {"widths": np.array([0.5, 2.0])},
        ),
    )
    def test_top_level_api_seams(self, api, hooks, params):
        """Every hook of the top-level APIs reaches the kernel: the proposal, the
        sweep order, the inner kernel parameters (which also seed init) and the
        update strategy. The strategy is built once with the caller's
        num_inner_steps / num_delete, and the updater it returns is the one the
        kernel actually runs."""
        calls = collections.Counter()
        strategy_calls = []
        sentinel = 1234.0

        def counted(name, fn):
            def wrapper(*args, **kwargs):
                calls[name] += 1
                return fn(*args, **kwargs)

            return wrapper

        def recording_strategy(step_fn, num_inner_steps, num_delete):
            strategy_calls.append((num_inner_steps, num_delete))
            inner_update_fn = from_mcmc.update_with_mcmc_take_last(
                step_fn, num_inner_steps, num_delete
            )

            def update_fn(rng_key, state, loglikelihood_0, **step_parameters):
                particles, update_info = inner_update_fn(
                    rng_key, state, loglikelihood_0, **step_parameters
                )
                # tagging the info distinguishes "this updater ran" from
                # "the factory was called and its result discarded"
                return particles, {
                    "sentinel": jnp.full((num_delete,), sentinel),
                    "inner": update_info,
                }

            return update_fn

        algo = api(
            gaussian_logprior,
            gaussian_loglikelihood,
            num_inner_steps=4,
            num_delete=2,
            inner_kernel_params=lambda rng_key, state, info, _: params,
            update_strategy=recording_strategy,
            **{name: counted(name, fn) for name, fn in hooks.items()},
        )
        # the strategy is a build-time seam: consulted once, with what we passed
        self.assertEqual(strategy_calls, [(4, 2)])
        state = algo.init(jax.random.normal(self.key, (20, 2)))
        # init seeds the params with the supplied function, not just the default
        chex.assert_trees_all_close(state.inner_kernel_params, params)

        new_state, info = jax.jit(algo.step)(self.key, state)

        self.assertEqual(set(calls), set(hooks), "a hook was never called")
        # the returned updater is installed, not merely constructed
        chex.assert_trees_all_close(
            info.update_info["sentinel"], jnp.full((2,), sentinel)
        )
        self.assertTrue(info.update_info["inner"].is_accepted.all())
        chex.assert_shape(new_state.particles.position, (20, 2))
        contour = info.particles.loglikelihood.max()
        self.assertTrue(
            (new_state.particles.loglikelihood > contour).all(),
            "a replacement is not above the contour",
        )

    def test_custom_proposal_defaults_to_live_covariance(self):
        """A custom covariance proposal still receives ``cov`` by default."""
        positions = jax.random.normal(self.key, (20, 2))
        algo = nss.as_top_level_api(
            gaussian_logprior,
            gaussian_loglikelihood,
            num_inner_steps=4,
            proposal=lambda *args, cov: nss.covariance_proposal(*args, cov),
        )
        params = algo.init(positions).inner_kernel_params
        self.assertEqual(set(params), {"cov"})
        np.testing.assert_allclose(
            params["cov"], np.cov(positions, rowvar=False, ddof=0), rtol=1e-5
        )


class NestedSamplingStatisticalTest(chex.TestCase):
    """Statistical correctness tests for nested sampling algorithms."""

    def setUp(self):
        super().setUp()
        self.key = jax.random.key(42)

    @classmethod
    def tearDownClass(cls):
        # Release compiled XLA kernels after the heavy end-to-end tests to avoid
        # cumulative memory pressure under pytest-xdist parallel workers.
        jax.clear_caches()
        super().tearDownClass()

    @parameterized.parameters("gaussian", "constant")
    def test_evidence_from_log_weights(self, likelihood):
        """The simulated log weights of a sorted dead set give the analytic evidence."""
        prior_a, prior_b = -3.0, 3.0
        prior_width = prior_b - prior_a
        # Dead points on a grid over the uniform prior, all born from the prior.
        positions = jnp.linspace(prior_a + 0.05, prior_b - 0.05, NUM_PARTICLES)
        if likelihood == "gaussian":
            # Z = ∫[-3,3] (1/6) * exp(-0.5*x²) dx
            loglik = jnp.sort(-0.5 * positions**2)
            evidence = np.sqrt(2 * np.pi) * (norm.cdf(3.0) - norm.cdf(-3.0))
            analytical_log_evidence = np.log(evidence / prior_width)
        else:
            loglik = jnp.full(NUM_PARTICLES, -1.5)
            analytical_log_evidence = -1.5

        mock_info = make_mock_nsinfo(
            positions[:, None],
            loglik,
            jnp.full_like(loglik, -jnp.inf),
            jnp.full_like(loglik, -jnp.log(prior_width)),
        )
        log_weights = utils.log_weights(jax.random.key(789), mock_info, shape=7500)
        log_evidence = jax.scipy.special.logsumexp(log_weights, axis=0)

        self.assertTrue(jnp.all(jnp.isfinite(log_evidence)))
        # 95% interval of the volume simulation
        bias = float(jnp.abs(log_evidence.mean() - analytical_log_evidence))
        self.assertLess(bias, 1.96 * float(log_evidence.std()))
        self.assertLess(bias, 1.0)

    def test_evidence_monotonicity(self):
        """Real NS steps value-check the production integrator: prior volume
        logX strictly decreases, evidence logZ accumulates, and every replaced
        particle beats the death contour."""
        states, dead = _short_ns_run()

        # init_integrator contract: full prior volume, no evidence accumulated yet
        self.assertAlmostEqual(float(states[0].integrator.logX), 0.0, places=6)
        self.assertEqual(float(states[0].integrator.logZ), float("-inf"))

        logX = np.array([state.integrator.logX for state in states])
        logZ = np.array([state.integrator.logZ for state in states[1:]])
        self.assertTrue(np.all(np.diff(logX) < 0), f"prior volume grew: {logX}")
        self.assertTrue(np.all(np.isfinite(logZ)), f"evidence not finite: {logZ}")
        self.assertTrue(np.all(np.diff(logZ) >= 0), f"evidence fell: {logZ}")
        for i, (state, info) in enumerate(zip(states[1:], dead)):
            self.assertGreater(
                np.min(state.particles.loglikelihood),
                np.max(info.particles.loglikelihood),
                f"step {i}: a live point is not above the deleted contour",
            )

    def test_2d_gaussian_evidence(self):
        """End-to-end: NS recovers the analytic evidence of a 2D Gaussian prior
        x correlated-Gaussian likelihood, via the production integrator."""
        prior_mean, prior_cov = jnp.zeros(2), jnp.eye(2)
        like_mean = jnp.array([0.5, -0.5])
        like_cov = jnp.array([[1.0, 0.3], [0.3, 0.6]])

        def logprior(x):
            return stats.multivariate_normal.logpdf(x, prior_mean, prior_cov)

        def loglikelihood(x):
            return stats.multivariate_normal.logpdf(x, like_mean, like_cov)

        # Gaussian x Gaussian: Z = N(prior_mean; like_mean, prior_cov + like_cov)
        analytic_logZ = float(
            stats.multivariate_normal.logpdf(
                prior_mean, like_mean, prior_cov + like_cov
            )
        )

        n_live = 50
        key = jax.random.key(0)
        key, init_key = jax.random.split(key)
        positions = jax.random.multivariate_normal(
            init_key, prior_mean, prior_cov, (n_live,)
        )
        # num_delete=2 exercises the batch-delete path while keeping the compiled
        # kernel small (the kernel vmaps over num_delete replacements); the dynamic
        # termination criterion converges well within the 200-step cap for dim=2.
        algo = nss.as_top_level_api(
            logprior, loglikelihood, num_inner_steps=6, num_delete=2
        )
        state = algo.init(positions)

        step = jax.jit(algo.step)
        for _ in range(200):  # dynamic termination (logZ_live - logZ < -3), capped
            if float(state.integrator.logZ_live - state.integrator.logZ) < -3.0:
                break
            key, sub = jax.random.split(key)
            state, _ = step(sub, state)

        total_logZ = float(
            jnp.logaddexp(state.integrator.logZ, state.integrator.logZ_live)
        )
        self.assertAlmostEqual(total_logZ, analytic_logZ, delta=0.75)

    def test_nnurs_evidence_and_spacing(self):
        """End-to-end: nested NURS recovers the analytic evidence of a 2D Gaussian
        prior x correlated-Gaussian likelihood, and adapts its lattice spacing."""
        like_mean = jnp.array([0.5, -0.5])
        like_cov = jnp.array([[0.3, 0.2], [0.2, 0.3]])
        analytic_logZ = stats.multivariate_normal.logpdf(
            jnp.zeros(2), like_mean, jnp.eye(2) + like_cov
        )
        num_live, num_delete, num_inner_steps, num_steps = 200, 20, 6, 60
        algo = nnurs.as_top_level_api(
            gaussian_logprior,
            lambda x: stats.multivariate_normal.logpdf(x, like_mean, like_cov),
            num_inner_steps,
            num_delete,
        )

        @jax.jit
        def run(rng_key):
            init_key, run_key = jax.random.split(rng_key)
            state = algo.init(jax.random.normal(init_key, (num_live, 2)))

            def one_step(state, key):
                new_state, info = algo.step(key, state)
                # Equal if all moves are rejected: the particle is then a copy.
                is_above = jnp.min(new_state.particles.loglikelihood) >= jnp.max(
                    info.particles.loglikelihood
                )
                scale = state.inner_kernel_params["scale"]
                return new_state, (scale, info.update_info.is_accepted, is_above)

            return jax.lax.scan(one_step, state, jax.random.split(run_key, num_steps))

        state, (scales, is_accepted, is_above) = run(self.key)

        self.assertTrue(is_above.all(), "a live point is below the contour")
        self.assertEqual(is_accepted.shape, (num_steps, num_delete, num_inner_steps))
        move_rate = np.mean(is_accepted, axis=(1, 2))
        # The scale starts at one and follows log s += 0.5 * (move rate - 0.6).
        log_scales = np.concatenate([[0.0], np.cumsum(0.5 * (move_rate - 0.6))])[:-1]
        np.testing.assert_allclose(scales, np.exp(log_scales), rtol=1e-4)
        np.testing.assert_allclose(move_rate[-30:].mean(), 0.6, atol=0.05)

        self.assertLess(state.integrator.logZ_live - state.integrator.logZ, -3.0)
        total_logZ = jnp.logaddexp(state.integrator.logZ, state.integrator.logZ_live)
        self.assertAlmostEqual(float(total_logZ), float(analytic_logZ), delta=0.5)

    def test_swig_2d_gaussian_evidence(self):
        """End-to-end: the SwiG (slice-within-Gibbs) sampler recovers the analytic
        evidence of a 2D Gaussian prior x axis-aligned-Gaussian likelihood."""
        prior_mean, prior_cov = jnp.zeros(2), jnp.eye(2)
        like_mean = jnp.array([0.5, -0.5])
        like_cov = jnp.array([[1.0, 0.0], [0.0, 0.6]])  # axis-aligned: SwiG's regime

        def logprior(x):
            return stats.multivariate_normal.logpdf(x, prior_mean, prior_cov)

        def loglikelihood(x):
            return stats.multivariate_normal.logpdf(x, like_mean, like_cov)

        analytic_logZ = float(
            stats.multivariate_normal.logpdf(
                prior_mean, like_mean, prior_cov + like_cov
            )
        )

        n_live = 50
        key = jax.random.key(0)
        key, init_key = jax.random.split(key)
        positions = jax.random.multivariate_normal(
            init_key, prior_mean, prior_cov, (n_live,)
        )
        algo = nss.swig_as_top_level_api(
            logprior, loglikelihood, num_inner_steps=6, num_delete=2
        )
        state = algo.init(positions)

        step = jax.jit(algo.step)
        for _ in range(200):  # dynamic termination (logZ_live - logZ < -3), capped
            if float(state.integrator.logZ_live - state.integrator.logZ) < -3.0:
                break
            key, sub = jax.random.split(key)
            state, _ = step(sub, state)

        total_logZ = float(
            jnp.logaddexp(state.integrator.logZ, state.integrator.logZ_live)
        )
        self.assertAlmostEqual(total_logZ, analytic_logZ, delta=0.75)

    def test_evidence_integrator_constant_likelihood(self):
        """Telescoping regression: a constant likelihood makes the shells sum to
        the full prior volume, so the integrator must return Z = 1 (logZ_total = 0)
        for any num_live and num_delete. Anchoring shells on the post-deletion
        volume instead biases logZ low by ~1/n, which this catches."""

        def constant_particles(n):
            zeros = jnp.zeros(n)
            return base.StateWithLogLikelihood(
                position=jnp.zeros((n, 1)),
                logdensity=zeros,
                loglikelihood=zeros,  # logL = 0 everywhere
                loglikelihood_birth=jnp.full(n, -jnp.inf),
            )

        def swept_logZ(live, dead, n_iter):
            # accumulate n_iter constant-likelihood deletions in one compiled
            # scan (vs an un-jitted Python loop of eager update_integrator calls)
            def body(integ, _):
                return integrator.update_integrator(integ, live, dead), None

            integ, _ = jax.lax.scan(
                body, integrator.init_integrator(live), None, length=n_iter
            )
            return jnp.logaddexp(integ.logZ, integ.logZ_live)

        for num_live, num_delete in [(20, 1), (20, 4)]:
            # dead shells (logZ) + remaining live volume (logZ_live) = full prior
            total_logZ = float(
                swept_logZ(
                    constant_particles(num_live),
                    constant_particles(num_delete),
                    (num_live * 8) // num_delete,
                )
            )
            self.assertAlmostEqual(
                total_logZ,
                0.0,
                places=2,
                msg=f"constant-L evidence off for "
                f"num_live={num_live}, num_delete={num_delete}",
            )

    @parameterized.parameters((1,), (30,), (100,))
    def test_evidence_integrator_plateau(self, num_delete):
        """Tied likelihoods: 60% of the prior has zero likelihood and the rest has
        three levels. Replacements are drawn exactly, so at every step the evidence
        must match the analytic value and the prior volume the finalised run."""
        num_live, num_steps, num_runs = 100, 100 // num_delete + 2, 200
        lower_edges = jnp.array([0.0, 0.6, 0.75, 0.9])
        levels = jnp.array([-jnp.inf, 0.0, 1.0, 2.0])
        log_evidence = jnp.log(0.15 + 0.15 * jnp.exp(1.0) + 0.1 * jnp.exp(2.0))

        def make_particles(u, birth):
            loglikelihood = levels[jnp.searchsorted(lower_edges, u, side="right") - 1]
            return base.StateWithLogLikelihood(
                u, jnp.zeros_like(u), loglikelihood, jnp.broadcast_to(birth, u.shape)
            )

        def run(rng_key):
            init_key, rng_key = jax.random.split(rng_key)
            live = make_particles(jax.random.uniform(init_key, (num_live,)), jnp.nan)

            def step(carry, rng_key):
                live, integ = carry
                dead_idx, _ = base.delete_fn(base.NSState(live), num_delete)
                dead = jax.tree.map(lambda x: x[dead_idx], live)
                contour = dead.loglikelihood[-1]
                # uniform draws from the part of the prior above the contour
                floor = lower_edges[jnp.searchsorted(levels, contour, side="right")]
                u = floor + (1 - floor) * jax.random.uniform(rng_key, (num_delete,))
                live = jax.tree.map(
                    lambda x, y: x.at[dead_idx].set(y), live, make_particles(u, contour)
                )
                integ = integrator.update_integrator(integ, live, dead)
                total = jnp.logaddexp(integ.logZ, integ.logZ_live)
                return (live, integ), (dead, total, integ.logX)

            keys = jax.random.split(rng_key, num_steps)
            return jax.lax.scan(step, (live, integrator.init_integrator(live)), keys)

        keys = jax.random.split(jax.random.key(0), num_runs)
        (live, _), (dead, log_totals, logX) = jax.jit(jax.vmap(run))(keys)

        standard_error = log_totals.std(axis=0) / jnp.sqrt(num_runs)
        error = jnp.abs(log_totals.mean(axis=0) - log_evidence)
        self.assertTrue(jnp.all(error < 5 * standard_error + 0.01))

        # Same live counts as the post-processing of the finalised run
        dead = jax.tree.map(lambda x: x[0].reshape(-1), dead)
        live = jax.tree.map(lambda x: x[0], live)
        final = utils.finalise(
            base.NSState(live), [base.NSInfo(dead, None)], update_info=False
        )
        num_dead_at_zero = int(jnp.sum(dead.loglikelihood == -jnp.inf))
        num_live_post = utils.compute_num_live(final)[:num_dead_at_zero]
        step_in_plateau = num_dead_at_zero // num_delete
        chex.assert_trees_all_close(
            logX[0, step_in_plateau - 1] if step_in_plateau else 0.0,
            -jnp.sum(1.0 / num_live_post[: step_in_plateau * num_delete]),
            rtol=1e-5,
        )

    def test_reject_constrained_step_rw_evidence(self):
        """End-to-end: NS with a generic random-walk inner kernel (wrapped via
        from_mcmc.reject_constrained_step) recovers the analytic evidence of a 2D
        Gaussian prior x axis-aligned-Gaussian likelihood. Exercises the
        propose-then-reject path and ConstrainedMCMCInfo, which the slice
        samplers bypass."""
        prior_mean, prior_cov = jnp.zeros(2), jnp.eye(2)
        like_mean = jnp.array([0.5, -0.5])
        like_cov = jnp.array([[1.0, 0.0], [0.0, 0.6]])

        def logprior(x):
            return stats.multivariate_normal.logpdf(x, prior_mean, prior_cov)

        def loglikelihood(x):
            return stats.multivariate_normal.logpdf(x, like_mean, like_cov)

        analytic_logZ = float(
            stats.multivariate_normal.logpdf(
                prior_mean, like_mean, prior_cov + like_cov
            )
        )

        n_live = 50
        key = jax.random.key(0)
        key, init_key = jax.random.split(key)
        positions = jax.random.multivariate_normal(
            init_key, prior_mean, prior_cov, (n_live,)
        )
        # num_inner_steps=6 satisfies the >= max(5, 2*dim) = 5 floor for dim=2;
        # num_delete=2 keeps the vmapped replacement kernel compact.
        init_fn, kernel = build_rw_nested_sampler(
            logprior, loglikelihood, num_inner_steps=6, num_delete=2
        )
        state = init_fn(positions)

        step = jax.jit(kernel)
        info = None
        for _ in range(200):  # dynamic termination (logZ_live - logZ < -3), capped
            if float(state.integrator.logZ_live - state.integrator.logZ) < -3.0:
                break
            key, sub = jax.random.split(key)
            state, info = step(sub, state)

        total_logZ = float(
            jnp.logaddexp(state.integrator.logZ, state.integrator.logZ_live)
        )
        self.assertAlmostEqual(total_logZ, analytic_logZ, delta=1.0)
        # the inner update info is the propose-then-reject info, not a SliceInfo
        self.assertIsInstance(info.update_info, from_mcmc.ConstrainedMCMCInfo)

    def test_finalise_combines_dead_and_live(self):
        """finalise concatenates all dead particles with the final live set; per
        its contract the update_info covers the dead steps only, so it is shorter
        than particles by the number of live points (and is None when disabled)."""
        states, dead = _short_ns_run()
        state = states[-1]
        n_live = state.particles.loglikelihood.shape[0]
        n_dead = sum(d.particles.loglikelihood.shape[0] for d in dead)

        final = utils.finalise(state, dead)
        self.assertEqual(final.particles.loglikelihood.shape[0], n_dead + n_live)
        ui_len = jax.tree_util.tree_leaves(final.update_info)[0].shape[0]
        self.assertEqual(ui_len, n_dead)  # dead steps only, no live entry

        final_no_ui = utils.finalise(state, dead, update_info=False)
        self.assertIsNone(final_no_ui.update_info)

    def test_sample_resamples_from_finalised(self):
        """sample draws (with replacement) from the finalised particle set by
        weight: the output has the requested leading dimension and every drawn
        point is one of the finalised particles."""
        states, dead = _short_ns_run()
        final = utils.finalise(states[-1], dead)

        n_samples = 500
        samples = utils.sample(jax.random.key(99), final, shape=n_samples)
        chex.assert_shape(samples.position, (n_samples, 2))
        chex.assert_shape(samples.loglikelihood, (n_samples,))
        self.assertFalse(bool(jnp.any(jnp.isnan(samples.position))))
        # resampling, not generation: every drawn point is a finalised particle
        self.assertTrue(
            bool(
                jnp.all(jnp.isin(samples.loglikelihood, final.particles.loglikelihood))
            )
        )

    def test_nested_sampling_utils_statistical_properties(self):
        """Test statistical properties of nested sampling utility functions."""
        key = jax.random.key(101112)

        # Create realistic mock data
        n_dead = NUM_PARTICLES

        # Generate realistic loglikelihood sequence (increasing)
        base_loglik = jnp.linspace(-10, -1, n_dead)
        noise = jax.random.normal(key, (n_dead,)) * 0.1
        dead_loglik = jnp.sort(base_loglik + noise)

        # Create more realistic birth likelihoods that reflect actual NS behavior
        # Particles can be born at various levels, not just at previous death
        key, subkey = jax.random.split(key)
        birth_noise = jax.random.uniform(subkey, (n_dead,)) * 2.0 - 1.0  # [-1, 1]
        dead_loglik_birth = jnp.concatenate(
            [
                jnp.array([-jnp.inf]),  # First particle born from prior
                dead_loglik[:-1] + birth_noise[1:] * 0.5,  # Others with some variation
            ]
        )
        # Ensure birth likelihoods don't exceed death likelihoods
        dead_loglik_birth = jnp.minimum(dead_loglik_birth, dead_loglik - 0.01)

        mock_info = make_mock_nsinfo(
            jnp.zeros((n_dead, 2)), dead_loglik, dead_loglik_birth, jnp.zeros(n_dead)
        )

        # Test compute_num_live
        num_live = utils.compute_num_live(mock_info)
        chex.assert_shape(num_live, (n_dead,))

        # Basic sanity checks for number of live points
        # NOTE: num_live should NOT be monotonically decreasing in general NS!
        # It follows a sawtooth pattern as particles die and are replenished
        self.assertTrue(
            jnp.all(num_live >= 1), "Should always have at least 1 live point"
        )
        self.assertTrue(
            jnp.all(num_live <= 1000),  # Reasonable upper bound
            "Number of live points should be reasonable",
        )
        self.assertFalse(
            jnp.any(jnp.isnan(num_live)), "Number of live points should not be NaN"
        )

        # Test logX simulation
        n_samples = 100
        logX_seq, logdX_seq = utils.logX(key, mock_info, shape=n_samples)
        chex.assert_shape(logX_seq, (n_dead, n_samples))
        chex.assert_shape(logdX_seq, (n_dead, n_samples))

        # Log volumes should be decreasing
        self.assertTrue(
            jnp.all(logX_seq[1:] <= logX_seq[:-1]), "Log volumes should be decreasing"
        )

        # All log volume elements should be negative (since dX < X)
        finite_logdX = logdX_seq[jnp.isfinite(logdX_seq)]
        if len(finite_logdX) > 0:
            self.assertTrue(
                jnp.all(finite_logdX <= 0.0), "Log volume elements should be negative"
            )

        # Test log_weights function
        log_weights_matrix = utils.log_weights(key, mock_info, shape=n_samples)
        chex.assert_shape(log_weights_matrix, (n_dead, n_samples))

        # Weights should be finite for most particles
        finite_weights = jnp.isfinite(log_weights_matrix)
        self.assertGreater(
            jnp.sum(finite_weights),
            n_dead * n_samples * 0.5,
            "Most weights should be finite",
        )

    def test_effective_sample_size_calculation(self):
        """Test effective sample size calculation."""
        key = jax.random.key(67890)

        # Create mock data with varying weights
        n_dead = NUM_PARTICLES
        dead_loglik = jax.random.uniform(key, (n_dead,)) * 5 - 10  # Range [-10, -5]
        dead_loglik_birth = jnp.full(n_dead, -jnp.inf)

        mock_info = make_mock_nsinfo(
            jnp.zeros((n_dead, 1)),
            jnp.sort(dead_loglik),  # Ensure increasing
            dead_loglik_birth,
            jnp.zeros(n_dead),
        )

        # Calculate ESS
        ess_value = utils.ess(key, mock_info)

        # ESS should be positive and reasonable
        self.assertIsInstance(ess_value, (float, jax.Array))
        self.assertGreater(ess_value, 0.0, "ESS should be positive")
        self.assertLessEqual(
            ess_value, n_dead, "ESS should not exceed number of samples"
        )
        self.assertFalse(jnp.isnan(ess_value), "ESS should not be NaN")


if __name__ == "__main__":
    absltest.main()
