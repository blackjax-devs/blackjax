import functools
import itertools

import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
from absl.testing import absltest, parameterized
from jax.flatten_util import ravel_pytree
from scipy import stats as scipy_stats

import blackjax
from blackjax.mcmc import metrics
from blackjax.mcmc.barker import _barker_pdf, _barker_sample, _log1pexp
from blackjax.util import run_inference_algorithm
from tests.fixtures import std_normal_logdensity


class BarkerSamplingTest(chex.TestCase):
    def test_nd(self):
        n_samples = 100_000

        key = jax.random.key(1234)
        m, a, scale = (
            jnp.array([1.0, 0.5, 0.0, 0.0]),
            jnp.array([1.0, -2.0, 10.0, 0.0]),
            0.5,
        )

        metric = metrics.default_metric(jnp.eye(4))
        keys = jax.random.split(key, n_samples)
        samples = jax.jit(jax.vmap(lambda k: _barker_sample(k, m, a, scale, metric)))(
            keys
        )

        # Moments of the density, one integral per coordinate.
        grid = jnp.linspace(-10, 10, 50_000)[:, None]
        density = _barker_pdf(grid, m, a, scale)
        for power in (1, 2):
            chex.assert_trees_all_close(
                jnp.mean(samples**power, 0),
                jnp.trapezoid(grid**power * density, grid, axis=0),
                atol=1e-2,
                rtol=1e-2,
                custom_message=f"moment {power}",
            )

    def test_python_float_position(self):
        """An eager step takes the position as it is; jit turns it into an array."""
        sampler = blackjax.barker(std_normal_logdensity, 0.5)
        state, key = sampler.init(1.0), jax.random.key(0)
        chex.assert_trees_all_close(
            sampler.step(key, state), jax.jit(sampler.step)(key, state), rtol=1e-5
        )


class BarkerPreconditioiningTest(chex.TestCase):
    @parameterized.product(diagonal=[True, False], pytree=[True, False])
    def test_riemannian_acceptance_probability(self, diagonal, pytree):
        """The acceptance ratio includes the position-dependent Gaussian base."""
        base_mass = np.array([[1.0, 0.3], [0.3, 1.5]])
        if diagonal:
            base_mass = np.diag(np.diag(base_mass))

        def mass_matrix(position):
            flat_position, _ = ravel_pytree(position)
            mass = jnp.asarray(base_mass) / (1 + jnp.sum(flat_position**2))
            return jnp.diag(mass) if diagonal else mass

        def proposal_logpdf(destination, origin, step_size):
            mass = base_mass / (1 + origin @ origin)
            cholesky = np.linalg.cholesky(mass)
            displacement = cholesky.T @ (destination - origin)
            gradient = np.linalg.solve(cholesky, -origin)
            return (
                scipy_stats.multivariate_normal.logpdf(
                    destination, mean=origin, cov=step_size**2 * np.linalg.inv(mass)
                )
                + origin.size * np.log(2)
                - np.logaddexp(0, -displacement * gradient).sum()
            )

        position = (
            {"a": jnp.array(1.0), "b": jnp.array([-0.5])}
            if pytree
            else jnp.array([1.0, -0.5])
        )

        @jax.jit
        def step(rng_key, step_size):
            sampler = blackjax.barker(std_normal_logdensity, step_size, mass_matrix)
            return sampler.step(rng_key, sampler.init(position))[1]

        x = np.asarray(ravel_pytree(position)[0], dtype=np.float64)
        for step_size, seed in itertools.product([0.5, 1.0, 2.0], [2, 5]):
            info = step(jax.random.key(seed), step_size)
            y = np.asarray(ravel_pytree(info.proposal.position)[0], dtype=np.float64)
            log_ratio = (
                -0.5 * (y @ y - x @ x)
                + proposal_logpdf(x, y, step_size)
                - proposal_logpdf(y, x, step_size)
            )
            expected = np.exp(min(0.0, log_ratio))
            chex.assert_trees_all_close(
                info.acceptance_rate,
                expected,
                atol=1e-6,
                rtol=1e-6,
                custom_message=f"step_size={step_size}, seed={seed}",
            )

    @parameterized.parameters(["diagonal", "dense", "low_rank", "riemannian"])
    def test_moves_scale_with_inverse_mass_matrix(self, metric):
        """Without a gradient the move has covariance step_size**2 * M^{-1}, so that the
        covariance found by window adaptation can be used as inverse mass matrix."""
        step_size = 0.3
        inverse_mass_matrix = np.array([[4.0, 0.6], [0.6, 0.25]])
        if metric == "diagonal":
            inverse_mass_matrix = np.diag([4.0, 0.25])
            argument = jnp.array([4.0, 0.25])
        elif metric == "dense":
            argument = jnp.asarray(inverse_mass_matrix)
        elif metric == "low_rank":
            sigma, U = np.array([2.0, 0.5]), np.array([[0.6], [0.8]])
            argument = metrics.LowRankInverseMassMatrix(
                jnp.asarray(sigma), jnp.asarray(U), jnp.array([3.0])
            )
            inverse_mass_matrix = np.outer(sigma, sigma) * (np.eye(2) + 2 * U @ U.T)
        else:
            mass_matrix = jnp.asarray(np.linalg.inv(inverse_mass_matrix))
            argument = lambda position: mass_matrix

        sampler = blackjax.barker(lambda x: 0.0 * jnp.sum(x), step_size, argument)
        state = sampler.init(jnp.zeros(2))
        keys = jax.random.split(jax.random.key(0), 100_000)
        _, info = jax.jit(jax.vmap(sampler.step, in_axes=(0, None)))(keys, state)
        np.testing.assert_allclose(
            np.cov(np.asarray(info.proposal.position).T) / step_size**2,
            inverse_mass_matrix,
            rtol=5e-2,
            atol=2e-2,
        )

    def test_preconditioning_matrix(self):
        """Test two different ways of using pre-conditioning matrix has exactly same effect.

        We follow the discussion in Appendix G of the Barker 2020 paper.
        """
        # The two chains only differ by rounding, which float32 makes visible.
        self.enterContext(jax.enable_x64())

        key = jax.random.key(1234)
        init_key, inference_key = jax.random.split(key, 2)

        # setup some 2D multivariate normal model
        # setup sampling mean and cov
        true_x = jnp.array([0.0, 1.0])
        # Few observations and a strong correlation, so that the direction of each
        # move depends on the preconditioned gradient.
        data = jax.random.normal(init_key, shape=(5,)) * true_x[1] + true_x[0]

        # some non-diagonal positive-defininte matrix for pre-conditioning
        inv_mass_matrix = jnp.array([[1.0, 0.9], [0.9, 2.0]])
        metric = metrics.default_metric(inv_mass_matrix)

        # define barker kernel two ways
        # non-scaled, use pre-conditioning
        def logdensity(x, data):
            mu_prior = stats.norm.logpdf(x[0], loc=0, scale=1)
            sigma_prior = stats.uniform.logpdf(x[1], 0.0, 3.0)
            return mu_prior + sigma_prior + jnp.sum(stats.norm.logcdf(data, x[0], x[1]))

        logposterior_fn1 = functools.partial(logdensity, data=data)
        barker1 = blackjax.barker(logposterior_fn1, 1e-1, inv_mass_matrix)

        # scaled, trivial pre-conditioning
        def scaled_logdensity(x_scaled, data, metric):
            x = metric.scale(x_scaled, x_scaled, inv=True, trans=False)
            return logdensity(x, data)

        logposterior_fn2 = functools.partial(
            scaled_logdensity, data=data, metric=metric
        )
        barker2 = blackjax.barker(logposterior_fn2, 1e-1, jnp.eye(2))

        def run(sampler, position):
            _, positions = run_inference_algorithm(
                rng_key=inference_key,
                initial_position=position,
                inference_algorithm=sampler,
                transform=lambda state, info: state.position,
                num_steps=20,
            )
            return positions

        @jax.jit
        def run_both():
            true_x_trans = metric.scale(true_x, true_x, inv=False, trans=True)
            unscale = lambda s: metric.scale(s, s, inv=True, trans=False)
            return run(barker1, true_x), jax.vmap(unscale)(run(barker2, true_x_trans))

        # states should be the exact same with same random key after transforming
        states1, states2_trans = run_both()
        self.assertGreater(len(np.unique(states1[:, 0])), 1, "the chain never moved")
        np.testing.assert_allclose(states1, states2_trans, rtol=1e-5, atol=1e-8)

    @parameterized.parameters(["gaussian", "riemannian"])
    def test_invariance(self, metric):
        logpdf = lambda x: -0.5 * jnp.sum(x**2)

        n_samples, m_steps = 10_000, 50

        key = jax.random.key(1234)
        init_key, inference_key = jax.random.split(key, 2)
        inference_keys = jax.random.split(inference_key, n_samples)
        if metric == "gaussian":
            inv_mass_matrix = jnp.ones((2,))
            metric = metrics.default_metric(inv_mass_matrix)
        else:
            # bit of a random metric but we are testing invariance, not efficiency
            metric = metrics.gaussian_riemannian(
                lambda x: 1 / jnp.sum(1 + jnp.sum(x**2)) * jnp.eye(2)
            )

        barker = blackjax.barker(logpdf, 0.5, metric)
        init_samples = jax.random.normal(init_key, shape=(n_samples, 2))

        def loop(state, key_):
            return barker.step(key_, state)[0], None

        def get_samples(init_sample, key_):
            state = barker.init(init_sample)
            state, _ = jax.lax.scan(loop, state, jax.random.split(key_, m_steps))
            return state.position

        samples = jax.jit(jax.vmap(get_samples))(init_samples, inference_keys)
        # now we test the distance versus a Gaussian
        chex.assert_trees_all_close(
            jnp.mean(samples, 0), jnp.zeros((2,)), atol=1e-1, rtol=1e-1
        )
        chex.assert_trees_all_close(
            jnp.cov(samples.T), jnp.eye(2), atol=1e-1, rtol=1e-1
        )


class BarkerNumericalStabilityTest(chex.TestCase):
    @parameterized.parameters(jnp.float32, jnp.float64)
    def test_log1pexp_values_and_gradients(self, dtype):
        with jax.enable_x64(dtype == jnp.float64):
            values = jnp.array(
                [-1000.0, -100.0, -1.0, 0.0, 1.0, 100.0, 1000.0], dtype=dtype
            )
            value_and_grad = jax.jit(jax.value_and_grad(lambda x: _log1pexp(x).sum()))
            actual, gradient = value_and_grad(values)
            host = np.asarray(values, dtype=np.float64)
            expected = np.logaddexp(0.0, host).sum()
            # Stable sigmoid, including both saturated tails and its derivative at zero.
            expected_grad = np.exp(-np.logaddexp(0.0, -host))
            chex.assert_trees_all_close(actual, expected, rtol=1e-6)
            chex.assert_trees_all_close(gradient, expected_grad, atol=1e-7, rtol=1e-6)

    @parameterized.parameters(
        (jnp.float32, False), (jnp.float32, True), (jnp.float64, False)
    )
    def test_accept_improving_proposal_with_large_gradient(self, dtype, pytree):
        with jax.enable_x64(dtype == jnp.float64):
            # A finite Gaussian state can have logistic corrections beyond exp's range.
            # Use a larger initial position in float64 to exercise that dtype's range too.
            initial = 20.0 if dtype == jnp.float32 else 60.0
            position = jnp.array([initial], dtype=dtype)
            if pytree:
                position = {"x": position}
            logdensity = lambda x: -0.5 * sum(jnp.sum(v**2) for v in jax.tree.leaves(x))
            algorithm = blackjax.barker(logdensity, step_size=initial / 2)
            state = algorithm.init(position)
            new_state, info = jax.jit(algorithm.step)(jax.random.key(2), state)
            proposed = float(jax.tree.leaves(info.proposal.position)[0][0])
            delta = proposed - initial
            # Independent Gaussian target and forward/reverse Barker proposal ratio.
            log_accept = (
                0.5 * (initial**2 - proposed**2)
                + np.logaddexp(0.0, initial * delta)
                - np.logaddexp(0.0, -proposed * delta)
            )
            self.assertGreater(log_accept, 0.0)
            self.assertEqual(float(info.acceptance_rate), 1.0)
            self.assertTrue(bool(info.is_accepted))
            chex.assert_trees_all_equal(new_state.position, info.proposal.position)


if __name__ == "__main__":
    absltest.main()
