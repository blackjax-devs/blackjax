"""Test the tempered SMC steps and routine"""

import functools

import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
from absl.testing import absltest, parameterized

import blackjax
import blackjax.smc.resampling as resampling
import blackjax.smc.solver as solver
from blackjax import adaptive_tempered_smc, tempered_smc
from blackjax.smc import extend_params
from tests.fixtures import (
    BlackJAXTest,
    random_walk_step,
    run_adaptive_smc,
    run_smc_schedule,
    std_normal_logdensity,
)
from tests.smc import SMCLinearRegressionTestCase


class TemperedSMCTest(SMCLinearRegressionTestCase):
    """Test posterior mean estimate."""

    def test_adaptive_tempered_smc(self):
        num_particles = 100

        rng = np.random.default_rng(np.asarray(jax.random.key_data(self.next_key())))
        x_data = rng.normal(0, 1, size=(1000, 1))
        y_data = 3 * x_data + rng.normal(size=x_data.shape)
        observations = {"x": x_data, "preds": y_data}

        def logprior_fn(x):
            return (
                stats.expon.logpdf(jnp.exp(x[0]), 0, 1) + x[0] + stats.norm.logpdf(x[1])
            )

        loglikelihood_fn = lambda x: self.logdensity_fn(*x, **observations)

        log_scale_init = np.log(rng.exponential(1, num_particles))
        coeffs_init = 3 + 2 * rng.normal(size=num_particles)
        smc_state_init = [log_scale_init, coeffs_init]

        hmc_kernel = blackjax.hmc.build_kernel()
        hmc_init = blackjax.hmc.init

        base_params = extend_params(
            {
                "step_size": 10e-2,
                "inverse_mass_matrix": jnp.eye(2),
                "num_integration_steps": 10,
            }
        )

        # step_size differs per particle in the second run, the rest is shared
        mixed_params = base_params | {
            "step_size": jnp.repeat(base_params["step_size"], num_particles, axis=0)
        }

        for target_ess, hmc_parameters in ((0.5, base_params), (0.75, mixed_params)):
            tempering = adaptive_tempered_smc(
                logprior_fn,
                loglikelihood_fn,
                hmc_kernel,
                hmc_init,
                hmc_parameters,
                resampling.systematic,
                target_ess,
                solver.dichotomy,
                5,
            )
            init_state = tempering.init(smc_state_init)

            result, _ = jax.jit(functools.partial(run_adaptive_smc, tempering.step))(
                self.next_key(), init_state
            )

            np.testing.assert_allclose(
                np.mean(np.exp(result.particles[0])), 1.0, rtol=1e-1
            )
            np.testing.assert_allclose(np.mean(result.particles[1]), 3.0, rtol=1e-1)

    def test_fixed_schedule_tempered_smc(self):
        (
            init_particles,
            logprior_fn,
            loglikelihood_fn,
        ) = self.particles_prior_loglikelihood()

        num_tempering_steps = 10

        lambda_schedule = np.logspace(-5, 0, num_tempering_steps)
        hmc_init = blackjax.hmc.init
        hmc_kernel = blackjax.hmc.build_kernel()
        hmc_parameters = extend_params(
            {
                "step_size": 10e-2,
                "inverse_mass_matrix": jnp.eye(2),
                "num_integration_steps": 10,
            },
        )

        tempering = tempered_smc(
            logprior_fn,
            loglikelihood_fn,
            hmc_kernel,
            hmc_init,
            hmc_parameters,
            resampling.systematic,
            10,
        )
        init_state = tempering.init(init_particles)
        result = jax.jit(functools.partial(run_smc_schedule, tempering.step))(
            self.next_key(), init_state, lambda_schedule
        )
        self.assert_linear_regression_test_case(result)


class AdaptiveScheduleTest(BlackJAXTest):
    """The schedule accounts for the resampling that precedes the reweighting."""

    def test_step_reaches_target_ess(self):
        # Systematic resampling copies the particles exactly 4, 3 and 1 times.
        weights = jnp.array([0.5, 0.375, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0])
        # A zero likelihood at x < 0 gave the others no weight. They are not resampled,
        # so they must not lower the target either.
        particles = jnp.array([0.0, 2.0, 5.0, -1.0, -2.0, -3.0, -4.0, -5.0])
        target_ess = 0.75
        smc = adaptive_tempered_smc(
            lambda x: 0.0,
            lambda x: jnp.where(x < 0, -jnp.inf, -x),
            lambda key, state, logdensity_fn: (state, None),
            blackjax.additive_step_random_walk.init,
            {},
            resampling.systematic,
            target_ess,
            num_mcmc_steps=1,
        )
        state = smc.init(particles)._replace(weights=weights)
        state, _ = jax.jit(smc.step)(self.next_key(), state)
        assert state.tempering_param < 1.0
        np.testing.assert_allclose(
            1 / jnp.sum(state.weights**2), target_ess * len(weights), rtol=1e-3
        )

        # NaN weights, e.g. from a NaN likelihood, must not reach the temperature.
        nan_state = smc.init(particles)._replace(weights=jnp.full(8, jnp.nan))
        nan_state, _ = jax.jit(smc.step)(self.next_key(), nan_state)
        assert nan_state.tempering_param == 0.0


class BatchedTemperedSMCTest(BlackJAXTest):
    @parameterized.parameters("fixed", "adaptive")
    def test_batch_size_does_not_change_the_step(self, schedule):
        """Batching the particles bounds memory; it must not change the result."""
        init_particles = jax.random.normal(self.next_key(), (10, 2))
        algorithm, algorithm_parameters, step_parameters = {
            "fixed": (tempered_smc, {}, (0.5,)),
            "adaptive": (adaptive_tempered_smc, {"target_ess": 0.9}, ()),
        }[schedule]
        step_key = self.next_key()

        def one_step(batch_size):
            tempering = algorithm(
                std_normal_logdensity,
                lambda x: std_normal_logdensity(x - 3.0),
                random_walk_step,
                blackjax.additive_step_random_walk.init,
                extend_params({"scale": 1.0}),
                resampling.systematic,
                num_mcmc_steps=1,
                batch_size=batch_size,
                **algorithm_parameters,
            )
            state = tempering.init(init_particles)
            return jax.jit(tempering.step)(step_key, state, *step_parameters)[0]

        # 3 does not divide 10, so the remainder batch is exercised too.
        expected = one_step(0)
        chex.assert_trees_all_close(one_step(3), expected, rtol=1e-4, atol=1e-6)
        if schedule == "fixed":
            np.testing.assert_allclose(expected.tempering_param, 0.5, rtol=1e-6)
        else:
            assert 0 < expected.tempering_param < 1


def normal_logdensity_fn(x, chol_cov):
    """minus log-density of a centered multivariate normal distribution"""
    dim = chol_cov.shape[0]
    y = jax.scipy.linalg.solve_triangular(chol_cov, x, lower=True)
    normalizing_constant = (
        np.sum(np.log(np.abs(np.diag(chol_cov)))) + dim * np.log(2 * np.pi) / 2.0
    )
    norm_y = jnp.sum(y * y, -1)
    return -(0.5 * norm_y + normalizing_constant)


class NormalizingConstantTest(BlackJAXTest):
    """Test normalizing constant estimate."""

    def test_normalizing_constant(self):
        num_particles = 100
        num_dim = 2

        rng_key = jax.random.key(2356)
        rng_key, cov_key = jax.random.split(rng_key, 2)
        chol_cov = jax.random.uniform(cov_key, shape=(num_dim, num_dim))
        iu = np.triu_indices(num_dim, 1)
        chol_cov = chol_cov.at[iu].set(0.0)
        cov = chol_cov @ chol_cov.T

        logprior_fn = lambda x: stats.multivariate_normal.logpdf(
            x, jnp.zeros((num_dim,)), jnp.eye(num_dim)
        )
        loglikelihood_fn = lambda x: normal_logdensity_fn(x, chol_cov)

        rng_key, init_key = jax.random.split(rng_key, 2)
        x_init = jax.random.normal(init_key, shape=(num_particles, num_dim))

        hmc_init = blackjax.hmc.init
        hmc_kernel = blackjax.hmc.build_kernel()
        hmc_parameters = extend_params(
            {
                "step_size": 10e-2,
                "inverse_mass_matrix": jnp.eye(num_dim),
                "num_integration_steps": 10,
            },
        )

        tempering = adaptive_tempered_smc(
            logprior_fn,
            loglikelihood_fn,
            hmc_kernel,
            hmc_init,
            hmc_parameters,
            resampling.systematic,
            0.9,
            solver.dichotomy,
            10,
        )
        _, log_likelihood = jax.jit(
            functools.partial(run_adaptive_smc, tempering.step)
        )(rng_key, tempering.init(x_init))

        expected_log_likelihood = -0.5 * np.linalg.slogdet(np.eye(num_dim) + cov)[
            1
        ] - num_dim / 2 * np.log(2 * np.pi)

        np.testing.assert_allclose(log_likelihood, expected_log_likelihood, rtol=1e-1)


class HardConstraintTest(BlackJAXTest):
    """The likelihood is zero in part of the prior."""

    def test_evidence_with_elliptical_slice(self):
        """The first pass targets the prior, so it must also visit x < 0."""
        logprior_fn = lambda x: -0.5 * jnp.sum(x**2)
        loglikelihood_fn = lambda x: jnp.where(x[0] > 0, 0.0, -jnp.inf)

        # The elliptical slice sampler takes the prior as its Gaussian and must be
        # given the rest of the tempered posterior.
        elliptical_slice = blackjax.elliptical_slice.build_kernel(
            jnp.ones(1), jnp.zeros(1)
        )

        def without_prior(logposterior_fn):
            return lambda x: logposterior_fn(x) - logprior_fn(x)

        smc = blackjax.tempered_smc(
            logprior_fn,
            loglikelihood_fn,
            lambda key, state, logdensity_fn: elliptical_slice(
                key, state, without_prior(logdensity_fn)
            ),
            lambda x, logdensity_fn: blackjax.elliptical_slice.init(
                x, without_prior(logdensity_fn)
            ),
            {},
            resampling.systematic,
            num_mcmc_steps=5,
        )

        def step(state, inputs):
            key, tempering_param = inputs
            state, info = smc.step(key, state, tempering_param)
            return state, info.log_likelihood_increment

        particles = jax.random.normal(self.next_key(), (10_000, 1))
        state, increments = jax.lax.scan(
            step,
            smc.init(particles),
            (jax.random.split(self.next_key(), 3), jnp.array([0.1, 0.5, 1.0])),
        )
        np.testing.assert_allclose(increments.sum(), np.log(0.5), atol=0.06)
        np.testing.assert_allclose(
            state.particles.mean(), np.sqrt(2 / np.pi), atol=0.05
        )

    def _hard_constraint_smc(self, algorithm, **parameters):
        """A standard normal prior of which the likelihood keeps x > 0.5."""
        smc = algorithm(
            std_normal_logdensity,
            lambda x: jnp.where(x[0] > 0.5, 0.0, -jnp.inf),
            random_walk_step,
            blackjax.additive_step_random_walk.init,
            extend_params({"scale": 1.0}),
            resampling.systematic,
            num_mcmc_steps=1,
            **parameters,
        )
        return smc, smc.init(jax.random.normal(self.next_key(), (10_000, 1)))

    def test_adaptive_schedule_leaves_temperature_zero(self):
        """With 31% of the particles feasible, a target of 50% is out of reach."""
        smc, state = self._hard_constraint_smc(adaptive_tempered_smc, target_ess=0.5)
        state, info = jax.jit(smc.step)(self.next_key(), state)
        # The likelihood is constant where it is not zero: one step is enough.
        np.testing.assert_allclose(state.tempering_param, 1.0)
        np.testing.assert_allclose(state.weights.sum(), 1.0, rtol=1e-3)
        np.testing.assert_array_equal(state.weights[state.particles[:, 0] <= 0.5], 0.0)
        np.testing.assert_allclose(
            info.log_likelihood_increment, stats.norm.logsf(0.5), atol=0.08
        )

    def test_step_to_the_same_temperature_keeps_uniform_weights(self):
        smc, state = self._hard_constraint_smc(tempered_smc)
        state, info = jax.jit(smc.step)(self.next_key(), state, 0.0)
        np.testing.assert_allclose(state.weights, 1e-4, rtol=1e-3)
        np.testing.assert_allclose(info.log_likelihood_increment, 0.0, atol=1e-5)


if __name__ == "__main__":
    absltest.main()
