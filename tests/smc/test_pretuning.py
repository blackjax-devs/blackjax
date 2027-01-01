import unittest

import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

import blackjax
from blackjax.smc import extend_params, resampling
from blackjax.smc.pretuning import (
    build_pretune,
    esjd,
    init,
    update_parameter_distribution,
)
from tests.fixtures import (
    BlackJAXTest,
    run_smc_schedule,
    std_normal_logdensity,
)
from tests.smc import SMCLinearRegressionTestCase


class TestMeasureOfChainMixing(unittest.TestCase):
    previous_position = np.array([jnp.array([10.0, 15.0]), jnp.array([3.0, 4.0])])

    next_position = np.array([jnp.array([20.0, 30.0]), jnp.array([9.0, 12.0])])

    def test_measure_of_chain_mixing_identity(self):
        """
        Given identity matrix and 1. acceptance probability
        then the mixing is the square of norm 2.
        """
        m = np.eye(2)

        acceptance_probabilities = np.array([1.0, 1.0])
        chain_mixing = esjd(m)(
            self.previous_position, self.next_position, acceptance_probabilities
        )
        np.testing.assert_allclose(chain_mixing[0], 325)
        np.testing.assert_allclose(chain_mixing[1], 100)

    def test_measure_of_chain_mixing_with_non_1_acceptance_rate(self):
        """
        Given identity matrix
        then the mixing is the square of norm 2. multiplied by the acceptance rate
        """
        m = np.eye(2)

        acceptance_probabilities = np.array([0.5, 0.2])
        chain_mixing = esjd(m)(
            self.previous_position, self.next_position, acceptance_probabilities
        )
        np.testing.assert_allclose(chain_mixing[0], 162.5)
        np.testing.assert_allclose(chain_mixing[1], 20)

    def test_measure_of_chain_mixing_with_correlations(self):
        """d' M d and |L d|^2, with M = L L', agree only for a diagonal M."""
        m = np.array([[2.0, 0.6], [0.6, 1.0]])
        chain_mixing = esjd(m)(self.previous_position, self.next_position, np.ones(2))
        d = self.next_position - self.previous_position
        np.testing.assert_allclose(chain_mixing, np.sum((d @ m) * d, 1), rtol=1e-5)

    def test_measure_of_chain_mixing(self):
        m = np.array([[3, 0], [0, 5]])

        previous_position = np.array([jnp.array([10.0, 15.0]), jnp.array([3.0, 4.0])])

        next_position = np.array([jnp.array([20.0, 30.0]), jnp.array([9.0, 12.0])])

        acceptance_probabilities = np.array([1.0, 1.0])

        chain_mixing = esjd(m)(
            previous_position, next_position, acceptance_probabilities
        )

        assert chain_mixing.shape == (2,)
        np.testing.assert_allclose(chain_mixing[0], 10 * 10 * 3 + 15 * 15 * 5)
        np.testing.assert_allclose(chain_mixing[1], 6 * 6 * 3 + 8 * 8 * 5)


class TestUpdateParameterDistribution(BlackJAXTest):
    def setUp(self):
        super().setUp()
        self.previous_position = np.array(
            [jnp.array([10.0, 15.0]), jnp.array([10.0, 15.0]), jnp.array([3.0, 4.0])]
        )
        self.next_position = np.array(
            [jnp.array([20.0, 30.0]), jnp.array([10.0, 15.0]), jnp.array([9.0, 12.0])]
        )

    def test_update_multi_sigmas(self):
        """
        Given an extremely good mixing on one chain, and that the alpha parameter
        is 0, then the parameters of that chain with a slight mutation due to
        noise are reused, for all the parameters of the chain together.
        """
        key = jax.random.key(20270101)
        sigma_b = jnp.array([[1e-3, 2e-3], [3e-3, 4e-3], [5e-3, 6e-3]])
        (
            new_parameter_distribution,
            chain_mixing_measurement,
        ) = jax.jit(
            update_parameter_distribution, static_argnames="measure_of_chain_mixing"
        )(
            key,
            {
                "param_a": jnp.array([1.0, 2.0, 3.0]),
                "param_b": jnp.array([[5.0, 6.0], [6.0, 7.0], [4.0, 5.0]]),
            },
            self.previous_position,
            self.next_position,
            measure_of_chain_mixing=lambda x, y, z: jnp.array([1.0, 0.0, 0.0]),
            alpha=0,
            sigma_parameters={"param_a": 0.0001, "param_b": sigma_b},
            acceptance_probability=None,
        )
        np.testing.assert_allclose(chain_mixing_measurement, np.array([1.0, 0, 0]))

        np.testing.assert_allclose(
            new_parameter_distribution["param_a"], jnp.array([1.0, 1.0, 1.0]), rtol=1e-3
        )
        # A sigma with the shape of the parameter scales each element.
        noise_key = jax.random.split(jax.random.split(key)[0])[1]
        noise = jax.random.normal(noise_key, (6,), "float32").reshape(3, 2)
        np.testing.assert_allclose(
            new_parameter_distribution["param_b"],
            np.array([5.0, 6.0]) + np.asarray(sigma_b) * np.asarray(noise),
            atol=1e-6,
        )
        # Every chain has its own noise, although all come from the same chain.
        for values in new_parameter_distribution.values():
            assert len(np.unique(values, axis=0)) == 3

    def test_no_chain_moves(self):
        """
        Given that alpha is 0 and that no chain moved, then the weights are equal,
        and stratified resampling keeps the parameters of every chain once.
        """
        new_parameter_distribution, _ = update_parameter_distribution(
            self.next_key(),
            {"param_a": jnp.array([1.0, 2.0, 3.0])},
            self.previous_position,
            self.previous_position,
            measure_of_chain_mixing=lambda x, y, z: jnp.zeros(3),
            alpha=0,
            sigma_parameters={"param_a": 0.0},
            acceptance_probability=None,
        )
        np.testing.assert_array_equal(
            new_parameter_distribution["param_a"], [1.0, 2.0, 3.0]
        )

    @parameterized.parameters(((1000,),), ((1000, 2),))
    def test_same_shape_parameters_get_independent_noise(self, shape):
        """Parameters of the same shape are perturbed by independent draws."""
        # All parameters start at zero and every chain gets the same weight, so the
        # resampled values are the noise draws themselves.
        num_chains = shape[0]
        new_parameter_distribution, _ = update_parameter_distribution(
            self.next_key(),
            {"step_size": jnp.zeros(shape), "num_integration_steps": jnp.zeros(shape)},
            self.previous_position,
            self.next_position,
            measure_of_chain_mixing=lambda x, y, z: jnp.ones(num_chains),
            alpha=0,
            sigma_parameters={"step_size": 1.0, "num_integration_steps": 1.0},
            acceptance_probability=None,
        )
        step_size_samples = np.ravel(new_parameter_distribution["step_size"])
        integration_steps_samples = np.ravel(
            new_parameter_distribution["num_integration_steps"]
        )
        correlation = np.corrcoef(step_size_samples, integration_steps_samples)[0, 1]
        assert abs(correlation) < 0.2


class PretuningSMCTest(SMCLinearRegressionTestCase):
    def setUp(self):
        super().setUp()
        self.key = jax.random.key(53)

    def test_tempered(self):
        (
            init_particles,
            logprior_fn,
            loglikelihood_fn,
        ) = self.particles_prior_loglikelihood()

        num_particles = 100
        sampling_key, step_size_key, integration_steps_key = jax.random.split(
            self.next_key(), 3
        )
        integration_steps_distribution = jnp.round(
            jax.random.uniform(
                integration_steps_key, (num_particles,), minval=1, maxval=100
            )
        ).astype(int)

        step_sizes_distribution = jax.random.uniform(
            step_size_key, (num_particles,), minval=0, maxval=0.1
        )

        # Fixes inverse_mass_matrix and distribution for the other two parameters.
        initial_parameters = dict(
            inverse_mass_matrix=extend_params(jnp.eye(2)),
            step_size=step_sizes_distribution,
            num_integration_steps=integration_steps_distribution,
        )
        assert initial_parameters["step_size"].shape == (num_particles,)
        assert initial_parameters["num_integration_steps"].shape == (num_particles,)

        pretune = build_pretune(
            blackjax.hmc.init,
            blackjax.hmc.build_kernel(),
            alpha=1,
            n_particles=num_particles,
            sigma_parameters={"step_size": 0.01, "num_integration_steps": 2},
            natural_parameters=["num_integration_steps"],
            positive_parameters=["step_size"],
        )

        step = blackjax.smc.pretuning.build_kernel(
            blackjax.tempered_smc,
            logprior_fn,
            loglikelihood_fn,
            blackjax.hmc.build_kernel(),
            blackjax.hmc.init,
            resampling.systematic,
            num_mcmc_steps=3,
            pretune_fn=pretune,
        )

        def loop(rng_key, state):
            return run_smc_schedule(
                lambda key, state, lmbda: step(key, state, tempering_param=lmbda),
                rng_key,
                state,
                jnp.logspace(-5, 0, 10),
            )

        initial_state = init(
            blackjax.tempered_smc.init, init_particles, initial_parameters
        )
        result = jax.jit(loop)(sampling_key, initial_state)
        self.assert_linear_regression_test_case(result.sampler_state)
        assert set(result.parameter_override.keys()) == {
            "step_size",
            "num_integration_steps",
            "inverse_mass_matrix",
        }
        assert result.parameter_override["step_size"].shape == (num_particles,)
        assert result.parameter_override["num_integration_steps"].shape == (
            num_particles,
        )
        assert all(result.parameter_override["step_size"] > 0)
        assert all(result.parameter_override["num_integration_steps"] > 0)

    def test_natural_parameters_clamped_to_at_least_one(self):
        """build_pretune must guarantee natural parameters stay >= 1 even when the
        RW + rounding step would otherwise produce 0 (regression test).

        This exercises the boundary case where num_integration_steps starts at 1
        with high sigma (σ=2), so Gaussian RW perturbations can cross 0. Without
        the clamp fix, about one particle in six would end with 0 integration
        steps, which is degenerate for HMC (no chain progress).
        """
        num_particles = 100
        pretune = build_pretune(
            blackjax.hmc.init,
            blackjax.hmc.build_kernel(),
            alpha=1,
            n_particles=num_particles,
            sigma_parameters={"step_size": 0.01, "num_integration_steps": 2},
            natural_parameters=["num_integration_steps"],
            positive_parameters=["step_size"],
        )
        particles = jax.random.normal(self.next_key(), (num_particles, 2))
        initial_parameters = dict(
            inverse_mass_matrix=extend_params(jnp.eye(2)),
            step_size=jnp.ones(num_particles) * 0.05,
            num_integration_steps=jnp.ones(num_particles, dtype=int),
        )
        unchanged = dict(initial_parameters)

        # Only the key is traced: jit would pass a copy of a traced state.
        parameters = jax.jit(
            lambda key: pretune(
                key,
                init(blackjax.tempered_smc.init, particles, initial_parameters),
                std_normal_logdensity,
            )
        )(self.next_key())

        for name, value in unchanged.items():
            assert initial_parameters[name] is value, f"{name} was overwritten"

        steps = np.asarray(parameters["num_integration_steps"])
        assert np.all(steps >= 1), f"num_integration_steps below 1: {steps}"
        assert np.any(steps > 1), "the parameters were not perturbed"

    def test_batch_size_does_not_change_the_step(self):
        """Batching the particles bounds memory; it must not change the result."""
        num_particles = 10
        init_particles = jax.random.normal(self.next_key(), (num_particles, 2))

        def one_step(batch_size):
            pretune = build_pretune(
                blackjax.hmc.init,
                blackjax.hmc.build_kernel(),
                alpha=1,
                n_particles=num_particles,
                sigma_parameters={"step_size": 0.01},
                positive_parameters=["step_size"],
                batch_size=batch_size,
            )
            kernel = blackjax.smc.pretuning.build_kernel(
                blackjax.tempered_smc,
                std_normal_logdensity,
                lambda x: std_normal_logdensity(x - 1.0),
                blackjax.hmc.build_kernel(),
                blackjax.hmc.init,
                resampling.systematic,
                num_mcmc_steps=1,
                pretune_fn=pretune,
                batch_size=batch_size,
            )
            initial_parameters = dict(
                inverse_mass_matrix=extend_params(jnp.eye(2)),
                step_size=jnp.full(num_particles, 0.05),
                num_integration_steps=extend_params(5),
            )
            state = init(blackjax.tempered_smc.init, init_particles, initial_parameters)
            return jax.jit(kernel)(jax.random.key(0), state, tempering_param=0.5)[0]

        expected = one_step(0)
        # 3 does not divide 10, so the remainder batch is exercised too.
        batched = one_step(3)
        chex.assert_trees_all_close(
            batched.sampler_state, expected.sampler_state, rtol=1e-5
        )
        chex.assert_trees_all_close(
            batched.parameter_override, expected.parameter_override, rtol=1e-5
        )


if __name__ == "__main__":
    absltest.main()
