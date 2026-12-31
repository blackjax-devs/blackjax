"""Test the tempered SMC steps and routine"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest

import blackjax
import blackjax.smc.resampling as resampling
from blackjax import adaptive_tempered_smc, tempered_smc
from blackjax.smc import extend_params
from blackjax.smc.waste_free import update_waste_free, waste_free_smc
from tests.fixtures import (
    BlackJAXTest,
    random_walk_step,
    run_adaptive_smc,
    run_smc_schedule,
    std_normal_logdensity,
)
from tests.smc import SMCLinearRegressionTestCase


class WasteFreeSMCTest(SMCLinearRegressionTestCase):
    """Test posterior mean estimate."""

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
            None,
            waste_free_smc(100, 4),
        )
        init_state = tempering.init(init_particles)
        result = jax.jit(functools.partial(run_smc_schedule, tempering.step))(
            self.next_key(), init_state, lambda_schedule
        )
        self.assert_linear_regression_test_case(result)


class Update_waste_free_multivariate_particles(BlackJAXTest):
    def test_update_waste_free_multivariate_particles(self):
        """
        Given resampled multivariate particles,
        when updating with waste free, they are joined
        by the result of iterating the MCMC chain to
        get a bigger set of particles.
        """
        num_resampled, p = 5, 3
        n_particles = num_resampled * p
        resampled_particles = jax.random.normal(jax.random.key(0), (num_resampled, 3))
        update, _ = waste_free_smc(n_particles, p)(
            blackjax.additive_step_random_walk.init,
            std_normal_logdensity,
            functools.partial(random_walk_step, scale=0.1),
            n_particles,
        )

        updated_particles, infos = jax.jit(update)(
            jax.random.split(jax.random.key(10), num_resampled), resampled_particles, {}
        )

        # The resampled particles come first, then the p - 1 states of each chain.
        chains = infos.proposal.position
        assert infos.is_accepted.shape == (num_resampled, p - 1)
        assert infos.is_accepted.any(), "no move was accepted"
        expected = [resampled_particles]
        for start, proposals, accepted in zip(
            resampled_particles, chains, infos.is_accepted
        ):
            for proposal, is_accepted in zip(proposals, accepted):
                start = proposal if is_accepted else start
                expected.append(start[None])
        np.testing.assert_array_equal(updated_particles, np.concatenate(expected))


class BatchedWasteFreeSMCTest(SMCLinearRegressionTestCase):
    """Verify batch_size > 0 paths run correctly in waste-free SMC."""

    def test_adaptive_tempered_smc_waste_free_batched(self):
        """adaptive_tempered_smc + waste_free_smc with batch_size > 0 should converge."""
        (
            init_particles,
            logprior_fn,
            loglikelihood_fn,
        ) = self.particles_prior_loglikelihood()

        hmc_init = blackjax.hmc.init
        hmc_kernel = blackjax.hmc.build_kernel()
        hmc_parameters = extend_params(
            {
                "step_size": 10e-2,
                "inverse_mass_matrix": jnp.eye(2),
                "num_integration_steps": 5,
            }
        )

        tempering = adaptive_tempered_smc(
            logprior_fn,
            loglikelihood_fn,
            hmc_kernel,
            hmc_init,
            hmc_parameters,
            resampling.systematic,
            0.5,
            update_strategy=waste_free_smc(100, 4),
            num_mcmc_steps=None,
            batch_size=5,
        )
        init_state = tempering.init(init_particles)

        result, _ = jax.jit(functools.partial(run_adaptive_smc, tempering.step))(
            self.next_key(), init_state
        )

        self.assert_linear_regression_test_case(result)


def test_waste_free_set_num_mcmc_steps():
    with pytest.raises(ValueError, match="with a num_mcmc_steps parameter"):
        update_waste_free(
            lambda x: x, lambda x: 1, lambda x: 1, 100, 10, 3, num_mcmc_steps=50
        )


def test_waste_free_p_non_divier():
    with pytest.raises(ValueError, match="p must be a divider"):
        waste_free_smc(100, 3)


if __name__ == "__main__":
    absltest.main()
