import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

import blackjax
import blackjax.smc.resampling as resampling
from blackjax.smc import extend_params


class PartialPosteriorsMutationTest(parameterized.TestCase):
    """Check the mutation target without relying on sampling convergence."""

    @parameterized.parameters(0, 3)
    def test_mutation_preserves_previous_posterior(self, batch_size):
        observations = jnp.array([2.0, -1.0])

        def factory(mask):
            def logposterior(x):
                return -0.5 * jnp.sum(x**2) - 0.5 * jnp.sum(
                    mask * (x[0] - observations) ** 2
                )

            return logposterior

        hmc_step = blackjax.hmc.build_kernel()
        parameters = {
            "step_size": 0.4,
            "inverse_mass_matrix": jnp.ones(1),
            "num_integration_steps": 3,
        }
        sampler = blackjax.partial_posteriors_smc(
            hmc_step,
            blackjax.hmc.init,
            extend_params(parameters),
            resampling.systematic,
            1,
            factory,
            batch_size=batch_size,
        )
        state = sampler.init(jnp.linspace(-1.5, 1.5, 8).reshape(-1, 1), 2)

        @jax.jit
        def step(key, state, mask):
            result, infos = jax.lax.scan(
                lambda s, m: sampler.step(key, s, m), state, mask[None, :]
            )
            return result, jax.tree.map(lambda x: x[0], infos)

        @jax.jit
        def expected_step(chain_keys, positions, previous_mask, mask):
            previous_logposterior = factory(previous_mask)

            def expected_mutation(chain_key, position):
                mcmc_state = blackjax.hmc.init(position, previous_logposterior)
                mcmc_key = jax.random.split(chain_key, 1)[0]
                return hmc_step(
                    mcmc_key, mcmc_state, previous_logposterior, **parameters
                )[0].position

            particles = jax.vmap(expected_mutation)(chain_keys, positions)
            return particles, (
                jax.vmap(factory(mask))(particles)
                - jax.vmap(previous_logposterior)(particles)
            )

        # Include unchanged masks, then two successive data additions.
        for i, mask in enumerate(([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0])):
            mask = jnp.array(mask, dtype=bool if batch_size == 0 else float)
            key = jax.random.key(i)
            result, info = step(key, state, mask)
            updating_key = jax.random.split(key)[0]
            chain_keys = jax.random.split(updating_key, len(state.weights))
            expected_particles, log_weights = expected_step(
                chain_keys, state.particles[info.ancestors], state.data_mask, mask
            )
            log_weights = np.asarray(log_weights)
            unnormalized_weights = np.exp(log_weights - log_weights.max())
            expected_weights = unnormalized_weights / unnormalized_weights.sum()
            expected_log_increment = log_weights.max() + np.log(
                unnormalized_weights.mean()
            )
            np.testing.assert_allclose(
                result.particles, expected_particles, rtol=2e-6, atol=2e-6
            )
            np.testing.assert_allclose(
                result.weights, expected_weights, rtol=2e-6, atol=2e-6
            )
            np.testing.assert_allclose(
                info.log_likelihood_increment,
                expected_log_increment,
                rtol=2e-6,
                atol=2e-6,
            )
            np.testing.assert_array_equal(result.data_mask, mask)
            state = result


if __name__ == "__main__":
    absltest.main()
