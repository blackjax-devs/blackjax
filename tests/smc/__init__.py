import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np

from tests.fixtures import BlackJAXTest


class SMCLinearRegressionTestCase(BlackJAXTest):
    def logdensity_fn(self, log_scale, coefs, preds, x):
        """Linear regression"""
        scale = jnp.exp(log_scale)
        y = jnp.dot(x, coefs)
        return jnp.sum(stats.norm.logpdf(preds, y, scale))

    def logprior_fn(self, log_scale, coefs):
        return log_scale + stats.norm.logpdf(log_scale) + stats.norm.logpdf(coefs)

    def particles_prior_loglikelihood(self):
        # Seeded from the test key, so that a failure can be replayed.
        rng = np.random.default_rng(np.asarray(jax.random.key_data(self.next_key())))

        x_data = rng.normal(size=(1000, 1))
        y_data = 3 * x_data + rng.normal(size=x_data.shape)
        observations = {"x": x_data, "preds": y_data}

        logprior_fn = lambda x: self.logprior_fn(**x)
        loglikelihood_fn = lambda x: self.logdensity_fn(**x, **observations)

        num_particles = 100
        log_scale_init = rng.normal(size=num_particles)
        coeffs_init = rng.normal(size=num_particles)
        init_particles = {"log_scale": log_scale_init, "coefs": coeffs_init}

        return init_particles, logprior_fn, loglikelihood_fn

    def assert_linear_regression_test_case(self, result):
        np.testing.assert_allclose(
            np.mean(np.exp(result.particles["log_scale"])), 1.0, rtol=1e-1
        )
        np.testing.assert_allclose(np.mean(result.particles["coefs"]), 3.0, rtol=1e-1)
