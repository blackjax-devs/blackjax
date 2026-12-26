import collections

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from optax import adam, sgd

import blackjax
from blackjax.vi.svgd import (
    SVGDState,
    build_kernel,
    init,
    median_heuristic,
    rbf_kernel,
)
from tests.fixtures import BlackJAXTest, normal_mean_model


class SVGDUnitTest(BlackJAXTest):
    """Unit tests for SVGD building blocks."""

    def setUp(self):
        super().setUp()
        self.optimizer = adam(1e-2)
        self.svgd = blackjax.svgd(lambda x: -x, self.optimizer)

    # ---- rbf_kernel ----

    def test_rbf_kernel_value(self):
        """The kernel is ``exp(-|x - y|^2 / length_scale)`` over all the leaves."""
        x = {"a": jnp.array([1.0]), "b": jnp.array([0.0, 0.5])}
        y = {"a": jnp.array([0.0]), "b": jnp.array([1.0, 1.0])}
        np.testing.assert_allclose(rbf_kernel(x, y), np.exp(-2.25), rtol=1e-6)
        value = rbf_kernel(x, y, length_scale=0.5)
        np.testing.assert_allclose(value, np.exp(-4.5), rtol=1e-6)

    # ---- median_heuristic ----

    def test_median_heuristic_value(self):
        """The length scale is ``median(distances)^2 / log(n)``, in a new dict."""
        particles = {"a": jnp.array([[0.0], [3.0], [0.0]]), "b": jnp.array([0.0, 4, 9])}
        params = {"length_scale": 1.0, "extra": 2.0}
        updated = median_heuristic(params, particles)

        # Pairwise distances: 5, 9 and sqrt(9 + 25) = 5.83.
        np.testing.assert_allclose(
            updated["length_scale"], 34.0 / np.log(3.0), rtol=1e-5
        )
        self.assertEqual(updated["extra"], 2.0)
        self.assertEqual(params, {"length_scale": 1.0, "extra": 2.0})

    def test_median_heuristic_single_particle_preserves_length_scale(self):
        """median_heuristic preserves length_scale when given a single particle."""
        particles = jnp.array([[2.0, -1.0]])
        params = {"length_scale": 2.5}
        updated = median_heuristic(params, particles)
        np.testing.assert_allclose(updated["length_scale"], 2.5)

    def test_median_heuristic_coincident_particles_avoids_zero_length_scale(self):
        """median_heuristic falls back to a positive length_scale when median distance is 0."""
        particles = jnp.ones((5, 2))
        updated = median_heuristic({"length_scale": 2.5}, particles)
        np.testing.assert_allclose(updated["length_scale"], 2.5)

        updated_nonpositive = median_heuristic({"length_scale": 0.0}, particles)
        np.testing.assert_allclose(updated_nonpositive["length_scale"], 1.0)

    def test_svgd_steps_stay_finite_for_single_and_coincident_particles(self):
        """Multi-step SVGD stays finite for single-particle and coincident initializations."""
        for particles in (jnp.array([[2.0, -1.0]]), jnp.ones((5, 2))):
            state = self.svgd.init(particles)

            def scan_step(carry, _):
                return self.svgd.step(carry), None

            final_state, _ = jax.lax.scan(scan_step, state, None, length=3)
            assert jnp.all(jnp.isfinite(final_state.particles))
            assert jnp.isfinite(final_state.kernel_parameters["length_scale"])
            assert float(final_state.kernel_parameters["length_scale"]) > 0.0

    # ---- build_kernel / step ----

    def test_kernel_step_follows_stein_direction(self):
        """One gradient step matches Algorithm 1 of Liu and Wang (2016) in NumPy."""
        particles = np.random.default_rng(0).normal(size=(6, 2))
        length_scale, learning_rate = 2.0, 0.1
        score = lambda x: 1.0 - 3.0 * x

        direction = np.zeros_like(particles)
        for j, y in enumerate(particles):
            for x in particles:
                k = np.exp(-np.sum((x - y) ** 2) / length_scale)
                grad_k = -2.0 * (x - y) / length_scale * k
                direction[j] += (k * score(x) + grad_k) / len(particles)

        optimizer = sgd(learning_rate)
        state = init(jnp.asarray(particles), {"length_scale": length_scale}, optimizer)
        kernel = jax.jit(build_kernel(optimizer), static_argnums=(1, 2))
        new_state = kernel(state, score, rbf_kernel)
        self.assertIsInstance(new_state, SVGDState)
        np.testing.assert_allclose(
            new_state.particles, particles + learning_rate * direction, rtol=1e-5
        )

    def test_step_does_not_mutate_kernel_parameters(self):
        """A step changes neither the caller's dict, the old state nor the default."""
        particles = jnp.array([[0.0], [5.0], [10.0]])
        params = {"length_scale": 1.0}
        for state in (self.svgd.init(particles, params), self.svgd.init(particles)):
            new_state = self.svgd.step(state)
            assert new_state.kernel_parameters["length_scale"] != 1.0
            self.assertEqual(state.kernel_parameters["length_scale"], 1.0)
        self.assertEqual(params, {"length_scale": 1.0})
        independent_state = self.svgd.init(particles)
        self.assertEqual(independent_state.kernel_parameters["length_scale"], 1.0)

    def test_step_in_scan_preserves_ordered_kernel_parameters(self):
        """An SVGD step preserves OrderedDict carry structure under lax.scan."""
        particles = jnp.array([[0.0], [5.0], [10.0]])
        params = collections.OrderedDict(length_scale=1.0)
        state = self.svgd.init(particles, params)

        def scan_step(carry, _):
            return self.svgd.step(carry), None

        final_state, _ = jax.lax.scan(scan_step, state, None, length=2)

        self.assertIsInstance(final_state.kernel_parameters, collections.OrderedDict)


class SvgdTest(BlackJAXTest):
    def test_recover_posterior(self):
        """Simple Normal mean test"""
        key_observed, key_init = jax.random.split(self.next_key(), 2)
        true_cov = jnp.array([[1.0, 0.5], [0.5, 2.0]])
        logdensity, posterior_mean, _ = normal_mean_model(
            key_observed, jnp.arange(2.0), true_cov, 20
        )

        svgd = blackjax.svgd(jax.grad(logdensity), adam(0.2))
        state = svgd.init(jax.random.normal(key_init, (50, 2)))
        step = jax.jit(svgd.step)  # type: ignore[attr-defined]
        for _ in range(200):
            state = step(state)

        error = jnp.linalg.norm(posterior_mean - state.particles.mean(0))
        self.assertAlmostEqual(error, 0.0, delta=0.1)


if __name__ == "__main__":
    absltest.main()
