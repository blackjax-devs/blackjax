import chex
import jax
import jax.numpy as jnp
from absl.testing import absltest
from jax.flatten_util import ravel_pytree

from blackjax.util import run_inference_algorithm
from blackjax.vi.schrodinger_follmer import SchrodingerFollmerState
from blackjax.vi.schrodinger_follmer import as_top_level_api as schrodinger_follmer
from tests.fixtures import BlackJAXTest, normal_mean_model, std_normal_logdensity


class SchrodingerFollmerTest(BlackJAXTest):
    def test_run_from_initial_position(self):
        algorithm = schrodinger_follmer(std_normal_logdensity, 1, 1)
        state, _ = jax.eval_shape(
            lambda key, position: run_inference_algorithm(
                key, algorithm, num_steps=1, initial_position=position
            ),
            self.next_key(),
            {"x": jax.ShapeDtypeStruct((2,), jnp.float32)},
        )
        expected = SchrodingerFollmerState(
            {"x": jax.ShapeDtypeStruct((2,), jnp.float32)},
            jax.ShapeDtypeStruct((), jnp.float32),
        )
        chex.assert_trees_all_equal_shapes(state, expected)

    def test_coordinate_shape_invariance(self):
        """Leaves of every rank give the same result as one flat vector."""
        position = {
            # The leading axis equals n_inner_samples, so that reducing the
            # wrong axis gives a valid shape and a wrong value.
            "matrix": jnp.zeros((4, 3)),
            "tensor": jnp.zeros((2, 2, 3)),
            "vector": jnp.zeros(3),
            "scalar": jnp.array(0.0),
        }
        flat_position, _ = ravel_pytree(position)

        def logdensity(x):
            return -0.5 * sum(jnp.sum((a - 0.4) ** 2) for a in jax.tree.leaves(x))

        algorithm = schrodinger_follmer(logdensity, n_steps=4, n_inner_samples=4)

        @jax.jit
        def run(key, state):
            return algorithm.step(key, state), algorithm.sample(key, state, 3)

        key = jax.random.key(0)
        (next_state, info), samples = run(key, algorithm.init(position))
        (flat_next_state, flat_info), flat_samples = run(
            key, algorithm.init(flat_position)
        )
        # The pytree and flat programs sum the same float32 terms in different
        # orders, and the drift divides two such sums, so they agree only to a
        # few ulp. A wrong reduction axis is off by O(1).
        atol = 1e-5
        chex.assert_trees_all_close(
            ravel_pytree(info.drift)[0], flat_info.drift, atol=atol
        )
        chex.assert_trees_all_close(
            ravel_pytree(next_state.position)[0], flat_next_state.position, atol=atol
        )
        flattened_samples = jax.vmap(lambda x: ravel_pytree(x)[0])(samples.position)
        chex.assert_trees_all_close(flattened_samples, flat_samples.position, atol=atol)

    def test_samples_keep_the_dtype_of_the_position(self):
        for x64, dtype, logdensity_dtype in (
            (True, jnp.float32, jnp.float32),
            (True, jnp.float32, jnp.float64),
            (False, jnp.float16, jnp.float16),
        ):
            logdensity = lambda x: std_normal_logdensity(x).astype(logdensity_dtype)
            algorithm = schrodinger_follmer(logdensity, 4, 8)
            with jax.enable_x64(x64):
                samples = jax.eval_shape(
                    lambda: algorithm.sample(
                        jax.random.key(0), algorithm.init(jnp.zeros(2, dtype)), 3
                    )
                )
            self.assertEqual(samples.position.dtype, dtype)

    def test_drift_is_relative_to_the_standard_normal(self):
        """The diffusion ends at N(0, I) without a drift towards or away from it.

        For that target every inner sample has the same weight, so the drift does not
        depend on the position. It does if the Gaussian base measure is forgotten.
        """
        algorithm = schrodinger_follmer(std_normal_logdensity, 4, 8)
        key, step = self.next_key(), jax.jit(algorithm.step)
        state = algorithm.init(jnp.zeros(2))
        _, info = step(key, state)
        _, far_info = step(key, state._replace(position=jnp.array([2.0, -3.0])))
        chex.assert_trees_all_close(info.drift, far_info.drift, atol=1e-4)

    def test_recover_posterior(self):
        """Simple Normal mean test"""
        key_observed, key_sample = jax.random.split(self.next_key(), 2)
        true_cov = jnp.array([[1.0, 0.5], [0.5, 2.0]])
        logdensity, posterior_mean, _ = normal_mean_model(
            key_observed, jnp.arange(2.0), true_cov, 25
        )

        # n_steps=100 SDE steps with n_inner_samples=100 drift Monte Carlo
        # samples — previously (50, 25), which gave a variational bias of order
        # ~0.13 on the second posterior component for an unlucky `BlackJAXTest`
        # date-rotated seed (e.g. 2026-05-20 → seed=20260520). Doubling each
        # parameter cuts the worst-seed max-diff from 0.131 → 0.060, giving a
        # comfortable safety margin under `atol=0.1` across 20 sampled daily
        # seeds.
        algorithm = schrodinger_follmer(logdensity, 100, 100)
        initial_state = algorithm.init(jnp.zeros(2))
        samples = jax.jit(lambda k, s: algorithm.sample(k, s, 100))(
            key_sample, initial_state
        )
        chex.assert_trees_all_close(
            samples.position.mean(0), posterior_mean, rtol=1e-2, atol=1e-1
        )


if __name__ == "__main__":
    absltest.main()
