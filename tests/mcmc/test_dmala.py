"""Finite-state references for the binary Metropolis-adjusted Langevin kernel."""

import itertools

import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

import blackjax
from blackjax.mcmc import dmala
from tests.fixtures import BlackJAXTest


def _logdensity(x):
    return (
        jnp.array([0.4, -0.7, 0.2]) @ x
        + 0.8 * x[0] * x[1]
        - 0.55 * x[1] * x[2]
        + 0.35 * x[0] * x[1] * x[2]
        + 0.2 * jnp.sin(x[0] + 2 * x[2])
    )


def _reference(alpha):
    """Enumerate equation (1), using NumPy and analytic derivatives."""
    states = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
    x0, x1, x2 = states.T
    values = (
        states @ np.array([0.4, -0.7, 0.2])
        + 0.8 * x0 * x1
        - 0.55 * x1 * x2
        + 0.35 * x0 * x1 * x2
        + 0.2 * np.sin(x0 + 2 * x2)
    )
    gradients = np.column_stack(
        [
            0.4 + 0.8 * x1 + 0.35 * x1 * x2 + 0.2 * np.cos(x0 + 2 * x2),
            -0.7 + 0.8 * x0 - 0.55 * x2 + 0.35 * x0 * x2,
            0.2 - 0.55 * x1 + 0.35 * x0 * x1 + 0.4 * np.cos(x0 + 2 * x2),
        ]
    )
    # Normalise the Gaussian-form weights over all eight discrete states;
    # do not reuse the implementation's Bernoulli/log-sigmoid arithmetic.
    means = states + alpha * gradients / 2
    weights = -np.sum((states[None, :, :] - means[:, None, :]) ** 2, axis=-1) / (
        2 * alpha
    )
    q = np.exp(weights - weights.max(axis=1, keepdims=True))
    q /= q.sum(axis=1, keepdims=True)
    target = np.exp(values - values.max())
    target /= target.sum()
    acceptance = np.minimum(1, target[None, :] * q.T / (target[:, None] * q))
    transition = q * acceptance
    transition[np.diag_indices(8)] += 1 - transition.sum(axis=1)
    return states, target, q, acceptance, transition


class DMALATest(BlackJAXTest):
    """Tests for :mod:`blackjax.mcmc.dmala`."""

    @parameterized.parameters(jnp.float32, jnp.float64)
    def test_proposal_matches_enumerated_gaussian_weights(self, dtype):
        @jax.jit
        def proposal_probabilities(positions, alpha):
            states = jax.vmap(lambda x: dmala.init(x, _logdensity))(positions)
            logprob = lambda x, y: dmala._proposal_logprob(x, y, alpha)
            return jnp.exp(
                jax.vmap(jax.vmap(logprob, (None, 0)), (0, None))(states, states)
            )

        for alpha in (0.2, 0.7, 4.0):
            positions, target, expected, _, _ = _reference(alpha)
            with jax.enable_x64(dtype == jnp.float64):
                actual = proposal_probabilities(
                    jnp.asarray(positions, dtype=dtype), alpha
                )
                self.assertEqual(actual.dtype, dtype)
                actual_row_sums = np.asarray(actual.sum(axis=1))
                q = np.asarray(actual)
            msg = f"alpha={alpha}"
            np.testing.assert_allclose(q, expected, rtol=2e-6, atol=1e-7, err_msg=msg)
            np.testing.assert_allclose(actual_row_sums, 1, atol=1e-6, err_msg=msg)
            # Exact transition using these independently validated proposal weights.
            p = q * np.minimum(1, target[None, :] * q.T / (target[:, None] * q))
            p[np.diag_indices(8)] += 1 - p.sum(axis=1)
            np.testing.assert_allclose(
                target[:, None] * p, (target[:, None] * p).T, atol=1e-8, err_msg=msg
            )
            np.testing.assert_allclose(target @ p, target, atol=1e-8, err_msg=msg)

    def test_actual_kernel_matches_finite_transition_matrix(self):
        count = 4096
        keys = jax.random.split(jax.random.key(19), 8 * count).reshape((8, count))

        @jax.jit
        def one_step(positions, alpha):
            algorithm = blackjax.dmala(_logdensity, alpha)
            initial = jax.vmap(algorithm.init)(positions)
            samples, info = jax.vmap(jax.vmap(algorithm.step, (0, None)))(keys, initial)
            cached = (samples.logdensity, samples.logdensity_grad)
            recomputed = jax.vmap(jax.vmap(jax.value_and_grad(_logdensity)))(
                samples.position
            )
            return samples.position, info, cached, recomputed

        encode = lambda x: (np.asarray(x) @ np.array([4, 2, 1])).astype(np.int32)
        for alpha in (0.2, 0.7, 4.0):
            msg = f"alpha={alpha}"
            positions, _, _, acceptance, transition = _reference(alpha)
            samples, info, cached, recomputed = one_step(jnp.asarray(positions), alpha)
            proposed_indices = encode(info.proposal.position)
            expected_acceptance = acceptance[np.arange(8)[:, None], proposed_indices]
            np.testing.assert_allclose(
                info.acceptance_rate,
                expected_acceptance,
                rtol=2e-6,
                atol=1e-7,
                err_msg=msg,
            )
            observed = np.stack(
                [np.bincount(row, minlength=8) / count for row in encode(samples)]
            )
            standard_error = np.sqrt(transition * (1 - transition) / count)
            np.testing.assert_array_less(
                np.abs(observed - transition), 7 * standard_error + 0.003, err_msg=msg
            )
            self.assertTrue(bool(jnp.any(info.is_accepted)), msg)
            self.assertTrue(bool(jnp.any(~info.is_accepted)), msg)
            np.testing.assert_allclose(cached[0], recomputed[0], atol=1e-6, err_msg=msg)
            np.testing.assert_allclose(cached[1], recomputed[1], atol=1e-6, err_msg=msg)

    @parameterized.named_parameters(
        ("typed_key_compiled", True, True),
        ("legacy_key_eager", False, False),
    )
    def test_pytree_binary_state_and_key_api(self, typed_key, compiled):
        fn = lambda x: 0.3 * jnp.sum(x["vector"]) - 0.8 * x["scalar"]
        algorithm = blackjax.dmala(fn, 0.6)
        initial = {"vector": jnp.array([0, 1], dtype=jnp.int32), "scalar": False}
        initialise = jax.jit(algorithm.init) if compiled else algorithm.init
        state = initialise(initial)
        step = jax.jit(algorithm.step) if compiled else algorithm.step
        key = jax.random.key(4) if typed_key else jax.random.PRNGKey(4)
        new_state, info = step(key, state)
        for before, after in zip(
            jax.tree.leaves(state.position), jax.tree.leaves(new_state.position)
        ):
            self.assertEqual(after.shape, before.shape)
            self.assertEqual(after.dtype, before.dtype)
            self.assertEqual(after.dtype, jnp.float32)
            self.assertTrue(bool(jnp.all((after == 0) | (after == 1))))
        self.assertTrue(bool(jnp.isfinite(info.acceptance_rate)))
        self.assertGreaterEqual(float(info.acceptance_rate), 0.0)
        self.assertLessEqual(float(info.acceptance_rate), 1.0)
        self.assertEqual(info.proposal.position.keys(), initial.keys())

    def test_extreme_finite_logits_keep_transition_information_finite(self):
        fn = lambda x: 1000 * jnp.sum(x)
        algorithm = blackjax.dmala(fn, 1.0)
        state = algorithm.init(jnp.zeros(3))
        new_state, info = jax.jit(algorithm.step)(self.next_key(), state)
        chex.assert_tree_all_finite((info.acceptance_rate, new_state))

    def test_low_level_kernel_and_traced_step_size_match_top_level(self):
        key = self.next_key()
        algorithm = blackjax.dmala(_logdensity, 0.7)
        state = algorithm.init(jnp.zeros(3))
        kernel = blackjax.dmala.build_kernel()
        direct = jax.jit(lambda alpha: kernel(key, state, _logdensity, alpha))(0.7)
        expected = algorithm.step(key, state)
        chex.assert_trees_all_close(direct, expected, rtol=2e-6, atol=1e-7)


if __name__ == "__main__":
    absltest.main()
