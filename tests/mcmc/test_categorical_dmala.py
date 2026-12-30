"""Finite-state references for the categorical Metropolis-adjusted Langevin kernel."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

import blackjax
from blackjax.mcmc import categorical_dmala, dmala
from tests.fixtures import BlackJAXTest

# Two variables with three categories and one with two: 18 states of 8 numbers.
FIELD = np.array([0.5, -0.3, 0.1, 0.0, 0.7, -0.4, 0.2, -0.6])
COUPLING = np.zeros((8, 8))
COUPLING[[0, 1, 2, 4, 3], [3, 4, 5, 7, 6]] = [0.9, 0.4, -0.7, 0.8, -0.5]
ALPHAS = (0.4, 1.4, 8.0)


def _logdensity(x):
    z = jnp.concatenate([x["three"].ravel(), x["two"]])
    return FIELD @ z + z @ COUPLING @ z + 0.6 * z[0] * z[4] * z[7] + 0.3 * z[1] ** 3


def _unravel(z):
    return {"three": z[..., :6].reshape((*z.shape[:-1], 2, 3)), "two": z[..., 6:]}


def _states():
    eye3, eye2 = np.eye(3), np.eye(2)
    return np.array(
        [
            np.concatenate([eye3[i], eye3[j], eye2[k]])
            for i, j, k in itertools.product(range(3), range(3), range(2))
        ]
    )


def _reference(alpha):
    """Enumerate equation (1) of the paper, using NumPy and analytic derivatives."""
    z = _states()
    values = (
        z @ FIELD
        + np.einsum("si,ij,sj->s", z, COUPLING, z)
        + 0.6 * z[:, 0] * z[:, 4] * z[:, 7]
        + 0.3 * z[:, 1] ** 3
    )
    gradients = FIELD + z @ (COUPLING + COUPLING.T)
    gradients[:, 0] += 0.6 * z[:, 4] * z[:, 7]
    gradients[:, 4] += 0.6 * z[:, 0] * z[:, 7]
    gradients[:, 7] += 0.6 * z[:, 0] * z[:, 4]
    gradients[:, 1] += 0.9 * z[:, 1] ** 2
    # Normalise the Gaussian-form weights over all states; do not reuse the softmax
    # over the categories of one variable.
    means = z + alpha * gradients / 2
    weights = -np.sum((z[None] - means[:, None]) ** 2, axis=-1) / (2 * alpha)
    q = np.exp(weights - weights.max(axis=1, keepdims=True))
    q /= q.sum(axis=1, keepdims=True)
    target = np.exp(values) / np.exp(values).sum()
    acceptance = np.minimum(1, target[None, :] * q.T / (target[:, None] * q))
    transition = q * acceptance
    transition[np.diag_indices(len(z))] += 1 - transition.sum(axis=1)
    return target, q, acceptance, transition


def _index(position):
    three = np.asarray(position["three"]).argmax(axis=-1)
    return 6 * three[..., 0] + 2 * three[..., 1] + np.argmax(position["two"], axis=-1)


class CategoricalDMALATest(BlackJAXTest):
    """Tests for :mod:`blackjax.mcmc.categorical_dmala`."""

    @parameterized.parameters(jnp.float32, jnp.float64)
    def test_proposal_matches_enumerated_gaussian_weights(self, dtype):
        @jax.jit
        def proposal_probabilities(positions, alpha):
            states = jax.vmap(lambda x: categorical_dmala.init(x, _logdensity))(
                positions
            )
            logprob = lambda x, y: categorical_dmala._proposal_logprob(x, y, alpha)
            return jnp.exp(
                jax.vmap(jax.vmap(logprob, (None, 0)), (0, None))(states, states)
            )

        with jax.enable_x64(dtype == jnp.float64):
            positions = _unravel(jnp.asarray(_states(), dtype=dtype))
            for alpha in ALPHAS:
                actual = proposal_probabilities(positions, alpha)
                self.assertEqual(actual.dtype, dtype)
                np.testing.assert_allclose(
                    actual, _reference(alpha)[1], rtol=5e-6, err_msg=f"alpha={alpha}"
                )

    def test_kernel_matches_finite_transition_matrix(self):
        num_draws, num_states = 4096, 18
        keys = jax.random.split(self.next_key(), (num_states, num_draws))
        # Integer one-hot vectors are converted by ``init``.
        positions = _unravel(jnp.asarray(_states(), dtype=jnp.int32))

        @jax.jit
        def one_step(alpha):
            algorithm = blackjax.categorical_dmala(_logdensity, alpha)
            initial = jax.vmap(algorithm.init)(positions)
            new_state, info = jax.vmap(jax.vmap(algorithm.step, (0, None)))(
                keys, initial
            )
            cached = (new_state.logdensity, new_state.logdensity_grad)
            recomputed = jax.vmap(jax.vmap(jax.value_and_grad(_logdensity)))(
                new_state.position
            )
            return new_state.position, info, cached, recomputed

        for alpha in ALPHAS:
            msg = f"alpha={alpha}"
            target, _, acceptance, transition = _reference(alpha)
            np.testing.assert_allclose(target @ transition, target, atol=1e-12)
            samples, info, cached, recomputed = one_step(alpha)
            for leaf in jax.tree.leaves(samples):
                self.assertEqual(leaf.dtype, jnp.float32)
                self.assertTrue(bool(jnp.all((leaf == 0) | (leaf == 1))), msg)
                self.assertTrue(bool(jnp.all(leaf.sum(axis=-1) == 1)), msg)
            np.testing.assert_allclose(
                info.acceptance_rate,
                acceptance[np.arange(num_states)[:, None], _index(info.proposal[0])],
                rtol=1e-5,
                err_msg=msg,
            )
            observed = np.stack(
                [np.bincount(r, minlength=num_states) for r in _index(samples)]
            )
            standard_error = np.sqrt(transition * (1 - transition) / num_draws)
            np.testing.assert_array_less(
                np.abs(observed / num_draws - transition),
                7 * standard_error + 0.003,
                err_msg=msg,
            )
            self.assertTrue(bool(jnp.any(~info.is_accepted)), msg)
            jax.tree.map(
                lambda x, y: np.testing.assert_allclose(x, y, atol=1e-5, err_msg=msg),
                cached,
                recomputed,
            )

    def test_two_categories_match_the_binary_sampler(self):
        def binary_logdensity(x):
            return 0.4 * x[0] - 0.7 * x[1] + 0.8 * x[0] * x[1] ** 2

        bits = jnp.array(list(itertools.product([0.0, 1.0], repeat=2)))
        one_hot = jnp.stack([1 - bits, bits], axis=-1)

        def probabilities(module, positions, logdensity_fn, alpha):
            states = jax.vmap(lambda x: module.init(x, logdensity_fn))(positions)
            logprob = lambda x, y: module._proposal_logprob(x, y, alpha)
            return jax.vmap(jax.vmap(logprob, (None, 0)), (0, None))(states, states)

        # One-hot vectors of two categories are at squared distance 2, bits at 1.
        binary, categorical = jax.jit(
            lambda alpha: (
                probabilities(dmala, bits, binary_logdensity, alpha),
                probabilities(
                    categorical_dmala,
                    one_hot,
                    lambda x: binary_logdensity(x[:, 1]),
                    2 * alpha,
                ),
            )
        )(0.7)
        np.testing.assert_allclose(categorical, binary, rtol=1e-5)


if __name__ == "__main__":
    absltest.main()
