import unittest

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

import blackjax
from blackjax.mcmc.random_walk import (
    RWState,
    build_additive_step,
    build_irmh,
    build_rmh_transition_energy,
    rmh_proposal,
)


class AdditiveStepTest(unittest.TestCase):
    def test_one_step_addition(self):
        """New position is an addition to previous position.
        The step raises the log density, so it is accepted with probability 1.
        The random step may depend on the previous position
        """
        rng_key = jax.random.key(0)
        initial_position = jnp.array([50.0])

        def random_step(key, position):
            assert position == initial_position
            return jnp.array([10.0])

        step = build_additive_step()

        new_state, info = step(
            rng_key,
            RWState(position=initial_position, logdensity=-1.0),
            lambda position: 0.0,
            random_step,
        )

        assert info.acceptance_rate == 1.0
        np.testing.assert_allclose(new_state.position, jnp.array([60.0]))


class IRMHTest(unittest.TestCase):
    def proposal_distribution(self, key):
        return jnp.array([10.0])

    def logdensity_accepts(self, position):
        """
        a logdensity that gets maximized after the step
        """
        return 0.0 if all(position - 10.0 < 1e-10) else 0.5

    def test_proposal_is_independent_of_position(self):
        """New position does not depend on previous position"""
        rng_key = jax.random.key(0)
        initial_position = jnp.array([50.0])
        other_position = jnp.array([15000.0])

        step = build_irmh()

        for previous_position in [initial_position, other_position]:
            new_state, state_info = step(
                rng_key,
                RWState(position=previous_position, logdensity=1.0),
                self.logdensity_accepts,
                self.proposal_distribution,
                lambda from_state, to_state: 0.0,
            )
            np.testing.assert_allclose(new_state.position, jnp.array([10.0]))
            np.testing.assert_allclose(state_info.acceptance_rate, 0.367879, rtol=1e-5)

    def test_non_symmetric_proposal(self):
        """
        Given that proposal_logdensity_fn is included,
        thus the proposal is non-symmetric.
        When computing the acceptance of the proposed state
        Then proposal_logdensity_fn value is taken into account
        """
        rng_key = jax.random.key(0)
        initial_position = jnp.array([50.0])

        def test_proposal_logdensity(from_state, to_state):
            return 0.1 if all(from_state.position - 10 < 1e-10) else 0.5

        step = build_irmh()

        for previous_position in [initial_position]:
            _, state_info = step(
                rng_key,
                RWState(position=previous_position, logdensity=1.0),
                self.logdensity_accepts,
                self.proposal_distribution,
                test_proposal_logdensity,
            )

            np.testing.assert_allclose(state_info.acceptance_rate, 0.246597)

    def test_proposal_logdensity_is_evaluated_at_to_state(self):
        """With q evaluated at ``to_state`` the acceptance ratio is
        pi(y) q(x) / (pi(x) q(y)), for pi = N(0, 1) and q = N(0, 4)."""
        logdensity_fn = lambda x: -0.5 * jnp.sum(x**2)
        proposal_distribution = lambda key: 2.0 * jax.random.normal(key, (1,))
        algorithm = blackjax.irmh(
            logdensity_fn,
            proposal_distribution,
            lambda from_state, to_state: -0.125 * jnp.sum(to_state.position**2),
        )
        for seed in range(5):
            key = jax.random.key(seed)
            x = 0.1
            y = float(proposal_distribution(jax.random.split(key)[0])[0])
            _, info = algorithm.step(key, algorithm.init(jnp.array([x])))
            expected = min(1.0, np.exp((0.5 - 0.125) * (x**2 - y**2)))
            np.testing.assert_allclose(info.acceptance_rate, expected, rtol=1e-5)

    def test_proposal_logdensity_is_required(self):
        """``irmh`` and its kernel raise a ``TypeError`` without
        ``proposal_logdensity_fn``. Leaving it out used to accept moves as if the
        proposal were symmetric, which targets pi * q instead of pi."""
        logdensity_fn = lambda x: -0.5 * jnp.sum(x**2)
        proposal_distribution = lambda key: jax.random.normal(key, (1,))
        missing = "missing 1 required positional argument: 'proposal_logdensity_fn'"
        with self.assertRaisesRegex(TypeError, missing):
            blackjax.irmh(logdensity_fn, proposal_distribution)
        state = blackjax.irmh.init(jnp.zeros(1), logdensity_fn)
        with self.assertRaisesRegex(TypeError, missing):
            build_irmh()(jax.random.key(0), state, logdensity_fn, proposal_distribution)


class RMHProposalTest(unittest.TestCase):
    def transition_distribution(self, key, position):
        return jnp.array([10.0])

    def reject(self, key, log_p_accept, previous_proposal, new_proposal):
        return previous_proposal, (False, 0.3, None)

    def accept(self, key, log_p_accept, previous_proposal, new_proposal):
        return new_proposal, (True, 0.5, None)

    def compute_ratio(self, new_state, prev_state):
        return 0.5

    def test_generate_reject(self):
        """
        Steps from previous state,
        Builds a proposal from the new state
        and given that the sampling rule rejects,
        the prev_state is proposed again
        """
        rng_key = jax.random.key(0)

        prev_state = RWState(jnp.array([30.0]), 15.0)

        generate = rmh_proposal(
            logdensity_fn=lambda _: 50.0,
            transition_distribution=self.transition_distribution,
            compute_acceptance_ratio=self.compute_ratio,
            sample_proposal=self.reject,
        )

        sampled_proposal, do_accept, p_accept = generate(rng_key, prev_state)

        assert not do_accept
        assert p_accept == 0.3
        np.testing.assert_allclose(sampled_proposal.position, jnp.array([30.0]))

    def test_generate_accept(self):
        rng_key = jax.random.key(0)
        prev_state = RWState(jnp.array([30.0]), 15.0)

        generate = rmh_proposal(
            logdensity_fn=lambda _: 50.0,
            transition_distribution=self.transition_distribution,
            compute_acceptance_ratio=self.compute_ratio,
            sample_proposal=self.accept,
        )
        sampled_proposal, do_accept, p_accept = generate(rng_key, prev_state)

        np.testing.assert_allclose(sampled_proposal.position, jnp.array([10.0]))


class RMHInfoTest(unittest.TestCase):
    def test_info_has_the_proposal_after_a_rejection(self):
        rmh = blackjax.rmh(lambda x: -0.5 * jnp.sum(x**2), lambda key, x: x + 100.0)
        state = rmh.init(jnp.zeros(1))
        new_state, info = rmh.step(jax.random.key(0), state)
        assert not info.is_accepted
        np.testing.assert_allclose(new_state.position, 0.0)
        np.testing.assert_allclose(info.proposal.position, 100.0)
        np.testing.assert_allclose(info.proposal.logdensity, -5000.0)


class RMHTransitionEnergyTest(unittest.TestCase):
    def test_energy(self):
        one_state = RWState(None, 50.0)
        another_state = RWState(None, 30.0)

        def proposal_logdensity(from_state, to_state):
            return 100 if from_state == one_state else 200

        energy = build_rmh_transition_energy(None)
        np.testing.assert_allclose(energy(one_state, another_state), -30.0)
        np.testing.assert_allclose(energy(another_state, one_state), -50.0)

        energy = build_rmh_transition_energy(proposal_logdensity)
        np.testing.assert_allclose(energy(one_state, another_state), -230)
        np.testing.assert_allclose(energy(another_state, one_state), -150)


if __name__ == "__main__":
    absltest.main()
