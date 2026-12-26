import functools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

import blackjax.mcmc.hmc as hmc
from blackjax.adaptation.step_size import (
    bisection_monotonic_fn,
    find_reasonable_step_size,
)
from tests.fixtures import BlackJAXTest, std_normal_logdensity


class StepSizeTest(BlackJAXTest):
    def test_reasonable_step_size_crosses_target(self):
        """The search doubles or halves until the acceptance rate crosses the target.

        Its last two step sizes must therefore lie on opposite sides of it.
        """
        reference_state = hmc.init(jnp.full(5, 1.0), std_normal_logdensity)
        rng_key, target = self.next_key(), 0.65

        def kernel_generator(step_size):
            return functools.partial(
                hmc.build_kernel(),
                logdensity_fn=std_normal_logdensity,
                step_size=step_size,
                inverse_mass_matrix=jnp.ones(5),
                num_integration_steps=10,
            )

        @jax.jit
        def acceptance_rate(step_size, iteration):
            key = jax.random.fold_in(rng_key, iteration)
            return kernel_generator(step_size)(key, reference_state)[1].acceptance_rate

        find_step_size = jax.jit(
            lambda initial_step_size: find_reasonable_step_size(
                rng_key, kernel_generator, reference_state, initial_step_size, target
            )
        )
        # Too small: the search goes up. Too large: it goes down.
        for initial, direction in ((0.01, 1), (100.0, -1)):
            with self.subTest(initial_step_size=initial):
                step_size = float(find_step_size(initial))
                doublings = direction * np.log2(step_size / initial)
                iteration = round(doublings)
                self.assertGreaterEqual(iteration, 1, "the search did not move")
                np.testing.assert_allclose(doublings, iteration, atol=1e-5)

                previous = acceptance_rate(step_size / 2.0**direction, iteration - 1)
                last = acceptance_rate(step_size, iteration)
                above, below = (previous, last)[::direction]
                self.assertGreater(float(above), target)
                self.assertLessEqual(float(below), target)

    def test_bisection_keeps_step_size_that_reached_target(self):
        """The first step size within tolerance is kept, whatever is measured later."""
        update = bisection_monotonic_fn(0.8)

        @jax.jit
        def run(step_size, acceptance_rates):
            def body(carry, acceptance_rate):
                carry = update(*carry, acceptance_rate)
                return carry, carry[1]

            state = (jnp.array([-jnp.inf, jnp.inf]), False)
            return jax.lax.scan(body, (state, step_size), acceptance_rates)[1]

        # Acceptance rates, and log2 of the step size after each of them. From 1.0 the
        # search doubles or halves until it has a bracket, then takes the midpoint.
        for name, rates, expected in (
            ("at once", [0.82, 0.1, 0.99, 0.1, 0.99], [0, 0, 0, 0, 0]),
            ("while doubling", [0.99, 0.85, 0.78, 0.1, 0.99], [1, 2, 2, 2, 2]),
            ("while halving", [0.1, 0.75, 0.82, 0.1, 0.99], [-1, -2, -2, -2, -2]),
            ("by bisection", [0.99, 0.1, 0.99, 0.78, 0.1], [1, 0.5, 0.75, 0.75, 0.75]),
            ("never", [0.99, 0.1, 0.99, 0.1, 0.99], [1, 0.5, 0.75, 0.625, 0.6875]),
        ):
            with self.subTest(target_reached=name):
                step_sizes = run(1.0, jnp.array(rates))
                np.testing.assert_allclose(np.log2(step_sizes), expected, atol=1e-6)


if __name__ == "__main__":
    absltest.main()
