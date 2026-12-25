import functools

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

import blackjax.mcmc.hmc as hmc
from blackjax.adaptation.step_size import find_reasonable_step_size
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


if __name__ == "__main__":
    absltest.main()
