import itertools

import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
from absl.testing import absltest, parameterized
from jax.flatten_util import ravel_pytree
from scipy.special import ellipj

import blackjax.mcmc.integrators as integrators
from blackjax.mcmc.integrators import esh_dynamics_momentum_update_one_step
from blackjax.mcmc.metrics import LowRankInverseMassMatrix
from blackjax.util import generate_unit_vector


def HarmonicOscillator(inv_mass_matrix, k=1.0, m=1.0):
    """Potential and Kinetic energy of an harmonic oscillator."""

    def neg_potential_energy(q):
        return -jnp.sum(0.5 * k * jnp.square(q["x"]))

    def kinetic_energy(p, position=None):
        del position
        v = jnp.multiply(inv_mass_matrix, p["x"])
        return jnp.sum(0.5 * jnp.dot(v, p["x"]))

    return neg_potential_energy, kinetic_energy


def PlanetaryMotion(inv_mass_matrix):
    """Potential and kinetic energy for planar planetary motion."""

    def neg_potential_energy(q):
        return 1.0 / jnp.power(q["x"] ** 2 + q["y"] ** 2, 0.5)

    def kinetic_energy(p, position=None):
        del position
        z = jnp.stack([p["x"], p["y"]], axis=-1)
        return 0.5 * jnp.dot(inv_mass_matrix, z**2)

    return neg_potential_energy, kinetic_energy


def MultivariateNormal(inv_mass_matrix):
    """Potential and kinetic energy for a multivariate normal distribution."""

    def log_density(q):
        q, _ = ravel_pytree(q)
        return stats.multivariate_normal.logpdf(q, jnp.zeros_like(q), inv_mass_matrix)

    def kinetic_energy(p, position=None):
        del position
        p, _ = ravel_pytree(p)
        return 0.5 * p.T @ inv_mass_matrix @ p

    return log_density, kinetic_energy


mvnormal_position_init = {
    "a": 0.0,
    "b": jnp.asarray([1.0, 2.0, 3.0]),
    "c": jnp.ones((2, 1)),
}
_, unravel_fn = ravel_pytree(mvnormal_position_init)
mvnormal_momentum_init = {
    "a": jnp.asarray(0.53288144),
    "b": jnp.asarray([0.25310317, 1.3788314, -0.13486017]),
    "c": jnp.asarray([[-0.59082425], [1.2088736]]),
}

cov = jnp.asarray(
    [
        [5.9959664, 1.1494889, -1.0420643, -0.6328479, -0.20363973, 2.1600752],
        [1.1494889, 1.3504763, -0.3601517, -0.98311526, 1.1569028, -1.4185406],
        [-1.0420643, -0.3601517, 6.3011055, -2.0662997, -0.10126236, 1.2898219],
        [-0.6328479, -0.98311526, -2.0662997, 4.82699, -2.575554, 2.5724294],
        [-0.20363973, 1.1569028, -0.10126236, -2.575554, 3.35319, -2.9411654],
        [2.1600752, -1.4185406, 1.2898219, 2.5724294, -2.9411654, 6.3740206],
    ]
)

# Validated numerically
mvnormal_position_end = unravel_fn(
    jnp.asarray([0.38887993, 0.85231394, 2.7879136, 3.0339851, 0.5856687, 1.9291426])
)
mvnormal_momentum_end = unravel_fn(
    jnp.asarray([0.46576163, 0.23854092, 1.2518811, -0.35647452, -0.742138, 1.2552949])
)

examples = {
    "harmonic_oscillator": {
        "model": HarmonicOscillator,
        "num_steps": 100,
        "step_size": 0.01,
        "q_init": {"x": 0.0},
        "p_init": {"x": 1.0},
        "q_final": {"x": jnp.sin(1.0)},
        "p_final": {"x": jnp.cos(1.0)},
        "inv_mass_matrix": jnp.array([1.0]),
    },
    "planetary_motion": {
        "model": PlanetaryMotion,
        "num_steps": 628,
        "step_size": 0.01,
        "q_init": {"x": 1.0, "y": 0.0},
        "p_init": {"x": 0.0, "y": 1.0},
        "q_final": {"x": 1.0, "y": 0.0},
        "p_final": {"x": 0.0, "y": 1.0},
        "inv_mass_matrix": jnp.array([1.0, 1.0]),
    },
    "multivariate_normal": {
        "model": MultivariateNormal,
        "num_steps": 16,
        "step_size": 0.005,
        "q_init": mvnormal_position_init,
        "p_init": mvnormal_momentum_init,
        "q_final": mvnormal_position_end,
        "p_final": mvnormal_momentum_end,
        "inv_mass_matrix": cov,
    },
}

algorithms = {
    "velocity_verlet": {"algorithm": integrators.velocity_verlet, "precision": 1e-4},
    "mclachlan": {"algorithm": integrators.mclachlan, "precision": 1e-4},
    "yoshida": {"algorithm": integrators.yoshida, "precision": 1e-4},
    "omelyan": {"algorithm": integrators.omelyan, "precision": 1e-4},
    "implicit_midpoint": {
        "algorithm": integrators.implicit_midpoint,
        "precision": 1e-4,
    },
    "isokinetic_velocity_verlet": {"algorithm": integrators.isokinetic_velocity_verlet},
    "isokinetic_mclachlan": {"algorithm": integrators.isokinetic_mclachlan},
    "isokinetic_yoshida": {"algorithm": integrators.isokinetic_yoshida},
    "isokinetic_omelyan": {"algorithm": integrators.isokinetic_omelyan},
}


class IntegratorTest(chex.TestCase):
    """Test the numerical accuracy of trajectory integrators.

    We compare the evolution of the trajectory to analytical integration, and
    the conservation of energy. JAX's default float precision is 32bit; it is
    possible to change it to 64bit but only at startup. It is thus impossible
    to test both in the same run; we run the tests with the lower precision.
    """

    @parameterized.parameters(
        itertools.product(
            [
                "harmonic_oscillator",
                "planetary_motion",
                "multivariate_normal",
            ],
            [
                "velocity_verlet",
                "mclachlan",
                "yoshida",
                "omelyan",
                "implicit_midpoint",
            ],
        )
    )
    def test_euclidean_integrator(self, example_name, integrator_name):
        integrator = algorithms[integrator_name]
        example = examples[example_name]

        model = example["model"]
        neg_potential, kinetic_energy = model(example["inv_mass_matrix"])

        step = jax.jit(integrator["algorithm"](neg_potential, kinetic_energy))

        step_size = example["step_size"]

        q = example["q_init"]
        p = example["p_init"]
        initial_state = integrators.IntegratorState(
            q, p, neg_potential(q), jax.grad(neg_potential)(q)
        )

        final_state = jax.lax.fori_loop(
            0,
            example["num_steps"],
            lambda _, state: step(state, step_size),
            initial_state,
        )

        # We make sure that the particle moved from its initial position.
        chex.assert_trees_all_close(final_state.position, example["q_final"], atol=1e-2)

        # We now check the conservation of energy, the property that matters the most in HMC.
        energy = -neg_potential(q) + kinetic_energy(p)
        new_energy = -neg_potential(final_state.position) + kinetic_energy(
            final_state.momentum
        )
        self.assertAlmostEqual(energy, new_energy, delta=integrator["precision"])

    @parameterized.parameters([3, 5])
    def test_esh_momentum_update(self, dims):
        """
        Test the numerically efficient version of the momentum update currently
        implemented match the naive implementation according to the Equation 16 in
        :cite:p:`robnik2023microcanonical`
        """
        step_size = 1e-3
        key0, key1 = jax.random.split(jax.random.key(62))
        gradient = jax.random.uniform(key0, shape=(dims,))
        momentum = jax.random.uniform(key1, shape=(dims,))
        momentum /= jnp.linalg.norm(momentum)

        # Navie implementation
        gradient_norm = jnp.linalg.norm(gradient)
        gradient_normalized = gradient / gradient_norm
        delta = step_size * gradient_norm / (dims - 1)
        next_momentum = (
            momentum
            + gradient_normalized
            * (
                jnp.sinh(delta)
                + jnp.dot(gradient_normalized, momentum * (jnp.cosh(delta) - 1))
            )
        ) / (jnp.cosh(delta) + jnp.dot(gradient_normalized, momentum * jnp.sinh(delta)))

        # Efficient implementation
        update_stable = jax.jit(
            esh_dynamics_momentum_update_one_step(inverse_mass_matrix=1.0)
        )
        next_momentum1, *_ = update_stable(momentum, gradient, step_size, 1.0)
        np.testing.assert_array_almost_equal(next_momentum, next_momentum1)

    def test_esh_momentum_update_low_rank(self):
        """A low-rank metric is a change of variables with ``L L^T = M^{-1}``:
        the unpreconditioned update of ``L^T grad``, whose velocity is mapped by ``L``.
        """
        keys = jax.random.split(jax.random.key(63), 4)
        sigma = 0.5 + jax.random.uniform(keys[0], (5,))
        U, _ = jnp.linalg.qr(jax.random.normal(keys[1], (5, 2)))
        lam = jnp.array([4.0, 0.25])
        L = jnp.diag(sigma) @ (jnp.eye(5) + U @ jnp.diag(jnp.sqrt(lam) - 1.0) @ U.T)
        momentum = jax.random.normal(keys[2], (5,))
        momentum /= jnp.linalg.norm(momentum)
        gradient = jax.random.normal(keys[3], (5,))

        low_rank = esh_dynamics_momentum_update_one_step(
            LowRankInverseMassMatrix(sigma, U, lam)
        )
        new_momentum, velocity, energy_change = low_rank(momentum, gradient, 0.5, 1.0)
        plain = esh_dynamics_momentum_update_one_step(1.0)
        expected, _, expected_energy_change = plain(momentum, L.T @ gradient, 0.5, 1.0)

        np.testing.assert_allclose(new_momentum, expected, atol=1e-5)
        np.testing.assert_allclose(velocity, L @ expected, atol=1e-5)
        np.testing.assert_allclose(energy_change, expected_energy_change, atol=1e-5)

    def test_isokinetic_velocity_verlet(self):
        cov = jnp.asarray([[1.0, 0.5, 0.1], [0.5, 2.0, -0.1], [0.1, -0.1, 3.0]])
        logdensity_fn = lambda x: stats.multivariate_normal.logpdf(
            x, jnp.zeros([3]), cov
        )

        step = jax.jit(integrators.isokinetic_velocity_verlet(logdensity_fn))

        rng = jax.random.key(4263456)
        key0, key1 = jax.random.split(rng, 2)
        position_init = jax.random.normal(key0, (3,))
        momentum_init = generate_unit_vector(key1, position_init)
        step_size = 0.0001
        initial_state = integrators.new_integrator_state(
            logdensity_fn, position_init, momentum_init
        )
        next_state, kinetic_energy_change = step(initial_state, step_size)

        # explicit integration
        op1 = esh_dynamics_momentum_update_one_step(inverse_mass_matrix=1.0)
        op2 = integrators.euclidean_position_update_fn(logdensity_fn)
        position, momentum, _, logdensity_grad = initial_state
        momentum, kinetic_grad, kinetic_energy_change0 = op1(
            momentum,
            logdensity_grad,
            step_size,
            0.5,
            None,
        )
        position, logdensity, logdensity_grad, position_update_info = op2(
            position,
            kinetic_grad,
            step_size,
            1.0,
            None,
        )
        momentum, kinetic_grad, kinetic_energy_change1 = op1(
            momentum,
            logdensity_grad,
            step_size,
            0.5,
            None,
        )
        next_state_ = integrators.IntegratorState(
            position, momentum, logdensity, logdensity_grad
        )

        chex.assert_trees_all_close(next_state, next_state_)
        np.testing.assert_almost_equal(
            kinetic_energy_change, kinetic_energy_change0 + kinetic_energy_change1
        )

    @parameterized.parameters(
        [
            "isokinetic_velocity_verlet",
            "isokinetic_mclachlan",
            "isokinetic_yoshida",
            "isokinetic_omelyan",
        ],
    )
    def test_isokinetic_integrator(self, integrator_name):
        integrator = algorithms[integrator_name]
        cov = jnp.asarray([[1.0, 0.5], [0.5, 2.0]])
        logdensity_fn = lambda x: stats.multivariate_normal.logpdf(
            x, jnp.zeros([2]), cov
        )

        step = jax.jit(integrator["algorithm"](logdensity_fn))

        rng = jax.random.key(4263456)
        key0, key1 = jax.random.split(rng, 2)
        position_init = jax.random.normal(key0, (2,))
        momentum_init = generate_unit_vector(key1, position_init)
        step_size = 0.1
        initial_state = integrators.new_integrator_state(
            logdensity_fn, position_init, momentum_init
        )

        final_state, kinetic_energy_change = jax.lax.scan(
            lambda state, _: step(state, step_size),
            initial_state,
            xs=None,
            length=15,
        )

        # Check the conservation of energy, over a distance where it is not trivial.
        logdensity_change = final_state.logdensity - initial_state.logdensity
        self.assertGreater(abs(logdensity_change), 0.1)
        energy_change = jnp.sum(kinetic_energy_change) - logdensity_change
        self.assertAlmostEqual(energy_change, 0, delta=1e-3)

    def test_non_separable(self):
        """Test the integration of a non-separable Hamiltonian with a known
        closed-form solution, as defined in https://arxiv.org/abs/1609.02212.
        """

        def neg_potential(q):
            return -0.5 * (q**2 + 1)

        def kinetic_energy(p, position=None):
            return 0.5 * p**2 * (1 + position**2)

        step = jax.jit(integrators.implicit_midpoint(neg_potential, kinetic_energy))
        step_size = 1e-3
        q = jnp.array(-1.0)
        p = jnp.array(0.0)
        initial_state = integrators.IntegratorState(
            q, p, neg_potential(q), jax.grad(neg_potential)(q)
        )

        def scan_body(state, _):
            state = step(state, step_size)
            return state, state

        final_state, traj = jax.lax.scan(
            scan_body,
            initial_state,
            xs=None,
            length=10_000,
        )

        # The closed-form solution is computed as follows:
        t = step_size * np.arange(len(traj.position))
        expected = q * ellipj(t * np.sqrt(1 + q**2), q**2 / (1 + q**2))[1]

        # Check that the trajectory matches the closed-form solution to
        # acceptable precision
        chex.assert_trees_all_close(traj.position, expected, atol=step_size)

        # And check the conservation of energy
        energy = -neg_potential(q) + kinetic_energy(p, position=q)
        new_energy = -neg_potential(final_state.position) + kinetic_energy(
            final_state.momentum, position=final_state.position
        )
        self.assertAlmostEqual(energy, new_energy, delta=1e-4)


if __name__ == "__main__":
    absltest.main()
