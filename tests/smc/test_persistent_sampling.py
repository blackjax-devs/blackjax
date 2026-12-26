"""Test the Persistent Sampling steps and routine"""

from collections.abc import Callable
from functools import partial

import chex
import jax
import jax.numpy as jnp
import jax.scipy.stats as stats
import numpy as np
from absl.testing import absltest, parameterized
from jax.scipy.special import logsumexp

import blackjax
import blackjax.smc.resampling as resampling
from blackjax import adaptive_persistent_sampling_smc, persistent_sampling_smc
from blackjax.base import SamplingAlgorithm
from blackjax.smc import extend_params
from blackjax.smc.persistent_sampling import (
    PersistentSMCState,
    compute_log_persistent_weights,
    compute_persistent_ess,
    init,
    remove_padding,
    resample_from_persistent,
)
from blackjax.types import ArrayLikeTree, PRNGKey
from tests.fixtures import random_walk_step, run_smc_schedule
from tests.smc import SMCLinearRegressionTestCase

########################################################################################
# Unit Tests
########################################################################################


class PersistentSamplingUnitTest(chex.TestCase):
    """Unit tests for core persistent sampling functions."""

    def setUp(self) -> None:
        """Set up test case with random key."""
        super().setUp()
        self.key = jax.random.key(10)

    @parameterized.named_parameters(
        ("2d_array", lambda key: jax.random.normal(key, (10, 3))),
        (
            "nested_dict",
            lambda key: {
                "outer": {
                    "inner1": jax.random.normal(key, (10, 2)),
                    "inner2": jax.random.normal(jax.random.fold_in(key, 1), (10,)),
                },
                "scalar": jax.random.normal(jax.random.fold_in(key, 2), (10,)),
            },
        ),
    )
    def test_init(self, particle_generator: Callable) -> None:
        """Test that init properly sets up the PersistentSMCState with different pytree
        shapes."""
        num_particles = 10
        n_schedule = 5

        # Generate particles
        rng_key, init_key = jax.random.split(self.key, 2)
        particles = particle_generator(init_key)

        def loglikelihood_fn(x: ArrayLikeTree) -> jax.Array:
            leaves = jax.tree.leaves(x)
            return jnp.array(sum(jnp.sum(leaf) for leaf in leaves))

        state = init(particles, loglikelihood_fn, n_schedule)

        # Check state properties
        assert isinstance(state, PersistentSMCState)
        assert state.iteration == 0
        assert state.tempering_schedule[0] == 0.0
        assert state.persistent_log_Z[0] == 0.0

        # Check shapes
        assert state.persistent_log_likelihoods.shape == (n_schedule + 1, num_particles)
        assert state.tempering_schedule.shape == (n_schedule + 1,)
        assert state.persistent_log_Z.shape == (n_schedule + 1,)

        # Check that log-likelihoods are computed
        expected_log_likelihoods = jax.vmap(loglikelihood_fn)(particles)
        np.testing.assert_allclose(
            state.persistent_log_likelihoods[0],
            expected_log_likelihoods,
            rtol=1e-5,
        )

        # Verify particles structure matches
        state_leaves = jax.tree.leaves(state.particles)
        input_leaves = jax.tree.leaves(particles)
        assert len(state_leaves) == len(input_leaves)

        for state_leaf, input_leaf in zip(state_leaves, input_leaves):
            np.testing.assert_allclose(state_leaf, input_leaf, rtol=1e-5)

    def test_init_keeps_the_dtype_of_the_particles(self) -> None:
        particles = {
            "position": jnp.ones((10, 2), jnp.float32),
            "count": jnp.ones(10, jnp.int32),
        }
        with jax.enable_x64():
            state = jax.eval_shape(
                lambda x: init(x, lambda x: x["position"].sum(), 3), particles
            )
        assert state.persistent_particles["position"].dtype == jnp.float32
        assert state.persistent_particles["count"].dtype == jnp.int32

    def test_remove_padding(self) -> None:
        """Test that remove_padding correctly removes zero-padded arrays."""
        num_particles = 10
        num_dim = 2
        n_schedule = 5

        key, init_key = jax.random.split(self.key, 2)
        particles = jax.random.normal(init_key, shape=(num_particles, num_dim))

        def loglikelihood_fn(x: jax.Array) -> jax.Array:
            return stats.norm.logpdf(x).sum()

        state = init(particles, loglikelihood_fn, n_schedule)

        # Simulate advancing to iteration 2
        state = state._replace(iteration=2)

        # Remove padding
        trimmed_state = remove_padding(state)

        # Check that the leaves of the persistent particles are trimmed correctly, i.e.
        # the first dimension matches iteration + 1 for persistent_particles
        trimmed_leaves = jax.tree.leaves(trimmed_state.persistent_particles)
        original_leaves = jax.tree.leaves(state.persistent_particles)
        for trimmed_leaf, original_leaf in zip(trimmed_leaves, original_leaves):
            assert trimmed_leaf.shape[0] == 3  # iteration + 1
            assert trimmed_leaf.shape[1:] == original_leaf.shape[1:]

        # Check that remaining arrays are trimmed to iteration + 1
        assert trimmed_state.persistent_log_likelihoods.shape[0] == 3
        assert trimmed_state.tempering_schedule.shape[0] == 3
        assert trimmed_state.persistent_log_Z.shape[0] == 3
        assert trimmed_state.iteration == 2

    @parameterized.product(
        include_current=[False, True], normalize_to_one=[False, True]
    )
    def test_compute_log_persistent_weights(
        self, include_current: bool, normalize_to_one: bool
    ) -> None:
        """Weights and log_Z match equations 14 to 16 of Karamanis et al. (2025)."""
        num_particles, iteration = 20, 2
        log_likelihoods = np.asarray(
            jax.random.normal(self.key, shape=(5, num_particles)), np.float64
        )
        log_Z = np.array([0.0, -0.4, -0.9, 0.0, 0.0])
        schedule = np.array([0.0, 0.3, 0.6, 1.0, 0.0])

        log_weights, new_log_Z = jax.jit(
            partial(
                compute_log_persistent_weights,
                include_current=include_current,
                normalize_to_one=normalize_to_one,
            )
        )(
            jnp.asarray(log_likelihoods),
            jnp.asarray(log_Z),
            jnp.asarray(schedule),
            iteration,
        )

        num_rows = iteration + include_current
        rows = log_likelihoods[:num_rows]
        mixture = np.mean(
            [np.exp(schedule[i] * rows - log_Z[i]) for i in range(num_rows)], axis=0
        )
        expected = np.exp(schedule[iteration] * rows) / mixture
        expected_Z = expected.mean()
        expected /= expected.sum() if normalize_to_one else expected_Z

        np.testing.assert_allclose(new_log_Z, np.log(expected_Z), atol=1e-6)
        assert log_weights.shape == log_likelihoods.shape
        np.testing.assert_allclose(
            np.exp(log_weights[:num_rows]), expected, rtol=1e-5, err_msg="weights"
        )
        # The masked rows are -inf, or the most negative finite float on JAX
        # releases where `jnp.nan_to_num(nan=-jnp.inf)` re-clipped the
        # substituted value (jax-ml/jax#42406).
        assert np.all(np.exp(log_weights[num_rows:]) == 0.0), "later rows not masked"

    def test_log_persistent_weights_with_zero_likelihoods(self) -> None:
        """A likelihood to the power 0 is 1, also where the likelihood is zero."""
        log_likelihoods = jnp.zeros((3, 4)).at[:2, :1].set(-jnp.inf)
        compute = jax.jit(compute_log_persistent_weights)

        log_weights, log_Z = compute(log_likelihoods, jnp.zeros(3), jnp.zeros(3), 2)
        np.testing.assert_allclose(log_Z, 0.0, atol=1e-6)
        np.testing.assert_allclose(np.exp(log_weights[:2]), 1.0, rtol=1e-6)

        # The first iterations at temperature 0, the next one at 0.5.
        schedule = jnp.array([0.0, 0.0, 0.5])
        log_weights, log_Z = compute(log_likelihoods, jnp.zeros(3), schedule, 2)
        np.testing.assert_allclose(log_Z, np.log(3 / 4), rtol=1e-6)
        np.testing.assert_allclose(
            np.exp(log_weights[:2]), [[0, 4 / 3, 4 / 3, 4 / 3]] * 2, rtol=1e-6
        )

    def test_persistent_ess(self) -> None:
        """Uniform weights count every particle, a single non-zero weight one."""
        shape = (3, 200)
        uniform = jnp.ones(shape)
        single = jnp.full(shape, -jnp.inf).at[0, 0].set(0.0)
        persistent_ess = jax.jit(compute_persistent_ess, static_argnums=1)

        for name, log_weights, expected in (
            ("uniform", uniform, 600),
            ("single", single, 1),
        ):
            normalized = log_weights - logsumexp(log_weights)
            np.testing.assert_allclose(
                persistent_ess(normalized, False), expected, rtol=1e-5, err_msg=name
            )
            np.testing.assert_allclose(
                persistent_ess(log_weights, True), expected, rtol=1e-5, err_msg=name
            )

    def test_resample_from_persistent(self) -> None:
        """Every leaf is indexed by the same (iteration, particle) pairs."""
        num_iterations, num_particles = 3, 8
        particles = {
            "scalar": np.arange(24.0).reshape(3, 8),
            "nested": {"matrix": np.arange(144.0).reshape(3, 8, 3, 2)},
        }
        # No weight on the first iteration, so the pairs must reach later rows.
        weights = np.ones((num_iterations, num_particles)) / (2 * num_particles)
        weights[0] = 0.0

        resampled, idx = jax.jit(
            partial(resample_from_persistent, resample_fn=resampling.systematic)
        )(self.key, particles, jnp.asarray(weights))

        assert idx.shape == (num_particles,)
        iterations, chosen = np.divmod(np.asarray(idx), num_particles)
        assert set(iterations) == {1, 2}, f"resampled iterations {iterations}"
        chex.assert_trees_all_equal(
            resampled, jax.tree.map(lambda x: x[iterations, chosen], particles)
        )


########################################################################################
# State Update Tests
########################################################################################


def gaussian_prior(x: jax.Array) -> jax.Array:
    return jnp.sum(stats.norm.logpdf(x))


def gaussian_likelihood(x: jax.Array) -> jax.Array:
    return jnp.sum(stats.norm.logpdf(x, loc=1.0))


def gaussian_sampler(algorithm: Callable, **parameters) -> SamplingAlgorithm:
    """Random walk mutations on a 2-D Gaussian prior and likelihood."""
    return algorithm(
        logprior_fn=gaussian_prior,
        loglikelihood_fn=gaussian_likelihood,
        mcmc_step_fn=random_walk_step,
        mcmc_init_fn=blackjax.additive_step_random_walk.init,
        mcmc_parameters=extend_params({"scale": 0.5}),
        resampling_fn=resampling.systematic,
        num_mcmc_steps=5,
        **parameters,
    )


class PersistentSamplingStateUpdateTest(chex.TestCase):
    """Tests that verify state updates properly at each iteration."""

    def setUp(self) -> None:
        super().setUp()
        self.key = jax.random.key(4242)

    @parameterized.parameters(
        (persistent_sampling_smc, "n_schedule"),
        (adaptive_persistent_sampling_smc, "max_iterations"),
    )
    def test_init_accepts_a_key(self, algorithm: Callable, length: str) -> None:
        """``run_inference_algorithm`` calls ``init(position, rng_key)``."""
        ps = gaussian_sampler(algorithm, **{length: 2})
        state = jax.eval_shape(ps.init, jnp.zeros((4, 2)), self.key)
        assert isinstance(state, PersistentSMCState)

    def test_state_updates_each_iteration(self) -> None:
        """Each step fills one row of every history and leaves the others alone."""
        num_particles, n_schedule = 10, 3
        rng_key, init_key = jax.random.split(self.key, 2)
        ps = gaussian_sampler(persistent_sampling_smc, n_schedule=n_schedule)
        initial = jax.random.normal(init_key, (num_particles, 2))
        state: PersistentSMCState = ps.init(initial)  # type: ignore
        step = jax.jit(ps.step)
        log_persistent_weights = jax.jit(compute_log_persistent_weights)
        persistent_weights = jax.jit(lambda state: state.persistent_weights)

        # n_schedule is larger than the number of steps, so padding remains.
        for iteration, lmbda in enumerate((0.3, 1.0), start=1):
            previous = state
            state, info = step(jax.random.fold_in(rng_key, iteration), state, lmbda)  # type: ignore

            assert state.iteration == iteration
            np.testing.assert_allclose(state.tempering_param, lmbda, rtol=1e-6)

            _, expected_log_Z = log_persistent_weights(
                previous.persistent_log_likelihoods,
                previous.persistent_log_Z,
                state.tempering_schedule,
                iteration,
            )
            np.testing.assert_allclose(
                state.log_Z, expected_log_Z, atol=1e-6, err_msg="log_Z"
            )
            np.testing.assert_allclose(
                state.persistent_log_likelihoods[iteration],
                jax.vmap(gaussian_likelihood)(state.particles),  # type: ignore
                rtol=1e-5,
                err_msg="log-likelihoods are not those of the new particles",
            )
            (previous_particles,) = jax.tree.leaves(previous.persistent_particles)
            ancestors = previous_particles.reshape(-1, 2)[info.ancestors]
            assert np.any(state.particles != ancestors), (
                "particles were resampled but not mutated"
            )

            other_rows = np.arange(n_schedule + 1) != iteration
            for name in (
                "persistent_particles",
                "persistent_log_likelihoods",
                "persistent_log_Z",
                "tempering_schedule",
            ):
                np.testing.assert_array_equal(
                    getattr(state, name)[other_rows],
                    getattr(previous, name)[other_rows],
                    err_msg=f"{name}: step {iteration} changed another iteration",
                )

            # The weights sum to the number of particles so far.
            weights = persistent_weights(state)
            assert weights.shape == (n_schedule + 1, num_particles)
            assert jnp.all(weights >= 0)
            total = (iteration + 1) * num_particles
            np.testing.assert_allclose(jnp.sum(weights), total, rtol=1e-4)
            ess = compute_persistent_ess(jnp.log(weights), normalize_weights=True)
            assert 0 < ess <= total * (1 + 1e-5), f"ESS {ess} outside (0, {total}]"


class HardConstraintTest(chex.TestCase):
    def test_step_at_temperature_zero_targets_the_prior(self) -> None:
        """A schedule may start at 0, where half of the prior has no likelihood."""
        init_key, step_key = jax.random.split(jax.random.key(11))
        ps = persistent_sampling_smc(
            logprior_fn=gaussian_prior,
            loglikelihood_fn=lambda x: jnp.where(x[0] > 0, 0.0, -jnp.inf),
            n_schedule=1,
            mcmc_step_fn=random_walk_step,
            mcmc_init_fn=blackjax.additive_step_random_walk.init,
            mcmc_parameters=extend_params({"scale": 1.0}),
            resampling_fn=resampling.systematic,
            num_mcmc_steps=1,
        )
        state = ps.init(jax.random.normal(init_key, (4000, 1)))  # type: ignore
        state = jax.jit(ps.step)(step_key, state, 0.0)[0]  # type: ignore
        np.testing.assert_allclose(state.log_Z, 0.0, atol=1e-5)
        # Standard error 0.008.
        np.testing.assert_allclose(np.mean(state.particles < 0), 0.5, atol=0.05)


def inference_loop_adaptive(
    rng_key: PRNGKey,
    kernel: Callable,
    initial_state: PersistentSMCState,
    target_ess: float,
    max_iterations: int,
) -> PersistentSMCState:
    """Run adaptive SMC until condition is met."""

    def cond(carry: tuple[PersistentSMCState, PRNGKey]) -> jax.Array:
        """Returns True while lambda < 1.0 or ESS < target_ess and
        iteration < max_iterations."""
        state, _ = carry
        ess = blackjax.persistent_sampling.compute_persistent_ess(
            jnp.log(state.persistent_weights),
            normalize_weights=True,
        )
        return jnp.logical_and(
            jnp.logical_or(
                state.tempering_param < 1.0, ess < target_ess * state.num_particles
            ),
            state.iteration < max_iterations,
        )

    def one_step(
        carry: tuple[PersistentSMCState, PRNGKey],
    ) -> tuple[PersistentSMCState, PRNGKey]:
        state, key = carry
        key, subkey = jax.random.split(key)
        state, _ = kernel(subkey, state)
        return state, key

    final_state, _ = jax.lax.while_loop(
        cond,
        one_step,
        (initial_state, rng_key),
    )

    return final_state


########################################################################################
# Posterior Estimation Tests
########################################################################################


class PersistentSamplingPosteriorTest(SMCLinearRegressionTestCase):
    """Integration tests for persistent sampling on regression problems,
    adapted from blackjax.tests.smc.tempered.TemperedSMCLinearRegressionTestCase."""

    def setUp(self) -> None:
        super().setUp()
        self.key = jax.random.key(10)

    def test_fixed_schedule_persistent_sampling(self) -> None:
        """Test persistent sampling with fixed tempering schedule."""
        (
            init_particles,
            logprior_fn,
            loglikelihood_fn,
        ) = self.particles_prior_loglikelihood()

        num_tempering_steps = 5

        lambda_schedule = np.logspace(-5, 0, num_tempering_steps)
        hmc_init = blackjax.hmc.init
        hmc_kernel = blackjax.hmc.build_kernel()
        hmc_parameters = extend_params(
            {
                "step_size": 10e-2,
                "inverse_mass_matrix": jnp.eye(2),
                "num_integration_steps": 10,
            },
        )

        ps = persistent_sampling_smc(
            logprior_fn=logprior_fn,
            loglikelihood_fn=loglikelihood_fn,
            n_schedule=num_tempering_steps,
            mcmc_step_fn=hmc_kernel,
            mcmc_init_fn=hmc_init,
            mcmc_parameters=hmc_parameters,
            resampling_fn=resampling.systematic,
            num_mcmc_steps=5,
        )
        init_state = ps.init(init_particles)  # type: ignore

        result = jax.jit(partial(run_smc_schedule, ps.step))(
            self.next_key(), init_state, lambda_schedule
        )

        # Check that we get reasonable posterior estimates
        self.assert_linear_regression_test_case(result)

    def test_adaptive_persistent_sampling(self) -> None:
        """Test persistent sampling with adaptive schedule."""
        num_particles = 100
        max_iterations = 100

        (
            init_particles,
            logprior_fn,
            loglikelihood_fn,
        ) = self.particles_prior_loglikelihood()

        iterates = []

        hmc_kernel = blackjax.hmc.build_kernel()
        hmc_init = blackjax.hmc.init

        base_params = extend_params(
            {
                "step_size": 10e-2,
                "inverse_mass_matrix": jnp.eye(2),
                "num_integration_steps": 10,
            }
        )
        assert isinstance(base_params, dict)
        # step_size differs per particle in the second run, the rest is shared
        mixed_params = base_params | {
            "step_size": jnp.repeat(base_params["step_size"], num_particles, axis=0)
        }

        for target_ess, hmc_parameters in ((1, base_params), (3, mixed_params)):
            ps = adaptive_persistent_sampling_smc(
                logprior_fn=logprior_fn,
                loglikelihood_fn=loglikelihood_fn,
                max_iterations=max_iterations,
                mcmc_step_fn=hmc_kernel,
                mcmc_init_fn=hmc_init,
                mcmc_parameters=hmc_parameters,
                resampling_fn=resampling.systematic,
                target_ess=target_ess,
                num_mcmc_steps=5,
            )
            init_state = ps.init(init_particles)  # type: ignore

            result = jax.jit(
                partial(
                    inference_loop_adaptive,
                    kernel=ps.step,
                    target_ess=target_ess,
                    max_iterations=max_iterations,
                )
            )(rng_key=self.next_key(), initial_state=init_state)
            iterates.append(result.iteration)

            # Check that iterations do not exceed max allowed
            # NOTE: This is not enforced in the algorithm, and needs to be
            # checked post-hoc, e.g. in the inference loop. Its checked here
            # to make sure that the final distribution gets sampled.
            assert result.iteration < max_iterations

            # Check that we get reasonable posterior estimates
            self.assert_linear_regression_test_case(result)

        # Check that higher ESS leads to more iterations
        assert iterates[1] >= iterates[0]


########################################################################################
# Normalizing Constant / Marginal Likelihood Tests
########################################################################################


def multivariate_normal_log_pdf(
    x: jax.Array,
    chol_cov: jax.Array,
) -> jax.Array:
    """Compute log density of multivariate normal with zero mean and covariance
    defined by its Cholesky factor."""
    dim = chol_cov.shape[0]
    y = jax.scipy.linalg.solve_triangular(chol_cov, x, lower=True)
    normalizing_constant = (
        np.sum(np.log(np.abs(np.diag(chol_cov)))) + dim * np.log(2 * np.pi) / 2.0
    )
    norm_y = jnp.sum(y * y, -1)
    return -(0.5 * norm_y + normalizing_constant)


class NormalizingConstantTest(chex.TestCase):
    """Test normalizing constant estimate for persistent sampling,
    adapted from blackjax.tests.smc.tempered.NormalizingConstantTest."""

    def setUp(self) -> None:
        super().setUp()
        self.key = jax.random.key(2356)

    def _setup_test_problem(
        self, num_dim: int
    ) -> tuple[
        PRNGKey,
        jax.Array,
        Callable,
        Callable,
    ]:
        """Setup common test problem: random covariance and log functions."""
        rng_key, cov_key = jax.random.split(self.key, 2)
        chol_cov = jax.random.uniform(cov_key, shape=(num_dim, num_dim))
        iu = np.triu_indices(num_dim, 1)
        chol_cov = chol_cov.at[iu].set(0.0)
        cov = chol_cov @ chol_cov.T

        def logprior_fn(x: jax.Array) -> jax.Array:
            return jnp.array(
                stats.multivariate_normal.logpdf(
                    x, jnp.zeros((num_dim,)), jnp.eye(num_dim)
                )
            )

        loglikelihood_fn = partial(multivariate_normal_log_pdf, chol_cov=chol_cov)

        return rng_key, cov, logprior_fn, loglikelihood_fn

    def _get_hmc_config(self, num_dim: int) -> dict:
        """Get HMC kernel configuration."""
        return {
            "init": blackjax.hmc.init,
            "kernel": blackjax.hmc.build_kernel(),
            "parameters": extend_params(
                {
                    "step_size": 10e-2,
                    "inverse_mass_matrix": jnp.eye(num_dim),
                    "num_integration_steps": 50,
                }
            ),
        }

    def _compute_expected_log_likelihood(self, cov: jax.Array, num_dim: int) -> float:
        """Compute expected log marginal likelihood for prior :math:`N(0, I)` and
        likelihood :math:`N(0, cov)`."""
        return -0.5 * np.linalg.slogdet(np.eye(num_dim) + cov)[
            1
        ] - num_dim / 2 * np.log(2 * np.pi)

    def test_normalizing_constant_fixed_schedule(self) -> None:
        """Test that persistent sampling with fixed schedule accurately
        estimates the normalizing constant."""
        num_particles = 500
        num_dim = 2
        num_tempering_steps = 20

        rng_key, cov, logprior_fn, loglikelihood_fn = self._setup_test_problem(num_dim)
        hmc_config = self._get_hmc_config(num_dim)

        rng_key, init_key = jax.random.split(rng_key, 2)
        x_init = jax.random.normal(init_key, shape=(num_particles, num_dim))

        lambda_schedule = np.logspace(-5, 0, num_tempering_steps)

        ps = persistent_sampling_smc(
            logprior_fn=logprior_fn,
            loglikelihood_fn=loglikelihood_fn,
            n_schedule=num_tempering_steps,
            mcmc_step_fn=hmc_config["kernel"],
            mcmc_init_fn=hmc_config["init"],
            mcmc_parameters=hmc_config["parameters"],
            resampling_fn=resampling.systematic,
            num_mcmc_steps=10,
        )

        init_state = ps.init(x_init)  # type: ignore
        rng_key, sample_key = jax.random.split(rng_key)

        result = jax.jit(partial(run_smc_schedule, ps.step))(
            sample_key, init_state, lambda_schedule
        )

        # Calculate analytical expected marginal likelihood based
        # on a standard normal prior (:math:`N(0, I)`) and likelihood
        # :math:`N(0, cov)`.
        expected = self._compute_expected_log_likelihood(cov, num_dim)

        # Check that the estimated log marginal likelihood is close to the expected
        # value
        np.testing.assert_allclose(result.log_Z, expected, rtol=1e-1)

    def test_normalizing_constant_adaptive_schedule(self) -> None:
        """Test that persistent sampling with adaptive schedule accurately
        estimates the normalizing constant."""
        num_particles = 500
        num_dim = 2
        max_iterations = 30
        target_ess = 3

        rng_key, cov, logprior_fn, loglikelihood_fn = self._setup_test_problem(num_dim)
        hmc_config = self._get_hmc_config(num_dim)

        rng_key, init_key = jax.random.split(rng_key, 2)
        x_init = jax.random.normal(init_key, shape=(num_particles, num_dim))

        ps = adaptive_persistent_sampling_smc(
            logprior_fn=logprior_fn,
            loglikelihood_fn=loglikelihood_fn,
            max_iterations=max_iterations,
            mcmc_step_fn=hmc_config["kernel"],
            mcmc_init_fn=hmc_config["init"],
            mcmc_parameters=hmc_config["parameters"],
            resampling_fn=resampling.systematic,
            target_ess=target_ess,
            num_mcmc_steps=10,
        )

        init_state = ps.init(x_init)  # type: ignore
        rng_key, sample_key = jax.random.split(rng_key)

        result = jax.jit(
            partial(
                inference_loop_adaptive,
                kernel=ps.step,
                target_ess=target_ess,
                max_iterations=max_iterations,
            )
        )(
            rng_key=sample_key,
            initial_state=init_state,
        )

        # Calculate analytical expected marginal likelihood based
        # on a standard normal prior (:math:`N(0, I)`) and likelihood
        # :math:`N(0, cov)`.
        expected = self._compute_expected_log_likelihood(cov, num_dim)

        # check if we did not exceed max iterations, so that correct target
        # distribution was sampled
        # NOTE: This is not enforced in the algorithm, and needs to be
        # checked post-hoc, e.g. in the inference loop. Its checked here
        # to make sure that the final distribution gets sampled.
        assert result.iteration < max_iterations

        # Check that the estimated log marginal likelihood is close to the expected
        # value
        np.testing.assert_allclose(result.log_Z, expected, rtol=1e-1)


########################################################################################
# Batching Tests
########################################################################################


class BatchedPersistentSamplingTest(chex.TestCase):
    """Verify batch_size > 0 paths produce the same outputs as full vmap."""

    @parameterized.parameters("fixed", "adaptive")
    def test_batch_size_does_not_change_the_step(self, schedule: str) -> None:
        """batch_size > 0 must produce results matching batch_size=0 to rtol=1e-5.

        Uses a simple 2-D Gaussian prior/likelihood (no sum over external data)
        to ensure jax.vmap and jax.lax.map produce numerically equivalent
        log-likelihoods regardless of the outer batch size, avoiding
        floating-point divergence through the discrete resampling step.
        """
        init_key, step_key = jax.random.split(jax.random.key(77))
        init_particles = jax.random.normal(init_key, (10, 2))
        cases: dict[str, tuple[Callable, dict, tuple]] = {
            "fixed": (persistent_sampling_smc, {"n_schedule": 1}, (0.5,)),
            "adaptive": (
                adaptive_persistent_sampling_smc,
                {"max_iterations": 1, "target_ess": 0.9},
                (),
            ),
        }
        algorithm, algorithm_parameters, step_parameters = cases[schedule]

        def run(batch_size: int) -> PersistentSMCState:
            ps = gaussian_sampler(
                algorithm, batch_size=batch_size, **algorithm_parameters
            )
            state = ps.init(init_particles)  # type: ignore
            return jax.jit(ps.step)(step_key, state, *step_parameters)[0]

        # 3 does not divide 10, so the remainder batch is exercised too.
        expected = run(batch_size=0)
        chex.assert_trees_all_close(run(batch_size=3), expected, rtol=1e-5)
        assert 0 < expected.tempering_param < 1


if __name__ == "__main__":
    absltest.main()
