"""Test the ess function"""

import functools

import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax.scipy.special import logsumexp
from jax.scipy.stats.norm import logpdf as univariate_logpdf

import blackjax.smc.ess as ess
import blackjax.smc.solver as solver
from tests.fixtures import BlackJAXTest


class SMCEffectiveSampleSizeTest(BlackJAXTest):
    def test_ess(self):
        # All particles have zero weight but one
        weights = jnp.array([-jnp.inf, -jnp.inf, 0, -jnp.inf])
        assert jax.jit(ess.ess)(weights) == 1.0

        weights = jnp.ones(12)
        assert jax.jit(ess.ess)(weights) == 12

    @chex.variants(with_jit=True, without_jit=True)
    @parameterized.product(
        dtype=[np.float32, np.float64],
        offset_sign=[-1, 0, 1],
        log_weights=[
            [0, 0, 0, 0],
            [0, -16, -32, -np.inf],
            [0, -np.inf, -np.inf, -np.inf],
        ],
    )
    def test_ess_common_log_weight_offset(self, dtype, offset_sign, log_weights):
        offset = offset_sign * (1e8 if dtype == np.float32 else 1e15)
        shifted = np.asarray(log_weights, dtype=dtype) + dtype(offset)
        weights = np.exp(shifted.astype(np.float64) - np.max(shifted))
        expected = weights.sum() ** 2 / np.square(weights).sum()
        with jax.enable_x64(dtype == np.float64):
            inputs = jnp.asarray(shifted)
            np.testing.assert_allclose(
                self.variant(ess.ess)(inputs), expected, rtol=1e-6
            )
            np.testing.assert_allclose(
                self.variant(ess.log_ess)(inputs),
                np.log(expected),
                rtol=1e-6,
                atol=1e-7,
            )

    @parameterized.product(
        dtype=[np.float32, np.float64],
        log_weights=[[-2.0, -1.0, 0.0, 0.5], [-1.0, 0.0, 0.0, -2.0]],
    )
    def test_log_ess_derivatives(self, dtype, log_weights):
        values = np.asarray(log_weights, dtype=np.float64)
        weights = np.exp(values - values.max())
        p = weights / weights.sum()
        q = weights**2 / np.square(weights).sum()
        expected_gradient = 2 * (p - q)
        expected_hessian = 2 * (np.diag(p) - np.outer(p, p)) - 4 * (
            np.diag(q) - np.outer(q, q)
        )
        tolerance = 1e-6 if dtype == np.float32 else 1e-12
        with jax.enable_x64(dtype == np.float64):
            inputs = jnp.asarray(log_weights, dtype=dtype)
            np.testing.assert_allclose(
                jax.jit(jax.grad(ess.log_ess))(inputs),
                expected_gradient,
                rtol=tolerance,
                atol=tolerance,
            )
            np.testing.assert_allclose(
                jax.jit(jax.hessian(ess.log_ess))(inputs),
                expected_hessian,
                rtol=tolerance,
                atol=tolerance,
            )

    @parameterized.parameters([0.2, 0.95])
    def test_ess_solver(self, target_ess):
        # NOTE: ``ess_solver`` expects a log-density (positive sign — same as
        # the log-likelihood passed by ``adaptive_tempered_smc``), NOT a
        # potential. Passing ``-logpdf`` here would silently work for
        # symmetric distributions and mask the sign bug in #914.
        num_particles = 1000
        logdensity_fn = jax.vmap(lambda x: univariate_logpdf(x, scale=0.1))
        particles = jax.random.normal(self.next_key(), (num_particles, 1))

        delta = jax.jit(
            functools.partial(
                ess.ess_solver,
                logdensity_fn,
                target_ess=target_ess,
                max_delta=1.0,
                root_solver=solver.dichotomy,
            )
        )(particles)
        assert delta > 0

        # Verify the solver's solution against the same weight expression
        # the SMC kernel uses (``delta * loglikelihood``, see
        # blackjax/smc/tempered.py:log_weights_fn). Using the wrong sign
        # here would re-introduce the silent #914 cancellation.
        ess_val = ess.ess(delta * logdensity_fn(particles).squeeze(-1))
        np.testing.assert_allclose(
            ess_val, target_ess * num_particles, atol=1e-1, rtol=1e-2
        )

    @parameterized.parameters(0.3, 0.8)
    def test_ess_solver_with_zero_likelihoods(self, fraction_nonzero):
        """An unreachable target applies to the particles that can survive.

        A zero likelihood removes its particle for every delta > 0. With fewer
        than ``target_ess`` left, the only solution of the plain target is
        delta = 0, which leaves the temperature where it is. A NaN likelihood
        counts as zero.
        """
        num_particles, target_ess = 1000, 0.5
        num_nonzero = int(fraction_nonzero * num_particles)
        x = jax.random.normal(self.next_key(), (num_particles,))
        index = jnp.arange(num_particles)
        loglikelihood = jnp.where(
            index < num_nonzero,
            -50.0 * x**2,
            jnp.where(index % 2 == 0, -jnp.inf, jnp.nan),
        )
        delta = jax.jit(
            lambda values: ess.ess_solver(
                lambda values: values, values, target_ess, 1.0, solver.dichotomy
            )
        )(loglikelihood)

        num_available = num_nonzero if fraction_nonzero < target_ess else num_particles
        np.testing.assert_allclose(
            ess.ess(delta * loglikelihood[:num_nonzero]),
            target_ess * num_available,
            rtol=1e-2,
        )

    def test_ess_solver_without_any_likelihood_ends_the_schedule(self):
        """No increment helps; a loop until temperature 1 must still end."""
        loglikelihood = jnp.full(10, -jnp.inf)
        delta = ess.ess_solver(
            lambda values: values, loglikelihood, 0.5, 0.7, solver.dichotomy
        )
        np.testing.assert_allclose(delta, 0.7)

    def test_ess_solver_asymmetric_loglikelihood(self):
        """The ESS solver's bisection sign must track the correct search direction.

        With a Cauchy prior and a sharply concentrated Gaussian likelihood
        centred away from 0, the prior-IS estimator already achieves an ESS
        well above the target with ``delta=1.0`` (one-step IS suffices, no
        tempering needed). The bisection must therefore return
        ``delta = max_delta = 1.0``. A wrong sign in the bisection direction
        would instead report ``delta ~ 5e-8``, which causes
        ``adaptive_tempered_smc`` to stall at ``lambda ~ 0``.

        We choose ``max_delta = 1.0`` so the boundary case ``delta == 1.0``
        is in-range; the asymmetric log-likelihood values (chi-squared-like,
        not invariant under sign flip) ensure the bug cannot hide.
        """
        N = 8192
        target_ess = 0.9 * 1024 / N  # ~0.1125

        key = jax.random.key(0)
        u = jax.random.uniform(key, (N,))
        # Cauchy prior via inverse-CDF.
        particles = jnp.tan(jnp.pi * (u - 0.5))
        # Gaussian log-likelihood centred at mu=2, sigma=0.5 — asymmetric in
        # the particle index, with a long left tail of very negative values.
        loglikelihood_fn = lambda x: -0.5 * ((x - 2.0) / 0.5) ** 2

        delta = jax.jit(
            functools.partial(
                ess.ess_solver,
                lambda _particles: loglikelihood_fn(_particles),
                target_ess=target_ess,
                max_delta=1.0,
                root_solver=solver.dichotomy,
            )
        )(particles)

        # Cross-check via the closed-form posterior IS ESS estimator
        # (one-step reweighting from prior to posterior).
        ll = loglikelihood_fn(particles)
        ess_posterior = float(jnp.exp(2 * logsumexp(ll) - logsumexp(2 * ll)))
        assert ess_posterior > target_ess * N, (
            "Test premise broken: prior-IS ESS must already exceed target."
        )

        # The bisection should return (close to) max_delta.
        np.testing.assert_allclose(float(delta), 1.0, atol=1e-2)


if __name__ == "__main__":
    absltest.main()
