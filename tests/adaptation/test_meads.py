"""Unit tests for the full K-fold MEADS adaptation (issue #781)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import blackjax
from blackjax.adaptation.meads_adaptation import (
    _LRD_EIGENVALUE_FLOOR,
    MEADSAdaptationState,
    _low_rank_precondition_pos,
    base,
    maximum_eigenvalue,
)
from blackjax.mcmc.metrics import LowRankInverseMassMatrix, gaussian_euclidean_low_rank
from tests.fixtures import BlackJAXTest


def make_logdensity(dim=2):
    def logdensity(x):
        return -0.5 * jnp.sum(x**2)

    return logdensity


class TestMEADSBase(BlackJAXTest):
    """Tests for the base() init/update functions."""

    def _positions_and_grads(self, num_chains=8, dim=3):
        """Random inputs whose gradients keep every step size below its cap of 1."""
        shape = (num_chains, dim)
        positions = jax.random.normal(self.next_key(), shape)
        return positions, 10.0 * jax.random.normal(self.next_key(), shape)

    def test_init_repeats_the_same_params_for_every_fold(self):
        """Fold parameters have a leading axis of size num_folds and start equal."""
        num_folds, dim = 4, 3
        init, _ = base(num_folds=num_folds)
        state = init(*self._positions_and_grads(dim=dim))

        self.assertIsInstance(state, MEADSAdaptationState)
        for name in ("step_size", "alpha", "delta"):
            value = getattr(state, name)
            self.assertEqual(value.shape, (num_folds,), name)
            self.assertTrue(jnp.all(jnp.isfinite(value)), name)
            np.testing.assert_array_equal(value, value[0], err_msg=name)
        self.assertEqual(state.position_sigma.shape, (num_folds, dim))

    def test_update_only_changes_target_fold(self):
        """update() writes the parameters of the fold after the source fold only."""
        num_folds, n_per_fold = 4, 4
        init, update = base(num_folds=num_folds)
        positions, grads = self._positions_and_grads(num_folds * n_per_fold)
        state = init(positions, grads)

        for source in range(num_folds):
            chains = slice(source * n_per_fold, (source + 1) * n_per_fold)
            new_state = update(state, positions[chains], grads[chains], source)
            self.assertEqual(new_state.current_iteration, source + 1)
            is_target = np.arange(num_folds) == (source + 1) % num_folds
            for name in ("step_size", "position_sigma", "alpha", "delta"):
                old, new = getattr(state, name), getattr(new_state, name)
                self.assertTrue(jnp.all(jnp.isfinite(new)), name)
                changed = np.any(np.reshape(old != new, (num_folds, -1)), axis=1)
                if source == 0 and name in ("alpha", "delta"):
                    # The damping floor at the first iteration has the same value
                    # as at init, so the target fold need not change.
                    self.assertFalse(np.any(changed & ~is_target), name)
                else:
                    np.testing.assert_array_equal(changed, is_target, err_msg=name)
            state = new_state

        # Every fold has now been set from different chains.
        self.assertLen(np.unique(state.step_size), num_folds)

    def test_step_size_multiplier_effect(self):
        """step_size_multiplier should scale the step size."""
        positions, grads = self._positions_and_grads()
        half, _ = base(num_folds=4, step_size_multiplier=0.5)
        one, _ = base(num_folds=4, step_size_multiplier=1.0)

        step_size = one(positions, grads).step_size
        self.assertTrue(jnp.all((step_size > 0.0) & (step_size < 1.0)), step_size)
        np.testing.assert_allclose(
            step_size, 2.0 * half(positions, grads).step_size, rtol=1e-5
        )

    def test_damping_slowdown_effect(self):
        """Higher damping_slowdown should produce stronger damping (higher alpha)."""
        num_chains, dim = 8, 3
        positions = jax.random.normal(self.next_key(), (num_chains, dim))
        grads = jax.random.normal(self.next_key(), (num_chains, dim))

        init1, _ = base(num_folds=4, damping_slowdown=1.0)
        init2, _ = base(num_folds=4, damping_slowdown=10.0)

        state1 = init1(positions, grads)
        state2 = init2(positions, grads)

        # Higher damping_slowdown raises the floor on gamma, so alpha is larger.
        # The floor term is damping_slowdown/(t*eps); with the eigenvalue-based
        # term fixed, a 10x larger floor must produce a larger alpha.
        self.assertTrue(
            jnp.all(state2.alpha > state1.alpha),
            "Higher damping_slowdown should produce a larger alpha",
        )

    def test_invalid_num_folds_base(self):
        """base() should raise for num_folds < 1."""
        with pytest.raises(ValueError, match="num_folds"):
            base(num_folds=0)


class TestMEADSAdaptation(BlackJAXTest):
    """Tests for the full meads_adaptation run loop."""

    def _make_problem(self, num_chains=16, dim=2):
        logdensity = make_logdensity(dim)
        positions = jax.random.normal(self.next_key(), (num_chains, dim))
        return logdensity, positions

    def test_invalid_num_chains(self):
        """Should raise if num_chains not divisible by num_folds."""
        with pytest.raises(ValueError, match="divisible"):
            blackjax.meads_adaptation(make_logdensity(), num_chains=10, num_folds=4)

    def test_one_chain_per_fold_raises(self):
        """Its variance is zero, so every adapted parameter was NaN."""
        warmup = blackjax.meads_adaptation(make_logdensity(), num_chains=4, num_folds=4)
        with pytest.raises(ValueError, match="2 chains per fold"):
            warmup.run(self.next_key(), jnp.eye(4, 2), num_steps=2)

    def test_invalid_num_folds(self):
        """Should raise if num_folds < 1."""
        with pytest.raises(ValueError, match="num_folds"):
            blackjax.meads_adaptation(make_logdensity(), num_chains=8, num_folds=0)
        with pytest.raises(ValueError, match="num_folds"):
            blackjax.meads_adaptation(make_logdensity(), num_chains=8, num_folds=-1)

    def test_num_folds_1_chains_advance(self):
        """With num_folds=1 all chains must advance every step (no fold frozen)."""
        num_chains, dim = 8, 2
        logdensity, positions = self._make_problem(num_chains, dim)

        warmup = blackjax.meads_adaptation(
            logdensity, num_chains=num_chains, num_folds=1
        )
        (last_states, params), warmup_info = warmup.run(
            self.next_key(), positions, num_steps=5
        )

        # With num_folds=1 the single fold is never frozen, so every chain
        # should have moved from its starting position by at least one step.
        init_pos = np.array(positions)
        final_pos = np.array(last_states.position)
        self.assertFalse(
            np.allclose(init_pos, final_pos),
            "All chains stayed at init with num_folds=1 — fold was incorrectly frozen",
        )

        # The per-step trajectory: at no step should all chains be unchanged
        # from the previous step (which would indicate a full freeze).
        pos_trace = np.array(warmup_info.state.position)  # [5, num_chains, dim]
        for t in range(1, 5):
            self.assertFalse(
                np.allclose(pos_trace[t], pos_trace[t - 1]),
                f"All chains frozen at step {t} with num_folds=1",
            )

        # Output shapes should still be correct with a single fold
        self.assertEqual(params["step_size"].shape, ())

    def test_second_run_does_not_retrace(self):
        """A second run reuses the traced loop: only the initial states are traced."""
        num_chains, dim = 8, 2
        num_traces = 0

        def logdensity(x):
            nonlocal num_traces
            num_traces += 1
            return -0.5 * jnp.sum(x**2)

        _, positions = self._make_problem(num_chains, dim)
        warmup = blackjax.meads_adaptation(
            logdensity, num_chains=num_chains, num_folds=4
        )
        warmup.run(self.next_key(), positions, num_steps=5)
        first, num_traces = num_traces, 0
        warmup.run(self.next_key(), positions, num_steps=5)

        self.assertGreater(first, 1, "the first run must trace the loop")
        self.assertEqual(num_traces, 1, "the second run traced the loop again")

    def test_run_returns_parameters_ghmc_accepts(self):
        """Scalar parameters, a diagonal scale, and a finite step taken with them.

        The position is a matrix, whose scale is not a dense mass matrix.
        """
        num_chains, shape = 16, (2, 2)
        logdensity, positions = self._make_problem(num_chains, 4)
        positions = positions.reshape(num_chains, *shape)

        warmup = blackjax.meads_adaptation(
            logdensity, num_chains=num_chains, num_folds=4
        )
        (last_states, params), _ = warmup.run(self.next_key(), positions, num_steps=5)

        self.assertEqual(last_states.position.shape, (num_chains, *shape))
        # Parameters should be scalar (mean across folds)
        self.assertEqual(params["step_size"].shape, ())
        self.assertEqual(params["alpha"].shape, ())
        self.assertEqual(params["delta"].shape, ())
        # The default metric is diagonal.
        self.assertEqual(params["momentum_inverse_scale"].shape, shape)

        step = jax.jit(jax.vmap(blackjax.ghmc(logdensity, **params).step))
        keys = jax.random.split(self.next_key(), num_chains)
        new_states, _ = step(keys, last_states)
        self.assertEqual(new_states.position.shape, (num_chains, *shape))
        self.assertTrue(jnp.all(jnp.isfinite(new_states.logdensity)))


def make_correlated_pair_logdensity(dim, rho=0.9):
    """Target with a genuine rank-2 correlation structure: dims 0-1 have
    correlation ``rho`` (a valid, unit-diagonal correlation matrix), the rest
    are independent -- exactly the structure a low-rank momentum metric is
    meant to capture.
    """
    C = jnp.eye(dim)
    C = C.at[0, 1].set(rho)
    C = C.at[1, 0].set(rho)
    precision = jnp.linalg.inv(C)

    def logdensity(x):
        return -0.5 * x @ precision @ x

    return logdensity


class TestMEADSLowRank(BlackJAXTest):
    """Tests for the MEADS-LRD low-rank momentum-metric extension
    (``low_rank_rank``)."""

    def _make_correlated_problem(self, num_chains=32, dim=6, rho=0.9):
        logdensity = make_correlated_pair_logdensity(dim, rho)
        positions = jax.random.normal(self.next_key(), (num_chains, dim))
        return logdensity, positions

    def test_low_rank_rank_is_clamped_to_chains_and_dimension(self):
        """The rank used is min(low_rank_rank, num_chains - 1, d).

        The metric is estimated from the full population, so the first bound does
        not depend on the number of chains per fold. A rank above d is a regression
        case: the two jax.lax.cond branches disagreed on the shape of U.
        """
        dim = 6
        # (num_chains, num_folds, rank used)
        for num_chains, num_folds, rank in ((4, 2, 3), (32, 4, 6)):
            logdensity, positions = self._make_correlated_problem(num_chains, dim)
            warmup = blackjax.meads_adaptation(
                logdensity, num_chains=num_chains, num_folds=num_folds, low_rank_rank=7
            )
            (last_states, params), _ = warmup.run(
                self.next_key(), positions, num_steps=8
            )
            metric = params["momentum_inverse_scale"]
            self.assertEqual(metric.U.shape, (dim, rank))
            self.assertEqual(metric.lam.shape, (rank,))
            self.assertTrue(jnp.all(jnp.isfinite(last_states.position)))

    def test_low_rank_rank_does_not_carry_over_between_runs(self):
        """A run in 2 dimensions must not lower the rank of the next one."""
        warmup = blackjax.meads_adaptation(
            make_logdensity(), num_chains=8, num_folds=2, low_rank_rank=5
        )
        for dim in (2, 6):
            (_, params), _ = jax.eval_shape(
                lambda key, x: warmup.run(key, x, num_steps=2),
                self.next_key(),
                jnp.zeros((8, dim)),
            )
            self.assertEqual(
                params["momentum_inverse_scale"].U.shape, (dim, min(dim, 5))
            )

    def test_low_rank_rank_unreachable_for_single_chain_raises(self):
        """The low-rank metric is estimated from the full num_chains
        population, so it's unreachable only when num_chains - 1 < 1, i.e.
        num_chains == 1: must raise ValueError."""
        with pytest.raises(ValueError, match="low_rank_rank"):
            blackjax.meads_adaptation(
                make_logdensity(dim=3),
                num_chains=1,
                num_folds=1,
                low_rank_rank=1,
            )


class TestMEADSLowRankHighDimFixes(BlackJAXTest):
    """Tests for the MEADS-LRD high-dimension (d >> num_chains) fixes: the
    window-accumulated covariance (FIX 1), the step-size/low-rank-metric
    decouple (FIX 2), and the eigenvalue floor (FIX 3)."""

    def test_invalid_low_rank_window_fraction(self):
        """low_rank_window_fraction must be in [0.0, 1.0]."""
        with pytest.raises(ValueError, match="low_rank_window_fraction"):
            blackjax.meads_adaptation(
                make_logdensity(dim=3),
                num_chains=8,
                num_folds=4,
                low_rank_rank=1,
                low_rank_window_fraction=1.5,
            )
        with pytest.raises(ValueError, match="low_rank_window_fraction"):
            blackjax.meads_adaptation(
                make_logdensity(dim=3),
                num_chains=8,
                num_folds=4,
                low_rank_rank=1,
                low_rank_window_fraction=-0.1,
            )

    def test_step_size_independent_of_low_rank_metric(self):
        """FIX 2 (ε-decouple): the step size after one warmup step must be
        bit-for-bit identical whether low_rank_rank is None or set. It is
        computed purely from the pre-step diagonal-preconditioned gradients
        (identical in both configs at step 0), never from the low-rank
        metric."""
        num_chains, num_folds, dim = 16, 4, 6
        logdensity = make_correlated_pair_logdensity(dim, rho=0.9)
        positions = jax.random.normal(self.next_key(), (num_chains, dim))
        key = self.next_key()

        warmup_diag = blackjax.meads_adaptation(
            logdensity, num_chains=num_chains, num_folds=num_folds
        )
        warmup_lrd = blackjax.meads_adaptation(
            logdensity, num_chains=num_chains, num_folds=num_folds, low_rank_rank=3
        )
        (_, params_diag), _ = warmup_diag.run(key, positions, num_steps=1)
        (_, params_lrd), _ = warmup_lrd.run(key, positions, num_steps=1)

        np.testing.assert_array_equal(params_diag["step_size"], params_lrd["step_size"])

    def test_low_rank_floors_degenerate_eigenvalues_collinear_init(self):
        """FIX 3: a collinear (rank-1) initial ensemble -- tuningfork's
        canonical init -- must not produce a degenerate low-rank metric that
        could self-reinforce into a metric collapse."""
        num_chains, num_folds, dim = 32, 4, 6
        logdensity = make_correlated_pair_logdensity(dim, rho=0.9)

        direction = jax.random.normal(self.next_key(), (dim,))
        direction = direction / jnp.linalg.norm(direction)
        scalars = jax.random.normal(self.next_key(), (num_chains,))
        positions = scalars[:, None] * direction[None, :]  # exactly rank-1

        warmup = blackjax.meads_adaptation(
            logdensity, num_chains=num_chains, num_folds=num_folds, low_rank_rank=3
        )
        (last_states, params), _ = warmup.run(self.next_key(), positions, num_steps=20)

        mis = params["momentum_inverse_scale"]
        self.assertTrue(jnp.all(mis.lam >= _LRD_EIGENVALUE_FLOOR))
        self.assertTrue(jnp.all(jnp.isfinite(mis.lam)))
        self.assertTrue(jnp.all(jnp.isfinite(last_states.position)))

    def test_low_rank_higher_dim_no_step_size_collapse(self):
        """Regression guard at d larger than num_chains: window accumulation
        (FIX 1) plus the ε-decouple (FIX 2) must keep the step size in a
        sane, non-collapsed range -- this is the failure mode a single,
        p >> n snapshot caused (measured on the real radon model: ~20x
        collapse). A smaller synthetic analogue here for test speed."""
        num_chains, num_folds, dim = 32, 4, 40
        direction = jax.random.normal(jax.random.key(0), (dim,))
        direction = direction / jnp.linalg.norm(direction)

        def logdensity(x):
            proj = x @ direction
            return -0.5 * jnp.sum(x**2) - 0.5 * 24.0 * proj**2

        positions = jax.random.normal(self.next_key(), (num_chains, dim))

        warmup = blackjax.meads_adaptation(
            logdensity, num_chains=num_chains, num_folds=num_folds, low_rank_rank=10
        )
        (last_states, params), _ = warmup.run(self.next_key(), positions, num_steps=60)

        self.assertGreater(float(params["step_size"]), 1e-2)
        self.assertTrue(jnp.all(jnp.isfinite(last_states.position)))
        self.assertTrue(jnp.all(jnp.isfinite(params["momentum_inverse_scale"].lam)))

    def test_low_rank_metric_captures_correlated_subspace(self):
        """The metric is well formed, usable by ghmc, and informative.

        A metric silently degraded to uninformative passes all other tests. On the
        make_correlated_pair_logdensity fixture (correlated pair lives in
        span{e0, e1}), the leading eigenvector's energy in the correlated subspace
        must be substantial."""
        num_chains, num_folds, dim, rank = 32, 4, 6, 2
        logdensity = make_correlated_pair_logdensity(dim, rho=0.9)
        # Use a fixed seed for determinism
        positions = jax.random.normal(jax.random.key(42), (num_chains, dim))

        warmup = blackjax.meads_adaptation(
            logdensity, num_chains=num_chains, num_folds=num_folds, low_rank_rank=rank
        )
        (last_states, params), _ = warmup.run(
            jax.random.key(42), positions, num_steps=40
        )

        metric = params["momentum_inverse_scale"]
        self.assertIsInstance(metric, LowRankInverseMassMatrix)
        self.assertEqual(metric.sigma.shape, (dim,))
        self.assertEqual(metric.U.shape, (dim, rank))
        self.assertEqual(metric.lam.shape, (rank,))
        self.assertTrue(jnp.all(jnp.isfinite(metric.sigma)))
        self.assertTrue(jnp.all(jnp.isfinite(metric.lam)))
        np.testing.assert_allclose(
            metric.U.T @ metric.U, jnp.eye(rank), atol=1e-4, err_msg="U not orthonormal"
        )

        # The leading eigenvector is column 0 of U (columns are sorted by |lam - 1|).
        self.assertGreater(
            float(jnp.linalg.norm(metric.U[:2, 0])),
            0.5,
            "Leading eigenvector does not capture the correlated subspace",
        )
        # The correlation matrix has eigenvalues 0.1, 1.9 and 1. The diagonal
        # fallback has U = (e0, e1) and lam = 1: it passes the check above.
        self.assertGreater(
            float(jnp.abs(metric.lam[0] - 1.0)), 0.5, "The metric is still diagonal"
        )

        step = jax.jit(jax.vmap(blackjax.ghmc(logdensity, **params).step))
        new_states, _ = step(
            jax.random.split(jax.random.key(43), num_chains), last_states
        )
        self.assertTrue(jnp.all(jnp.isfinite(new_states.position)))
        self.assertTrue(jnp.all(jnp.isfinite(new_states.logdensity)))

    def test_low_rank_precondition_pos_whitens_heterogeneous_scales(self):
        """_low_rank_precondition_pos must apply (M^{1/2})^T = B D^{-1} so that
        Cov(tilde_x) = I even when marginal scales sigma differ."""
        sigma = jnp.array([1.0, 100.0])
        rho = 0.99
        corr = jnp.array([[1.0, rho], [rho, 1.0]])
        cov = jnp.diag(sigma) @ corr @ jnp.diag(sigma)
        lam, U = jnp.linalg.eigh(corr)

        chol = jnp.linalg.cholesky(cov)
        samples = jax.random.normal(jax.random.key(0), (2000, 2)) @ chol.T

        whitened = _low_rank_precondition_pos(samples, sigma, U, lam)
        metric = gaussian_euclidean_low_rank(sigma, U, lam)
        expected = jax.vmap(lambda x: metric.scale(x, x, inv=False, trans=True))(
            samples
        )
        np.testing.assert_allclose(whitened, expected, rtol=1e-5, atol=1e-5)

        whitened_cov = jnp.cov(whitened.T)
        np.testing.assert_allclose(whitened_cov, jnp.eye(2), atol=0.1)
        lmax = float(maximum_eigenvalue(whitened - whitened.mean(axis=0)))
        np.testing.assert_allclose(lmax, 1.0, atol=0.1)

    def test_low_rank_damping_invariant_to_heterogeneous_scales(self):
        """MEADS-LRD damping alpha should not collapse to the iteration floor
        on correlated targets with heterogeneous marginal scales."""
        sigma = jnp.array([0.05, 1.0])
        rho = 0.95
        corr = jnp.array([[1.0, rho], [rho, 1.0]])
        cov = jnp.diag(sigma) @ corr @ jnp.diag(sigma)
        precision = jnp.linalg.inv(cov)

        def logdensity(x):
            return -0.5 * x @ precision @ x

        chol = jnp.linalg.cholesky(cov)
        init_pos = jax.random.normal(jax.random.key(1), (64, 2)) @ chol.T
        num_steps = 60

        warmup = blackjax.meads_adaptation(
            logdensity,
            num_chains=64,
            num_folds=4,
            low_rank_rank=2,
            low_rank_window_fraction=0.0,
        )
        (_, params), _ = warmup.run(jax.random.key(2), init_pos, num_steps=num_steps)

        floor_alpha = 1.0 - float(jnp.exp(-2.0 / num_steps))
        self.assertGreater(float(params["alpha"]), 5.0 * floor_alpha)


class TestMEADSLRDX64Sanity(BlackJAXTest):
    """x64 sanity test for the MEADS-LRD run() path after the buffer-layer swap.

    Not a cross-dtype output comparison (adaptive sampler divergence makes
    such comparisons meaningless at 20 steps -- measured rtol ~120%). The
    correct test class for adaptive samplers is sanity bounds: the output must
    be finite, the step size must be positive, and eigenvalues must respect the
    floor.
    """

    def test_meads_lrd_run_x64_sanity(self):
        """Full run() under x64: step_size positive, lam finite ≥ floor, positions finite."""
        with jax.enable_x64():
            dim, num_chains, num_folds, low_rank_rank, num_steps = 6, 16, 4, 3, 20
            logdensity = make_correlated_pair_logdensity(dim, rho=0.9)
            positions = jax.random.normal(self.next_key(), (num_chains, dim))

            warmup = blackjax.meads_adaptation(
                logdensity,
                num_chains=num_chains,
                num_folds=num_folds,
                low_rank_rank=low_rank_rank,
            )
            (last_states, params), _ = warmup.run(
                self.next_key(), positions, num_steps=num_steps
            )

            mis = params["momentum_inverse_scale"]
            self.assertGreater(
                float(params["step_size"]),
                0.0,
                "step_size must be positive after warmup",
            )
            self.assertTrue(
                jnp.all(jnp.isfinite(mis.lam)),
                "lam must be finite",
            )
            self.assertTrue(
                jnp.all(mis.lam >= _LRD_EIGENVALUE_FLOOR),
                f"lam must be ≥ eigenvalue floor {_LRD_EIGENVALUE_FLOOR}",
            )
            self.assertTrue(
                jnp.all(jnp.isfinite(last_states.position)),
                "positions must be finite after warmup",
            )
