import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax import random
from jax.flatten_util import ravel_pytree
from jax.scipy import linalg

from blackjax.mcmc import integrators, metrics, nuts
from blackjax.optimizers.lbfgs import (
    lbfgs_inverse_hessian_factors,
    lbfgs_inverse_hessian_formula_1,
)


class CovarianceFormattingTest(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = random.key(0)
        self.dtype = "float32"

    @parameterized.named_parameters(
        {"testcase_name": "0d", "shape": (), "is_inv": False},
        {"testcase_name": "0d_inv", "shape": (), "is_inv": True},
        {"testcase_name": "3d", "shape": (1, 2, 3), "is_inv": False},
        {"testcase_name": "3d_inv", "shape": (1, 2, 3), "is_inv": True},
    )
    def test_invalid(self, shape, is_inv):
        """Test formatting raises error for invalid shapes"""
        mass_matrix = jnp.zeros(shape=shape)
        with self.assertRaisesRegex(
            ValueError, "The mass matrix has the wrong number of dimensions"
        ):
            metrics._format_covariance(mass_matrix, is_inv)

    @parameterized.named_parameters(
        {"testcase_name": "inv", "is_inv": True},
        {"testcase_name": "no_inv", "is_inv": False},
    )
    def test_dim_1(self, is_inv):
        """Test formatting for 1D mass matrix"""
        mass_matrix = jnp.asarray([1 / 4], dtype=self.dtype)
        mass_matrix_sqrt, inv_mass_matrix_sqrt, diag = metrics._format_covariance(
            mass_matrix, is_inv
        )
        if is_inv:
            chex.assert_trees_all_close(inv_mass_matrix_sqrt, mass_matrix**0.5)
            chex.assert_trees_all_close(mass_matrix_sqrt, mass_matrix**-0.5)
        else:
            chex.assert_trees_all_close(mass_matrix_sqrt, mass_matrix**0.5)
            chex.assert_trees_all_close(inv_mass_matrix_sqrt, mass_matrix**-0.5)

        chex.assert_trees_all_close(diag(mass_matrix), mass_matrix)

    @parameterized.named_parameters(
        {"testcase_name": "inv", "is_inv": True},
        {"testcase_name": "no_inv", "is_inv": False},
    )
    def test_dim_2(self, is_inv):
        """Test formatting for 2D mass matrix"""
        mass_matrix = jnp.asarray([[2 / 3, 0.5], [0.5, 3 / 4]], dtype=self.dtype)
        mass_matrix_sqrt, inv_mass_matrix_sqrt, diag = metrics._format_covariance(
            mass_matrix, is_inv
        )
        if is_inv:
            chex.assert_trees_all_close(
                mass_matrix_sqrt @ mass_matrix_sqrt.T, linalg.inv(mass_matrix)
            )
            chex.assert_trees_all_close(
                inv_mass_matrix_sqrt @ inv_mass_matrix_sqrt.T, mass_matrix
            )

        else:
            chex.assert_trees_all_close(
                mass_matrix_sqrt @ mass_matrix_sqrt.T, mass_matrix
            )
            chex.assert_trees_all_close(
                inv_mass_matrix_sqrt @ inv_mass_matrix_sqrt.T, linalg.inv(mass_matrix)
            )

    def test_dim2_inv_and_not_inv_agree(self):
        mass_matrix = jnp.asarray([[2 / 3, 0.5], [0.5, 3 / 4]], dtype=self.dtype)
        mass_matrix_sqrt, inv_mass_matrix_sqrt, _ = metrics._format_covariance(
            mass_matrix, False
        )
        mass_matrix_sqrt_inv, inv_mass_matrix_sqrt_inv, _ = metrics._format_covariance(
            linalg.inv(mass_matrix), True
        )

        chex.assert_trees_all_close(
            mass_matrix_sqrt @ mass_matrix_sqrt.T,
            mass_matrix_sqrt_inv @ mass_matrix_sqrt_inv.T,
        )
        chex.assert_trees_all_close(
            inv_mass_matrix_sqrt @ inv_mass_matrix_sqrt.T,
            inv_mass_matrix_sqrt_inv @ inv_mass_matrix_sqrt_inv.T,
        )


class GaussianEuclideanMetricsTest(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = random.key(0)
        self.dtype = "float32"

    @parameterized.named_parameters(
        {"testcase_name": "0d", "shape": ()},
        {"testcase_name": "3d", "shape": (1, 2, 3)},
    )
    def test_gaussian_euclidean_ndim_invalid(self, shape):
        """Test Gaussian Euclidean Function returns correct function invalid ndim"""
        x = jnp.ones(shape=shape)
        with self.assertRaisesRegex(
            ValueError, "The mass matrix has the wrong number of dimensions"
        ):
            _ = metrics.gaussian_euclidean(x)

    @chex.variants(with_jit=True, without_jit=True)
    def test_gaussian_euclidean_dim_1(self):
        """Test Gaussian Euclidean Function with ndim 1"""
        inverse_mass_matrix = jnp.asarray([1 / 4], dtype=self.dtype)
        momentum, kinetic_energy, _, scale = metrics.gaussian_euclidean(
            inverse_mass_matrix
        )

        arbitrary_position = jnp.asarray([12345], dtype=self.dtype)
        momentum_val = self.variant(momentum)(self.key, arbitrary_position)

        # 2 is square root inverse of 1/4
        expected_momentum_val = 2 * random.normal(self.key)

        kinetic_energy_val = self.variant(kinetic_energy)(momentum_val)
        velocity = inverse_mass_matrix * momentum_val
        expected_kinetic_energy_val = 0.5 * velocity * momentum_val

        assert momentum_val == expected_momentum_val
        assert kinetic_energy_val == expected_kinetic_energy_val

        inv_scaled_momentum = scale(
            arbitrary_position, momentum_val, inv=True, trans=False
        )
        scaled_momentum = scale(
            arbitrary_position, momentum_val, inv=False, trans=False
        )

        expected_scaled_momentum = momentum_val / jnp.sqrt(inverse_mass_matrix)
        expected_inv_scaled_momentum = momentum_val * jnp.sqrt(inverse_mass_matrix)

        chex.assert_trees_all_close(inv_scaled_momentum, expected_inv_scaled_momentum)
        chex.assert_trees_all_close(scaled_momentum, expected_scaled_momentum)

    @chex.variants(with_jit=True, without_jit=True)
    def test_gaussian_euclidean_dim_2(self):
        """Test Gaussian Euclidean Function with ndim 2"""
        inverse_mass_matrix = jnp.asarray(
            [[2 / 3, 0.5], [0.5, 3 / 4]], dtype=self.dtype
        )
        momentum, kinetic_energy, _, scale = metrics.gaussian_euclidean(
            inverse_mass_matrix
        )

        arbitrary_position = jnp.asarray([12345, 23456], dtype=self.dtype)
        momentum_val = self.variant(momentum)(self.key, arbitrary_position)

        L_inv = linalg.inv(linalg.cholesky(inverse_mass_matrix, lower=False))

        expected_momentum_val = L_inv @ random.normal(self.key, shape=(2,))

        kinetic_energy_val = self.variant(kinetic_energy)(momentum_val)
        velocity = jnp.dot(inverse_mass_matrix, momentum_val)
        expected_kinetic_energy_val = 0.5 * jnp.matmul(velocity, momentum_val)

        np.testing.assert_allclose(expected_momentum_val, momentum_val)
        np.testing.assert_allclose(kinetic_energy_val, expected_kinetic_energy_val)

        inv_scaled_momentum = scale(
            arbitrary_position, momentum_val, inv=True, trans=False
        )
        scaled_momentum = scale(
            arbitrary_position, momentum_val, inv=False, trans=False
        )

        expected_inv_scaled_momentum = jnp.linalg.inv(L_inv).T @ momentum_val
        expected_scaled_momentum = L_inv @ momentum_val

        chex.assert_trees_all_close(inv_scaled_momentum, expected_inv_scaled_momentum)
        chex.assert_trees_all_close(scaled_momentum, expected_scaled_momentum)


class GaussianRiemannianMetricsTest(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = random.key(0)
        self.dtype = "float32"

    @parameterized.named_parameters(
        {"testcase_name": "0d", "shape": ()},
        {"testcase_name": "3d", "shape": (1, 2, 3)},
    )
    def test_gaussian_riemannian_value_errors(self, shape):
        x = jnp.ones(shape=shape)
        metric = metrics.gaussian_riemannian(lambda _: x)
        with self.assertRaisesRegex(
            ValueError, "The mass matrix has the wrong number of dimensions"
        ):
            metric.sample_momentum(self.key, x)

        with self.assertRaisesRegex(
            ValueError, "The mass matrix has the wrong number of dimensions"
        ):
            metric.kinetic_energy(x, position=x)

        with self.assertRaisesRegex(
            ValueError, "must be called with the position specified"
        ):
            metric.kinetic_energy(x)

    def test_nuts_reports_that_it_does_not_support_it(self):
        algorithm = nuts.as_top_level_api(
            lambda x: -0.5 * jnp.sum(x**2),
            0.1,
            lambda _: jnp.ones(2),
            integrator=integrators.implicit_midpoint,
        )
        with self.assertRaisesRegex(NotImplementedError, "Riemannian"):
            state = algorithm.init(jnp.ones(2))
            jax.eval_shape(algorithm.step, random.key(0), state)

    @chex.variants(with_jit=True, without_jit=True)
    def test_gaussian_riemannian_dim_1(self):
        inverse_mass_matrix = jnp.asarray([1 / 4], dtype=self.dtype)
        mass_matrix = jnp.asarray([4.0], dtype=self.dtype)
        momentum, kinetic_energy, _, scale = metrics.gaussian_riemannian(
            lambda _: mass_matrix
        )

        arbitrary_position = jnp.asarray([12345], dtype=self.dtype)
        momentum_val = self.variant(momentum)(self.key, arbitrary_position)

        # 2 is square root inverse of 1/4
        expected_momentum_val = 2 * random.normal(self.key)

        kinetic_energy_val = self.variant(kinetic_energy)(
            momentum_val, position=arbitrary_position
        )
        velocity = inverse_mass_matrix * momentum_val
        expected_kinetic_energy_val = 0.5 * velocity * momentum_val
        expected_kinetic_energy_val += 0.5 * jnp.sum(jnp.log(2 * jnp.pi * mass_matrix))

        np.testing.assert_allclose(expected_momentum_val, momentum_val)
        np.testing.assert_allclose(kinetic_energy_val, expected_kinetic_energy_val)

        inv_scaled_momentum = scale(
            arbitrary_position, momentum_val, inv=True, trans=False
        )
        scaled_momentum = scale(
            arbitrary_position, momentum_val, inv=False, trans=False
        )
        expected_scaled_momentum = momentum_val / jnp.sqrt(inverse_mass_matrix)
        expected_inv_scaled_momentum = momentum_val * jnp.sqrt(inverse_mass_matrix)

        chex.assert_trees_all_close(inv_scaled_momentum, expected_inv_scaled_momentum)
        chex.assert_trees_all_close(scaled_momentum, expected_scaled_momentum)

    @chex.variants(with_jit=True, without_jit=True)
    def test_gaussian_riemannian_dim_2(self):
        inverse_mass_matrix = jnp.asarray(
            [[2 / 3, 0.5], [0.5, 3 / 4]], dtype=self.dtype
        )
        mass_matrix = jnp.linalg.inv(inverse_mass_matrix)
        momentum, kinetic_energy, _, scale = metrics.gaussian_riemannian(
            lambda _: mass_matrix
        )

        arbitrary_position = jnp.asarray([12345, 23456], dtype=self.dtype)
        momentum_val = self.variant(momentum)(self.key, arbitrary_position)

        L_inv = linalg.cholesky(linalg.inv(inverse_mass_matrix), lower=True)
        expected_momentum_val = L_inv @ random.normal(self.key, shape=(2,))

        sqrt_mass_matrix, inv_sqrt_mass_matrix, _ = metrics._format_covariance(
            inverse_mass_matrix, True
        )

        kinetic_energy_val = self.variant(kinetic_energy)(
            momentum_val, position=arbitrary_position
        )
        velocity = jnp.dot(inverse_mass_matrix, momentum_val)
        expected_kinetic_energy_val = 0.5 * jnp.matmul(velocity, momentum_val)
        expected_kinetic_energy_val += 0.5 * jnp.linalg.slogdet(mass_matrix)[1]
        expected_kinetic_energy_val += 0.5 * len(mass_matrix) * jnp.log(2 * jnp.pi)

        np.testing.assert_allclose(expected_momentum_val, momentum_val)
        np.testing.assert_allclose(kinetic_energy_val, expected_kinetic_energy_val)

        inv_scaled_momentum = scale(
            arbitrary_position, momentum_val, inv=True, trans=False
        )
        scaled_momentum = scale(
            arbitrary_position, momentum_val, inv=False, trans=False
        )
        expected_inv_scaled_momentum = jnp.linalg.inv(L_inv).T @ momentum_val
        expected_scaled_momentum = L_inv @ momentum_val

        chex.assert_trees_all_close(inv_scaled_momentum, expected_inv_scaled_momentum)
        chex.assert_trees_all_close(scaled_momentum, expected_scaled_momentum)


class GaussianEuclideanLowRankTest(chex.TestCase):
    """Tests for gaussian_euclidean_low_rank metric."""

    def setUp(self):
        super().setUp()
        self.key = random.key(20240101)
        d, k = 8, 3
        # Non-trivial sigma and U not aligned with basis vectors
        sigma_key, u_key = random.split(self.key)
        self.sigma = jnp.exp(random.normal(sigma_key, (d,)) * 0.3)  # positive
        Q, _ = jnp.linalg.qr(random.normal(u_key, (d, k)))
        self.U = Q
        self.lam = jnp.array([4.0, 0.5, 2.5])
        self.d = d
        self.metric = metrics.gaussian_euclidean_low_rank(self.sigma, self.U, self.lam)
        self.pos = jnp.zeros(d)

        # True M = D^{-1} C D^{-1}, M^{-1} = D A D
        D_inv = jnp.diag(1.0 / self.sigma)
        C = jnp.eye(d) + self.U @ jnp.diag(1.0 / self.lam - 1.0) @ self.U.T
        self.M_true = D_inv @ C @ D_inv
        A = jnp.eye(d) + self.U @ jnp.diag(self.lam - 1.0) @ self.U.T
        self.M_inv_true = jnp.diag(self.sigma) @ A @ jnp.diag(self.sigma)

    def _scale_matrix(self, inv, trans):
        """Return the d×d matrix represented by metric.scale(·, inv=inv, trans=trans)."""
        rows = jax.vmap(
            lambda e: ravel_pytree(
                self.metric.scale(self.pos, e, inv=inv, trans=trans)
            )[0]
        )(jnp.eye(self.d))
        return rows  # rows[i] = scale(e_i), so rows.T = the matrix

    def test_kinetic_energy_formula(self):
        """K(p) = 0.5 * p^T M^{-1} p."""
        key = random.fold_in(self.key, 1)
        p = random.normal(key, (self.d,))
        K_metric = self.metric.kinetic_energy(p)
        K_direct = 0.5 * p @ self.M_inv_true @ p
        np.testing.assert_allclose(float(K_metric), float(K_direct), rtol=1e-5)

    def test_scale_ff(self):
        """scale(e, inv=False, trans=False) = M^{1/2}: S^T S = M."""
        S = self._scale_matrix(False, False)
        np.testing.assert_allclose(S.T @ S, self.M_true, atol=1e-5)

    def test_scale_ft(self):
        """scale(e, inv=False, trans=True) = (M^{1/2})^T: S S^T = M."""
        S = self._scale_matrix(False, True)
        np.testing.assert_allclose(S @ S.T, self.M_true, atol=1e-5)

    def test_scale_tf(self):
        """scale(e, inv=True, trans=False) = M^{-1/2}: S^T S = M^{-1}."""
        S = self._scale_matrix(True, False)
        np.testing.assert_allclose(S.T @ S, self.M_inv_true, atol=1e-5)

    def test_scale_tt(self):
        """scale(e, inv=True, trans=True) = (M^{-1/2})^T: S S^T = M^{-1}."""
        S = self._scale_matrix(True, True)
        np.testing.assert_allclose(S @ S.T, self.M_inv_true, atol=1e-5)

    def test_diagonal_case_matches_euclidean(self):
        """With lam=ones the metric reduces to diagonal gaussian_euclidean."""
        lr_metric = metrics.gaussian_euclidean_low_rank(self.sigma, self.U, jnp.ones(3))

        # diagonal inverse mass matrix = sigma^2
        diag_metric = metrics.gaussian_euclidean(self.sigma**2)

        key = random.fold_in(self.key, 99)
        p_lr, _ = ravel_pytree(lr_metric.sample_momentum(key, self.pos))
        p_diag, _ = ravel_pytree(diag_metric.sample_momentum(key, self.pos))
        np.testing.assert_allclose(p_lr, p_diag, rtol=1e-5)

        p_test = random.normal(key, (self.d,))
        np.testing.assert_allclose(
            lr_metric.kinetic_energy(p_test),
            diag_metric.kinetic_energy(p_test),
            rtol=1e-5,
        )

    def test_is_turning_detects_uturn(self):
        """is_turning returns True for a perfect U-turn."""
        p = jnp.ones(self.d)
        # p_left = p, p_right = -p → p_sum = 0, velocity · 0 = 0 → turning
        turning = self.metric.check_turning(p, -p, jnp.zeros(self.d))
        self.assertTrue(bool(turning))

    def test_is_turning_false_for_straight(self):
        """is_turning returns False when trajectory is moving straight."""
        p = jnp.ones(self.d)
        # p_left = p_right = p_sum/2 = p (constant momentum → not turning)
        not_turning = self.metric.check_turning(p, p, 2 * p)
        self.assertFalse(bool(not_turning))

    def test_is_turning_uses_the_inverse_mass_matrix(self):
        """The criterion is the sign of ``p^T M^{-1} rho`` at both ends."""
        keys = random.split(random.fold_in(self.key, 7), 3)
        left, right, total = (np.asarray(random.normal(k, (64, self.d))) for k in keys)
        rho = total - (left + right) / 2
        at_ends = [np.sum((p @ self.M_inv_true) * rho, axis=1) for p in (left, right)]
        expected = (at_ends[0] <= 0) | (at_ends[1] <= 0)

        turning = jax.vmap(self.metric.check_turning)(left, right, total)

        np.testing.assert_array_equal(turning, expected)
        # The mass matrix must matter here, or M^{-1} could be left out unseen.
        euclidean = (np.sum(left * rho, axis=1) <= 0) | (
            np.sum(right * rho, axis=1) <= 0
        )
        self.assertTrue(np.any(expected != euclidean))


def _make_positive_vector(key, n, lo=0.2, hi=3.0):
    """Return a random positive vector of length n drawn log-uniformly."""
    return jnp.exp(random.uniform(key, (n,), minval=jnp.log(lo), maxval=jnp.log(hi)))


def _materialize_low_rank_metric(lrim):
    """Materialise a LowRankInverseMassMatrix to a dense (d,d) matrix M^{-1}."""
    sigma, U, lam = lrim.sigma, lrim.U, lrim.lam
    d = sigma.shape[0]
    inner = jnp.eye(d) + U @ jnp.diag(lam - 1.0) @ U.T
    return jnp.diag(sigma) @ inner @ jnp.diag(sigma)


class LbfgsAdapterParityTest(chex.TestCase):
    """lbfgs_inverse_hessian_to_low_rank_metric materializes to formula_1 dense output."""

    def _make_lbfgs_factors(self, d, m, key):
        """Produce (alpha, beta, gamma) from a plausible L-BFGS history.

        Generates valid S/Z pairs by drawing S randomly and computing Z from
        a diagonal curvature matrix A, ensuring the curvature condition
        S_i^T Z_i > 0 holds for all columns.
        """
        k1, k2, k3 = random.split(key, 3)
        # Diagonal curvature (ensures PD Hessian)
        A_diag = _make_positive_vector(k1, d)
        # Position differences S: (d, m)
        S = random.normal(k2, (d, m)) * 0.1
        # Gradient differences Z = A S (Hessian-times-S)
        Z = jnp.diag(A_diag) @ S
        # Diagonal alpha: small positive values
        alpha = _make_positive_vector(k3, d)
        # Compute (beta, gamma) from lbfgs_inverse_hessian_factors
        beta, gamma = lbfgs_inverse_hessian_factors(S, Z, alpha)
        return alpha, beta, gamma, lbfgs_inverse_hessian_formula_1

    def _check_adapter(self, d, m, atol, rtol):
        """The adapter has the documented fields and equals the dense formula."""
        key = random.key(2024_01_05 + d * 100 + m)
        alpha, beta, gamma, formula_1 = self._make_lbfgs_factors(d, m, key)
        lrim = metrics.lbfgs_inverse_hessian_to_low_rank_metric(alpha, beta, gamma)

        rank = min(d, 2 * m)
        self.assertEqual(lrim.U.shape, (d, rank))
        np.testing.assert_allclose(lrim.sigma, jnp.sqrt(alpha), atol=1e-6)
        np.testing.assert_allclose(lrim.U.T @ lrim.U, jnp.eye(rank), atol=1e-5)
        np.testing.assert_allclose(
            _materialize_low_rank_metric(lrim),
            formula_1(alpha, beta, gamma),
            atol=atol,
            rtol=rtol,
        )

    @parameterized.named_parameters(
        {"testcase_name": "d8_m3", "d": 8, "m": 3},
        # 2m > d: the thin QR limits the rank to d.
        {"testcase_name": "d4_m3", "d": 4, "m": 3},
    )
    def test_adapter_parity_f64(self, d, m):
        """Adapter output materialises to formula_1 dense matrix (f64, atol=1e-9)."""
        with jax.enable_x64():
            self._check_adapter(d, m, atol=1e-9, rtol=0)

    def test_adapter_parity_f32(self):
        """Adapter output materialises to formula_1 dense matrix (f32, atol=1e-4)."""
        # f32 accumulates more rounding error in the QR + eigh vs direct formula
        self._check_adapter(8, 3, atol=1e-4, rtol=1e-4)

    def test_empty_history_edge(self):
        """Adapter with m=0 (empty L-BFGS history) returns pure diagonal metric."""
        d = 7
        key = random.key(2024_01_07)
        alpha = _make_positive_vector(key, d)
        # Empty beta/gamma
        beta = jnp.zeros((d, 0))
        gamma = jnp.zeros((0, 0))

        lrim = metrics.lbfgs_inverse_hessian_to_low_rank_metric(alpha, beta, gamma)

        self.assertEqual(lrim.U.shape, (d, 0))
        self.assertEqual(lrim.lam.shape, (0,))
        np.testing.assert_allclose(lrim.sigma, jnp.sqrt(alpha))

        # Materialize should give diag(alpha) since U is empty (no correction)
        dense = _materialize_low_rank_metric(lrim)
        np.testing.assert_allclose(dense, jnp.diag(alpha), atol=1e-6)


if __name__ == "__main__":
    absltest.main()
