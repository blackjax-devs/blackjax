# Copyright 2026- The Blackjax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for Low-Rank + Diagonal (LRD) preconditioned MCLMC integrator."""

import jax
import jax.numpy as jnp
import numpy as np

import blackjax.mcmc.mclmc as mclmc_module
from blackjax.mcmc.integrators import esh_dynamics_momentum_update_one_step
from blackjax.mcmc.metrics import LowRankInverseMassMatrix


def _make_lrd_imm(cov: jax.Array, k: int) -> LowRankInverseMassMatrix:
    """Decompose a dense covariance into LowRankInverseMassMatrix(sigma, U, lam).

    Returns sigma, U, lam such that:
        M⁻¹ = diag(sigma) (I + U(Λ-I)Uᵀ) diag(sigma)
    approximates ``cov`` at rank k.
    """
    sigma = jnp.sqrt(jnp.diagonal(cov))
    inv_sigma = 1.0 / sigma
    # Correlation matrix
    C = cov * inv_sigma[:, None] * inv_sigma[None, :]
    eigenvals, eigenvectors = jnp.linalg.eigh(C)
    # Sort by |λ - 1| descending — highest preconditioning impact first
    sort_idx = jnp.argsort(jnp.abs(eigenvals - 1.0))[::-1]
    top_idx = sort_idx[:k]
    return LowRankInverseMassMatrix(
        sigma=sigma,
        U=eigenvectors[:, top_idx],
        lam=eigenvals[top_idx],
    )


def _rotated_gaussian_cov(key: jax.Array, d: int, condition_number: float):
    """Covariance of a rotated, ill-conditioned Gaussian.

    Eigenvalues are log-spaced between ``1/sqrt(κ)`` and ``sqrt(κ)``.
    A random rotation is applied so the axes are *not* aligned with the
    coordinate axes — this makes the problem genuinely hard for diagonal
    preconditioning.
    """
    log_kappa = jnp.log10(condition_number)
    eigs = jnp.logspace(-0.5 * log_kappa, 0.5 * log_kappa, d)
    # Random orthogonal matrix via QR
    Q, _ = jnp.linalg.qr(jax.random.normal(key, shape=(d, d)))
    return Q @ jnp.diag(eigs) @ Q.T


def test_esh_dynamics_lrd_dispatch():
    """The LRD update is the unpreconditioned update of the whitened gradient.

    With the dense factor ``L = diag(sigma) (I + U(√Λ-I)Uᵀ)``, for which
    ``L Lᵀ = M⁻¹``, the momentum moves along ``Lᵀ grad`` and the position moves
    along ``L momentum``.
    """
    d, k = 15, 4
    step_size, coef = 0.1, 0.2
    keys = jax.random.split(jax.random.key(7), 5)
    sigma = jnp.abs(jax.random.normal(keys[0], shape=(d,))) + 0.2
    U, _ = jnp.linalg.qr(jax.random.normal(keys[1], shape=(d, k)))
    lam = jnp.abs(jax.random.normal(keys[2], shape=(k,))) + 0.3
    momentum = jax.random.normal(keys[3], shape=(d,))
    momentum /= jnp.linalg.norm(momentum)
    # Large enough for the gradient to change the momentum noticeably.
    logdensity_grad = 100.0 * jax.random.normal(keys[4], shape=(d,))

    L = jnp.diag(sigma) @ (jnp.eye(d) + U @ jnp.diag(jnp.sqrt(lam) - 1.0) @ U.T)

    imm = LowRankInverseMassMatrix(sigma=sigma, U=U, lam=lam)
    new_momentum, velocity, kinetic_change = esh_dynamics_momentum_update_one_step(imm)(
        momentum, logdensity_grad, step_size, coef
    )
    expected_momentum, _, expected_change = esh_dynamics_momentum_update_one_step(1.0)(
        momentum, L.T @ logdensity_grad, step_size, coef
    )
    assert jnp.linalg.norm(new_momentum - momentum) > 0.1
    np.testing.assert_allclose(
        new_momentum, expected_momentum, atol=1e-5, err_msg="momentum"
    )
    np.testing.assert_allclose(
        kinetic_change, expected_change, rtol=1e-5, err_msg="kinetic energy change"
    )
    np.testing.assert_allclose(
        velocity, L @ new_momentum, rtol=1e-5, atol=1e-6, err_msg="velocity"
    )


def _sample_rotated_gaussian(
    master_key, d=10, condition_number=100.0, n_samples=20_000
):
    """MCLMC draws for a rotated Gaussian, preconditioned by its covariance."""
    geom_key, position_key, momentum_key, sample_key = jax.random.split(master_key, 4)
    cov = _rotated_gaussian_cov(geom_key, d, condition_number)
    precision = jnp.linalg.inv(cov)
    logdensity_fn = lambda x: -0.5 * x @ precision @ x
    # Keep d-1 eigenvectors: the rank is not full.
    lrd_imm = _make_lrd_imm(cov, d - 1)

    state = mclmc_module.init(
        jax.random.normal(position_key, shape=(d,)), logdensity_fn, momentum_key
    )
    kernel = mclmc_module.build_kernel()

    def one_step(state, rng_key):
        # The preconditioned target is close to a standard normal, for which
        # these are the values that the MCLMC tuning starts from.
        state, _ = kernel(
            rng_key,
            state,
            logdensity_fn,
            inverse_mass_matrix=lrd_imm,
            L=jnp.sqrt(d),
            step_size=0.25 * jnp.sqrt(d),
        )
        return state, state.position

    _, samples = jax.lax.scan(one_step, state, jax.random.split(sample_key, n_samples))
    return samples, cov


def test_mclmc_lrd_sampling_rotated_gaussian():
    """MCLMC with LRD preconditioning samples a rotated Gaussian (d=10, κ=100).

    This is a smoke test, not a convergence benchmark: it verifies that the LRD
    path is wired up correctly end-to-end.
    """
    samples, cov = jax.jit(_sample_rotated_gaussian)(jax.random.key(98765))
    true_variance = jnp.diagonal(cov)

    mean_norm = float(jnp.linalg.norm(jnp.mean(samples, axis=0)))
    rel_err_var = float(
        jnp.mean(jnp.abs(jnp.var(samples, axis=0) - true_variance) / true_variance)
    )
    assert mean_norm < 0.5, (
        f"LRD MCLMC posterior mean far from 0: norm = {mean_norm:.3f}"
    )
    assert rel_err_var < 0.1, (
        f"LRD MCLMC diagonal variance relative error too large: {rel_err_var:.3f}"
    )
