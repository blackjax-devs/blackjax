# Copyright 2020- The Blackjax Authors.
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
"""Tests for mclmc_lrd_warmup (Scheme A, pilot-free LRD warmup).

A full warmup compiles several tuning loops, so only two tests run one: one per
inner kernel. The decisions taken between the phases (rank guard, warm start,
trajectory-length floor) are tested with fake phases that return fixed values.
"""

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import blackjax
import blackjax.adaptation.mclmc_lrd_adaptation as lrd_mod
import blackjax.mcmc.adjusted_mclmc as adj_mod
import blackjax.mcmc.mclmc as mclmc_mod
from blackjax.adaptation.mclmc_adaptation import (
    MCLMCAdaptationState,
    mclmc_find_L_and_step_size,
)
from blackjax.adaptation.mclmc_lrd_adaptation import (
    MCLMCLRDAdaptationState,
    _check_da_ceiling_warning,
    _extract_lrd_from_samples,
    _kappa_eff_pilot,
    mclmc_lrd_warmup,
)
from blackjax.mcmc.metrics import LowRankInverseMassMatrix
from tests.fixtures import std_normal_logdensity

D = 6
K = 3  # rank for most tests


class TestExtractLrd:
    """Shape and contract tests for the internal SVD extraction helper."""

    def test_shapes_scales_and_orthonormal_directions(self):
        d, n, k = 8, 50, 3
        samples = jax.random.normal(jax.random.key(0), (n, d))
        sigma, U, lam, lam_all = _extract_lrd_from_samples(samples, k=k)
        assert sigma.shape == (d,)
        assert U.shape == (d, k)
        assert lam.shape == (k,)
        assert lam_all.shape == (d,)  # min(n, d)
        np.testing.assert_allclose(lam_all[:k], lam, err_msg="top-k must come first")
        np.testing.assert_allclose(sigma, jnp.std(samples, axis=0), rtol=1e-5)
        np.testing.assert_allclose(
            U.T @ U, jnp.eye(k), atol=1e-5, err_msg="U is not orthonormal"
        )

    def test_zero_variance_dim_gets_unit_sigma(self):
        """A dimension with zero variance must not produce NaN/Inf sigma."""
        samples = jax.random.normal(jax.random.key(2), (30, 4))
        samples = samples.at[:, 0].set(0.0)
        sigma, _, _, _ = _extract_lrd_from_samples(samples, k=2)
        assert jnp.all(jnp.isfinite(sigma))
        assert sigma[0] == 1.0

    def test_isotropic_lam_near_one(self):
        """For an isotropic Gaussian, all eigenvalues should be close to 1."""
        samples = jax.random.normal(jax.random.key(4), (5000, 6))
        _, _, lam, _ = _extract_lrd_from_samples(samples, k=3)
        np.testing.assert_allclose(lam, jnp.ones(3), atol=0.15)


@pytest.fixture
def fake_phases(monkeypatch):
    """Replace the pilot kernel and both tuners; record the tuners' arguments.

    The pilot draws are independent normals with Cholesky factor
    ``calls["scale_tril"]``. Each tuner returns the parameters stored under
    ``calls["returned"]`` for its phase.
    """

    def params(L, step_size):
        return MCLMCAdaptationState(jnp.array(L), jnp.array(step_size), jnp.ones(D))

    calls = {
        "scale_tril": jnp.eye(D),
        "returned": {
            "pilot": params(3.0, 0.7),
            "unadjusted": params(2.0, 1.0),
            "adjusted": params(2.4, 1.2),
        },
        "pilot": [],
        "unadjusted": [],
        "adjusted": [],
    }

    def kernel(rng_key, state, **kwargs):
        noise = jax.random.normal(rng_key, (D,))
        return state._replace(position=calls["scale_tril"] @ noise), None

    def tuner(state, diagonal_preconditioning, **kwargs):
        phase = "pilot" if diagonal_preconditioning else "unadjusted"
        calls[phase].append(kwargs)
        return state, calls["returned"][phase], 0

    def adjusted_tuner(state, **kwargs):
        calls["adjusted"].append(kwargs)
        return state, calls["returned"]["adjusted"], 0

    monkeypatch.setattr(mclmc_mod, "build_kernel", lambda: kernel)
    monkeypatch.setattr(lrd_mod, "mclmc_find_L_and_step_size", tuner)
    monkeypatch.setattr(lrd_mod, "adjusted_mclmc_find_L_and_step_size", adjusted_tuner)
    return calls


def _warmup(k=K, pilot_num_samples=200, **kwargs):
    return mclmc_lrd_warmup(
        std_normal_logdensity,
        jnp.zeros(D),
        jax.random.key(0),
        k=k,
        pilot_num_samples=pilot_num_samples,
        num_chains=2,
        **kwargs,
    )


class TestRankGuard:
    """The rank is limited to half of the pilot's effective sample size."""

    def test_rank_is_clamped_to_half_the_effective_sample_size(
        self, monkeypatch, fake_phases
    ):
        # (effective sample size, requested rank, k_safe, rank used)
        cases = [(10.9, 20, 5, 5), (1.0, 3, 0, 1), (6.0, 3, 3, 3)]
        for n_eff, k, k_safe, k_used in cases:
            # The guard must use the worst dimension.
            ess = jnp.full(D, 100.0).at[1].set(n_eff)
            monkeypatch.setattr(
                lrd_mod, "effective_sample_size", lambda x, ess=ess: ess
            )
            if k_used < k:
                with pytest.warns(UserWarning, match="rank-safety"):
                    result = _warmup(k=k)
            else:
                # pytest.ini turns an unexpected warning into an error.
                result = _warmup(k=k)
            diagnostics = result.diagnostics
            assert diagnostics["n_eff"] == pytest.approx(n_eff)
            assert (diagnostics["k_safe"], diagnostics["k_used"]) == (k_safe, k_used)
            assert result.inverse_mass_matrix.U.shape == (D, k_used)

    def test_non_finite_pilot_ess_is_refused_before_rank_selection(
        self, monkeypatch, fake_phases
    ):
        """An invalid pilot fails with a descriptive error, before the SVD.

        The discriminating assertion is the message match: the pre-guard tree
        also raised, but as a bare "cannot convert float NaN to integer". The
        tripwire adds that the guard has not drifted below the SVD, which
        matters because `_extract_lrd_from_samples` consumes the same
        contaminated draws and returns an all-NaN preconditioner from them.
        """

        def _tripwire(*args, **kwargs):
            raise AssertionError("SVD ran despite invalid pilot diagnostics")

        monkeypatch.setattr(
            lrd_mod, "effective_sample_size", lambda x: jnp.full(D, jnp.nan)
        )
        monkeypatch.setattr(lrd_mod, "_extract_lrd_from_samples", _tripwire)

        with pytest.raises(ValueError, match="pilot diagnostics are invalid"):
            _warmup()


class TestMCLMCLRDWarmup:
    """One full warmup per inner kernel."""

    def test_unadjusted_warmup(self):
        """Dict position, isotropic target: valid result, E1 start, sane step."""

        def logdensity_fn(x):
            return -0.5 * (jnp.sum(x["a"] ** 2) + jnp.sum(x["b"] ** 2))

        # The law 1.22 * sqrt(d) holds for large d. The tuned step is 0.87 of it
        # at d=6 and 0.92 at d=10.
        d = 10
        position = {"a": jnp.zeros(6), "b": jnp.zeros(4)}
        result = mclmc_lrd_warmup(
            logdensity_fn,
            position,
            jax.random.key(200),
            k=K,
            pilot_num_warmup=300,
            pilot_num_samples=2000,
            lrd_num_steps=500,
            num_chains=32,
        )

        assert isinstance(result, MCLMCLRDAdaptationState)
        assert jnp.shape(result.L) == () and jnp.shape(result.step_size) == ()
        assert jnp.isfinite(result.L) and result.L > 0

        imm = result.inverse_mass_matrix
        assert isinstance(imm, LowRankInverseMassMatrix)
        assert (imm.sigma.shape, imm.U.shape, imm.lam.shape) == ((d,), (d, K), (K,))
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in imm)

        diagnostics = result.diagnostics
        assert diagnostics["inner_kernel"] == "mclmc"
        assert diagnostics["n_eff"] > 0
        assert diagnostics["k_used"] == K <= diagnostics["k_safe"]
        assert diagnostics["pilot_num_grad_evals"] == (300 + 2000) * 2
        assert diagnostics["pilot_L"] > 0 and diagnostics["pilot_step_size"] > 0
        assert diagnostics["lrd_L"] == pytest.approx(float(result.L))
        assert diagnostics["lrd_step_size"] == pytest.approx(float(result.step_size))
        assert not {"L_init", "floor_active", "N_sample"} & diagnostics.keys(), (
            "adjusted-only diagnostics on the unadjusted path"
        )

        assert diagnostics["e1_fired"] is True, (
            f"no sqrt(d) start: kappa_eff={diagnostics['kappa_eff_pilot']}"
        )
        step_ratio = float(result.step_size) / (1.22 * math.sqrt(d))
        assert 0.85 <= step_ratio <= 1.15, f"step is {step_ratio} of 1.22 * sqrt(d)"

        state = mclmc_mod.init(position, logdensity_fn, jax.random.key(99))
        kernel = mclmc_mod.build_kernel()
        _, info = jax.jit(
            lambda key: kernel(
                key, state, logdensity_fn, imm, result.L, result.step_size
            )
        )(jax.random.key(100))
        assert info.nonans, "the kernel diverged with the adapted parameters"

    def test_adjusted_warmup(self):
        """Valid result, L = 2 * step, and parameters the kernel accepts."""
        result = mclmc_lrd_warmup(
            std_normal_logdensity,
            jnp.zeros(D),
            jax.random.key(50),
            k=K,
            pilot_num_warmup=200,
            pilot_num_samples=400,
            lrd_num_steps=200,
            num_chains=2,
            inner_kernel="adjusted_mclmc",
        )

        assert jnp.shape(result.L) == () and jnp.shape(result.step_size) == ()
        assert jnp.isfinite(result.step_size) and result.step_size > 0
        np.testing.assert_allclose(result.L, 2.0 * result.step_size, rtol=1e-5)

        imm = result.inverse_mass_matrix
        assert isinstance(imm, LowRankInverseMassMatrix)
        assert (imm.sigma.shape, imm.U.shape, imm.lam.shape) == ((D,), (D, K), (K,))

        diagnostics = result.diagnostics
        assert diagnostics["inner_kernel"] == "adjusted_mclmc"
        assert diagnostics["N_sample"] == 2
        for key in ("pilot_L", "pilot_step_size", "lrd_L", "lrd_step_size"):
            assert diagnostics[key] > 0, key

        state = adj_mod.init(jnp.zeros(D), std_normal_logdensity)
        kernel = adj_mod.build_kernel()
        state, _ = jax.jit(
            lambda key: kernel(
                key,
                state,
                std_normal_logdensity,
                result.step_size,
                inverse_mass_matrix=imm,
            )
        )(jax.random.key(99))
        assert jnp.all(jnp.isfinite(state.position))

    def test_top_level_api_exposed(self):
        """blackjax.mclmc_lrd_warmup must resolve to the correct function."""
        assert blackjax.mclmc_lrd_warmup is mclmc_lrd_warmup

    def test_invalid_inner_kernel_raises(self):
        """Passing an unknown inner_kernel must raise ValueError immediately."""
        with pytest.raises(ValueError, match="inner_kernel"):
            _warmup(inner_kernel="nuts")

    def test_invalid_warmup_step_init_raises(self):
        """Passing an unknown warmup_step_init must raise ValueError immediately."""
        with pytest.raises(ValueError, match="warmup_step_init"):
            _warmup(warmup_step_init="scaling")


class TestDACeilingWarning:
    """Tests for the DA-ceiling warning logic in _check_da_ceiling_warning."""

    def test_warning_fires_near_ceiling_and_names_floor_factor(self):
        """Warning must fire when step_size / (L_init / 1.1) >= 0.999."""
        L_init = 10.0
        for ratio in (1.0, 0.9995):
            with pytest.warns(UserWarning, match="ceiling.*floor_factor"):
                _check_da_ceiling_warning(ratio * L_init / 1.1, L_init, 1.15)

    def test_no_warning_when_well_below_ceiling(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _check_da_ceiling_warning(0.8 * 10.0 / 1.1, 10.0, 1.15)


class TestAdjustedPhase:
    """What the last phase receives when the inner kernel is adjusted."""

    def test_trajectory_length_floor_and_tuner_arguments(self, fake_phases):
        # The unadjusted phase returns L = 2 and step 1: the floor is floor_factor.
        for floor_factor, L_init, active in ((1000.0, 1000.0, True), (0.0, 2.0, False)):
            result = _warmup(inner_kernel="adjusted_mclmc", floor_factor=floor_factor)
            assert result.diagnostics["L_init"] == L_init
            assert result.diagnostics["floor_active"] is active

            arguments = fake_phases["adjusted"][-1]
            assert arguments["params"].L == L_init
            assert arguments["params"].step_size == 1.0
            # The variance-based L estimator ignores the low-rank metric, and
            # diagonal preconditioning would overwrite it.
            assert arguments["frac_tune2"] == 0.0
            assert arguments["diagonal_preconditioning"] is False

            # The result comes from the adjusted tuner, not from L_init.
            np.testing.assert_allclose((result.L, result.step_size), (2.4, 1.2))
            assert result.diagnostics["N_sample"] == 2


class TestKappaEffPilot:
    """Unit tests for the corrected κ_eff computation.

    _kappa_eff_pilot(lam_all_sorted, k) takes the FULL eigenspectrum ordered
    by |λ-1| descending, and the rank k.  The top-k directions are whitened
    (eigenvalue 1 in M⁻¹Σ⁻¹); residuals contribute 1/μ_i.
    """

    def test_kappa_comes_from_the_residual_directions(self):
        # k=0: 1/μ = [0.1, 10, 1.11] → 100;  k=1: [10, 1.11] and 1 → 10;
        # k=2: [1.11] and 1 → 1.11;  k=3: everything is whitened → 1.
        lam_all = jnp.array([10.0, 0.1, 0.9])
        for k, expected in enumerate((100.0, 10.0, 1.0 / 0.9, 1.0)):
            kappa = _kappa_eff_pilot(lam_all_sorted=lam_all, k=k)
            assert isinstance(kappa, float)
            assert kappa == pytest.approx(expected, rel=1e-6), f"k={k}"

    def test_ill_conditioned_full_rank_imm_gives_kappa_near_one(self):
        """On an ill-cond target, k=d IMM (full-rank SVD) → κ_eff ≈ 1.

        This is the key regression test: the wrong formula gave κ≈863 at k=d;
        the correct formula must give 1.0 (all directions whitened).
        """
        d = 8
        rng = np.random.default_rng(7)
        eigenvalues = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 0.5])
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        scale_tril = np.linalg.cholesky(Q @ np.diag(eigenvalues) @ Q.T)
        draws = jnp.asarray((scale_tril @ rng.standard_normal((d, 5000))).T)

        # The full spectrum does not depend on the rank that was extracted.
        _, _, _, lam_all = _extract_lrd_from_samples(draws, k=d)
        assert _kappa_eff_pilot(lam_all_sorted=lam_all, k=d) == 1.0
        assert _kappa_eff_pilot(lam_all_sorted=lam_all, k=1) > 5.0


class TestE1WarmStart:
    """warmup_step_init="law" / "default" and the κ_eff gate."""

    def test_sqrt_d_start_needs_a_well_whitened_pilot(self, fake_phases):
        """The start of the unadjusted phase: the law if κ_eff <= 5, else the pilot.

        The diagonal part of the metric absorbs any per-coordinate scale, so
        κ_eff measures the *correlation* the low-rank part leaves over. On an
        equicorrelated target (unit variances, ρ=0.97) a rank-1 metric captures
        only the large direction, and κ_eff ≈ 1 / (1 - ρ) ≈ 33.
        """
        correlated = jnp.linalg.cholesky(0.03 * jnp.eye(D) + 0.97 * jnp.ones((D, D)))
        law = (0.85 * math.sqrt(D), 1.22 * math.sqrt(D))
        pilot = (3.0, 0.7)
        cases = [
            (jnp.eye(D), "law", True, law),
            (jnp.eye(D), "default", False, pilot),
            (correlated, "law", False, pilot),
        ]
        for scale_tril, mode, fires, start in cases:
            fake_phases["scale_tril"] = scale_tril
            result = _warmup(k=1, warmup_step_init=mode, pilot_num_samples=800)
            diagnostics = result.diagnostics
            kappa = diagnostics["kappa_eff_pilot"]
            assert isinstance(kappa, float) and kappa >= 1.0
            assert (kappa > 5.0) == (scale_tril is correlated), kappa
            assert diagnostics["e1_fired"] is fires, (mode, kappa)
            params = fake_phases["unadjusted"][-1]["params"]
            np.testing.assert_allclose((params.L, params.step_size), start, rtol=1e-6)

    def test_tuning_forgets_its_start(self):
        """With a large budget the law and the pilot start give the same answer."""
        num_chains = 64
        kernel = mclmc_mod.build_kernel()

        def tune(rng_key, L, step_size):
            init_key, tune_key = jax.random.split(rng_key)
            # A draw from the target, like the pilot's final position.
            position = jax.random.normal(init_key, (D,))
            state = mclmc_mod.init(position, std_normal_logdensity, init_key)
            _, params, _ = mclmc_find_L_and_step_size(
                mclmc_kernel=kernel,
                num_steps=2000,
                state=state,
                rng_key=tune_key,
                logdensity_fn=std_normal_logdensity,
                diagonal_preconditioning=False,
                params=MCLMCAdaptationState(L, step_size, jnp.ones(D)),
            )
            return params.L, params.step_size

        # Rows: the scaling law, and the default start of an untuned pilot.
        starts_L = jnp.repeat(jnp.array([0.85, 1.0]) * math.sqrt(D), num_chains)
        starts_step = jnp.repeat(jnp.array([1.22, 0.25]) * math.sqrt(D), num_chains)
        keys = jax.random.split(jax.random.key(202), 2 * num_chains)
        L, step_size = jax.jit(jax.vmap(tune))(keys, starts_L, starts_step)

        for name, value in (("L", L), ("step_size", step_size)):
            law, default = value.reshape(2, num_chains).mean(axis=1)
            assert 0.90 <= law / default <= 1.10, (
                f"{name}: law {law}, default {default}"
            )
