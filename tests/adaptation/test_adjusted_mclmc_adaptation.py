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
"""Tests for adjusted_mclmc_find_L_and_step_size — focusing on the
target_num_integration_steps fix that prevents the MALA collapse (avg ≈ 1).
"""

import jax
import jax.numpy as jnp
import numpy as np

import blackjax
from blackjax.adaptation.adjusted_mclmc_adaptation import (
    adjusted_mclmc_make_L_step_size_adaptation,
)
from blackjax.adaptation.mclmc_adaptation import MCLMCAdaptationState
from blackjax.mcmc.adjusted_mclmc import rescale
from blackjax.mcmc.integrators import isokinetic_mclachlan
from blackjax.util import run_inference_algorithm
from tests.fixtures import BlackJAXTest, std_normal_logdensity

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_DIM = 5
_NUM_STEPS = 4000  # total steps including warmup
_TUNE_TARGET = 0.65
_TUNE_FRAC1 = 0.1
_TUNE_FRAC2 = 0.1


def _make_initial_state(key, logdensity_fn, dim):
    init_key, rng_key = jax.random.split(key)
    position = jax.random.normal(init_key, (dim,))
    state = blackjax.mcmc.adjusted_mclmc_dynamic.init(
        position=position,
        logdensity_fn=logdensity_fn,
        random_generator_arg=rng_key,
    )
    return state


def _make_kernel():
    return blackjax.mcmc.adjusted_mclmc_dynamic.build_kernel(
        integrator=isokinetic_mclachlan,
        integration_steps_fn=lambda key, avg: jnp.ceil(
            jax.random.uniform(key) * rescale(avg)
        ).astype(jnp.int32),
    )


def _run_tuner(key, state, logdensity_fn, num_steps=_NUM_STEPS, **kwargs):
    _, params, num_tuning_steps = blackjax.adjusted_mclmc_find_L_and_step_size(
        mclmc_kernel=_make_kernel(),
        logdensity_fn=logdensity_fn,
        num_steps=num_steps,
        state=state,
        rng_key=key,
        target=_TUNE_TARGET,
        frac_tune1=_TUNE_FRAC1,
        frac_tune2=_TUNE_FRAC2,
        **kwargs,
    )
    assert params.step_size > 0
    assert num_tuning_steps > 0
    return params


def _run_chain(run_key, state, logdensity_fn, params, num_steps):
    step_size = params.step_size
    L = params.L
    alg = blackjax.adjusted_mclmc_dynamic(
        logdensity_fn=logdensity_fn,
        step_size=step_size,
        integration_steps_fn=lambda key, avg: jnp.ceil(
            jax.random.uniform(key) * rescale(avg)
        ).astype(jnp.int32),
        integration_steps_params=(L / step_size,),
        integrator=isokinetic_mclachlan,
        inverse_mass_matrix=params.inverse_mass_matrix,
    )
    _, (_, info) = run_inference_algorithm(
        rng_key=run_key,
        initial_state=state,
        inference_algorithm=alg,
        num_steps=num_steps,
        transform=lambda state, info: (state.position, info),
    )
    return info


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestAdjustedMclmcTargetIntegrationSteps(BlackJAXTest):
    """Tests for the target_num_integration_steps fix.

    Uses a standard isotropic Gaussian (d=5) as the target.
    All assertions use tolerance bands — statistical properties only.
    """

    def _setup_state(self):
        logdensity_fn = lambda x: std_normal_logdensity(x)
        state = _make_initial_state(self.next_key(), logdensity_fn, _DIM)
        return logdensity_fn, state

    def test_tuner_target_sets_L_over_step(self):
        """target_num_integration_steps=1.5 produces L/step=1.5.

        Verifies the parameter mechanism is correctly wired (not hardcoded to 2).
        Note: values < 1.1 (_AVG_FLOOR) are not reachable with avg-preserving
        calibration — the step collapses to zero.  Use 1.5 as the near-MALA
        test case (it sits above the floor and converges cleanly).
        """
        logdensity_fn, state = self._setup_state()
        params = _run_tuner(
            self.next_key(),
            state,
            logdensity_fn,
            num_steps=200,
            target_num_integration_steps=1.5,
        )
        np.testing.assert_allclose(params.L / params.step_size, 1.5, rtol=1e-5)

    def test_default_tuning_does_not_collapse_to_mala(self):
        """By default L/step is 2 and the dynamic kernel takes ~2 steps per proposal.

        Regression test for the MALA collapse: without the fix, the L-estimators
        produce L ≈ step and the median number of steps is 1.
        """
        logdensity_fn, state = self._setup_state()
        params = _run_tuner(self.next_key(), state, logdensity_fn)
        np.testing.assert_allclose(params.L / params.step_size, 2.0, rtol=1e-5)

        info = _run_chain(self.next_key(), state, logdensity_fn, params, 2000)
        median_steps = jnp.median(info.num_integration_steps.astype(jnp.float32))
        # avg=2 => steps ~ ceil(Uniform * rescale(2)) ~ Uniform[1, 3], median ~ 2.
        # We assert >= 1.5 to be conservative.
        assert median_steps >= 1.5, (
            f"Median integration steps {float(median_steps)} too low, "
            "expected >= 1.5 (regression: MALA collapse gives median ~ 1)."
        )


class TestAdjustedMclmcHighDimAcceptance(BlackJAXTest):
    """Acceptance at the tuned step: regression against the high-d collapse bug.

    Before the 2c avg-preserving fix, d=300 had acceptance ≈0.22 (vs target 0.65).
    After the fix the calibrated step correctly accounts for avg=2 → no collapse.
    d=10 guards the opposite failure, a step that diverges at small d.
    """

    _TARGET_K = 2.0
    _NUM_SAMPLING = 200  # short chain to measure acceptance post-tuning

    def _check_acceptance(self, dim, num_steps):
        logdensity_fn = lambda x: std_normal_logdensity(x)  # noqa: E731
        state = _make_initial_state(self.next_key(), logdensity_fn, dim)
        params = _run_tuner(
            self.next_key(),
            state,
            logdensity_fn,
            num_steps=num_steps,
            target_num_integration_steps=self._TARGET_K,
        )

        # 1. L/step invariant must hold exactly.
        ratio = float(params.L / params.step_size)
        np.testing.assert_allclose(
            ratio,
            self._TARGET_K,
            rtol=1e-5,
            err_msg=f"d={dim}: L/step={ratio} != {self._TARGET_K}",
        )

        # 2. Step must not be collapsed (proves avg-preserving calibration released
        # the clamp; with the bug the d=500 step over-shrinks toward zero).
        step = float(params.step_size)
        step_floor = 0.01 * float(jnp.sqrt(dim))
        assert step > step_floor, (
            f"d={dim}: step collapsed (step={step}, floor={step_floor})"
        )

        # 3. Run a short chain and check acceptance is near target (no collapse).
        info = _run_chain(
            self.next_key(), state, logdensity_fn, params, self._NUM_SAMPLING
        )
        acc = float(jnp.mean(info.acceptance_rate))
        assert acc >= 0.45, (
            f"d={dim}: acceptance={acc} collapsed (< 0.45). Before fix d=300 gave 0.22"
        )
        assert acc <= 0.88, (
            f"d={dim}: acceptance={acc} suspiciously high (> 0.88), step likely too small"
        )

    def test_no_collapse_d10(self):
        """d=10: L/step=2.0 exact, acceptance near target, step not collapsed."""
        self._check_acceptance(dim=10, num_steps=5000)

    def test_no_collapse_d300(self):
        """d=300: L/step=2.0 exact, acceptance not collapsed (was 0.22 before fix)."""
        self._check_acceptance(dim=300, num_steps=12000)


class TestAdjustedMclmcLUpdateOrderBugRegression(BlackJAXTest):
    """Regression test proving fix_L=False now updates L (the bug froze it)."""

    def test_inner_fn_fix_L_false_updates_L(self):
        """With fix_L=False, L should move when step_size changes.

        This tests the inner function adjusted_mclmc_make_L_step_size_adaptation
        directly, bypassing the post-override that masks the bug in the public API.

        Before the fix: the order-of-operations bug made L *= step_new/step_old
        effectively a no-op because step_old was already updated to step_new.
        With the fix, L should change as step_size adapts.
        """
        logdensity_fn = lambda x: std_normal_logdensity(x)
        state = _make_initial_state(self.next_key(), logdensity_fn, _DIM)

        # Use adjusted_mclmc_make_L_step_size_adaptation directly (the inner fn).
        # frac_tune2=0.0 means only pass-1 runs (no variance block).
        # fix_L_first_da=False means pass-1 runs with fix_L=False.
        adaptation = adjusted_mclmc_make_L_step_size_adaptation(
            kernel=_make_kernel(),
            logdensity_fn=logdensity_fn,
            dim=_DIM,
            frac_tune1=0.2,
            frac_tune2=0.0,
            target=_TUNE_TARGET,
            fix_L_first_da=False,
            diagonal_preconditioning=False,
        )

        # Initialize params with well-separated L and step_size.
        params_in = MCLMCAdaptationState(
            L=jnp.array(1.0),
            step_size=jnp.array(0.1),
            inverse_mass_matrix=jnp.ones(_DIM),
        )

        # Run the adaptation for a fraction of the total steps.
        num_adapt_steps = int(_NUM_STEPS * 0.2)  # matches frac_tune1
        state_out, params_out, _, _ = adaptation(
            state, params_in, num_adapt_steps, self.next_key()
        )

        # Regression: with the bug, params_out.L == params_in.L (L-update dead).
        # With the fix, params_out.L should move (L tracks step under fix_L=False).
        assert not jnp.allclose(params_out.L, params_in.L, rtol=1e-3), (
            f"L did not update: in={float(params_in.L)}, out={float(params_out.L)} (ORDER BUG)"
        )
