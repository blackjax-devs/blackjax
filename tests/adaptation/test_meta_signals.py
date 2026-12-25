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
"""Tests for single-chain signal computation (:mod:`blackjax.adaptation.meta._signals`).

Coverage:
- TestCriterionR2Gate: R² gate separates linear-residual from curvature geometry.
- TestCriterionSGap: S_gap separates a low-rank spike from an isotropic target.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from blackjax.adaptation.meta._calibration import (
    _R2_DEFERRED,
    _R2_FULL_AFFINE,
    _R2_PROJECTED,
    _R_MIN,
    _S_MIN,
)
from blackjax.adaptation.meta._signals import (
    _choose_rank,
    _compute_r2_score_linearity,
    _compute_s_gap,
    _compute_whitened_spectrum,
)
from blackjax.adaptation.metric_estimators import _compute_low_rank_metric
from tests.adaptation._meta_fixtures import (
    _make_correlated_buffer,
    _make_curvature_buffer,
    _make_isotropic_buffer,
)
from tests.fixtures import BlackJAXTest


class TestCriterionR2Gate(BlackJAXTest):
    """R² gate correctly separates linear-residual from curvature geometry."""

    d, capacity, max_rank = 20, 400, 5

    def _r2_fn(self):
        """R² and mode as a function of the buffers and the number of valid rows."""
        return jax.jit(
            functools.partial(
                _compute_r2_score_linearity,
                sigma=jnp.ones(self.d),
                U_k=jnp.eye(self.d)[:, : self.max_rank],
                max_rank=self.max_rank,
            )
        )

    def test_linear_score_passes_and_random_score_fails_the_gate(self):
        r2_fn = self._r2_fn()
        n = jnp.int32(self.capacity)

        r2, mode = r2_fn(*_make_isotropic_buffer(self.d, self.capacity, seed=1), n=n)
        self.assertEqual(int(mode), _R2_FULL_AFFINE)
        # The score is exactly linear, so only rounding keeps R² below 1.
        self.assertGreater(float(r2), 0.999, "linear score must give R² = 1")

        r2, _ = r2_fn(*_make_curvature_buffer(self.d, self.capacity, seed=2), n=n)
        self.assertFalse(np.isnan(float(r2)), "R² must not be deferred at n=400, d=20")
        self.assertLess(float(r2), _R_MIN, "a random score must fail the R² gate")

    def test_fit_tier_follows_the_number_of_draws(self):
        """Projected needs n >= 8 * (max_rank + 1), full-affine needs n >= 16 * d."""
        r2_fn = self._r2_fn()
        buffers = _make_isotropic_buffer(self.d, self.capacity, seed=4)
        n_projected, n_full = 8 * (self.max_rank + 1), 16 * self.d

        for n, expected_mode in (
            (n_projected - 1, _R2_DEFERRED),
            (n_projected, _R2_PROJECTED),
            (n_full - 1, _R2_PROJECTED),
            (n_full, _R2_FULL_AFFINE),
        ):
            r2, mode = r2_fn(*buffers, n=jnp.int32(n))
            self.assertEqual(int(mode), expected_mode, f"wrong fit tier at n={n}")
            if expected_mode == _R2_DEFERRED:
                self.assertTrue(np.isnan(float(r2)), "a deferred R² must be NaN")
            else:
                self.assertGreater(float(r2), 0.999, f"linear score at n={n}")


class TestCriterionSGap(BlackJAXTest):
    """S_gap is about 1 without structure and large with a low-rank spike."""

    def test_s_gap_separates_spike_from_isotropic(self):
        d, n, max_rank = 20, 500, 10
        n_arr = jnp.int32(n)

        @jax.jit
        def s_gap_fn(draws, grads):
            # Whiten with the Fisher sigma, as the controller does.
            sigma, _, _, _ = _compute_low_rank_metric(
                draws, grads, n_arr, max_rank, 1e-5, 2.0
            )
            eigenvalues, _ = _compute_whitened_spectrum(draws, sigma, n_arr, max_rank)
            return _compute_s_gap(
                eigenvalues, _choose_rank(eigenvalues, n_arr, max_rank)
            )

        isotropic = float(s_gap_fn(*_make_isotropic_buffer(d, n, seed=10)))
        self.assertAlmostEqual(isotropic, 1.0, delta=0.5, msg="isotropic S_gap")

        spike = _make_correlated_buffer(d, n, rank=2, lam_spike=20.0, seed=11)
        self.assertGreater(float(s_gap_fn(*spike)), _S_MIN, "rank-2 spike S_gap")
