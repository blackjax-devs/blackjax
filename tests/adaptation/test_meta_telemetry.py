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
"""Tests for opt-in metric-publication telemetry.

Three groups:

* **Default-path preservation.**  With telemetry off, the state types, their
  treedefs, their field lists and every number a warmup produces must be what
  they were before this feature existed -- on both the single- and multi-chain
  paths.
* **Contract.**  What the two masks mean, what the counters count, and what the
  three branch fields say.  These are the places where a plausible-looking
  reading of the record would be wrong.
* **Observation correctness.**  Checked against directly captured pre-``final()``
  inputs, or against branch outcomes the controller genuinely reaches on
  purpose-built buffers.  No controller outcome is forced or monkeypatched: the
  tests read the real gate locals through the record.

The buffer helpers produce fixed pseudorandom blocks -- deterministic states for
a controller call, not draws from an exactly-iid source.
"""

import functools

import chex
import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

import blackjax
import blackjax.adaptation.meta as meta
from blackjax.adaptation.low_rank_adaptation import build_growing_window_schedule
from blackjax.adaptation.meta import (
    build_meta_adaptation_core,
    build_multi_chain_meta_core,
)
from blackjax.adaptation.meta._state import (
    MetaAdaptationCoreState,
    MetaAdaptationTelemetryCoreState,
    MultiChainMetaAdaptationCoreState,
    MultiChainMetaAdaptationTelemetryCoreState,
)
from blackjax.adaptation.meta._telemetry import (
    BRANCH_BOTH,
    BRANCH_NONE,
    BRANCH_T,
    BRANCH_W,
    GATE_BITS,
    ROUTE_DIAGONAL,
    ROUTE_T,
    ROUTE_W,
    SCHEMA_VERSION,
    decode_gates,
    encode_gates,
    extract_publication_chronology,
    publication_adapt_info_fn,
    record_nbytes,
)
from blackjax.adaptation.staged_adaptation import build_schedule, staged_adaptation
from tests.fixtures import fill_metric_buffers, run_metric_windows

from ._meta_fixtures import (
    _make_correlated_buffer,
    _make_isotropic_buffer,
    _make_mc_both_branches,
    _make_mc_converging_split_chains,
    _make_mc_deep_spread,
    _make_mc_even_spread,
    _make_mc_isotropic,
    _make_mc_split_means,
)

_BUDGET = 1600
_NUM_STEPS = 200
_D = 5
_MC_M, _MC_N, _MC_D = 8, 60, 6
_MC_BUDGET = 40_000

#: Frozen: the controller states as they were before telemetry existed.
_EXPECTED_SC_FIELDS = (
    "inverse_mass_matrix",
    "mu_star",
    "draws_buffer",
    "grads_buffer",
    "buffer_idx",
    "background_split",
    "recompute_counter",
    "has_escalated",
    "escalation_rank",
    "s_gap_prev",
    "s_gap_curr",
    "r2_latest",
    "r2_mode",
    "budget_used",
    "converged_at_step",
    "prev_lam",
    "airm_vel_prev",
    "airm_vel_curr",
    "is_slow_mixing",
)


def _logdensity_fn(x):
    return -0.5 * jnp.sum((x / jnp.arange(1.0, _D + 1)) ** 2)


def _run(**kwargs):
    warmup = staged_adaptation(
        blackjax.nuts,
        _logdensity_fn,
        metric="auto",
        max_grad_budget=_BUDGET,
        **kwargs,
    )
    return warmup.run(jax.random.key(0), jnp.zeros(_D), num_steps=_NUM_STEPS)


_RUN_CACHE: dict = {}


def _shared_run():
    """One default telemetry warmup, shared read-only by every test needing it.

    Each `_run()` is a full 200-step NUTS warmup.  Paying one per assertion --
    thirteen across this module -- cost far more wall-clock than the assertions
    were worth, and every one of them was the same computation with the same
    key.  The custom info fn captures the publication record AND the step size
    so the chronology and epsilon tests share a single run.

    Callers must treat the result as read-only.
    """
    if not _RUN_CACHE:

        def info_fn(state, info, adaptation_state):
            del state, info
            return (
                adaptation_state.imm_state.publication,
                adaptation_state.step_size,
            )

        results, (records, step_sizes) = _run(
            metric_telemetry=True, adaptation_info_fn=info_fn
        )
        _RUN_CACHE["results"] = results
        _RUN_CACHE["records"] = records
        _RUN_CACHE["step_sizes"] = step_sizes
        _RUN_CACHE["chronology"] = extract_publication_chronology(records)
    return _RUN_CACHE


def _mc_core(**kwargs):
    return build_multi_chain_meta_core(_MC_BUDGET, _MC_M, **kwargs)


_N_CORE_UPDATES = 3


@functools.cache
def _mc_windows():
    """Every multi-chain scenario of this module, driven through one core.

    The controller's ``final()`` costs seconds to compile and milliseconds to
    run, so all scenarios share one compilation.  Read-only for callers.
    """
    core = _mc_core(telemetry=True)
    core = core._replace(final=jax.jit(core.final))
    deep = _make_mc_deep_spread(_MC_M, _MC_N, _MC_D)
    calm = _make_mc_isotropic(_MC_M, _MC_N, _MC_D)
    split = _make_mc_split_means(_MC_M, _MC_N, _MC_D)
    windows = run_metric_windows(
        core,
        _MC_D,
        {
            "w_only": [deep, deep],
            "t_only": [_make_mc_even_spread(_MC_M, _MC_N, _MC_D)],
            "both": [_make_mc_both_branches(_MC_M, _MC_N, _MC_D)],
            "neither": [calm],
            "split": [split, split, split],
            "split_then_calm": [split, split, calm],
            "converging_split": [_make_mc_converging_split_chains(_MC_M, _MC_N, _MC_D)],
        },
    )
    # Real update() calls: filling the buffers directly leaves the counters at
    # zero, where ``0 == 0 * M`` holds vacuously.
    draws, grads = deep
    state = core.init(_MC_D)
    for i in range(_N_CORE_UPDATES):
        state = core.update(state, draws[:, i, :], grads[:, i, :])
    windows["real_updates"] = [jax.device_get(core.final(state))]
    return windows


def _mc_record(scenario, window=0):
    """Publication record of one window boundary of a multi-chain scenario."""
    return _mc_windows()[scenario][window].publication


@functools.cache
def _sc_record(full_matrices=False):
    """Publication record of one un-escalated single-chain window."""
    core = build_meta_adaptation_core(
        _BUDGET, telemetry=True, full_matrices=full_matrices
    )
    core = core._replace(final=jax.jit(core.final))
    windows = run_metric_windows(core, _D, {"calm": [_make_isotropic_buffer(_D, 40)]})
    return windows["calm"][0].publication


@functools.cache
def _sc_support():
    """Records after partly filled, exactly full and overflowing buffers."""
    core = build_meta_adaptation_core(_BUDGET, telemetry=True)
    final = jax.jit(core.final)
    capacity = core.init(_D).draws_buffer.shape[0]
    counts = {"partial": 17, "full": capacity, "overflow": capacity + 12}
    draws, grads = _make_isotropic_buffer(_D, capacity + 12)
    support = {}
    for name, n_updates in counts.items():
        state = core.init(_D)
        for i in range(n_updates):
            state = core.update(state, draws[i], grads[i])
        support[name] = jax.device_get((state, final(state)))
    return support


class DefaultPathPreservationTest(chex.TestCase):
    """Telemetry off must be indistinguishable from telemetry not existing."""

    def test_single_chain_state_fields_unchanged(self):
        self.assertEqual(MetaAdaptationCoreState._fields, _EXPECTED_SC_FIELDS)

    def test_state_types_are_selected_at_build_time(self):
        self.assertIs(
            type(build_meta_adaptation_core(_BUDGET).init(_D)),
            MetaAdaptationCoreState,
        )
        self.assertIs(
            type(build_meta_adaptation_core(_BUDGET, telemetry=True).init(_D)),
            MetaAdaptationTelemetryCoreState,
        )
        self.assertIs(type(_mc_core().init(_MC_D)), MultiChainMetaAdaptationCoreState)
        self.assertIs(
            type(_mc_core(telemetry=True).init(_MC_D)),
            MultiChainMetaAdaptationTelemetryCoreState,
        )

    @parameterized.named_parameters(
        ("single", MetaAdaptationCoreState, MetaAdaptationTelemetryCoreState),
        (
            "multi",
            MultiChainMetaAdaptationCoreState,
            MultiChainMetaAdaptationTelemetryCoreState,
        ),
    )
    def test_telemetry_state_extends_default_state(self, plain, telemetry):
        """Drift guard: the twins must stay in step, telemetry field last."""
        self.assertEqual(telemetry._fields, plain._fields + ("publication",))

    def test_warmup_results_bitwise_identical_off_vs_on(self):
        """Telemetry must not move a single bit of the sampler's arithmetic."""
        (state_off, params_off), _ = _run()
        state_on, params_on = _shared_run()["results"]
        np.testing.assert_array_equal(
            np.asarray(state_off.position), np.asarray(state_on.position)
        )
        np.testing.assert_array_equal(
            np.asarray(params_off["step_size"]), np.asarray(params_on["step_size"])
        )
        for field in params_off["inverse_mass_matrix"]._fields:
            np.testing.assert_array_equal(
                np.asarray(getattr(params_off["inverse_mass_matrix"], field)),
                np.asarray(getattr(params_on["inverse_mass_matrix"], field)),
                err_msg=f"inverse_mass_matrix.{field} differs with telemetry on",
            )

    def test_core_parity_through_an_actual_escalation(self):
        """Deterministic replay, off vs on, along a path that really escalates.

        A sampler seed search is not needed to cover the escalated branch: the
        same update/final sequence is driven through both cores and every
        controller field is compared bitwise.
        """
        off, on = _mc_core(), _mc_core(telemetry=True)
        draws, grads = _make_mc_deep_spread(_MC_M, _MC_N, _MC_D)
        s_off = fill_metric_buffers(off.init(_MC_D), draws, grads)
        s_on = fill_metric_buffers(on.init(_MC_D), draws, grads)
        for _ in range(2):  # escalate, then republish
            s_off, s_on = off.final(s_off), on.final(s_on)
            self.assertTrue(bool(s_on.publication.has_escalated))
            s_off = fill_metric_buffers(s_off, draws, grads)
            s_on = fill_metric_buffers(s_on, draws, grads)
        for field in MultiChainMetaAdaptationCoreState._fields:
            a, b = getattr(s_off, field), getattr(s_on, field)
            for leaf_a, leaf_b in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                np.testing.assert_array_equal(
                    np.asarray(leaf_a),
                    np.asarray(leaf_b),
                    err_msg=f"{field} diverged with telemetry on",
                )


class MaskContractTest(chex.TestCase):
    """The two masks mean different things and are deliberately not nested."""

    def test_gate_bit_positions_are_independently_pinned(self):
        """Bit positions against a literal expectation, not Boolean algebra.

        Enumerating all 2**14 combinations re-derives that shifting and masking
        work; what actually needs protecting is that each NAME sits at the
        position a stored consumer expects.  Zero, all-bits, every one-hot and
        one mixed W/T mask cover that independently.
        """
        expected = {
            "deadline": 0,
            "sc_r2": 1,
            "sc_s_gap_magnitude": 2,
            "sc_s_gap_stability": 3,
            "w_magnitude": 4,
            "w_psi": 5,
            "w_r1": 6,
            "w_r2_raw": 7,
            "t_magnitude": 8,
            "t_collinearity": 9,
            "t_loo": 10,
            "t_support": 11,
            "t_unimodality": 12,
            "t_r2_routed": 13,
        }
        self.assertEqual(GATE_BITS, expected)

        self.assertEqual(int(encode_gates()), 0)
        all_true = {name: True for name in expected}
        self.assertEqual(int(encode_gates(**all_true)), (1 << len(expected)) - 1)
        self.assertEqual(decode_gates(encode_gates(**all_true)), all_true)

        for name, bit in expected.items():
            self.assertEqual(int(encode_gates(**{name: True})), 1 << bit)

        mixed = encode_gates(w_psi=True, t_loo=True, deadline=True)
        self.assertEqual(int(mixed), (1 << 5) | (1 << 10) | 1)
        decoded = decode_gates(mixed)
        self.assertTrue(decoded["w_psi"] and decoded["t_loo"] and decoded["deadline"])
        self.assertFalse(decoded["w_magnitude"])

    def test_encode_rejects_unknown_gate(self):
        with self.assertRaisesRegex(KeyError, "unknown gate"):
            encode_gates(no_such_gate=True)

    def test_stability_gate_inapplicable_in_first_window(self):
        """It needs the previous window's S_gap, which window 0 does not have."""
        chronology = _shared_run()["chronology"]
        first = chronology[0]
        self.assertFalse(first["gates_applicable"]["sc_s_gap_stability"])
        for name in ("sc_r2", "sc_s_gap_magnitude", "deadline"):
            self.assertTrue(first["gates_applicable"][name])
        for later in chronology[1:]:
            self.assertTrue(later["gates_applicable"]["sc_s_gap_stability"])

    def test_raw_predicates_survive_escalation_while_applicability_clears(self):
        """The masks are NOT nested: raw truth persists, applicability does not.

        JAX's ``&`` is eager, so the controller computes every predicate on
        every window including after escalation.  Reporting them as unevaluated
        would be false, and the multi-chain deferral latch -- which is gated on
        ``~escalate_T`` and not on ``has_escalated`` -- needs them.
        """
        first = _mc_record("w_only")
        self.assertTrue(bool(first.escalated_now))
        self.assertNotEqual(int(first.escalation_gate_applicable), 0)

        second = _mc_record("w_only", window=1)
        self.assertTrue(bool(second.has_escalated_before))
        self.assertFalse(bool(second.escalated_now))
        # Applicability is gone ...
        self.assertEqual(int(second.escalation_gate_applicable), 0)
        # ... but the raw predicates are still reported, and still true.
        self.assertNotEqual(int(second.gate_predicate_true), 0)
        self.assertEqual(
            int(second.gate_predicate_true),
            int(first.gate_predicate_true),
        )

    def test_a_false_sibling_does_not_clear_other_predicates(self):
        """T fires while both W magnitude and W psi are false, and vice versa."""
        t_only = _mc_record("t_only")
        true_bits = decode_gates(t_only.gate_predicate_true)
        self.assertFalse(true_bits["w_magnitude"])
        self.assertTrue(true_bits["t_magnitude"])
        self.assertTrue(true_bits["t_loo"])
        self.assertTrue(true_bits["w_r1"])  # a W sibling still reported true


class UnitsTest(chex.TestCase):
    """Counters are core updates, not warmup steps, and per-chain != pooled."""

    def test_core_update_count_lags_the_scan_index_under_fast_stages(self):
        """The host calls the core's update() only on slow stages.

        Stan's schedule opens with a 75-step fast buffer, so the two counts
        differ by exactly that.  A schedule with no fast prefix would hide this.
        """
        warmup = staged_adaptation(
            blackjax.nuts,
            _logdensity_fn,
            metric="auto",
            max_grad_budget=8000,
            schedule_fn=build_schedule,
            metric_telemetry=True,
            adaptation_info_fn=publication_adapt_info_fn(),
        )
        _, records = warmup.run(jax.random.key(0), jnp.zeros(_D), num_steps=400)
        chronology = extract_publication_chronology(records)
        schedule = np.asarray(build_schedule(400))
        fast_prefix = int(np.argmax(schedule[:, 0] == 1))
        self.assertGreater(fast_prefix, 0)
        for entry in chronology:
            self.assertEqual(
                entry["warmup_step_index"] + 1 - entry["core_updates_per_chain"],
                fast_prefix,
            )

    def test_warmup_step_index_matches_the_schedule_boundaries(self):
        schedule = np.asarray(build_growing_window_schedule(_NUM_STEPS))
        boundaries = np.flatnonzero(schedule[:, 1] == 1).tolist()
        got = [e["warmup_step_index"] for e in _shared_run()["chronology"]]
        self.assertEqual(got, boundaries)

    def test_single_chain_per_chain_and_total_counts_agree(self):
        for entry in _shared_run()["chronology"]:
            self.assertEqual(entry["n_chains"], 1)
            self.assertEqual(
                entry["core_updates_per_chain"],
                entry["core_chain_updates_total"],
            )
            self.assertEqual(entry["support_per_chain"], entry["support_pooled_rows"])

    def test_multi_chain_units_are_separated(self):
        record = _mc_record("real_updates")
        self.assertEqual(int(record.n_chains), _MC_M)
        self.assertEqual(int(record.core_updates_per_chain), _N_CORE_UPDATES)
        self.assertEqual(int(record.core_chain_updates_total), _N_CORE_UPDATES * _MC_M)
        self.assertEqual(int(record.support_per_chain), _N_CORE_UPDATES)
        # Pooled rows are retained buffer rows -- not an ESS, not independent
        # observations -- and are exactly per-chain support times chain count.
        self.assertEqual(int(record.support_pooled_rows), _N_CORE_UPDATES * _MC_M)


class SupportAccountingTest(chex.TestCase):
    """Capacity reached and draws dropped are different facts."""

    def test_support_matches_captured_pre_final_input(self):
        state, out = _sc_support()["partial"]
        self.assertEqual(int(state.buffer_idx), 17)

        record = out.publication
        self.assertEqual(int(record.support_per_chain), 17)
        self.assertEqual(int(record.buffer_capacity), state.draws_buffer.shape[0])
        self.assertFalse(bool(record.buffer_capacity_reached))
        self.assertEqual(int(record.dropped_draws), 0)
        # The information the record preserves is gone from the state itself.
        self.assertEqual(int(out.buffer_idx), 0)

    def test_capacity_reached_exactly_drops_nothing(self):
        state, out = _sc_support()["full"]
        record = out.publication
        self.assertTrue(bool(record.buffer_capacity_reached))
        self.assertEqual(int(record.dropped_draws), 0)
        self.assertEqual(int(record.support_per_chain), state.draws_buffer.shape[0])

    def test_overflow_reports_the_drop_count(self):
        state, out = _sc_support()["overflow"]
        record = out.publication
        self.assertTrue(bool(record.buffer_capacity_reached))
        self.assertEqual(int(record.dropped_draws), 12)
        self.assertEqual(int(record.support_per_chain), state.draws_buffer.shape[0])


class ChronologyTest(chex.TestCase):
    """One record per boundary, in order, deduplicated by window_index."""

    def setUp(self):
        super().setUp()
        shared = _shared_run()
        self.records = shared["records"]
        self.chronology = shared["chronology"]

    def test_one_publication_per_scheduled_boundary(self):
        schedule = np.asarray(build_growing_window_schedule(_NUM_STEPS))
        self.assertLen(self.chronology, int((schedule[:, 1] == 1).sum()))

    def test_window_index_is_contiguous_from_zero(self):
        self.assertEqual(
            [e["window_index"] for e in self.chronology],
            list(range(len(self.chronology))),
        )

    def test_window_index_is_minus_one_before_the_first_publication(self):
        schedule = np.asarray(build_growing_window_schedule(_NUM_STEPS))
        first = int(np.flatnonzero(schedule[:, 1] == 1)[0])
        stacked = np.asarray(self.records.window_index)
        self.assertTrue(np.all(stacked[:first] == -1))
        self.assertEqual(int(stacked[first]), 0)

    def test_record_is_held_unchanged_between_boundaries(self):
        schedule = np.asarray(build_growing_window_schedule(_NUM_STEPS))
        boundaries = np.flatnonzero(schedule[:, 1] == 1)
        stacked = np.asarray(self.records.window_index)
        self.assertTrue(np.all(stacked[int(boundaries[0]) : int(boundaries[1])] == 0))


class EpsilonChronologyTest(chex.TestCase):
    """Four distinct epsilons; none collapsed into another."""

    def setUp(self):
        super().setUp()
        shared = _shared_run()
        self.records = shared["records"]
        self.step_sizes = shared["step_sizes"]
        schedule = np.asarray(build_growing_window_schedule(_NUM_STEPS))
        self.boundaries = np.flatnonzero(schedule[:, 1] == 1)

    def test_epsilon_in_force_is_the_value_the_kernel_used(self):
        in_force = np.asarray(self.records.epsilon_in_force)
        observed = np.asarray(self.step_sizes)
        for boundary in self.boundaries:
            np.testing.assert_array_equal(in_force[boundary], observed[boundary - 1])

    def test_epsilon_next_window_is_the_published_step_size(self):
        next_eps = np.asarray(self.records.epsilon_next_window)
        observed = np.asarray(self.step_sizes)
        for boundary in self.boundaries:
            np.testing.assert_array_equal(next_eps[boundary], observed[boundary])

    def test_the_four_epsilons_are_captured_separately(self):
        """No equality is asserted between them: they are different quantities.

        ``epsilon_window_average`` and ``epsilon_next_window`` are related by
        ``exp(log(.))``, which is not guaranteed bitwise-identical, so this
        records that each is finite and captured rather than forcing agreement --
        and nothing in the adaptation is touched to make them agree.
        """
        for name in (
            "epsilon_in_force",
            "epsilon_after_window_da",
            "epsilon_window_average",
            "epsilon_next_window",
        ):
            values = np.asarray(getattr(self.records, name))[self.boundaries]
            self.assertTrue(np.all(np.isfinite(values)), msg=f"{name} not finite")
            self.assertTrue(np.all(values > 0.0), msg=f"{name} not positive")

        in_force = np.asarray(self.records.epsilon_in_force)[self.boundaries]
        after_da = np.asarray(self.records.epsilon_after_window_da)[self.boundaries]
        next_eps = np.asarray(self.records.epsilon_next_window)[self.boundaries]
        self.assertTrue(np.any(in_force != next_eps))
        self.assertTrue(np.any(in_force != after_da))

    def test_epsilons_carry_the_dual_averaging_dtype(self):
        """Never a hardcoded float32: that breaks bitwise chronology under x64."""
        expected = np.asarray(self.step_sizes).dtype
        for name in (
            "epsilon_in_force",
            "epsilon_after_window_da",
            "epsilon_window_average",
            "epsilon_next_window",
        ):
            self.assertEqual(np.asarray(getattr(self.records, name)).dtype, expected)


class SingleChainCandidateTest(chex.TestCase):
    """The candidate must be visible in the windows where it is withheld."""

    def test_default_record_reports_candidate_and_controller_summaries(self):
        record = _sc_record()
        self.assertFalse(bool(record.escalated_now))
        candidate = record.single_chain.candidate
        for name in ("logdet", "lam_max", "sigma_gm"):
            self.assertTrue(np.isfinite(np.asarray(getattr(candidate, name))), msg=name)
        self.assertGreater(float(candidate.lam_max), 0.0)
        self.assertGreaterEqual(int(record.single_chain.detection_rank), 0)
        self.assertGreaterEqual(int(record.single_chain.candidate.effective_rank), 0)
        self.assertEqual(int(record.deployed_effective_rank), 0)  # not escalated
        self.assertGreaterEqual(int(record.escalation_rank_stored), 0)
        self.assertTrue(np.isfinite(np.asarray(record.in_force_logdet)))
        self.assertTrue(np.isfinite(np.asarray(record.deployed_logdet)))
        self.assertTrue(np.isnan(np.asarray(record.epsilon_in_force)))
        self.assertTrue(np.isnan(np.asarray(record.epsilon_next_window)))
        self.assertEqual(int(record.warmup_step_index), -1)

    def test_full_matrices_absent_by_default_present_when_asked(self):
        compact = _sc_record()
        self.assertIsNone(compact.single_chain.candidate.full)
        self.assertIsNone(compact.deployed_full)
        full = _sc_record(full_matrices=True)
        self.assertIsNotNone(full.single_chain.candidate.full)
        self.assertEqual(full.single_chain.candidate.full.sigma.shape, (_D,))


class MultiChainBranchTest(chex.TestCase):
    """Fired / carried / deployed are three questions with three answers."""

    def test_w_only(self):
        record = _mc_record("w_only")
        self.assertTrue(bool(record.escalated_now))
        self.assertEqual(int(record.multi_chain.branch_fired_this_window), BRANCH_W)
        self.assertEqual(int(record.multi_chain.deployed_metric_route), ROUTE_W)

    def test_t_only(self):
        record = _mc_record("t_only")
        self.assertTrue(bool(record.escalated_now))
        self.assertEqual(int(record.multi_chain.branch_fired_this_window), BRANCH_T)
        self.assertEqual(int(record.multi_chain.deployed_metric_route), ROUTE_T)

    def test_both_branches_fire_but_the_w_metric_is_deployed(self):
        """The case the route field exists for: BOTH is not a route."""
        record = _mc_record("both")
        self.assertTrue(bool(record.escalated_now))
        self.assertEqual(int(record.multi_chain.branch_fired_this_window), BRANCH_BOTH)
        self.assertEqual(int(record.multi_chain.deployed_metric_route), ROUTE_W)

    def test_neither_branch_fires(self):
        record = _mc_record("neither")
        self.assertFalse(bool(record.escalated_now))
        self.assertEqual(int(record.multi_chain.branch_fired_this_window), BRANCH_NONE)
        self.assertEqual(int(record.multi_chain.deployed_metric_route), ROUTE_DIAGONAL)
        self.assertEqual(int(record.multi_chain.detection_branch_history), BRANCH_NONE)
        self.assertEqual(int(record.multi_chain.branch_first_set_at_window), -1)

        # Both candidates are built before routing, even when neither is
        # deployed, and their low-rank summaries must remain distinguishable.
        detail = record.multi_chain
        for candidate in (detail.candidate_w, detail.candidate_t):
            self.assertTrue(np.isfinite(np.asarray(candidate.logdet)))
        self.assertNotEqual(
            float(detail.candidate_w.logdet), float(detail.candidate_t.logdet)
        )

    def test_raw_and_routed_r2_are_separate_and_can_disagree(self):
        """The W branch uses the raw R2; the T branch uses the routed one."""
        warmup = staged_adaptation(
            blackjax.nuts,
            _logdensity_fn,
            metric="auto",
            max_grad_budget=16_000,
            n_chains=_MC_M,
            metric_telemetry=True,
            adaptation_info_fn=publication_adapt_info_fn(),
        )
        x0 = jax.random.normal(jax.random.key(1), (_MC_M, _D))
        _, records = warmup.run(jax.random.key(0), x0)
        chronology = extract_publication_chronology(records)
        disagreements = [
            e
            for e in chronology
            if np.isnan(e["multi_chain.r2_routed"]) != np.isnan(e["r2_raw"])
        ]
        self.assertNotEmpty(
            disagreements,
            msg="expected at least one window where raw and routed R2 differ",
        )
        # The raw and routed values must disagree in the same window as their
        # own gate bits: raw R2 passes W while routed R2 is NaN and fails T.
        split = [
            e
            for e in chronology
            if e["gates_true"]["w_r2_raw"] != e["gates_true"]["t_r2_routed"]
        ]
        self.assertNotEmpty(
            split,
            msg="expected a window where the raw and routed R2 gates disagree",
        )
        for entry in split:
            self.assertTrue(entry["gates_true"]["w_r2_raw"])
            self.assertFalse(entry["gates_true"]["t_r2_routed"])
            self.assertTrue(np.isnan(entry["multi_chain.r2_routed"]))
            self.assertFalse(np.isnan(entry["r2_raw"]))


class MultiChainEscalationSequenceTest(chex.TestCase):
    """Bounded deterministic update/final sequences starting un-escalated."""

    def test_first_escalation_then_republication(self):
        """After escalation the route republishes a freshly computed candidate.

        "Neither fires so the candidates were discarded" is a statement about
        the pre-escalation regime only.
        """
        rec1 = _mc_record("w_only")
        self.assertTrue(bool(rec1.escalated_now))
        self.assertFalse(bool(rec1.has_escalated_before))
        self.assertEqual(int(rec1.multi_chain.branch_first_set_at_window), 0)

        rec2 = _mc_record("w_only", window=1)
        self.assertFalse(bool(rec2.escalated_now))
        self.assertTrue(bool(rec2.has_escalated_before))
        self.assertEqual(int(rec2.window_index), 1)
        # Stamped on the genuine transition only, and unchanged afterwards.
        self.assertEqual(int(rec2.multi_chain.branch_first_set_at_window), 0)
        # The carried history still routes, and a metric is still published.
        self.assertEqual(int(rec2.multi_chain.branch_fired_this_window), BRANCH_NONE)
        self.assertEqual(int(rec2.multi_chain.detection_branch_history), BRANCH_W)
        self.assertEqual(int(rec2.multi_chain.deployed_metric_route), ROUTE_W)
        self.assertTrue(np.isfinite(np.asarray(rec2.deployed_logdet)))

    def test_deferral_needs_two_consecutive_flagged_windows(self):
        """The latch is a counter, and the count is on the record."""
        for window, deferred in enumerate((False, True, True)):
            detail = _mc_record("split", window).multi_chain
            self.assertEqual(int(detail.unimodality_flag_count), window + 1)
            self.assertEqual(
                bool(detail.deferred_to_ensemble),
                deferred,
                msg=f"deferral after {window + 1} flagged window(s)",
            )

    def test_persistent_split_never_escalates_through_the_t_branch(self):
        """A mode split looks like a slow direction to every other T gate."""
        for window in range(3):
            record = _mc_record("split", window)
            gates = decode_gates(record.gate_predicate_true)
            for name in ("t_magnitude", "t_collinearity", "t_loo", "t_support"):
                self.assertTrue(gates[name], msg=f"window {window}: {name} is false")
            self.assertFalse(gates["t_unimodality"], msg=f"window {window}")
            self.assertEqual(
                int(record.multi_chain.branch_fired_this_window), BRANCH_NONE
            )
            self.assertFalse(bool(record.has_escalated))

    def test_deferral_resets_when_the_flag_clears(self):
        """The latch is not monotone: a calm window withdraws the deferral."""
        before = _mc_record("split_then_calm", window=1).multi_chain
        self.assertTrue(bool(before.deferred_to_ensemble))
        reset = _mc_record("split_then_calm", window=2).multi_chain
        self.assertEqual(int(reset.unimodality_flag_count), 0)
        self.assertFalse(bool(reset.deferred_to_ensemble))

    def test_deferral_observables_remain_available_after_escalation(self):
        """Deferral is gated on ~escalate_T, not on has_escalated.

        Everything needed to reconstruct it must therefore still be reported in
        a post-escalation window.
        """
        self.assertTrue(bool(_mc_record("w_only").escalated_now))
        after = _mc_record("w_only", window=1)

        self.assertEqual(int(after.escalation_gate_applicable), 0)
        raw = decode_gates(after.gate_predicate_true)
        for name in ("t_magnitude", "t_loo", "t_support", "t_r2_routed"):
            self.assertIn(name, raw)
        detail = after.multi_chain
        for name in (
            "is_unimodal",
            "any_mode_flag",
            "unimodality_flag_count",
            "deferred_to_ensemble",
        ):
            self.assertIsNotNone(getattr(detail, name))
        self.assertTrue(np.isfinite(np.asarray(detail.t_contraction_stat)))

    def test_gap_stat_split_resolves_unimodality_false(self):
        """Branch (iii): not converging, gap-stat flags a split -> not resolved."""
        detail = _mc_record("split").multi_chain
        self.assertFalse(bool(detail.is_converging))
        self.assertFalse(bool(detail.is_unimodal))
        self.assertFalse(bool(detail.t_unimodality_resolved))
        self.assertTrue(np.isfinite(np.asarray(detail.unimodality_gap_ratio)))
        self.assertTrue(np.isfinite(np.asarray(detail.t_contraction_stat)))

    def test_converging_override_resolves_unimodality_true_on_its_own(self):
        """Branch (i): the override is the ONLY thing making this resolve True.

        Every other multi-chain fixture has ``is_converging=False`` and
        ``is_unimodal=True``, so the two branches of the three-way rule agree
        and a test cannot tell them apart -- wiring
        ``t_unimodality_resolved = is_unimodal`` would pass.  Here the chains are
        gap-stat mode-split (``is_unimodal=False``) yet measurably contracting,
        so the default branch is False and only the override can carry it.
        """
        detail = _mc_record("converging_split").multi_chain
        self.assertTrue(bool(detail.is_converging))
        self.assertFalse(bool(detail.is_unimodal))
        default_branch = bool(detail.is_unimodal) and not bool(detail.any_mode_flag)
        self.assertFalse(default_branch)
        self.assertTrue(bool(detail.t_unimodality_resolved))
        self.assertLess(float(detail.t_contraction_stat), -2.365)

    def test_stored_escalation_rank_is_the_t_detection_rank_even_when_w_fires(self):
        """Reported, not corrected: the controller stores k_new regardless.

        This is why the record keeps the stored nominal rank, the T detection
        rank and the deployed effective rank as three separate fields.
        """
        record = _mc_record("w_only")
        self.assertEqual(int(record.multi_chain.branch_fired_this_window), BRANCH_W)
        self.assertEqual(
            int(record.escalation_rank_stored),
            int(record.multi_chain.t_detection_rank),
        )


class PayloadAndSchemaTest(chex.TestCase):
    """Bounded, and measured from real leaves rather than a nominal constant."""

    def test_compact_record_is_scalar_bounded_and_measured(self):
        record = _sc_record()
        for leaf in jax.tree.leaves(record):
            self.assertEqual(jnp.asarray(leaf).shape, ())
        total = sum(int(jnp.asarray(x).size) for x in jax.tree.leaves(record))
        self.assertEqual(total, len(jax.tree.leaves(record)))
        expected = sum(int(jnp.asarray(x).nbytes) for x in jax.tree.leaves(record))
        self.assertEqual(record_nbytes(record), expected)
        self.assertLess(record_nbytes(record), 1024)

    def test_full_matrices_cost_is_why_they_are_opt_in(self):
        self.assertGreater(
            record_nbytes(_sc_record(full_matrices=True)),
            record_nbytes(_sc_record()),
        )

    def test_exactly_one_detail_subrecord_is_populated(self):
        single = _sc_record()
        self.assertIsNotNone(single.single_chain)
        self.assertIsNone(single.multi_chain)
        multi = _mc_record("neither")
        self.assertIsNone(multi.single_chain)
        self.assertIsNotNone(multi.multi_chain)

    def test_chronology_reports_only_the_relevant_controller_gates(self):
        entry = _shared_run()["chronology"][0]
        self.assertEqual(entry["schema_version"], SCHEMA_VERSION)
        self.assertIn("sc_r2", entry["gates_true"])
        self.assertNotIn("w_psi", entry["gates_true"])
        self.assertIn("deadline", entry["gates_true"])

    def test_chronology_rejects_unstacked_records(self):
        with self.assertRaisesRegex(ValueError, "leading step axis"):
            extract_publication_chronology(_sc_record())

    def test_serialized_contract_is_versioned_and_named(self):
        """One check on the emitted contract: version plus the key set.

        A field count alone carries no semantics -- two different schemas of the
        same size pass it.  This pins what a stored consumer actually binds to:
        the version, and the names present at that version.
        """
        entry = _shared_run()["chronology"][0]
        # Against a LITERAL, not against SCHEMA_VERSION: the extractor writes
        # entry["schema_version"] = SCHEMA_VERSION, so comparing the two is a
        # tautology that cannot fail whether or not the constant is bumped.
        self.assertEqual(entry["schema_version"], 3)
        self.assertEqual(SCHEMA_VERSION, 3)

        required = {
            "window_index",
            "warmup_step_index",
            "core_updates_per_chain",
            "core_chain_updates_total",
            "n_chains",
            "dim",
            "support_per_chain",
            "support_pooled_rows",
            "buffer_capacity",
            "buffer_capacity_reached",
            "dropped_draws",
            "gate_predicate_true",
            "escalation_gate_applicable",
            "escalated_now",
            "has_escalated_before",
            "has_escalated",
            "escalation_rank_stored",
            "deployed_effective_rank",
            "deployed_logdet",
            "deployed_sigma_gm",
            "in_force_logdet",
            "r2_raw",
            "r2_mode",
            "is_slow_mixing",
            "epsilon_in_force",
            "epsilon_after_window_da",
            "epsilon_window_average",
            "epsilon_next_window",
            "single_chain.detection_rank",
            "single_chain.candidate.effective_rank",
        }
        missing = required - set(entry)
        self.assertEqual(missing, set(), msg=f"schema lost fields: {missing}")
        # Renamed away and deleted: these must not reappear silently.
        for gone in (
            "core_update_steps_per_chain",
            "core_update_chain_steps_total",
            "first_escalation_window_index",
        ):
            self.assertNotIn(gone, entry)


class UnsupportedConfigurationTest(chex.TestCase):
    """Contradictory requests must fail loudly, never silently."""

    def test_full_matrices_requires_telemetry(self):
        with self.assertRaisesRegex(ValueError, "requires telemetry=True"):
            build_meta_adaptation_core(_BUDGET, full_matrices=True)
        with self.assertRaisesRegex(ValueError, "requires telemetry=True"):
            build_multi_chain_meta_core(_MC_BUDGET, _MC_M, full_matrices=True)
        with self.assertRaisesRegex(ValueError, "requires"):
            staged_adaptation(
                blackjax.nuts,
                _logdensity_fn,
                metric="auto",
                max_grad_budget=_BUDGET,
                telemetry_full_matrices=True,
            )

    def test_multi_chain_full_matrices_reaches_the_core(self):
        """Regression: the flag was accepted and silently dropped for n_chains>1.

        staged_adaptation forwarded full_matrices on the single-chain branch
        only, so a multi-chain caller got compact records with no error.
        """
        warmup = staged_adaptation(
            blackjax.nuts,
            _logdensity_fn,
            metric="auto",
            max_grad_budget=16_000,
            n_chains=_MC_M,
            metric_telemetry=True,
            telemetry_full_matrices=True,
            adaptation_info_fn=publication_adapt_info_fn(),
        )
        # Whether the factors are in the record is pytree structure: trace only.
        _, records = jax.eval_shape(
            warmup.run, jax.random.key(0), jnp.zeros((_MC_M, _D))
        )
        self.assertIsNotNone(records.deployed_full)
        self.assertIsNotNone(records.multi_chain.candidate_w.full)
        self.assertIsNotNone(records.multi_chain.candidate_t.full)

    def test_core_without_publication_is_rejected(self):
        warmup = staged_adaptation(
            blackjax.nuts,
            _logdensity_fn,
            metric="welford_diag",
            metric_telemetry=True,
        )
        with self.assertRaisesRegex(ValueError, "no 'publication' field"):
            warmup.run(jax.random.key(0), jnp.zeros(_D), num_steps=60)


class GateReconstructionTest(chex.TestCase):
    """The reported bits must be JOINTLY sufficient to rebuild the decision.

    Individually-correct bits are not enough: a bit-position collision, a
    raw/routed swap, or a conjunct the controller gained and the encoder did not
    would all leave every single bit right and the decision unrecoverable.  These
    assertions combine reported booleans only — they do not recompute any
    predicate, so they are not a second implementation of the controller.
    """

    @staticmethod
    def _reconstruct_mc(record):
        raw = decode_gates(record.gate_predicate_true)
        open_ = not bool(record.has_escalated_before)
        escalate_w = open_ and all(
            raw[n] for n in ("w_magnitude", "w_psi", "w_r1", "w_r2_raw", "deadline")
        )
        escalate_t = open_ and all(
            raw[n]
            for n in (
                "t_magnitude",
                "t_collinearity",
                "t_loo",
                "t_support",
                "t_unimodality",
                "t_r2_routed",
                "deadline",
            )
        )
        return escalate_w, escalate_t

    @parameterized.named_parameters(
        ("w_only", "w_only"),
        ("t_only", "t_only"),
        ("both", "both"),
        ("neither", "neither"),
    )
    def test_multi_chain_decision_rebuilds_from_the_reported_bits(self, scenario):
        record = _mc_record(scenario)
        escalate_w, escalate_t = self._reconstruct_mc(record)
        self.assertEqual(bool(record.escalated_now), escalate_w or escalate_t)

        expected_branch = {
            (True, True): BRANCH_BOTH,
            (True, False): BRANCH_W,
            (False, True): BRANCH_T,
            (False, False): BRANCH_NONE,
        }[(escalate_w, escalate_t)]
        self.assertEqual(
            int(record.multi_chain.branch_fired_this_window), expected_branch
        )

    def test_single_chain_decision_rebuilds_from_the_reported_bits(self):
        """Driven through a window that GENUINELY escalates.

        Reconstructing on the never-escalated record would assert that False
        rebuilds as False — dressing up the single-chain escalation blind spot
        as protection.  ``_make_correlated_buffer``, at the e2e module's own
        escalation configuration, gives R2 = 1 and S_gap >> _S_MIN; running two
        windows on identical data makes the S_gap relative change exactly zero,
        so the stability gate can pass too.
        """
        # Configuration reused verbatim from the established escalation control
        # in test_meta_builders_e2e.py.
        # Two windows alone do not guarantee S_gap. At d=5 the rank-2 spike
        # concentrates in a few coordinates, inflating diag(Sigma), and Welford
        # whitening then divides most of it away: the whitened top eigenvalue
        # lands under _choose_rank's cutoff, so S_gap stays below _S_MIN and the
        # MAGNITUDE gate blocks, not the stability gate the two windows address.
        # At d=20 the same spike spreads thinly across the diagonal and survives.
        d, n = 20, 500
        core = build_meta_adaptation_core(50_000, max_rank=10, telemetry=True)
        core = core._replace(final=jax.jit(core.final))
        window = _make_correlated_buffer(d, n, rank=2, lam_spike=20.0, seed=33)
        states = run_metric_windows(core, d, {"spike": [window, window]})["spike"]
        records = [state.publication for state in states]

        self.assertTrue(
            any(bool(r.escalated_now) for r in records),
            msg="fixture no longer escalates; this test would be vacuous",
        )

        for record in records:
            raw = decode_gates(record.gate_predicate_true)
            applicable = decode_gates(record.escalation_gate_applicable)
            rebuilt = (
                not bool(record.has_escalated_before)
                and raw["sc_r2"]
                and raw["sc_s_gap_magnitude"]
                and raw["sc_s_gap_stability"]
                and raw["deadline"]
                # the availability precondition lives in the applicability mask
                and applicable["sc_s_gap_stability"]
            )
            self.assertEqual(bool(record.escalated_now), rebuilt)

    def test_escalated_window_reports_a_nonzero_deployed_rank(self):
        """The only value assertion on deployed_effective_rank was `== 0`."""
        record = _mc_record("w_only")
        self.assertTrue(bool(record.escalated_now))
        self.assertGreater(int(record.deployed_effective_rank), 0)


class PublicSurfaceTest(chex.TestCase):
    """The branch codes must be reachable without importing a private module."""

    def test_branch_and_route_codes_are_public(self):
        for name in (
            "BRANCH_NONE",
            "BRANCH_W",
            "BRANCH_T",
            "BRANCH_BOTH",
            "ROUTE_DIAGONAL",
            "ROUTE_W",
            "ROUTE_T",
        ):
            self.assertTrue(hasattr(meta, name), msg=f"{name} not exported")
            self.assertIn(name, meta.__all__)
        self.assertEqual(
            {meta.BRANCH_NONE, meta.BRANCH_W, meta.BRANCH_T, meta.BRANCH_BOTH},
            {0, 1, 2, 3},
        )


if __name__ == "__main__":
    absltest.main()
