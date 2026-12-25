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
"""Unit tests for the jaxtap-powered progress bar."""

import os
import tempfile
import threading
import warnings
from unittest import mock

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import absltest

pytest.importorskip("jaxtap")
pytest.importorskip("tqdm")

import jaxtap as tap

import blackjax
from blackjax import progress_reader
from blackjax.base import SamplingAlgorithm
from blackjax.progress_bar import ProgressState
from blackjax.progress_reader import read_progress
from blackjax.util import run_inference_algorithm
from tests.fixtures import BlackJAXTest


def _random_walk_init(position, rng_key=None):
    return position


def _random_walk_step(rng_key, state):
    return state + jax.random.normal(rng_key, state.shape), None


# A minimal sampler: what it samples does not matter to the progress bar.
_RANDOM_WALK = SamplingAlgorithm(_random_walk_init, _random_walk_step)


class ProgressBarTest(BlackJAXTest):
    def test_vmap_no_crash(self):
        """Regression test for #927: ``jax.vmap`` over 2 chains of
        ``run_inference_algorithm`` must not crash inside the context manager."""

        def run(key, position):
            return run_inference_algorithm(
                rng_key=key,
                inference_algorithm=_RANDOM_WALK,
                num_steps=50,
                initial_position=position,
            )

        keys = jax.random.split(self.next_key(), 2)
        positions = jnp.zeros((2, 2))

        with blackjax.progress_bar(label="vmap") as state:
            (final_state, _) = jax.vmap(run)(keys, positions)
            jax.block_until_ready(final_state)

        chex.assert_shape(final_state, (2, 2))
        self.assertEqual(state.n_steps, 50)
        self.assertGreater(state.current_step, 0)

    def test_vmap_fire_count(self):
        """Under ``jax.vmap``, the callback fires exactly N times (once per
        scan step), NOT N × n_chains times.

        [TESTED] Mechanism: jaxtap B-core inserts the step counter as
        ``jnp.int32(0)`` in the carry — a compile-time constant that starts
        unbatched.  Because it only depends on itself (``step + 1``), it
        remains unbatched under vmap even though the rest of the carry is
        batched.  ``jax.debug.callback`` with an unbatched argument fires
        once per step for the entire batch; ``select=lambda _: ()`` prevents
        any batched carry bytes from reaching the host.

        This verifies the guarantee stated in the public docstring: "the
        progress bar fires exactly once per real outer step regardless of
        chain count."
        """

        def body(carry, x):
            return carry + x, carry

        n_chains = 4
        n_steps = 15
        fires = []

        with blackjax.progress_bar(label="vmap-count") as pstate:
            orig_cb = pstate._step_callback

            def counting_cb(idx):
                fires.append(int(idx))
                orig_cb(idx)

            pstate._step_callback = counting_cb

            results = jax.vmap(
                lambda init: jax.lax.scan(body, init, jnp.arange(n_steps))
            )(jnp.zeros(n_chains))
            jax.block_until_ready(results)

        self.assertEqual(
            len(fires),
            n_steps,
            f"expected {n_steps} fires (single-fire), got {len(fires)} "
            f"(would be {n_chains * n_steps} if per-chain)",
        )
        self.assertEqual(fires, list(range(n_steps)))
        self.assertEqual(pstate.n_steps, n_steps)

    def test_outermost_only(self):
        """Only the outermost scan (10 steps) is instrumented; the inner
        scan (5 steps, 50 total) must not double-fire the callback."""

        def inner_body(carry, x):
            return carry + x, carry

        def outer_body(carry, x):
            inner_final, _ = jax.lax.scan(inner_body, carry, jnp.arange(5))
            return inner_final, inner_final

        with blackjax.progress_bar(label="nested") as state:
            calls = []
            original_callback = state._step_callback

            def counting_callback(idx):
                calls.append(int(idx))
                original_callback(idx)

            state._step_callback = counting_callback

            final, _ = jax.lax.scan(outer_body, 0.0, jnp.arange(10))
            jax.block_until_ready(final)

        self.assertEqual(len(calls), 10)
        self.assertLessEqual(max(calls), 9)

    def test_output_file(self):
        """``output_file`` is written atomically during the run and removed
        on exit."""
        tmpdir = tempfile.mkdtemp()
        path = os.path.join(tmpdir, "bjx_progress.txt")

        def body(carry, x):
            return carry + x, carry

        with blackjax.progress_bar(
            label="file", output_file=path, print_rate=1
        ) as state:
            final, _ = jax.lax.scan(body, 0.0, jnp.arange(20))
            jax.block_until_ready(final)

            self.assertTrue(os.path.exists(path))
            step, total = read_progress(path)
            self.assertEqual(total, state.n_steps)
            self.assertGreaterEqual(step, 0)
            self.assertLess(step, total)

        self.assertFalse(os.path.exists(path))

    def test_progress_reader_read_progress(self):
        """Unit test the standalone parse helper directly (no subprocess)."""
        tmpdir = tempfile.mkdtemp()
        path = os.path.join(tmpdir, "progress.txt")

        # Missing file -> None.
        self.assertIsNone(read_progress(path))

        with open(path, "w") as fh:
            fh.write("7 42")
        self.assertEqual(read_progress(path), (7, 42))

        # Malformed content -> None, not an exception.
        with open(path, "w") as fh:
            fh.write("not-a-number")
        self.assertIsNone(read_progress(path))

    def test_progress_reader_main(self):
        """The reader waits for the file, follows it, and stops once it is gone."""
        reads = [None, (0, 40), (0, 40), (19, 40), (39, 40), None, None, None, None]
        shown = []
        with (
            mock.patch("tqdm.auto.tqdm") as tqdm,
            mock.patch.object(progress_reader, "read_progress", side_effect=reads),
            mock.patch.object(progress_reader.time, "sleep") as sleep,
        ):
            bar = tqdm.return_value
            bar.refresh.side_effect = lambda: shown.append(bar.n)
            progress_reader.main(["progress.txt", "--interval", "0.5"])

        tqdm.assert_called_once_with(total=40, desc="BlackJAX", unit="step")
        self.assertEqual(shown, [1, 20, 40])
        sleep.assert_called_with(0.5)
        bar.close.assert_called_once_with()

    def test_progress_reader_starts_again_for_each_phase(self):
        """A warmup writes the total of its current loop, which may be the same."""
        reads = [(9, 10), (0, 50), (49, 50), (0, 50), None, None, None, None]
        with (
            mock.patch("tqdm.auto.tqdm") as tqdm,
            mock.patch.object(progress_reader, "read_progress", side_effect=reads),
            mock.patch.object(progress_reader.time, "sleep"),
        ):
            progress_reader.main(["progress.txt"])
        self.assertEqual(
            tqdm.return_value.reset.call_args_list, [mock.call(total=50)] * 2
        )

    def test_failed_start_leaves_nothing_behind(self):
        """Neither a display thread nor a patched ``jax.lax.scan``."""
        threads, scan = threading.active_count(), jax.lax.scan
        for target, method in (
            (tap, "record"),
            (ProgressState, "_start_display"),
        ):
            with mock.patch.object(target, method) as failing:
                failing.side_effect = RuntimeError("no start")
                failing.return_value.__enter__.side_effect = RuntimeError("no start")
                if method == "record":
                    failing.side_effect = None
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    with self.assertRaisesRegex(RuntimeError, "no start"):
                        with blackjax.progress_bar():
                            pass
            self.assertEqual(threading.active_count(), threads, method)
            self.assertIs(jax.lax.scan, scan, method)

    def test_restoration(self):
        """After the context exits, ``jax.lax.scan`` is restored to the
        pre-context function and behaves normally.

        Behavioral assertion: capture the reference BEFORE entering the
        context (no active context → scan is the real original) and assert
        identity after exit.  This avoids coupling to jaxtap private symbols.
        """
        pre_ctx = jax.lax.scan  # unpatched at this point — no active context
        with blackjax.progress_bar(label="restore-me"):
            final, _ = jax.lax.scan(lambda c, x: (c + x, c), 0.0, jnp.arange(5))
            jax.block_until_ready(final)

        self.assertIs(jax.lax.scan, pre_ctx)

        # A plain scan after exit works exactly as jax.lax.scan normally does
        # -- no progress-bar machinery (and therefore no callback) is
        # reachable once jax.lax.scan is the unpatched function.
        final, ys = jax.lax.scan(lambda c, x: (c + x, c), 0.0, jnp.arange(5))
        np.testing.assert_allclose(final, 10.0)
        np.testing.assert_allclose(ys, jnp.array([0.0, 0.0, 1.0, 3.0, 6.0]))

    def test_sequential_scans_different_lengths(self):
        """Two sequential outermost scans of different lengths inside one
        context are each (re-)instrumented -- regression test for the
        multi-phase display bug (e.g. mclmc_find_L_and_step_size's several
        sequential warmup scans rendered with the first phase's total
        frozen for the rest of the run)."""
        calls = []

        def body(carry, x):
            return carry + x, carry

        with blackjax.progress_bar(label="sequential", print_rate=1) as state:
            original_callback = state._step_callback

            def counting_callback(idx):
                calls.append(int(idx))
                original_callback(idx)

            state._step_callback = counting_callback

            final1, _ = jax.lax.scan(body, 0.0, jnp.arange(30))
            final2, _ = jax.lax.scan(body, final1, jnp.arange(50))
            jax.block_until_ready(final2)

        self.assertEqual(len(calls), 30 + 50)
        self.assertEqual(calls.count(0), 2)  # both phases fired step 0
        self.assertEqual(calls[:30], list(range(30)))
        self.assertEqual(calls[30:], list(range(50)))
        self.assertEqual(state.n_steps, 50)

    def test_render_loop_restarts_bar_for_a_new_phase(self):
        """A new total, or a step that goes back, restarts the bar at that step."""
        ticks = [  # (n_steps, current_step) at each tick, and what the bar shows
            ((0, 0), []),  # nothing is traced yet
            ((10, 4), [("create", 10), ("show", 5)]),
            ((10, 4), []),
            ((10, 9), [("show", 10)]),
            ((20, 12), [("reset", 20), ("show", 13)]),  # new total, step ahead
            ((20, 3), [("reset", 20), ("show", 4)]),  # same total, step back
            ((30, 3), [("reset", 30), ("show", 4)]),  # new total, same step
        ]
        events = []

        class FakeBar:
            def __init__(self, total, desc, unit):
                self.total = total
                events.append(("create", total))

            def reset(self, total):
                self.total = total
                events.append(("reset", total))

            def refresh(self):
                events.append(("show", self.n))

            def close(self):
                events.append(("close",))

        state = ProgressState(label="phases", print_rate=1, output_file=None)
        state._tqdm_cls = FakeBar
        remaining = iter(ticks)

        def is_set():
            """Move to the next tick; stop after the last one."""
            tick = next(remaining, None)
            if tick is not None:
                state.n_steps, state.current_step = tick[0]
            return tick is None

        state._stop_event = mock.Mock(is_set=is_set)
        state._render_loop()

        expected = [event for _, shown in ticks for event in shown]
        self.assertEqual(events, [*expected, ("show", 30), ("close",)])

    def test_reverse_display_ascends(self):
        """``reverse=True`` must show an ascending display sequence ending
        at ``n - 1``, not a countdown that looks reset-to-zero on
        completion (adversarial-review finding #A4)."""
        n = 6
        seen = []

        def body(carry, x):
            return carry + x, carry

        with blackjax.progress_bar(label="reverse", print_rate=1) as state:
            original_callback = state._step_callback

            def recording_callback(idx):
                seen.append(int(idx))
                original_callback(idx)

            state._step_callback = recording_callback
            final, _ = jax.lax.scan(body, 0.0, jnp.arange(float(n)), reverse=True)
            jax.block_until_ready(final)

        self.assertEqual(seen, list(range(n)))
        self.assertEqual(state.current_step, n - 1)

    def test_unwritable_output_file_completes_with_one_warning(self):
        """An output write failure must warn once without interrupting the scan."""

        def body(carry, x):
            return carry + x, carry

        # Inject the write failure instead of relying on POSIX permissions, which
        # are unavailable on Windows and do not stop a privileged process.
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch(
                "blackjax.progress_bar.open",
                side_effect=PermissionError("simulated output write failure"),
                create=True,
            ) as writer,
        ):
            bad_path = os.path.join(tmpdir, "progress.txt")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with blackjax.progress_bar(
                    label="perm", output_file=bad_path, print_rate=1
                ) as state:
                    final, _ = jax.lax.scan(body, 0.0, jnp.arange(50))
                    jax.block_until_ready(final)
            output_file_warnings = [
                w
                for w in caught
                if issubclass(w.category, UserWarning)
                and "output_file" in str(w.message)
            ]
            self.assertEqual(len(output_file_warnings), 1)
            self.assertEqual(state.current_step, 49)
            self.assertIsNone(state.output_file)
            writer.assert_called_once_with(bad_path + ".tmp", "w")
            np.testing.assert_allclose(final, float(jnp.arange(50.0).sum()))

    def test_print_rate_zero_no_crash(self):
        """``print_rate=0`` (an innocent typo) must not
        ``ZeroDivisionError`` inside the callback."""

        def body(carry, x):
            return carry + x, carry

        with blackjax.progress_bar(label="zero-rate", print_rate=0) as state:
            final, _ = jax.lax.scan(body, 0.0, jnp.arange(30))
            jax.block_until_ready(final)

        self.assertEqual(state.current_step, 29)

    def test_step_callback_survives_promoted_warnings(self):
        """A write failure must stay nonfatal when UserWarning becomes an error."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch(
                "blackjax.progress_bar.open",
                side_effect=PermissionError("simulated output write failure"),
                create=True,
            ) as writer,
        ):
            bad_path = os.path.join(tmpdir, "progress.txt")
            state = ProgressState(label="direct", print_rate=1, output_file=bad_path)
            state.n_steps = 10
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                state._step_callback(jnp.array(0))
            self.assertIsNone(state.output_file)
            writer.assert_called_once_with(bad_path + ".tmp", "w")

    def test_concurrent_first_enter_no_self_capture(self):
        """Two threads racing to be the FIRST ``progress_bar()`` entrant
        must never self-recurse (self-capture of the patched scan as the
        session scan would cause infinite recursion on every pass-through
        call).  Repeated with a ``threading.Barrier`` so both threads hit
        ``__enter__`` at the same instant.

        Behavioral assertion: if self-capture occurs the worker hangs or
        stack-overflows; checking both threads join within timeout and
        produce correct n_steps results is sufficient.  After all contexts
        exit, ``jax.lax.scan`` is restored to what it was before the test.

        No jaxtap private symbol imports needed — the invariant is fully
        observable through external behavior.
        """

        def body(carry, x):
            return carry + x, carry

        before_test = jax.lax.scan  # capture pre-test reference

        for i in range(50):
            barrier = threading.Barrier(2)
            results = {}

            def worker(label, n):
                barrier.wait(timeout=5)
                with blackjax.progress_bar(label=label) as state:
                    f, _ = jax.lax.scan(body, 0.0, jnp.arange(n))
                    jax.block_until_ready(f)
                    results[label] = state.n_steps

            t1 = threading.Thread(target=worker, args=("r1", 4))
            t2 = threading.Thread(target=worker, args=("r2", 5))
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)

            self.assertFalse(t1.is_alive(), f"iteration {i}: thread 1 hung")
            self.assertFalse(t2.is_alive(), f"iteration {i}: thread 2 hung")
            self.assertEqual(results.get("r1"), 4)
            self.assertEqual(results.get("r2"), 5)

        self.assertIs(jax.lax.scan, before_test)

    def test_owner_thread_routing_two_contexts(self):
        """With >=2 simultaneously active contexts, a scan is attributed
        only to its OWNER thread (the thread that called ``__enter__``); a
        true bystander thread owning neither context falls through with no
        bar rather than being misattributed (adversarial-review finding
        #B4)."""

        def body(carry, x):
            return carry + x, carry

        def run_scan(n):
            f, _ = jax.lax.scan(body, 0.0, jnp.arange(n))
            jax.block_until_ready(f)

        # -- owner-correct cell: each thread's own scan lands on its own
        # context, never on the other's. --
        ready1, ready2, done1 = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        results = {}

        def owner_a():
            with blackjax.progress_bar(label="A") as sa:
                results["a"] = sa
                ready1.set()
                ready2.wait(timeout=5)
                run_scan(31)
                done1.set()

        def owner_b():
            ready1.wait(timeout=5)
            with blackjax.progress_bar(label="B") as sb:
                results["b"] = sb
                ready2.set()
                done1.wait(timeout=5)
                run_scan(32)

        ta, tb = threading.Thread(target=owner_a), threading.Thread(target=owner_b)
        ta.start()
        tb.start()
        ta.join(timeout=10)
        tb.join(timeout=10)

        self.assertEqual(results["a"].n_steps, 31)
        self.assertEqual(results["b"].n_steps, 32)

        # -- bystander cell: a genuine third thread owning NEITHER active
        # context must not be misattributed to either. --
        ready1.clear()
        ready2.clear()
        done1.clear()
        results2 = {}

        def owner_a2():
            with blackjax.progress_bar(label="A2") as sa:
                results2["a"] = sa
                ready1.set()
                ready2.wait(timeout=5)
                bystander = threading.Thread(target=lambda: run_scan(41))
                bystander.start()
                bystander.join(timeout=5)
                done1.set()

        def owner_b2():
            ready1.wait(timeout=5)
            with blackjax.progress_bar(label="B2") as sb:
                results2["b"] = sb
                ready2.set()
                done1.wait(timeout=5)

        # Both A2 and B2 legitimately end this cell with zero attributed
        # steps (that is the point of the test -- the bystander's scan
        # must land on neither), which by design now also triggers the
        # zero-step UserWarning on each context's exit; suppress it here
        # since it's expected, not a signal something went wrong under this
        # project's filterwarnings=error.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            ta2 = threading.Thread(target=owner_a2)
            tb2 = threading.Thread(target=owner_b2)
            ta2.start()
            tb2.start()
            ta2.join(timeout=10)
            tb2.join(timeout=10)

        self.assertEqual(results2["a"].n_steps, 0)
        self.assertEqual(results2["b"].n_steps, 0)

    def test_foreign_patch_chaining_and_restoration(self):
        """A third-party ``jax.lax.scan`` patch installed before our context
        keeps firing for scans run inside it (chaining), and is restored --
        not clobbered back to the true original -- on exit
        (adversarial-review finding #B8).

        Behavioral: capture ``jax.lax.scan`` BEFORE installing the foreign
        patch (no context active → this is the real original).  No jaxtap
        private symbol imports needed.
        """
        foreign_calls = []
        real_original = jax.lax.scan  # capture before any patching

        def foreign_patch(f, init, xs=None, length=None, **kwargs):
            foreign_calls.append(1)
            return real_original(f, init, xs=xs, length=length, **kwargs)

        def body(carry, x):
            return carry + x, carry

        jax.lax.scan = foreign_patch
        try:
            with blackjax.progress_bar(label="chain-test") as state:
                final, _ = jax.lax.scan(body, 0.0, jnp.arange(15))
                jax.block_until_ready(final)

            self.assertGreater(len(foreign_calls), 0)
            self.assertEqual(state.n_steps, 15)
            # Restored to the FOREIGN patch, not clobbered back to the true
            # original -- the foreign patch predates our session.
            self.assertIs(jax.lax.scan, foreign_patch)
        finally:
            jax.lax.scan = real_original

    def test_nonlifo_two_context_restore(self):
        """A enters, B enters, A exits first, B exits last --
        ``jax.lax.scan`` is restored to the pre-entry state once the LAST
        context exits, regardless of entry/exit order (adversarial-review
        finding #B8, non-LIFO exit-order case).

        Behavioral: capture ``jax.lax.scan`` before both contexts are
        entered (no context active → this is the real original).  After A
        exits (B still active), scan is NOT back to pre-entry; after B exits
        it IS.  No jaxtap private symbol imports needed.
        """

        def body(carry, x):
            return carry + x, carry

        before_both = jax.lax.scan  # capture before any context entered
        cm_a = blackjax.progress_bar(label="A")
        cm_b = blackjax.progress_bar(label="B")
        cm_a.__enter__()
        cm_b.__enter__()
        try:
            final, _ = jax.lax.scan(body, 0.0, jnp.arange(9))
            jax.block_until_ready(final)
        finally:
            # Both contexts are owned by this (the main) thread, so the
            # single scan above is attributed only to B (the most recently
            # entered of the two, per the owner-tie-break rule) -- A
            # legitimately sees zero steps and warns on exit; that warning
            # is expected here; it is not what this test is checking.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                cm_a.__exit__(None, None, None)
            # B still active → scan is still patched (not restored yet).
            self.assertIsNot(jax.lax.scan, before_both)
            cm_b.__exit__(None, None, None)

        # Both exited → restored to pre-entry state.
        self.assertIs(jax.lax.scan, before_both)

    def test_jit_cache_staleness(self):
        """Verify the two JIT-cache staleness cases under jaxtap's dynamic routing.

        Case A — compile in ctx1, call in ctx2 [TESTED: IMPROVED behavior]:
          jaxtap bakes ``_dynamic_router`` (a module-level singleton) into the
          XLA artifact — NOT a closure over ctx1's recorder.  A cache-hit in
          ctx2 routes events to ctx2's live recorder at call time.  The bar
          works; no zero-step warning fires.  (Under the old homegrown
          machinery the bar was silent and the warning fired — behavior
          improved by jaxtap's dynamic router.)

        Case B — compile BEFORE any context, call inside a context [TESTED:
          UNCHANGED behavior]: no ``_dynamic_router`` callback is baked in at
          all (the function was compiled when ``jax.lax.scan`` was still the
          original).  The context sees 0 events and the zero-step warning
          fires.  Workaround: ``jax.clear_caches()`` before entering.
        """
        sample_jitted = jax.jit(
            lambda key: run_inference_algorithm(
                rng_key=key,
                inference_algorithm=_RANDOM_WALK,
                num_steps=30,
                initial_position=jnp.zeros(2),
            )
        )

        # Case A: trace in ctx1, call cached version in ctx2.
        fires_ctx1 = []
        fires_ctx2 = []

        with blackjax.progress_bar(label="ctx1") as pstate1:
            orig_cb = pstate1._step_callback

            def counting_cb1(idx):
                fires_ctx1.append(int(idx))
                orig_cb(idx)

            pstate1._step_callback = counting_cb1
            _ = sample_jitted(self.next_key())
            jax.block_until_ready(_)

        self.assertEqual(len(fires_ctx1), 30)

        with warnings.catch_warnings(record=True) as w_ctx2:
            warnings.simplefilter("always")
            with blackjax.progress_bar(label="ctx2") as pstate2:
                orig_cb2 = pstate2._step_callback

                def counting_cb2(idx):
                    fires_ctx2.append(int(idx))
                    orig_cb2(idx)

                pstate2._step_callback = counting_cb2
                _ = sample_jitted(self.next_key())
                jax.block_until_ready(_)

        # Under jaxtap's dynamic router, the cache-hit routes to ctx2.
        self.assertEqual(
            len(fires_ctx2),
            30,
            "cache-hit in ctx2 should deliver events via jaxtap's _dynamic_router",
        )
        zero_step_warnings_ctx2 = [
            x
            for x in w_ctx2
            if issubclass(x.category, UserWarning)
            and "no scan step was ever observed" in str(x.message)
        ]
        self.assertEqual(
            len(zero_step_warnings_ctx2),
            0,
            "no zero-step warning expected when dynamic router delivers events",
        )

        # Case B: compile BEFORE any context, then call inside a context.
        # No _dynamic_router is baked in → 0 events, warning fires.
        pre_compiled = jax.jit(
            lambda key: run_inference_algorithm(
                rng_key=key,
                inference_algorithm=_RANDOM_WALK,
                num_steps=30,
                initial_position=jnp.zeros(2),
            )
        )
        # Compile outside any context.
        _ = pre_compiled(self.next_key())
        jax.block_until_ready(_)

        fires_case_b = []
        with warnings.catch_warnings(record=True) as w_case_b:
            warnings.simplefilter("always")
            with blackjax.progress_bar(label="case-b") as pstate_b:
                orig_cb_b = pstate_b._step_callback

                def counting_cb_b(idx):
                    fires_case_b.append(int(idx))
                    orig_cb_b(idx)

                pstate_b._step_callback = counting_cb_b
                _ = pre_compiled(self.next_key())
                jax.block_until_ready(_)

        self.assertEqual(
            len(fires_case_b),
            0,
            "function compiled before any context → no callback baked in → 0 events",
        )
        zero_step_warnings_b = [
            x
            for x in w_case_b
            if issubclass(x.category, UserWarning)
            and "no scan step was ever observed" in str(x.message)
        ]
        self.assertEqual(
            len(zero_step_warnings_b),
            1,
            "zero-step warning should fire when function was pre-compiled outside context",
        )

    def test_cross_consumer_user_trace_in_progress_bar(self):
        """Cross-consumer staleness: function compiled under user's ``tap.record(select=custom)``
        called inside ``progress_bar()``.

        Direction A of the cross-consumer gate.

        Under jaxtap's A-shell, the device-side ``select`` is baked at trace time
        (inside the compiled XLA artifact) but ``_dynamic_router`` is the module-level
        singleton, so events are routed to whichever context is active AT CALL TIME.

        Since jaxtap >= 0.2.1, ``_dynamic_router`` also applies the receiving context's
        ``max_depth`` filter at routing time: ``progress_bar()``'s ``max_depth=0`` means
        only depth-0 (outermost) events reach ``_on_step`` even when the cached artifact
        was compiled with ``max_depth=None`` (all depths).  Exactly ``n_steps`` events
        are delivered, in step order 0..N-1.

        ``_on_step`` must NOT crash regardless: it only reads ``event.step`` and
        ``event.total``, never touching ``event.value``.
        """

        def body(carry, x):
            return carry + x, carry

        n_steps = 20
        sample_fn = jax.jit(lambda xs: jax.lax.scan(body, 0.0, xs))

        # Trace under user's tap.record with a custom select that ships carry bytes.
        with tap.record(select=lambda carry: (carry[0],)):
            _ = sample_fn(jnp.arange(float(n_steps)))
            jax.block_until_ready(_)

        # Call the cached function inside progress_bar().  _dynamic_router routes
        # events to _on_step; event.value contains the custom carry bytes — must
        # NOT crash.
        fires_a = []
        with blackjax.progress_bar(label="cross-consumer-a") as pstate_a:
            orig = pstate_a._step_callback

            def counting_a(idx):
                fires_a.append(int(idx))
                orig(idx)

            pstate_a._step_callback = counting_a
            _ = sample_fn(jnp.arange(float(n_steps)))
            jax.block_until_ready(_)

        # No crash.  Since jaxtap >= 0.2.1, the receiving context's max_depth=0
        # filter is applied at routing time in _dynamic_router, so only the
        # outermost-scan events (depth 0, step 0..N-1) reach _on_step — not
        # extra nested-scan events from the user's all-depth trace.
        self.assertEqual(
            len(fires_a),
            n_steps,
            "_on_step must fire exactly once per outer scan step "
            "(jaxtap >= 0.2.1 applies max_depth=0 at routing time)",
        )
        self.assertEqual(
            fires_a,
            list(range(n_steps)),
            "steps must arrive in order 0..N-1",
        )
        self.assertEqual(
            pstate_a.n_steps,
            n_steps,
            "n_steps must be set from outer scan's event.total",
        )

    def test_cross_consumer_progress_bar_trace_in_user_record(self):
        """Cross-consumer staleness: function compiled under ``progress_bar()``
        called inside user's ``tap.record(select=custom)``.

        Direction B of the cross-consumer AYS-2(2) gate.

        jaxtap's documented boundary: the device-side ``select`` (``lambda _: ()``,
        baked when ``progress_bar()`` traced the function) wins over the user's
        custom select specified at ``tap.record()`` time — because that selection
        runs on-device and cannot be changed dynamically.

        The user's recorder DOES receive events (``_dynamic_router`` correctly
        routes to the user's context at call time), but ``event.value == ()``
        rather than the custom carry bytes the user's select would have produced.
        No crash occurs in either direction.
        """

        def body(carry, x):
            return carry + x, carry

        n_steps = 20
        sample_fn = jax.jit(lambda xs: jax.lax.scan(body, 0.0, xs))

        # Trace under progress_bar (baked select = lambda _: (), baked max_depth=0).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with blackjax.progress_bar(label="cross-consumer-b-trace"):
                _ = sample_fn(jnp.arange(float(n_steps)))
                jax.block_until_ready(_)

        # Call the cached function inside user's tap.record with a custom select.
        # _dynamic_router routes events to user's recorder.  But the device-side
        # select is baked as () from the progress_bar() trace, not the user's
        # custom select — so the user's events have value=() not carry bytes.
        with tap.record(select=lambda carry: (carry[0],)) as user_rec:
            _ = sample_fn(jnp.arange(float(n_steps)))
            jax.block_until_ready(_)

        # User recorder receives events (routing IS live) but value=() (select is baked).
        self.assertGreater(
            len(user_rec.events),
            0,
            "user recorder must receive events (host routing is live via _dynamic_router)",
        )
        self.assertTrue(
            all(e.value == () for e in user_rec.events),
            "event.value must be () — baked select=lambda _:() from progress_bar() "
            "wins device-side; user's custom select is not applied",
        )
        self.assertEqual(
            len(user_rec.events),
            n_steps,
            "exactly n_steps events expected (max_depth=0 baked; one outer scan)",
        )

    def test_zero_step_warns(self):
        """A context that never observes a scan step warns once, naming
        both possible root causes."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with blackjax.progress_bar(label="no-scan"):
                pass

        messages = [
            str(w.message) for w in caught if issubclass(w.category, UserWarning)
        ]
        self.assertTrue(any("no scan step was ever observed" in m for m in messages))

    def test_kwargs_passthrough(self):
        """``reverse=True`` and ``unroll=2`` are forwarded faithfully and
        still produce correct results."""

        def body(carry, x):
            return carry + x, carry

        xs = jnp.arange(6, dtype=jnp.float32)
        expected_final, expected_ys = jax.lax.scan(
            body, 0.0, xs, reverse=True, unroll=2
        )

        with blackjax.progress_bar(label="kwargs"):
            final, ys = jax.lax.scan(body, 0.0, xs, reverse=True, unroll=2)
            jax.block_until_ready(final)

        np.testing.assert_allclose(final, expected_final)
        np.testing.assert_allclose(ys, expected_ys)

    def test_compose_jaxtap_record_inside_progress_bar(self):
        """``blackjax.progress_bar()`` + user's ``jaxtap.record()`` simultaneously.

        Parity checklist item 6 (compose test).

        With >=2 jaxtap contexts active, attribution follows the
        innermost-owner-thread-wins rule from jaxtap's A-shell: scans run
        inside the user's ``tap.record()`` block route to the user's
        recorder, not to the progress bar.  Scans run outside the user's
        block (but inside ``progress_bar()``) continue to route to the
        progress bar.

        Semantics verdict [TESTED]: both consumers receive events from the
        scans attributed to them; no crash; no event corruption.  The
        progress bar does not update while the user's context is innermost
        -- documented boundary, not a bug (matches jaxtap's
        ``test_ashell_reentrant_contexts`` contract).
        """

        def body(carry, x):
            return carry + x, carry

        pre_compose = jax.lax.scan  # no context active → this is the original
        with blackjax.progress_bar(label="outer") as pstate:
            # Scan 1: outside user's context → progress bar gets it.
            final1, _ = jax.lax.scan(body, 0.0, jnp.arange(10))
            jax.block_until_ready(final1)

            # User opens their own tap.record() inside progress_bar():
            # innermost-wins → user's recorder gets the scan, bar silent.
            with tap.record() as user_rec:
                final2, _ = jax.lax.scan(body, final1, jnp.arange(15))
                jax.block_until_ready(final2)

            # Scan 3: user's context exited → progress bar active again.
            final3, _ = jax.lax.scan(body, final2, jnp.arange(5))
            jax.block_until_ready(final3)

        # User's recorder received exactly the 15-step scan.
        user_scan_events = [e for e in user_rec.events if e.path.startswith("scan")]
        self.assertEqual(len(user_scan_events), 15)

        # Progress bar saw the 10-step and 5-step scans; n_steps = 5 (the
        # last scan attributed to it).  The 15-step scan was NOT routed here.
        self.assertEqual(pstate.n_steps, 5)

        # No crash; scan restored to what it was before the contexts were entered.
        self.assertIs(jax.lax.scan, pre_compose)


if __name__ == "__main__":
    absltest.main()
