"""Candidate publication, durable attempt history and recovery."""

import concurrent.futures
import contextlib
import io
import json
import subprocess
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from redrsi_serve import run
from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.direct_goal import DirectGoalRunner
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.governance import FileEdit, PatchRequest
from redrsi_serve.nested_workflow import (
    ParallelNestedWorkflowRunner, ThreadSafeTaskNotes, inspect_source_spans,
)
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler
from redrsi_serve.reference_pack import save_pack
from redrsi_serve.workflow_evolution import WorkflowAndFleetEvolver

from tests._support import init_git
from tests.architecture import _helpers
from tests.architecture._helpers import PowerLoss


class VerifyPublishSplitTests(_helpers.VerifyPublishSplitTests):
    """Single-slot transaction boundaries, using the real workspace and no accelerators."""

    def test_eligible_measurement_needs_explicit_publication(self):
        tx = self.e.prepare(self.req, self.sources)
        self.assertEqual(self.file.read_text(), self.sources["layer.py"])
        self.e._run_golden_accuracy.assert_not_called()
        with self.assertRaises(RuntimeError):
            self.e.publish(tx)
        self.assertTrue(self.e.verify(tx, 100).passed)
        self.assertEqual(tx.receipt.metrics["latency_ms"], 95)
        self.assertIsNone(tx.result)
        self.assertNotIn("commit", self.events)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)
        self.assertEqual((self.e.best_probe_ms, self.e.best_wave_ms), (55, 30))
        self.e.device_timeline.finish_candidate.assert_not_called()
        self.e.refresh_accepted_runtime_launch.assert_not_called()
        with self.assertRaises(RuntimeError):
            self.e.verify(tx, 100)
        result = self.e.publish(tx)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["git_commit"], self.e.current_git_head())
        self.assertEqual(self.git("show", "HEAD:layer.py"), "value = 2")
        self.assertEqual((self.e.best_probe_ms, self.e.best_wave_ms), (41, 25))
        self.assertEqual(self.events[-1], "commit")
        self.e._run_speed_once.assert_called_once_with()
        self.e.refresh_accepted_runtime_launch.assert_called_once_with()
        self.e.device_timeline.finish_candidate.assert_called_once_with(True)
        for op in (self.e.rollback, self.e.publish):
            with self.assertRaises(RuntimeError):
                op(tx)

    def test_shape_change_still_bypasses_matched_wave(self):
        self.req.launch_updates = {"chunked_prefill_size": 2048}
        tx = self.e.prepare(self.req, {})
        self.assertTrue(self.e.verify(tx, 100).passed)
        self.e.publish(tx)
        self.e._run_matched_wave_screen.assert_not_called()
        self.assertEqual(self.e.best_wave_ms, 30)

    def test_explicit_discard_restores_state_and_retains_local_evidence(self):
        self.req.env_updates = {"FLAG": None}
        self.req.prefill_launch_updates, self.req.decode_launch_updates = {"p": 3}, {"d": 4}
        tx = self.e.prepare(self.req, self.sources)
        self.assertTrue(self.e.verify(tx, 100).passed)
        self.metadata.write_text("{}")
        result = self.e.rollback(tx)
        self.assertFalse(result["accepted"])
        self.assertEqual(tx.receipt.metrics["output_tok_s"], 120)
        self.assertEqual(self.events[-1], "revert")
        self.e.device_timeline.finish_candidate.assert_called_once_with(True)
        self.assert_restored()
        with self.assertRaises(RuntimeError):
            self.e.publish(tx)

    def test_ownership_and_abort_before_verify(self):
        tx = self.e.prepare(self.req, self.sources)
        with self.assertRaises(RuntimeError):
            self.e.prepare(self.req, {})
        with self.assertRaises(RuntimeError):
            self.engine().rollback(tx)
        self.e.rollback(tx)
        self.e._run_speed_once.assert_not_called()
        self.e.device_timeline.finish_candidate.assert_called_once_with(False)
        self.assert_restored()

    def test_preparation_failure_never_reaches_resident_or_measurement(self):
        self.req.unit_test_code = "raise ValueError('unit test sentinel')"
        tx = self.e.prepare(self.req, self.sources)
        self.assertEqual(tx.result["apply_mode"], "unit_test_reject")
        self.assertIn("unit test sentinel", tx.result["reject_reason"])
        self.assertEqual(self.events, [])
        self.e._run_speed_once.assert_not_called()
        self.assert_restored()

    def test_rejection_reverts_once_and_is_never_publishable(self):
        self.e._run_speed_once.return_value["latency_ms"] = 99.8
        tx = self.e.prepare(self.req, self.sources)
        self.assertEqual(self.e.verify(tx, 100).terminal, "performance_rejected")
        self.assertEqual(tx.result["after_ms"], 99.8)
        self.assertEqual(self.events.count("revert"), 1)
        self.assert_restored()
        with self.assertRaises(RuntimeError):
            self.e.publish(tx)

    def test_interruption_does_not_turn_into_a_gate_rejection(self):
        self.e._run_probe_once.side_effect = InterruptedError("stop")
        tx = self.e.prepare(self.req, self.sources)
        with patch("redrsi_serve.engine._http_json", return_value={}):
            self.assertIsNone(self.e.verify(tx, 100))
        self.assertEqual(tx.result["measurement_terminal"], "interrupted")
        self.e._run_speed_once.assert_not_called()
        self.assertEqual(self.events[-1], "revert")
        self.assert_restored()

    def test_failed_ack_restores_owned_git_state_and_requires_recovery(self):
        tx = self.e.prepare(self.req, self.sources)
        self.assertTrue(self.e.verify(tx, 100).passed)
        self.e._send_hook_cmd = Mock(return_value=(False, {"error": "missing ack"}))
        with patch("redrsi_serve.engine._http_json", return_value={}):
            result = self.e.publish(tx)
        self.assertEqual(result["measurement_terminal"], "commit_failed")
        self.assertTrue(result["eval_telemetry"]["recovery_required"])
        self.assertTrue(tx.verdict.passed)
        self.assertEqual(self.git("show", "refs/orsi/rejected/id:layer.py"), "value = 2")
        self.assertEqual(self.git("diff", "--cached", "--name-only"), "")
        self.assert_restored()
        self.e._send_hook_cmd = self.control
        self.e.start_or_restart_server = Mock(side_effect=lambda: setattr(self.e, "_server_dirty", False))
        pending = self.e.prepare(self.req, self.sources)
        self.e.start_or_restart_server.assert_called_once_with()
        self.e.rollback(pending)

    def test_legacy_entry_matches_split_order_and_result(self):
        def run(split):
            self.events.clear()
            engine = self.engine()
            engine._git_commit_accepted = Mock(return_value="fixed")
            engine._send_hook_cmd = lambda cmd, **kw: (self.events.append(cmd["action"]) or True, {})
            engine.eval_phase_callback = self.events.append
            if split:
                tx = engine.prepare(self.req, {})
                engine.verify(tx, 100)
                result = engine.publish(tx)
            else:
                result = engine.apply_verify_and_commit_or_revert(self.req, {}, 100)
            result.pop("gpu_eval_sec")
            result["eval_telemetry"].pop("phases_sec")
            return list(self.events), result
        combined = run(False)
        self.assertTrue(combined[1]["accepted"])
        self.assertEqual(combined, run(True))
        self.assertEqual(combined[0], [
            "prepare", "apply_files_and_unit_test", "hot_apply", "hot_sched", "accuracy", "untimed_warmup",
            "fast_probe", "matched_wave_screen", "full_benchmark", "commit", "commit", ""])


class PublishedSourceTests(unittest.TestCase):
    """Agents and parallel CPU checks must not see an in-flight engine patch."""

    path = "python/sglang/srt/layers/layernorm.py"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.engine = e = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.run_dir, e.engine_dir = root, root / "engine"
        e.engine_kind, e.decode_host, e.peer_hosts = "sglang", "", []
        e.build_env = dict
        self.file = e.engine_dir / self.path
        self.file.parent.mkdir(parents=True)
        self.file.write_text("def forward(x):\n    return x + 1\n")
        (e.engine_dir / "server_args.py").write_text("parser.add_argument('--tp-size', default=1)\n")
        init_git(e.engine_dir, "engine")
        self.board = SharedOptimizationBoard(root, "model", "cpu", 1)
        self.board.set_baseline(e.current_git_head(), 100, 10, {}, {})
        self.board.runtime_context["execution_capabilities"] = {
            "loaded_module_types": [{"source_file": str(self.file)}]
        }
        self.req = PatchRequest("id", "agent", "kernel_norm", "norm", "edit",
                                edits=[FileEdit(self.path, "forward", "return x + 1", "return x + 3")])
        e._stage_candidate(self.req, {self.path: "def forward(x):\n    return x + 2\n",
                                      "server_args.py": "parser.add_argument('--tp-size', default=2)\n"})
        self.scheduler = CentralGPUScheduler(e, self.board)
        self.addCleanup(self.scheduler.stop, wait=True)
        self.runner = ParallelNestedWorkflowRunner(
            agent_id="agent", role="kernel_norm", mission="test", llm=None,
            scheduler=self.scheduler, board=self.board, engine_dir=e.engine_dir,
            repo_root=Path(__file__).resolve().parents[2], task_notes=ThreadSafeTaskNotes(root),
        )

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.engine.engine_dir, text=True)

    def commit(self):
        self.git("commit", "-qam", "engine")

    def test_direct_reads_board_revision_even_after_git_commit_before_ack(self):
        self.commit()
        read = {"action": "tool", "tool": "read_file_range", "args": {"path": self.path}}
        llm = SimpleNamespace(chat_json_with_stats=lambda *a, **k: (read, 0, 0))
        runner = DirectGoalRunner("agent", llm, self.scheduler, self.board, self.engine.engine_dir)
        runner.run_one_workflow_round(threading.Event())
        self.assertIn("return x + 1", runner.history[-1]["result"]["content"])
        self.board.current_commit = self.engine.current_git_head()
        runner.run_one_workflow_round(threading.Event())
        self.assertIn("return x + 2", runner.history[-1]["result"]["content"])

    def test_nested_investigation_and_digest_are_pinned_for_the_round(self):
        stop = threading.Event()
        contexts = []

        def ask(system, prompt, **kwargs):
            contexts.append(json.loads(prompt.split("```json\n")[1].split("\n```")[0]))
            if len(contexts) == 1:
                self.commit()
                self.board.current_commit = self.engine.current_git_head()
                return {"action": "tool", "tool": "read_file_range", "args": {"path": self.path}}, 0, 0
            stop.set()
            return {"action": "insufficient_evidence"}, 0, 0

        self.runner.llm = SimpleNamespace(chat_json_with_stats=ask)
        self.runner.run_one_workflow_round(stop)
        windows = contexts[0]["runtime_overview"]["premounted_hot_source_windows"]
        self.assertIn("return x + 1", windows[self.path])
        self.assertIn("return x + 1", contexts[1]["prior_steps"][0]["output_preview"])
        self.assertEqual(self.runner._digest_cache["macro_lever_declarations"][0]["default_expression"], "1")

    def test_workflow_preflight_and_repair_read_published_source(self):
        ok, error = self.runner._validate_candidate_on_cpu(self.req, {})
        self.assertTrue(ok, error)
        self.req.edits[0].search_code = "return x + 2"
        ok, error = self.runner._validate_candidate_on_cpu(self.req, {})
        self.assertFalse(ok)
        self.assertIn("return x + 1", error)
        self.assertNotIn("return x + 2", error)

    def test_scheduler_cpu_check_queues_edit_against_published_source(self):
        future = concurrent.futures.Future()
        self.scheduler._validate_on_cpu_and_enqueue(self.req, future)
        if future.done():
            self.fail(future.result().reject_reason)
        item = self.scheduler._ready_q.get_nowait()
        self.assertEqual(item.source_commit, self.board.current_commit)
        self.assertIn("return x + 2", self.file.read_text())

    def test_concurrent_readers_preserve_the_evaluator_index(self):
        self.git("add", self.path)
        barrier = threading.Barrier(4)

        def check(n):
            request = PatchRequest(str(n), "agent", "kernel_norm", "norm", "edit",
                                   edits=[FileEdit(self.path, "forward", "return x + 1", f"return x + {n + 3}")])
            barrier.wait(timeout=5)
            return self.runner._validate_candidate_on_cpu(request, {})

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for ok, error in pool.map(check, range(4)):
                self.assertTrue(ok, error)
        self.assertEqual(self.git("diff", "--cached", "--name-only").strip(), self.path)
        self.assertEqual(self.git("show", ":" + self.path), self.file.read_text())

    def test_missing_revision_never_falls_back_to_pending_source(self):
        self.board.current_commit = "0" * 40
        with self.assertRaises(subprocess.CalledProcessError):
            self.runner._validate_candidate_on_cpu(self.req, {})

    def test_preflight_cannot_read_a_link_into_the_unpublished_checkout(self):
        linked = self.file.with_name("layernorm_alias.py")
        linked.symlink_to(self.file)
        self.git("add", str(linked))
        self.git("commit", "-qm", "alias")
        self.board.current_commit = self.engine.current_git_head()
        self.req.edits[0].file_path = linked.relative_to(self.engine.engine_dir).as_posix()
        ok, error = self.runner._validate_candidate_on_cpu(self.req, {})
        self.assertFalse(ok)
        self.assertNotIn("return x + 2", error)

    def test_concurrent_checkout_does_not_change_fifo_for_ready_peers(self):
        started, release, second_ready = threading.Event(), threading.Event(), threading.Event()
        self.addCleanup(release.set)
        def validate(req, *args, **kwargs):
            if req.req_id == "id":
                started.set()
                release.wait(5)
            return True, "", {}
        put = self.scheduler._ready_q.put
        def enqueue(item):
            put(item)
            if item.req.req_id == "second":
                second_ready.set()
        other = PatchRequest("second", "b", "kernel_norm", "norm", "edit",
                             edits=[FileEdit(self.path, "forward", "return x + 1", "return x + 4")])
        with patch("redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene", side_effect=validate), \
             patch.object(self.scheduler._ready_q, "put", side_effect=enqueue):
            self.scheduler.submit(self.req)
            self.assertTrue(started.wait(3))
            self.scheduler.submit(other)
            self.assertTrue(second_ready.wait(3))
            release.set()
            self.scheduler._cpu_pool.shutdown(wait=True)
        self.assertEqual(self.scheduler._next_ready_item().req.req_id, "id")

    def test_inspect_targets_cannot_reopen_the_mutable_workspace(self):
        view = self.engine.run_dir / "view"
        view.mkdir()
        (view / "link.py").symlink_to(self.file)
        targets = [{"file": "../engine/" + self.path}, {"file": "link.py"}]
        self.assertEqual(inspect_source_spans(view, targets), {})


class PublicationRecoveryTests(_helpers.PublicationRecoveryTests):
    """Crash boundaries of a real Git publication and the single-slot Board."""

    def test_interruption_before_git_staging_restores_sources(self):
        self.e._git_commit_accepted = Mock(side_effect=PowerLoss)
        with self.assertRaises(PowerLoss):
            self.publish()
        self.assert_old()

    def test_precommit_discards_only_owned_staging(self):
        self.crash_at_git(False)
        (self.root / "other").write_text("unrelated")
        self.git("add", "other")
        self.restart()
        self.assertEqual(self.git("diff", "--cached", "--name-only"), "other")
        self.assertEqual(self.file.read_bytes(), b"value = 1\r\n")
        self.assertFalse((self.root / "orsi_accepted_launch.json").exists())

    def test_git_updated_head_before_ack_is_not_acceptance(self):
        self.crash_at_git(True)
        self.assertNotEqual(self.git("rev-parse", "HEAD"), self.parent)
        self.assert_old()
        self.assertEqual(self.git("show", "refs/orsi/rejected/id:layer.py"), "value = 2")

    def test_git_status_failure_after_moving_head_rolls_back(self):
        original = self.e._git_commit_accepted

        def fail(*args):
            original(*args)
            raise OSError("Git status unavailable")

        self.e._git_commit_accepted = fail
        with patch("redrsi_serve.engine._http_json", return_value={}):
            result = self.publish()
        self.assertEqual(result["measurement_terminal"], "commit_failed")
        self.assert_old()

    def test_cold_commit_needs_no_hot_ack(self):
        self.e.requires_structural_reload.return_value = True
        self.e.start_or_restart_server = Mock()
        self.crash_at_git(True)
        self.assert_published_once()

    def test_ack_before_scheduler_accounting_is_replayed(self):
        result = self.publish()
        self.assertTrue(result["accepted"])
        self.assertEqual(self.events[-1], "commit")
        self.assertFalse(self.journal.exists())
        self.assert_published_once()

    def test_ack_durable_before_runtime_refresh(self):
        self.e.refresh_accepted_runtime_launch.side_effect = PowerLoss
        with self.assertRaises(PowerLoss):
            self.publish()
        self.assertEqual(self.events[-1], "commit")
        self.assert_published_once()

    def test_normal_receipt_is_returned_and_accounted_once(self):
        result = self.publish()
        self.board.best_probe_ms = result["probe_ms"]
        rec = self.scheduler._record_candidate_result(self.req, result, result["gpu_eval_sec"])
        self.assertEqual(rec.eval_telemetry, result["eval_telemetry"])
        self.assertEqual(rec.gpu_eval_sec, result["gpu_eval_sec"])
        self.assertEqual(self.events.count("commit"), 1)
        self.assertFalse(self.pending.exists())
        self.assert_published_once()

    def test_scheduler_does_not_reject_a_win_when_journal_write_fails(self):
        original = Path.open

        def fail(path, mode="r", *args, **kwargs):
            if path == self.journal and mode == "a":
                raise OSError("journal unavailable")
            return original(path, mode, *args, **kwargs)

        self.scheduler.start()
        try:
            with patch.object(Path, "open", fail), patch(
                "redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene",
                return_value=(True, "", {"layer.py": "value = 2\n"}),
            ), self.assertRaisesRegex(OSError, "journal unavailable"):
                self.scheduler.submit(self.req).result(timeout=10)
        finally:
            self.scheduler.stop(wait=True)
        self.board.finalize_shutdown()
        self.assertEqual(self.board.status, "stopped_error")
        self.assertFalse(self.board.rejected_ledger)
        self.assert_published_once()

    def test_interrupted_board_replace_keeps_one_attempt(self):
        result = self.publish()
        self.board.best_probe_ms = result["probe_ms"]
        replace = Path.replace

        def cut(path, target):
            if target == self.board.board_file:
                raise PowerLoss
            return replace(path, target)

        with patch.object(Path, "replace", cut), self.assertRaises(PowerLoss):
            self.scheduler._record_candidate_result(self.req, result, result["gpu_eval_sec"])
        self.assertEqual(len(self.journal.read_text().splitlines()), 1)
        self.assert_published_once()

    def test_torn_journal_tail_after_ack_recovers_from_the_outstanding_receipt(self):
        result = self.publish()
        original = self.board.board_file.read_bytes()
        with patch.object(self.board, "_persist_unlocked", side_effect=PowerLoss), self.assertRaises(PowerLoss):
            self.scheduler._record_candidate_result(self.req, result, result["gpu_eval_sec"])
        self.assertEqual(self.board.board_file.read_bytes(), original)
        raw = self.journal.read_bytes()
        self.journal.write_bytes(raw[:raw.index(b'"hypothesis"')])
        self.assert_published_once()

    def test_board_already_durable_before_pending_cleanup(self):
        result = self.publish()
        self.board.best_probe_ms = result["probe_ms"]
        unlink = Path.unlink

        def cut(path, *args, **kwargs):
            if path == self.pending:
                raise PowerLoss
            return unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", cut), self.assertRaises(PowerLoss):
            self.scheduler._record_candidate_result(self.req, result, result["gpu_eval_sec"])
        self.assertEqual(json.loads(self.board.board_file.read_text())["accepted_count"], 1)
        self.assert_published_once()

    def test_confirmed_publication_requires_its_exact_head(self):
        self.assertTrue(self.publish()["accepted"])
        self.file.write_text("value = 3\n")
        self.git("commit", "-qa", "--amend", "--no-edit")  # Same parent and marker, different commit.
        head = self.git("rev-parse", "HEAD")
        with self.assertRaisesRegex(RuntimeError, "HEAD"):
            self.restart()
        self.assertFalse(self.journal.exists())
        self.assertEqual(self.git("rev-parse", "HEAD"), head)

    def test_foreign_head_is_neither_accepted_nor_reset(self):
        self.crash_at_git(False)
        self.git("commit", "-qm", "unrelated")
        head = self.git("rev-parse", "HEAD")
        with self.assertRaisesRegex(RuntimeError, "HEAD"):
            self.restart()
        self.assertEqual(self.git("rev-parse", "HEAD"), head)

    def test_missing_ack_rolls_back_and_remains_rejected(self):
        original = self.e._send_hook_cmd
        self.e._send_hook_cmd = lambda cmd, **kw: ((False, {"error": "lost ack"})
                                                  if cmd["action"] == "commit" else original(cmd, **kw))
        with patch("redrsi_serve.engine._http_json", return_value={}):
            result = self.publish()
        self.assertEqual(result["measurement_terminal"], "commit_failed")
        rec = self.scheduler._record_candidate_result(self.req, result, result["gpu_eval_sec"])
        self.assertFalse(rec.accepted)
        self.assert_old()
        self.assertEqual(len(self.restart().rejected_ledger), 1)


class FullLedgerTests(unittest.TestCase):
    """The persisted display window must not truncate the decision history."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.board = self.create()
        self.board.set_baseline("parent", 100, 1000, {}, {})
        self.journal = self.root / "attempts.jsonl"

    def create(self):
        return SharedOptimizationBoard(self.root, "model", "cpu", 1, max_consecutive_no_gain=0)

    def resume(self):
        board = self.create()
        self.assertTrue(board.restore_from_existing())
        return board

    def req(self, i):
        return PatchRequest(str(i), "a", "schedule", "slot", "test", launch_updates={"value": i})

    def reject(self, i, mode="precheck_reject", reason="no gain"):
        return self.board.record_attempt(self.req(i), accepted=False, apply_mode=mode, reject_reason=reason)

    def test_restores_full_history_but_only_renders_last_30(self):
        for i in range(40):
            self.reject(i)
        b = self.resume()
        self.assertEqual(b.rejected_ledger, self.board.rejected_ledger)
        self.assertEqual(len(b.full_dict()["rejected_recent"]), 30)
        self.assertIsNotNone(b.check_duplicate(replace(self.req(0), req_id="retry")))
        self.assertEqual(b.agent_live["a"]["submissions"], 40)
        self.assertEqual(b.record_attempt(self.req(40), accepted=False, apply_mode="precheck_reject").seq_id, 41)

    def test_transient_classification_matches_live_board(self):
        for i, reason in enumerate(("unrecognized arguments: ----", "Connection refused", "timed out",
                                    "Cold-restart rate gate", "Scheduler error:", "System stopped:")):
            self.reject(i, reason=reason)
        self.reject(6, "compile_reject", "test timed out")
        self.reject(7, "runtime_error", "Connection refused")
        b = self.resume()
        for i in range(8):
            with self.subTest(i=i):
                self.assertEqual(b.check_duplicate(self.req(i)), self.board.check_duplicate(self.req(i)))
        self.assertEqual(b.consecutive_gpu_no_gain, 2)

    def test_repeated_terminal_is_idempotent_after_restart_with_and_without_an_attempt(self):
        self.board.observe_candidate("detached", "interrupted")
        self.reject(1)
        b = self.resume()
        b.observe_candidate("1", "runtime_failed")
        b.observe_candidate("detached", "submission_failed")
        self.assertEqual(b._observations["candidate_terminals"], {"interrupted": 1, "precheck_rejected": 1})

    def test_durable_attempt_after_last_snapshot_is_folded_exactly_once(self):
        self.reject(0)
        with patch.object(self.board, "_persist_unlocked", side_effect=OSError("interrupted snapshot")):
            with self.assertRaises(OSError):
                self.reject(1, "compile_reject")
        for _ in range(2):
            b = self.resume()
            self.assertEqual(b.rejected_ledger, self.board.rejected_ledger)
            self.assertEqual(b.agent_live["a"]["submissions"], 2)
            self.assertEqual(b.consecutive_gpu_no_gain, 1)
            self.assertEqual(b._observations["candidate_terminals"], {"precheck_rejected": 1, "compile_failed": 1})

    def test_unknown_torn_row_is_not_discarded(self):
        self.reject(0)
        with self.journal.open("ab") as f:
            f.write(b'{"attempt": {"seq_id": 2, "req_id": "unrelated"')
        before = self.journal.read_bytes()
        with self.assertRaises(ValueError):
            self.resume()
        self.assertEqual(self.journal.read_bytes(), before)

    def test_conflicting_sequence_fails_closed_without_overwriting_history(self):
        self.reject(1)
        row = json.loads(self.journal.read_text())
        row["attempt"]["req_id"] = "other"
        with self.journal.open("a") as f:
            f.write(json.dumps(row) + "\n")
        before = self.board.board_file.read_bytes()
        with self.assertRaisesRegex(ValueError, "sequence"):
            self.resume()
        self.assertEqual(before, self.board.board_file.read_bytes())


class ResumeConsistencyTests(unittest.TestCase):
    """Resume the real board, controller, workspace and frozen pack without workers."""

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.pack = root / "reference_pack.json"
        self.file = root / "search_protocol.json"
        self.engine = e = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.run_dir, e.model_path, e.engine_dir = root, root / "model", root / "engine"
        e.model_path.mkdir()
        (e.engine_dir / ".git").mkdir(parents=True)
        e.engine_kind = e._explicit_engine_kind = "sglang"
        e.minimal_baseline = e.weight_resident_only = False
        e.gpu_name, e.total_accelerators, e.topology_summary = "cpu", 1, "1x cpu"
        e.accelerator_profile, e.slo_contract = {}, {"workload_mode": "online"}
        e.accepted_runtime_launch, e.accepted_runtime_capabilities, e.baseline_startup_sec = {}, {}, 0
        e.speed_requests = e.speed_concurrency = e.speed_input_len = e.speed_output_len = 1
        e.golden_acc_inputs, e.golden_acc_tokens, e.golden_acc_bytes = [([1], 1)], [[2]], b"ok"
        e.golden_first_lps, e.golden_tf_lps = [-.1], []
        e.golden_speed_inputs, e.golden_probe_inputs = [[1]], [[2]]
        e.tol_mean_p_diff, e.tol_p95_p_diff, e.tol_w_kl = .025, .095, .025
        e.current_git_head = Mock(return_value="base")
        self.protocol = {
            "search_started_ts": 100, "search_budget_minutes": 1,
            "reference_pack_sha256": save_pack(e, self.pack),
            "agent_mode": "parallel", "engine_internal_only": False,
            "workload": e.slo_contract, "baseline_commit": "base", "extra": "retain",
        }
        self.file.write_text(json.dumps(self.protocol))
        e.current_git_head.return_value = "winner"
        e.reference_pack_sha256, e.best_wave_ms = "", 0
        e._build_default_launch_cfg = Mock(return_value={"restored_deleted_key": 1})
        e._run_golden_accuracy = Mock(return_value=(True, "ok", [], b""))
        e._tokenize_golden_texts_via_server = Mock(side_effect=AssertionError("recalibrating candidate"))
        e._run_probe_once = Mock(return_value={"latency_ms": 12})
        for name in ("_install_hot_hook_shim", "extract_cli_schema", "_start_async_checkpoint_page_cache_prewarm",
                     "_build_deterministic_inputs", "start_or_restart_server", "refresh_accepted_runtime_launch",
                     "collect_fast_profile_detailed", "request_stop", "stop_server"):
            setattr(e, name, Mock(return_value={}))
        board = SharedOptimizationBoard(root, "model", "cpu", 1)
        board.set_baseline("base", 100, 10, {"size": 1}, {}, probe_ms=20)
        board.record_attempt(PatchRequest("id", "a", "kernel", "layer", "test"), accepted=True,
                             apply_mode="hot", git_commit="winner", after_ms=90, after_tok_s=11,
                             updated_launch={"size": 2}, eval_telemetry={"best_wave_ms": 42, "wave_ms": 39})
        (e.engine_dir / "orsi_accepted_launch.json").write_text('{"size":2}')
        self.clock = Mock()
        self.clock.time.return_value, self.clock.monotonic.return_value = 150, 50
        self.clock.sleep.side_effect = AssertionError("budget not enforced")
        self.scheduler, self.team = Mock(), Mock()
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.multiple(run, time=self.clock, signal=Mock(),
            _update_latest_symlink=Mock(), enable_child_subreaper=Mock(), reap_zombie_children=Mock(),
            load_dotenv_if_present=Mock(), OpenAICompatibleLLMClient=Mock(), RoleSkillsAndKnowledgeBase=Mock(),
            ResidentSGLangEngine=Mock(return_value=e), CentralGPUScheduler=self.scheduler,
            AgentTeamManager=self.team, initialize_with_recovery=Mock(side_effect=AssertionError("new baseline"))))
        stack.enter_context(patch.object(run, "open", lambda *_: (root / "lock").open("a+"), create=True))
        stack.enter_context(patch("redrsi_serve.deliverable.export_out_of_the_box_deliverable"))
        self.patch_source = Mock(return_value={})
        self.git = Mock(return_value=Mock(returncode=0, stdout=""))
        stack.enter_context(patch.multiple("redrsi_serve.runtime.workspace", subprocess=Mock(run=self.git),
            patch_sglang_source_for_hot_reload=self.patch_source, apply_base_engine_optimizations=self.patch_source,
            introspect_model_and_engine=Mock(return_value={})))

    def resume(self, *flags, explicit_pack=True, stop=True):
        argv = ["start", "--model", str(self.engine.model_path), "--resume-dir", str(self.root), *flags]
        if explicit_pack:
            argv.extend(["--reference-pack", str(self.pack)])
        args = run._build_parser().parse_args(argv)
        self.engine.reference_pack = args.reference_pack
        if stop:
            self.team.return_value.start_initial_team.side_effect = lambda: self.team.call_args.kwargs["board"].request_manual_stop()
        return run._run_controller_foreground(args, self.root)

    def test_implicit_pack_is_verified_without_recording(self):
        original = self.pack.read_bytes()
        self.resume(explicit_pack=False)
        self.engine._run_golden_accuracy.assert_called_once_with(record_reference=False, allow_bf16_ulp=True)
        self.assertEqual(self.pack.read_bytes(), original)
        self.assertEqual(self.engine.reference_pack_sha256, self.protocol["reference_pack_sha256"])

    def test_different_self_consistent_pack_rejected_before_start(self):
        self.engine.tol_w_kl = 1
        self.pack = self.root / "other.json"
        save_pack(self.engine, self.pack)
        with self.assertRaisesRegex(ValueError, "reference|Reference"):
            self.resume()
        self.engine.start_or_restart_server.assert_not_called()

    def test_missing_pack_cannot_trigger_calibration(self):
        self.pack.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.resume(explicit_pack=False)
        self.engine.start_or_restart_server.assert_not_called()

    def test_head_drift_rejected_before_setup(self):
        self.engine.current_git_head.return_value = "unrelated"
        with self.assertRaisesRegex(ValueError, "HEAD|commit"):
            self.resume()
        self.patch_source.assert_not_called()
        self.engine.start_or_restart_server.assert_not_called()

    def test_uncommitted_candidate_cannot_run_as_winner(self):
        self.git.return_value.returncode = 1
        with self.assertRaisesRegex(ValueError, "uncommitted|dirty"):
            self.resume()
        self.engine.start_or_restart_server.assert_not_called()

    def test_resume_replays_exact_launch_and_screen_without_preparation_patches(self):
        self.resume()
        self.patch_source.assert_not_called()
        self.assertEqual(self.engine.launch_cfg, {"size": 2})
        self.assertEqual((self.engine.best_probe_ms, self.engine.best_wave_ms), (20, 39))

    def test_protocol_identity_mismatch_fails_closed(self):
        for key, bad in (("baseline_commit", "different"), ("agent_mode", "direct"), ("workload", {})):
            with self.subTest(key=key):
                self.file.write_text(json.dumps({**self.protocol, key: bad}))
                with self.assertRaisesRegex(ValueError, key):
                    self.resume()
                self.engine.start_or_restart_server.assert_not_called()

    def test_missing_search_protocol_cannot_restart_budget(self):
        self.file.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.resume()
        self.assertFalse(self.file.exists())

    def test_changed_topology_cannot_replace_the_saved_target(self):
        self.engine.total_accelerators = 2
        self.engine.topology_summary = "2x cpu"
        with self.assertRaisesRegex(ValueError, "topology"):
            self.resume()
        self.engine.start_or_restart_server.assert_not_called()
        self.assertEqual(json.loads((self.root / "shared_board.json").read_text())["tp_size"], 1)

    def test_cannot_silently_change_the_recorded_gate_on_resume(self):
        self.file.write_text(json.dumps({**self.protocol, "min_gain_pct": 0.35}))
        with self.assertRaisesRegex(ValueError, "min_gain_pct"):
            self.resume("--min-gain-pct", "0")
        self.engine.start_or_restart_server.assert_not_called()

    def test_stored_workflow_survives_first_team_start(self):
        previous = WorkflowAndFleetEvolver(self.root)
        previous.record_preflight_block("a", "kernel", "SyntaxError")
        self.resume()
        resumed = self.team.call_args.kwargs["evolver"]
        self.assertEqual(resumed.summary_dict(), previous.summary_dict())
        self.assertEqual(resumed.agent_stats, previous.agent_stats)

    def test_exhausted_budget_never_starts_another_search(self):
        self.clock.time.return_value = 161
        self.resume()
        self.scheduler.return_value.start.assert_not_called()
        self.assertEqual(json.loads(self.file.read_text()), self.protocol)

    def test_deadline_counts_downtime_and_preserves_protocol(self):
        def advance():
            self.clock.monotonic.return_value = 61
        self.team.return_value.start_initial_team.side_effect = advance
        self.resume(stop=False)
        self.assertEqual(json.loads(self.file.read_text()), self.protocol)

    def test_explicit_extension_keeps_the_original_start(self):
        self.clock.time.return_value = 161
        self.resume("--max-minutes", "2")
        self.scheduler.return_value.start.assert_called_once()
        self.assertEqual(json.loads(self.file.read_text()), {**self.protocol, "search_budget_minutes": 2})

    def test_saved_external_path_can_be_reused_without_overwriting_it(self):
        external = self.root / "common.json"
        self.pack.rename(external)
        self.file.write_text(json.dumps({**self.protocol, "reference_pack_path": str(external)}))
        self.resume(explicit_pack=False)
        self.assertEqual(self.engine.reference_pack_sha256, self.protocol["reference_pack_sha256"])
        self.assertFalse(self.pack.exists())

    def test_no_probe_measurement_is_introduced_on_resume(self):
        path = self.root / "shared_board.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "best_probe_ms": 0}))
        self.resume()
        self.engine._run_probe_once.assert_not_called()

    def test_snapshot_cannot_override_published_launch(self):
        (self.engine.engine_dir / "orsi_accepted_launch.json").write_text('{"size":999}')
        with self.assertRaisesRegex(ValueError, "launch"):
            self.resume()
        self.engine.start_or_restart_server.assert_not_called()

    def test_online_extension_remains_relative_to_original_start(self):
        def extend():
            self.clock.monotonic.return_value = 61
            self.file.write_text(json.dumps({**self.protocol, "search_budget_minutes": 2}))
        def advance(_):
            self.clock.monotonic.return_value = 121
            self.clock.sleep.side_effect = AssertionError("extension reset the start time")
        self.clock.sleep.side_effect = advance
        self.team.return_value.start_initial_team.side_effect = extend
        self.resume(stop=False)
        self.clock.sleep.assert_called_once()

    def test_missing_board_cannot_fall_back_to_fresh_bootstrap(self):
        (self.root / "shared_board.json").unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.resume(explicit_pack=False)
        run.initialize_with_recovery.assert_not_called()

    def test_broken_workflow_state_is_not_replaced_with_generation_one(self):
        (self.root / "workflow_evolution_state.json").write_text('{"generation": 3}')
        with self.assertRaisesRegex(ValueError, "workflow"):
            self.resume()
        self.engine.start_or_restart_server.assert_not_called()

    def test_missing_generation_cannot_reset_persisted_workflow(self):
        board = SharedOptimizationBoard(self.root, "model", "cpu", 1)
        board.restore_from_existing()
        board.workflow_evolution = {"generation": 3}
        board.finalize_shutdown()
        with self.assertRaisesRegex(ValueError, "workflow"):
            self.resume()
        self.engine.start_or_restart_server.assert_not_called()

    def test_bootstrap_only_without_any_search_can_start_once(self):
        self.file.unlink()
        (self.root / "attempts.jsonl").unlink()
        (self.engine.engine_dir / "orsi_accepted_launch.json").unlink()
        board = SharedOptimizationBoard(self.root, "model", "cpu", 1)
        board.set_baseline("base", 100, 10, {"size": 1}, {}, probe_ms=20)
        self.engine.current_git_head.return_value = "base"
        (self.root / "baseline_initialization.json").write_text(json.dumps({
            "commit": "base", "slo_contract": self.engine.slo_contract, "golden_sha256": "2689367b205c16ce",
        }))
        (self.root / "baseline_measurements.json").write_text(json.dumps({
            "wave_1": {"latency_ms": 40}, "wave_2": {"latency_ms": 44},
        }))
        self.resume("--max-minutes", "3", explicit_pack=False)
        self.assertEqual(self.engine.best_wave_ms, 42)
        self.assertEqual(json.loads(self.file.read_text())["search_started_ts"], 150)
        self.scheduler.return_value.start.assert_called_once()
