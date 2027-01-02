"""Shared single-slot transaction fixtures."""

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.governance import FileEdit, PatchRequest
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler

from tests._support import init_git, use_toolchain_git


class VerifyPublishSplitTests(unittest.TestCase):
    """A real Git checkout and a resident engine with simulated device calls."""

    def setUp(self, *, source=b"value = 1\r\n", metadata=b'{"size":1}\n', engine_dir="."):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.root = self.run_dir / engine_dir
        self.root.mkdir(exist_ok=True)
        self.file = self.root / "layer.py"
        self.file.write_bytes(source)
        self.metadata = self.root / "orsi_accepted_launch.json"
        if metadata is not None:
            self.metadata.write_bytes(metadata)
        use_toolchain_git(self)
        self.parent = init_git(self.root, "original")
        self.events = []
        self.req = PatchRequest("id", "agent", "kernel", "layer", "proposal",
                                edits=[FileEdit("layer.py", "", "value = 1", "value = 2")],
                                launch_updates={"max_prefill_tokens": 2048})
        self.sources = {"layer.py": "value = 2\n"}
        self.e = self.engine()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def engine(self):
        e = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.engine_dir, e.run_dir = self.root, self.run_dir
        e.engine_kind, e.python_bin = "sglang", sys.executable
        e.build_env = os.environ.copy
        e.launch_cfg, e.env_overrides = {"max_prefill_tokens": 1024}, {"FLAG": "a"}
        e.prefill_overrides, e.decode_overrides = {"p": 1}, {"d": 2}
        e._hook_supported, e._server_dirty, e.decode_host = True, False, ""
        e.proc, e.port = SimpleNamespace(poll=lambda: None), 123
        e.device_timeline = Mock(span=Mock(side_effect=lambda _: contextlib.nullcontext()))
        e.slo_contract, e.best_probe_ms, e.best_wave_ms = {"max_error_rate": 0}, 55, 30
        e.golden_probe_inputs, e.golden_speed_inputs = [[1]] * 4, [[2]] * 8
        e.requires_structural_reload = Mock(return_value=False)
        e._needs_decode_graph_recapture = Mock(return_value=False)
        e._run_golden_accuracy = Mock(return_value=(True, "ok", [], b""))
        e._run_speed_subset = Mock(return_value={})
        e._run_probe_once = Mock(return_value={"latency_ms": 41, "output_tok_s": 40, "error_rate": 0})
        e._run_matched_wave_screen = Mock(return_value={"latency_ms": 25, "error_rate": 0})
        e._run_speed_once = Mock(return_value={"latency_ms": 95, "output_tok_s": 120, "error_rate": 0})
        e._send_hook_cmd = self.control
        e.refresh_accepted_runtime_launch = Mock()
        e.failure_diagnostics = dict
        return e

    def control(self, cmd, **kw):
        self.events.append(cmd["action"])
        if cmd["action"] == "commit":
            self.assertNotEqual(self.git("rev-parse", "HEAD"), self.parent)
        return True, {"call_counts": {"layer": 1}}

    def assert_restored(self):
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)
        self.assertEqual(self.file.read_bytes(), b"value = 1\r\n")
        self.assertEqual(self.metadata.read_bytes(), b'{"size":1}\n')
        self.assertFalse((self.root / "orsi_accepted_stage_overrides.json").exists())
        self.assertEqual(self.e.launch_cfg, {"max_prefill_tokens": 1024})
        self.assertEqual(self.e.env_overrides, {"FLAG": "a"})
        self.assertEqual((self.e.prefill_overrides, self.e.decode_overrides), ({"p": 1}, {"d": 2}))
        self.assertEqual((self.e.best_probe_ms, self.e.best_wave_ms), (55, 30))
        self.e.refresh_accepted_runtime_launch.assert_not_called()


class PowerLoss(BaseException):
    """Bypass normal exception rollback, as a terminated controller would."""


class PublicationRecoveryTests(VerifyPublishSplitTests):
    """Publish a candidate in an engine subtree with a separate board and journal."""

    def setUp(self):
        super().setUp(metadata=None, engine_dir="engine")
        self.board = self.new_board()
        self.board.set_baseline(self.e.current_git_head(), 100, 110, self.e.launch_cfg, {}, probe_ms=55)
        self.scheduler = CentralGPUScheduler(self.e, self.board)
        self.addCleanup(self.scheduler.stop)
        self.journal = self.run_dir / "attempts.jsonl"
        self.pending = self.run_dir / "pending_publication.json"
        self.fingerprint = self.board.execution_key(self.req)

    def new_board(self):
        return SharedOptimizationBoard(self.run_dir, "model", "gpu", 1)

    def publish(self):
        return self.e.apply_verify_and_commit_or_revert(self.req, self.sources, 100)

    def restart(self):
        board = self.new_board()
        self.assertTrue(board.restore_from_existing())
        return board

    def assert_old(self):
        for _ in range(2):
            board = self.restart()
            self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)
            self.assertEqual(self.git("diff", "--cached", "--name-only"), "")
            self.assertEqual(self.file.read_bytes(), b"value = 1\r\n")
            self.assertFalse((self.root / "orsi_accepted_launch.json").exists())
            self.assertFalse((self.root / "orsi_accepted_stage_overrides.json").exists())
            self.assertFalse(board.accepted_ledger)
            self.assertEqual(board.current_commit, self.e.current_git_head())
            self.assertEqual(board.current_best_tok_s, 110)
            self.assertFalse(self.pending.exists())

    def assert_published_once(self):
        head = self.e.current_git_head()
        for _ in range(2):
            board = self.restart()
            self.assertEqual(board.current_commit, head)
            self.assertEqual(board.current_launch, {"max_prefill_tokens": 2048})
            self.assertEqual((board.current_best_ms, board.current_best_tok_s, board.best_probe_ms), (95, 120, 41))
            self.assertEqual(len(board.accepted_ledger), 1)
            rec = board.accepted_ledger[0]
            self.assertEqual((rec.req_id, rec.git_commit, rec.fingerprint), ("id", head, self.fingerprint))
            self.assertEqual((rec.before_tok_s, rec.after_tok_s), (110, 120))
            self.assertEqual(board.agent_live["agent"]["accepts"], 1)
            self.assertFalse(board.rejected_ledger)
            rows = [json.loads(line) for line in self.journal.read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["attempt"], vars(rec))
            self.assertEqual(rows[0]["measurement_terminal"], "accepted")
            self.assertEqual(board._observations["candidate_terminals"], {"accepted": 1})
            self.assertFalse(self.pending.exists())

    def crash_at_git(self, after):
        run = subprocess.run

        def cut(command, *args, **kwargs):
            if command[:2] == ["git", "commit"]:
                if after:
                    run(command, *args, **kwargs)
                raise PowerLoss
            return run(command, *args, **kwargs)

        with patch("subprocess.run", side_effect=cut), self.assertRaises(PowerLoss):
            self.publish()
        self.assertNotIn("commit", self.events)
