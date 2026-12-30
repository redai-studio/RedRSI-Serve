"""CPU checks of candidate outcomes, device time and convergence."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from redrsi_serve.board import CudaExtensionSpec, PatchRequest, SharedOptimizationBoard
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler
from tests._support import fast_scheduler, make_board


def request(name, **kwargs):
    return PatchRequest(str(name), "agent", "schedule", "launch", "example", **kwargs)


class _MeasurementCase(unittest.TestCase):
    def setUp(self):
        self.board = make_board(self, max_consecutive_no_gain=2)
        self.root = self.board.run_dir
        self.board.set_baseline("base", 100, 1000, {}, {})

    def make_scheduler(self, engine, **kwargs):
        scheduler = fast_scheduler(CentralGPUScheduler(engine, self.board, **kwargs))
        self.addCleanup(scheduler.stop, True)
        return scheduler

    def submit_launch(self, scheduler, name):
        req = request(name, launch_updates={"chunked_prefill_size": 4096})
        scheduler.start()
        try:
            return scheduler.submit(req).result(timeout=3)
        finally:
            scheduler.stop(wait=True)


class MeasurementLifecycleTests(_MeasurementCase):
    def metrics(self):
        return json.loads(self.board.board_file.read_text())["micro_metrics"]

    def test_cpu_and_gpu_outcomes_do_not_redefine_legacy_stopping(self):
        for name in ("precheck_reject", "compile_reject", "runtime_error"):
            self.board.record_attempt(request(name), accepted=False, apply_mode=name)
        old = self.board.full_dict()
        self.assertEqual((old["rejected_count"], old["consecutive_gpu_no_gain"]), (3, 2))
        self.assertEqual(old["status"], "stopped_converged")
        self.assertNotIn("micro_metrics", old)
        self.assertNotIn("micro_metrics", self.board.snapshot_for_agent("schedule"))
        self.assertEqual(self.metrics()["candidate_terminals"], {
            "precheck_rejected": 1, "compile_failed": 1, "runtime_failed": 1,
        })

    def test_resume_is_independent_of_recent_rejection_window(self):
        for i in range(32):
            self.board.record_attempt(request(str(i)), accepted=False, apply_mode="precheck_reject")
        resumed = SharedOptimizationBoard(self.root, "model", "cpu", 1)
        self.assertTrue(resumed.restore_from_existing())
        self.assertEqual(resumed.full_dict()["rejected_count"], 30)
        self.assertEqual(self.metrics()["candidate_terminals"], {"precheck_rejected": 32})

    def test_cancelled_and_compiler_exception_never_become_gate_rejects(self):
        engine = SimpleNamespace(engine_dir=self.root, precompile_cuda_extension_on_cpu=Mock(side_effect=TimeoutError))
        scheduler = self.make_scheduler(engine)
        with patch("redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene", return_value=(True, "", {})):
            with self.assertRaises(TimeoutError):
                scheduler.submit(request("ext", cuda_extension=CudaExtensionSpec("test", ""))).result(3)
        scheduler.stop(wait=True)
        self.assertTrue(scheduler.submit(request("late")).cancelled())
        self.board.finalize_shutdown()
        self.assertEqual(self.metrics()["candidate_terminals"], {"compile_failed": 1, "interrupted": 1})
        self.assertEqual(self.board.full_dict()["rejected_count"], 0)

    def test_diagnostics_are_not_candidates(self):
        self.board.update_agent_status("agent", "schedule", "2/6_investigate_s1")
        self.board.update_agent_status("agent", "schedule", "2/6_investigate_s2")
        engine = SimpleNamespace(run_operator_probe=lambda spec: {"ok": True})
        scheduler = self.make_scheduler(engine)
        scheduler.start()
        spec = {"reference_module": "torch.nn.functional", "reference_symbol": "silu",
                "candidate_source": "def candidate(x): return reference(x)",
                "arguments": [{"tensor": {"shape": [2], "dtype": "float16"}}]}
        try:
            self.assertTrue(scheduler.submit_probe("agent", "schedule", spec).result(3)["ok"])
        finally:
            scheduler.stop(wait=True)
        self.board.finalize_shutdown()
        self.assertEqual(self.metrics()["investigations"]["started"], 1)
        self.assertEqual(self.metrics()["operator_probes"], {"completed": 1})
        self.assertFalse(self.board.accepted_ledger or self.board.rejected_ledger)

    def test_full_batch_slo_failure_round_trip_does_not_enter_feedback(self):
        engine = self.engine()
        engine._run_speed_once.return_value["error_rate"] = 1
        scheduler = self.make_scheduler(engine)
        with patch("redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene",
                   return_value=(True, "", {})):
            record = self.submit_launch(scheduler, "slo")
        self.assertIsNone(record.after_ms)
        self.assertNotIn("measurement_terminal", record.eval_telemetry)
        self.assertEqual(self.metrics()["candidate_terminals"], {"full_slo_rejected": 1})
        entry = json.loads((self.root / "attempts.jsonl").read_text())
        self.assertEqual(entry["measurement_terminal"], "full_slo_rejected")
        self.assertEqual(self.board.full_dict()["rejected_count"], 1)

    def engine(self):
        engine = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        engine.engine_dir = engine.run_dir = self.root
        engine.launch_cfg, engine.prefill_overrides, engine.decode_overrides, engine.env_overrides = {}, {}, {}, {}
        engine._hook_supported, engine._server_dirty, engine.decode_host = True, False, ""
        engine.model_introspection = {}
        engine.build_env = dict
        engine.accepted_runtime_launch = {}
        engine.best_probe_ms, engine.slo_contract = 50, {"max_error_rate": 0}
        engine.current_git_head = lambda: "base"
        engine._git_commit_accepted = Mock(return_value="commit")
        engine._send_hook_cmd = lambda *a, **kw: (True, {})
        engine._run_golden_accuracy = Mock(return_value=(True, "ok", [], b""))
        engine._run_probe_once = Mock(return_value={"latency_ms": 50, "output_tok_s": 2, "error_rate": 0})
        engine._run_speed_once = Mock(return_value={"latency_ms": 99.6, "output_tok_s": 1004, "error_rate": 0})
        engine.failure_diagnostics = lambda: {}
        engine.proc = None
        return engine

    def test_gate_outcomes_depend_on_actual_exit_not_error_text_or_after_ms(self):
        for expected in ("accuracy_rejected", "fast_probe_rejected", "wave_rejected", "full_slo_rejected",
                         "performance_rejected", "accepted", "interrupted", "commit_failed"):
            with self.subTest(expected=expected):
                e = self.engine()
                if expected == "accuracy_rejected":
                    e._run_golden_accuracy.return_value = False, "any text", [], b""
                if expected == "fast_probe_rejected":
                    e._run_probe_once.return_value["error_rate"] = 1
                if expected == "wave_rejected":
                    e.best_wave_ms, e.golden_speed_inputs = 50, [1]
                    e._run_matched_wave_screen = lambda: {"error_rate": 0, "latency_ms": 55}
                if expected == "full_slo_rejected":
                    e._run_speed_once.return_value["error_rate"] = 1
                if expected == "performance_rejected":
                    e._run_speed_once.return_value["latency_ms"] = 99.7
                if expected == "interrupted":
                    e._run_probe_once.side_effect = InterruptedError()
                if expected == "commit_failed":
                    e._git_commit_accepted.side_effect = RuntimeError("commit unavailable")
                result = e.apply_verify_and_commit_or_revert(request(expected), {}, 100)
                self.assertEqual(result["accepted"], expected == "accepted", result)
                if expected != "accepted":
                    self.assertEqual(result["measurement_terminal"], expected, result)
                self.assertNotIn("measurement_terminal", result["eval_telemetry"])
                self.assertEqual(e._run_speed_once.call_count, int(expected in {
                    "full_slo_rejected", "performance_rejected", "accepted", "commit_failed"}))
