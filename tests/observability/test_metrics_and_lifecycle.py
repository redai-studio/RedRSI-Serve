"""CPU checks of candidate outcomes, device time and convergence."""

import json
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from redrsi_serve import device_observer
from redrsi_serve.board import CudaExtensionSpec, PatchRequest, SharedOptimizationBoard, compare_reports
from redrsi_serve.device_observer import DeviceTimeline, runtime_span, timed_cleanup
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.nested_workflow import ParallelNestedWorkflowRunner, ThreadSafeTaskNotes
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler
from redrsi_serve.runtime.workspace import EngineWorkspaceMixin
from redrsi_serve.workflow_evolution import WorkflowAndFleetEvolver
from tests._support import fast_scheduler, make_board, temp_dir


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

    def test_cpu_and_runtime_failures_preserve_ledger_without_triggering_convergence(self):
        for name in ("precheck_reject", "compile_reject", "runtime_error"):
            self.board.record_attempt(request(name), accepted=False, apply_mode=name)
        old = self.board.full_dict()
        self.assertEqual((old["rejected_count"], old["consecutive_gpu_no_gain"]), (3, 0))
        self.assertEqual(old["status"], "running")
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
        self.assertEqual(resumed.full_dict()["rejected_count"], 32)
        self.assertEqual(len(resumed.full_dict()["rejected_recent"]), 30)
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

    def test_dispatch_finishing_during_shutdown_still_records_service_time(self):
        engine = self.engine()
        scheduler = self.make_scheduler(engine)

        def final_batch():
            scheduler.stop(wait=False)
            return {"latency_ms": 99.7, "output_tok_s": 1003, "error_rate": 0}

        engine._run_speed_once.side_effect = final_batch
        with patch("redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene",
                   return_value=(True, "", {})):
            rec = self.submit_launch(scheduler, "last")
        self.assertEqual(rec.after_ms, 99.7)
        events = map(json.loads, (self.root / "scheduler_events.jsonl").read_text().splitlines())
        dispatch = [e for e in events if e.get("req_id") == "last" and e["event"] != "enqueued"]
        self.assertEqual([e["event"] for e in dispatch], ["started", "finished"])
        self.assertGreater(dispatch[-1]["service_sec"], 0)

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


class GPUAndGateTests(unittest.TestCase):
    """Deterministic accounting checks. No device, network or wall-clock sleeps."""

    def setUp(self):
        self.root = temp_dir(self)
        self.t = 0.0
        clock = patch.object(device_observer, "time", SimpleNamespace(monotonic=lambda: self.t))
        clock.start()
        self.addCleanup(clock.stop)

    def board(self, cards=8):
        return SharedOptimizationBoard(self.root, "fixture", "cpu", cards)

    def read(self):
        return json.loads((self.root / "shared_board.json").read_text())

    def test_exclusive_partition_and_measured_control_overhead(self):
        board = self.board()
        self.t = 1
        board.set_baseline("base", 100, 1000, {}, {})
        self.t = 1.25
        board.set_gpu_lock_state(True, holder="a", stage="hot_apply")
        self.t = 3
        board.set_gpu_lock_state(True, holder="a", stage="untimed_warmup")
        board.observe_counts("scheduler", cpu_compile_sec=40)  # overlaps, no claim on the device
        self.t = 4
        board.set_gpu_lock_state(True, holder="a", stage="full_benchmark")
        with board.device_timeline.span("formal_window"):
            self.t = 8
            board.update_scheduler_state({})
            self.assertEqual(self.read()["micro_metrics"]["gpu"]["card_sec"]["pending_measurement"], 32)
        self.t = 9
        board.set_gpu_lock_state(True, holder="a", stage="rollback")
        self.t = 10
        board.device_timeline.finish_candidate({"measurement_terminal": "performance_rejected"})
        self.t = 11
        board.set_gpu_lock_state(False)  # failure path need not provide add_busy_s
        self.t = 12
        board.finalize_shutdown()
        saved = self.read()
        gpu = saved["micro_metrics"]["gpu"]
        self.assertEqual(gpu["capacity_card_sec"], 96)
        self.assertEqual(sum(gpu["card_sec"].values()), 96)
        self.assertEqual(gpu["lock_card_sec"], 78)
        for key, expected in {"setup": 8, "idle": 10, "switch": 14, "warmup": 8,
                              "measurement": 32, "restore": 8, "control": 16, "compile": 0}.items():
            self.assertEqual(gpu["card_sec"][key], expected)
        self.assertEqual(gpu["phase_entries"]["hot_apply"], 1)
        self.assertEqual(gpu["phase_sec"]["rollback"], 1)
        self.assertTrue(saved["micro_gate"]["checks"]["card_time_conserved"])
        self.assertEqual(saved["micro_gate"]["lock_busy_pct"], saved["gpu_lock"]["gpu_busy_ratio_pct"])
        self.assertIsNone(saved["micro_gate"]["pool_allocation_pct"])
        self.assertIsNone(saved["micro_gate"]["hardware_busy_pct"])
        self.assertGreater(saved["micro_metrics"]["control"]["board_writes"], 0)
        self.assertNotIn("micro_gate", board.full_dict())
        self.t = 15
        self.assertEqual(board.device_timeline.snapshot(), gpu)

    def test_nested_cleanup_is_exclusive_even_when_restart_fails(self):
        clock = DeviceTimeline(2, threading.RLock())
        engine = SimpleNamespace(device_timeline=clock)

        @timed_cleanup
        def cleanup(_):
            self.t = 4
            raise OSError("teardown failed")

        with runtime_span(engine, "recover_accepted_service"):
            self.t = 1
            with self.assertRaises(OSError):
                cleanup(engine)
            self.t = 6
        gpu = clock.snapshot()
        self.assertEqual(gpu["card_sec"]["restore"], 6)
        self.assertEqual(gpu["card_sec"]["cleanup"], 6)
        self.assertEqual(gpu["phase_entries"]["recover_accepted_service"], 1)
        self.assertEqual(sum(gpu["card_sec"].values()), 12)

    def test_calibration_call_order_and_untimed_warmups_match_the_legacy_path(self):
        board = self.board()
        calls = []

        def step(name, result):
            def run(*args, **kwargs):
                calls.append(name)
                self.t += 1
                return result
            return run

        result = {"latency_ms": 120, "output_tok_s": 300.5, "e2e_p50_ms": 90, "error_rate": 0}
        engine = SimpleNamespace(
            device_timeline=board.device_timeline, run_dir=self.root, model_path=self.root,
            engine_kind="fixture", gpu_count=8, gpu_name="cpu", topology_summary="8x",
            accelerator_profile={}, model_introspection={}, launch_cfg={}, slo_contract={},
            golden_acc_bytes=b"", golden_probe_inputs=[[1]], golden_speed_inputs=[[1]],
            total_prefill_tokens=48, speed_requests=48, speed_concurrency=48, speed_output_len=1,
            prepare_workspace=step("prepare", {}), start_or_restart_server=step("load", None),
            _lock_verified_golden_reference=step("reference", None), refresh_accepted_runtime_launch=lambda: None,
            _run_speed_subset=step("warmup", result), _run_probe_once=step("probe", result),
            _run_speed_once=step("full", result), _run_matched_wave_screen=step("wave", result),
            collect_fast_profile_detailed=step("profile", {"hotspots": []}), current_git_head=lambda: "base",
        )
        with patch("redrsi_serve.engine.compute_roofline_bounds", return_value={}):
            info = EngineWorkspaceMixin.setup_workspace_and_start(engine)
        self.assertEqual(calls, ["prepare", "load", "reference", "warmup", "probe", "probe",
                                 "full", "wave", "wave", "full", "full", "profile"])
        self.assertEqual((info["baseline_ms"], info["baseline_tok_s"]), (120, 300.5))
        buckets = board.device_timeline.snapshot()["card_sec"]
        self.assertEqual((buckets["warmup"], buckets["calibration"], buckets["measurement"]), (16, 16, 0))
        self.assertEqual((buckets["screen"], buckets["profile"], sum(buckets.values())), (32, 8, 96))

    def test_full_slo_and_unfinished_windows_do_not_count_as_useful_work(self):
        clock = DeviceTimeline(8, threading.RLock())
        for valid in (False, False, True):
            with clock.span("formal_window"):
                self.t += 2
            clock.finish_candidate(valid)
        self.assertEqual(clock.snapshot()["card_sec"]["measurement"], 16)
        self.assertEqual(clock.snapshot()["card_sec"]["failed_measurement"], 32)

    def test_resume_excludes_downtime_and_does_not_assume_old_devices(self):
        board = self.board()
        board.set_baseline("base", 100, 1000, {}, {})
        self.t = 2
        board.set_gpu_lock_state(True, holder="a", stage="cold_restart")
        self.t = 5
        board.update_scheduler_state({})
        self.t = 205
        resumed = self.board(cards=2)
        self.assertTrue(resumed.restore_from_existing())
        self.t += 4
        resumed.finalize_shutdown()
        gpu = self.read()["micro_metrics"]["gpu"]
        self.assertEqual((gpu["capacity_card_sec"], gpu["wall_sec"]), (48, 9))
        self.assertEqual((gpu["card_sec"]["switch"], gpu["lock_card_sec"]), (24, 24))
        self.assertEqual(gpu["card_sec"]["idle"], 24)
        self.assertEqual(sum(gpu["card_sec"].values()), 48)

    def test_old_board_has_unknown_history_and_no_invented_measurements(self):
        self.board().board_file.write_text(json.dumps({"base_commit": "base", "wall_sec": 30, "tp_size": 8}))
        resumed = self.board(cards=2)
        resumed.restore_from_existing()
        self.t = 1
        resumed.finalize_shutdown()
        gpu = self.read()["micro_metrics"]["gpu"]
        self.assertEqual(gpu["card_sec"]["unknown"], 240)
        self.assertEqual(gpu["capacity_card_sec"], 242)
        self.assertEqual(gpu["card_sec"]["measurement"], 0)

    def test_missing_or_stale_sampling_does_not_use_mutex_as_hardware_utilization(self):
        board = self.board()
        p = self.root / "hardware_utilization.json"
        for age, devices, expected in [(0, [{"sm_util_pct": 0}], 0), (50, [{}], None), (0, [], None)]:
            p.write_text(json.dumps({"ts": time.time() - age, "mean_sm_util_pct": 0,
                                     "observer_sec": 0.42, "latest": {"devices": devices}}))
            board.set_gpu_lock_state(True, holder="a", stage="hot_apply")
            self.assertEqual(self.read()["micro_gate"]["hardware_busy_pct"], expected)
            self.assertEqual(self.read()["micro_gate"]["sampler_sec"], 0.42)

    def test_aggregate_gate_does_not_mix_probes_with_candidates_or_cost_coverage(self):
        board = self.board()
        board.observe_counts("scheduler", submissions=4, dispatched=3, queue_wait_sec=6)
        for i, outcome in enumerate(("compile_failed", "full_slo_rejected", "performance_rejected", "accepted")):
            board.observe_candidate(str(i), outcome)
        board.observe_counts("operator_probes", completed=10)
        board.observe_counts("llm", logical_calls=3, attempts=4, retries=1, responses=4,
                             succeeded=3, cached_input_tokens=17, cache_eligible_tokens=20,
                             cache_reported=2, cost_reported=1, cost_usd=0.07, concurrency_3=1)
        self.t = 3600
        board.finalize_shutdown()
        gate = self.read()["micro_gate"]
        self.assertEqual((gate["formal_trials"], gate["valid_trials_per_hour"], gate["accepted_per_hour"]), (3, 2, 1))
        self.assertEqual((gate["mean_queue_sec"], gate["valid_per_submission_pct"]), (2, 50))
        self.assertTrue(gate["checks"]["terminal_balance"])
        self.assertEqual((gate["cache_hit_pct"], gate["cache_coverage_pct"]), (85, 50))
        self.assertEqual(gate["llm_peak_concurrency"], 3)
        self.assertIsNone(gate["reported_usd_per_valid_trial"])

    def test_improvement_cannot_hide_a_regression_or_a_missing_signal(self):
        ref = {"valid_trials_per_hour": 8, "mean_queue_sec": 4, "cache_hit_pct": 80}
        trial = {"valid_trials_per_hour": 12, "mean_queue_sec": 5.1, "cache_hit_pct": None}
        limits = {"valid_trials_per_hour": ("higher", 0), "mean_queue_sec": ("lower", 1),
                  "cache_hit_pct": ("higher", 1)}
        result = compare_reports(ref, trial, limits)
        self.assertEqual(result, {"passed": False, "failed": ["mean_queue_sec"], "missing": ["cache_hit_pct"]})
        trial.update(mean_queue_sec=5, cache_hit_pct=79)
        self.assertTrue(compare_reports(ref, trial, limits)["passed"])
        trial["checks"] = {"terminal_balance": False}
        self.assertFalse(compare_reports(ref, trial, limits)["passed"])


class OutcomeClassificationTests(_MeasurementCase):
    """Only measured decisions may influence GPU rejection and stagnation counters."""

    def setUp(self):
        super().setUp()
        self.engine = SimpleNamespace(engine_kind="sglang", engine_dir=self.root, gpu_count=1,
                                      decode_host="", env_overrides={}, apply_verify_and_commit_or_revert=Mock(),
                                      precompile_cuda_extension_on_cpu=Mock(return_value=(False, "compiler diagnostic")))
        self.evolver = WorkflowAndFleetEvolver(self.root)
        self.scheduler = self.make_scheduler(self.engine, evolver=self.evolver)
        acl = patch("redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene", return_value=(True, "", {}))
        acl.start()
        self.addCleanup(acl.stop)

    def test_cpu_compiler_cannot_stop_a_run_without_dispatching_a_gpu_trial(self):
        for i in range(2):
            req = request(i, cuda_extension=CudaExtensionSpec("test", str(i)))
            self.assertEqual(self.scheduler.submit(req).result(3).apply_mode, "compile_reject")
        self.engine.apply_verify_and_commit_or_revert.assert_not_called()
        self.assertEqual(len(self.board.rejected_ledger), 2)
        self.assertFalse(self.board.should_stop()[0])
        self.assertEqual(self.board.agent_live["agent"].get("gpu_evals", 0), 0)

    def test_runtime_failure_must_not_teach_a_dead_symbol_or_trigger_retirement(self):
        self.engine.apply_verify_and_commit_or_revert.return_value = dict(
            accepted=False, apply_mode="hot_sched", measurement_terminal="runtime_failed",
            gpu_eval_sec=1, reject_reason="backend failure", eval_telemetry={"rebound_call_counts": {"target": 0}})
        rec = self.submit_launch(self.scheduler, 1)
        self.assertEqual(rec.reject_reason, "backend failure")
        self.assertFalse(self.evolver.dead_symbols)
        self.assertEqual(self.evolver.agent_stats.get("agent", {}).get("consecutive_rejects", 0), 0)
        self.assertEqual(self.board.agent_live["agent"].get("consecutive_rejects", 0), 0)

    def test_transport_failure_does_not_teach_a_source_deletion_rule(self):
        self.engine.apply_verify_and_commit_or_revert.return_value = dict(
            accepted=False, apply_mode="hot_code", measurement_terminal="apply_failed",
            reject_reason="Hot code swap failed: Missing rank receipts")
        before = list(self.evolver.evolved_guardrails)
        rec = self.submit_launch(self.scheduler, 1)
        self.assertIn("Missing rank receipts", rec.reject_reason)
        self.assertEqual(self.evolver.evolved_guardrails, before)

    def test_only_formal_performance_rejections_advance_convergence(self):
        for i, terminal in enumerate(("performance_rejected", "accuracy_rejected", "wave_rejected",
                                      "full_slo_rejected", "apply_failed", "commit_failed", "interrupted")):
            self.board.record_attempt(request(i), accepted=False, apply_mode="hot_code",
                                      measurement_terminal=terminal, gpu_eval_sec=1, reject_reason="same text")
        self.assertEqual(self.board.consecutive_gpu_no_gain, 1)
        self.assertEqual(self.board.agent_live["agent"]["gpu_evals"], 4)
        self.assertFalse(self.board.should_stop()[0])
        self.board.record_attempt(request(7), accepted=False, apply_mode="hot_code",
                                  measurement_terminal="performance_rejected", gpu_eval_sec=1)
        self.assertEqual(self.board.status, "stopped_converged")

    def test_replay_and_evolution_telemetry_count_verdicts_outside_the_display_window(self):
        for i, terminal in enumerate(("performance_rejected", "fast_probe_rejected", "runtime_failed")):
            self.board.record_attempt(request(i), accepted=False, apply_mode="hot_sched",
                                      measurement_terminal=terminal, gpu_eval_sec=0.01 if i == 1 else 5)
        for i in range(31):
            self.board.record_attempt(request(i + 3), accepted=False, apply_mode="compile_reject")
        self.scheduler.board = SharedOptimizationBoard(self.root, "model", "cpu", 1)
        self.assertTrue(self.scheduler.board.restore_from_existing())
        self.scheduler._append_evolution_telemetry_row()
        row = json.loads((self.root / "evolution_telemetry.jsonl").read_text())
        self.assertEqual((row["total_gpu_trials"], row["zero_gain_gpu_trials"], row["tier_counts"]["hot_fast"]),
                         (2, 1, 2))

    def test_compile_failure_does_not_advance_agent_stagnation_doctor(self):
        llm = Mock()
        llm.chat_json_with_stats.side_effect = [({"action": "insufficient_evidence"}, 0, 0),
                                                ({"summary": "analysis"}, 0, 0), ({"summary": "edit"}, 0, 0)]
        runner = ParallelNestedWorkflowRunner(
            agent_id="agent", role="schedule", mission="test", llm=llm, board=self.board,
            scheduler=self.scheduler, engine_dir=self.root,
            repo_root=Path(__file__).resolve().parents[2], task_notes=ThreadSafeTaskNotes(self.root))
        req = request(1, cuda_extension=CudaExtensionSpec("test", "x"))
        with patch.object(runner, "_get_or_refresh_digest", return_value={}), \
                patch.object(runner, "_parse_proposal_to_patch_request", return_value=(req, [])), \
                patch.object(runner, "_validate_candidate_on_cpu", return_value=(True, "")):
            runner.run_one_workflow_round(threading.Event())
        self.assertIn("compiler diagnostic", runner.last_feedback)
        self.assertEqual(runner.consecutive_gpu_non_adopt, 0)
