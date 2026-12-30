"""Benchmark receipts, accuracy evidence and performance decisions."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from redrsi_serve.agent_session_bench import session_score
from redrsi_serve.async_benchmark import summarize_batch
from redrsi_serve.board import PatchRequest, SharedOptimizationBoard
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.governance.benchmark import FullBatchBenchmark, Trial
from redrsi_serve.governance.contracts import MeasurementReceipt, thaw
from redrsi_serve.governance.gate import Gate, fallback_verdict, teacher_forced_verdict
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler
from redrsi_serve.runtime.evaluation import evaluate, evaluate_full_batch
from redrsi_serve.runtime.workspace import EngineWorkspaceMixin
from tests._support import make_board, temp_dir


def _engine(kind, port):
    engine = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
    engine.engine_kind, engine.model_path, engine.port, engine.launch_cfg = kind, "model", port, {}
    engine._flush_cache = Mock()
    return engine


class EvaluationDecouplingTests(unittest.TestCase):
    def test_one_whole_batch_and_no_measurement_when_reapplying_policy(self):
        raw = {"latency_ms": 99.6, "output_tok_s": 123, "error_rate": 0,
               "worker_observation": {"by_stage": [1, 2]}}
        run = Mock(return_value=raw)
        receipt = evaluate_full_batch(run)
        self.assertEqual(thaw(receipt.metrics), raw)
        self.assertTrue(Gate(100, 0).decide(receipt).passed)
        self.assertFalse(Gate(100, 0, 0.5).decide(receipt).passed)
        run.assert_called_once_with()

    def test_plan_owns_batches_and_consumes_in_declared_order(self):
        events = []

        class Fixture:
            def prepare(self):
                self.groups = iter([("a", "b"), ("c",), ()])

            def plan_trials(self):
                return [Trial(name) for name in next(self.groups)]

            def consume(self, trial, receipt):
                events.append((trial.trial_id, receipt.metrics["value"]))

            def finalize(self):
                return MeasurementReceipt({"n": len(events)})

        def dispatch(trials):
            events.append(tuple(t.trial_id for t in trials))
            return [(t.trial_id, MeasurementReceipt({"value": t.trial_id.upper()})) for t in reversed(trials)]

        self.assertEqual(evaluate(Fixture(), dispatch).metrics["n"], 5)
        self.assertEqual(events, [("a", "b"), ("a", "A"), ("b", "B"), ("c",), ("c", "C")])

    def test_missing_duplicate_and_unrequested_results_cannot_define_a_receipt(self):
        for ids in ([], ["full", "full"], ["foreign"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                evaluate(FullBatchBenchmark(), lambda _: [(k, MeasurementReceipt({})) for k in ids])
        boom = Mock(side_effect=InterruptedError("stop"))
        with self.assertRaises(InterruptedError):
            evaluate_full_batch(boom)
        boom.assert_called_once_with()

    def test_exact_boundary_uses_inverse_latency_not_rounded_gain_or_token_rate(self):
        for minimum in (0, 0.35, 1.5):
            threshold = 12921.26 / (1 + minimum / 100)
            gate = Gate(12921.26, 0, minimum)
            for ms, passed in ((threshold, True), (math.nextafter(threshold, math.inf), False)):
                decision = gate.decide(MeasurementReceipt({"latency_ms": ms, "error_rate": 0,
                                                            "output_tok_s": 1 if passed else 10000}))
                self.assertEqual(decision.passed, passed)
        gate = Gate(100, 0)
        self.assertEqual(gate.decide(MeasurementReceipt({"latency_ms": 10, "error_rate": 0.1})).terminal,
                         "full_slo_rejected")
        self.assertEqual(gate.decide(MeasurementReceipt({"latency_ms": 101, "error_rate": 0})).reason,
                         "Insufficient full-bench speedup (-0.99% < +0.35%, 101ms vs best 100ms)")

    def test_probe_is_diagnostic_and_matched_wave_retains_its_own_boundary(self):
        gate = Gate(2000, 0.01)
        self.assertTrue(gate.probe({"latency_ms": 5000, "error_rate": 0.01}).passed)
        self.assertFalse(gate.probe({"error_rate": 0.011}).passed)
        self.assertFalse(gate.wave_slo({"error_rate": 0.011}).passed)
        self.assertTrue(gate.wave_speed({"latency_ms": 101.2}, 100).passed)
        self.assertEqual(gate.wave_speed({"latency_ms": 102}, 100).reason,
                         "(-2.00%, wave 102ms vs best 100ms)")

    def test_fixed_and_variable_lengths_errors_and_rounding(self):
        for mode, timeout in [("offline", 900), ("online", 360)]:
            e = _engine("vllm", 31415)
            e.workload_mode, e.speed_output_len = mode, 4
            inputs = [[1], ([1, 2, 3], 2)]
            rows = [(4, 11.01, True), (1, 12.45, False)]
            with patch("redrsi_serve.runtime.evaluation.run_requests", new_callable=AsyncMock,
                       return_value=(rows, 0.125, {"peak_inflight": 2})) as sender:
                data = e._run_speed_subset(inputs, 2)
            e._flush_cache.assert_called_once_with()
            sender.assert_awaited_once_with(inputs, 2, 4, e.port, "vllm", "model", timeout=timeout)
            self.assertEqual((data["output_tok_s"], data["total_tok_s"], data["qps"]), (40, 72, 8))
            self.assertEqual((data["errors"], data["error_rate"], data["requests"]), (1, 0.5, 2))
            self.assertEqual((data["e2e_p50_ms"], data["e2e_p95_ms"]), (round(12.45, 1),) * 2)

    def test_agent_session_keeps_p90_score_separate_from_wall_throughput(self):
        e = _engine("vllm", 123)
        e.agent_session_suite = Mock()
        e.agent_session_suite.run_full_suite.return_value = {
            "latency_ms": 250, "output_tok_s": session_score(500, 250), "wall_output_tok_s": 100, "error_rate": 0}
        receipt = evaluate_full_batch(e._run_speed_once)
        e.agent_session_suite.run_full_suite.assert_called_once_with(port=123, model_id="model")
        self.assertEqual(receipt.metrics["output_tok_s"], 2000)
        self.assertEqual(receipt.metrics["wall_output_tok_s"], 100)
        self.assertEqual(e.latest_agent_session_breakdown, thaw(receipt.metrics))
        self.assertTrue(Gate(260, 0).decide(receipt).passed)

    def test_numeric_limits_inclusive_and_no_downgrade_of_frozen_evidence(self):
        thresholds = (0.025, 0.095, 0.025)
        self.assertTrue(teacher_forced_verdict(thresholds, *thresholds).passed)
        for idx in range(3):
            worse = list(thresholds)
            worse[idx] = math.nextafter(worse[idx], math.inf)
            self.assertFalse(teacher_forced_verdict(worse, *thresholds).passed)
        self.assertTrue(fallback_verdict(.08, .35).passed)
        self.assertFalse(fallback_verdict(.081, .35).passed)
        self.assertFalse(fallback_verdict(.08, .349).passed)
        e = _engine("sglang", 0)
        e.golden_acc_inputs = [([0], 2)]
        e.golden_acc_tokens, e.golden_acc_bytes, e.golden_tf_lps = [[1, 2]], b"x|1,2", [[-1, -1]]
        e._infer_one = Mock(return_value={"output_ids": [1, 2], "output_logprobs": [-1, -1], "text": "x"})
        e._query_teacher_forced_logprobs = Mock(return_value=None)
        self.assertEqual(e._run_golden_accuracy()[:2], (True, "byte_exact"))
        e._infer_one.return_value["output_ids"] = [1, 3]
        self.assertEqual(e._run_golden_accuracy(allow_bf16_ulp=False)[:2],
                         (False, "Strict byte-exact mismatch on Golden #0 pos 1: 3 != 2"))
        e._query_teacher_forced_logprobs.assert_not_called()
        self.assertIn("unavailable", e._run_golden_accuracy()[1])
        e._query_teacher_forced_logprobs.assert_called_once_with(concurrency=1)


class AccuracyEvidenceTests(unittest.TestCase):
    """A passing quality gate does not imply identical generated bytes."""

    def setUp(self):
        self.board = make_board(self)
        self.board.set_baseline("A", 100, 1000, {}, {})
        self.req = PatchRequest("req", "agent", "schedule", "launch", "test",
                                launch_updates={"chunked_prefill_size": 4096})
        e = self.e = _engine("sglang", 0)
        e.env_overrides, e.prefill_overrides, e.decode_overrides = {}, {}, {}
        e._server_dirty, e._hook_supported, e.decode_host = False, False, ""
        e.requires_structural_reload = Mock(return_value=False)
        e._needs_decode_graph_recapture = Mock(return_value=False)
        e._snapshot_candidate = Mock(return_value=SimpleNamespace(head="A", files={}))
        e._stage_candidate = Mock(return_value=None)
        e._restore_candidate, e.refresh_accepted_runtime_launch = Mock(), Mock()
        e._send_hook_cmd = Mock(return_value=(True, {}))
        e._git_commit_accepted = Mock(return_value="B")
        e.golden_acc_inputs, e.golden_acc_tokens, e.golden_acc_bytes = [([1], 2)], [[1, 2]], b"x|1,2"
        e._infer_one = Mock(return_value={"text": "y", "output_ids": [1, 3], "output_logprobs": [-1, -1]})
        e.golden_tf_lps = [[-1, -1]]
        e._query_teacher_forced_logprobs = Mock(return_value=[[-1, -1]])
        e.tol_mean_p_diff, e.tol_p95_p_diff, e.tol_w_kl = .025, .095, .025
        e.best_probe_ms, e.slo_contract = 0, {"max_error_rate": 0}
        e._run_probe_once = Mock(return_value={"error_rate": 0, "latency_ms": 2, "output_tok_s": 20})
        e._run_speed_once = Mock(return_value={"error_rate": 0, "latency_ms": 90, "output_tok_s": 1111})

    def multimodal_verifier(self):
        self.e._infer_one.return_value.update(text="x", output_ids=[1, 2])
        self.e.agent_session_suite = Mock()
        return self.e.agent_session_suite.verify_multiturn_multimodal_golden

    def measure(self):
        result = self.e.apply_verify_and_commit_or_revert(self.req, {}, 100)
        return CentralGPUScheduler._record_candidate_result(SimpleNamespace(board=self.board), self.req, result, 1)

    def test_teacher_forced_pass_is_not_byte_exact_even_on_publication(self):
        rec = self.measure()
        self.assertTrue(rec.accepted)
        self.assertIn("lossless_verified", rec.eval_telemetry["accuracy_check"])
        self.e._query_teacher_forced_logprobs.assert_called_once()
        self.assertIs(rec.byte_exact_passed, False)

    def test_tolerance_survives_performance_rejection(self):
        self.e._run_speed_once.return_value["latency_ms"] = 101
        self.e.golden_tf_lps = None
        self.e.golden_first_lps = [-1]
        self.e._infer_one.return_value["output_ids"] = [1, 2]
        rec = self.measure()
        self.assertFalse(rec.accepted)
        self.assertIn("spec_lossless", rec.eval_telemetry["accuracy_check"])
        self.assertIs(rec.byte_exact_passed, False)

    def test_discard_after_local_verification_preserves_tolerance_evidence(self):
        tx = self.e.prepare(self.req, {})
        self.assertTrue(self.e.verify(tx, 100).passed)
        self.assertIs(self.e.rollback(tx)["byte_exact_passed"], False)

    def test_exact_text_does_not_imply_exact_multimodal_output(self):
        verify = self.multimodal_verifier()
        for stage, expected in (("byte_exact", True), ("lossless_verified", False), ("golden_locked", None)):
            with self.subTest(stage=stage):
                verify.return_value = True, "multiturn_mm_" + stage
                rec = self.measure()
                self.assertTrue(rec.accepted)
                self.assertIs(rec.byte_exact_passed, expected)
        self.e._query_teacher_forced_logprobs.assert_not_called()

    def test_multimodal_timeout_leaves_no_complete_comparison(self):
        verify = self.multimodal_verifier()
        verify.return_value = (
            False, "Multimodal multi-turn golden HTTP failure: timeout")
        rec = self.measure()
        self.assertFalse(rec.accepted)
        self.assertIsNone(rec.byte_exact_passed)

    def test_primary_reference_is_required_for_an_exactness_claim(self):
        self.e.golden_acc_tokens, self.e.golden_acc_bytes = [], b""
        self.assertIsNone(self.measure().byte_exact_passed)

    def test_missing_outputs_survive_scheduler_and_ledger_replay(self):
        self.e._infer_one.side_effect = TimeoutError("no output")
        rec = self.measure()
        self.assertFalse(rec.accepted)
        self.e._run_speed_once.assert_not_called()
        self.assertIsNone(rec.byte_exact_passed)
        self.board.restore_from_existing()
        self.assertIsNone(self.board.rejected_ledger[-1].byte_exact_passed)

    def test_unmeasured_precheck_has_no_accuracy_claim(self):
        rec = self.board.record_attempt(self.req, accepted=False, apply_mode="precheck_reject")
        self.assertIsNone(rec.byte_exact_passed)


def batch(ms, lengths=(20, 100)):
    inputs = [([1], length) for length in lengths]
    rows = [(length, ms, True) for length in lengths]
    return summarize_batch(inputs, rows, ms / 1000, 64, {}, 0, ms / 1000)


class CalibrationMetricsTests(unittest.TestCase):
    """The reported baseline score must describe the same two timed trials as the Gate."""

    def setUp(self):
        self.root = temp_dir(self)

    def calibrate(self, first, second):
        warmup = batch(10)
        engine = SimpleNamespace(
            run_dir=self.root, model_path=self.root, engine_kind="fixture", gpu_count=1, gpu_name="cpu",
            topology_summary="1x", accelerator_profile={}, model_introspection={}, launch_cfg={}, slo_contract={},
            golden_acc_bytes=b"", golden_probe_inputs=[[1]], total_prefill_tokens=2, speed_requests=2,
            speed_concurrency=2, speed_output_len=64, prepare_workspace=lambda: {}, start_or_restart_server=Mock(),
            _lock_verified_golden_reference=Mock(), refresh_accepted_runtime_launch=Mock(),
            _run_speed_subset=Mock(return_value=warmup), _run_probe_once=Mock(return_value=warmup),
            _run_speed_once=Mock(side_effect=[warmup, first, second]), current_git_head=lambda: "A",
        )
        with patch("redrsi_serve.engine.compute_roofline_bounds", return_value={}):
            info = EngineWorkspaceMixin.setup_workspace_and_start(engine, collect_profile=False)
        self.assertEqual(engine._run_speed_once.call_count, 3)
        return info["baseline_ms"], info["baseline_tok_s"]

    def test_fast_slow_batches_cannot_invert_the_sign_of_an_accepted_gain(self):
        ms, rate = self.calibrate(batch(100), batch(300))
        board = SharedOptimizationBoard(self.root, "model", "cpu", 1)
        board.set_baseline("A", ms, rate, {}, {})
        receipt = evaluate_full_batch(lambda: batch(190))
        self.assertTrue(Gate(ms, 0).decide(receipt).passed)
        req = PatchRequest("req", "agent", "schedule", "launch", "trial")
        record = board.record_attempt(req, accepted=True, apply_mode="hot", after_ms=190,
                                      after_tok_s=receipt.metrics["output_tok_s"], git_commit="B")
        self.assertEqual(record.speedup_pct, 5.26)
        self.assertEqual(board.full_dict()["cumulative_speedup_pct"], 5.26)
        self.assertEqual((ms, rate), (200, 600))

    def test_variable_token_counts_use_total_measured_output_over_total_duration(self):
        for a, b in ((100, 300), (300, 100)):
            with self.subTest(ms=a):
                self.assertEqual(self.calibrate(batch(a, (32, 48)), batch(b, (48, 112))), (200, 600))

    def test_session_score_uses_ttft_and_never_wall_throughput(self):
        def session(ms, wall):
            return {"latency_ms": ms, "agent_ttft_p90_ms": ms, "wall_output_tok_s": wall,
                    "output_tok_s": session_score(120, ms), "e2e_p50_ms": 25, "error_rate": 0}
        self.assertEqual(self.calibrate(session(300, 12), session(100, 19)), (200, session_score(120, 200)))


class SpeedupReportingTests(unittest.TestCase):
    """Board and full Gate report inverse-latency speedup even without a token score."""

    def test_full_bench_rejection_reports_speedup_and_keeps_threshold(self):
        verdict = Gate(100, 0).decide(MeasurementReceipt({"latency_ms": 200, "error_rate": 0}))
        self.assertFalse(verdict.passed)
        self.assertIn("-50.00% < +0.35%", verdict.reason)

    def test_latency_only_speedup_matches_a_fixed_output_rate_ratio(self):
        board = make_board(self)
        board.set_baseline("A", 100, 1000, {}, {})
        for elapsed, expected in [(50, 100), (200, -50)]:
            with self.subTest(elapsed=elapsed):
                req = PatchRequest(str(elapsed), "agent", "schedule", "launch", "trial")
                row = board.record_attempt(req, accepted=False, apply_mode="hot", after_ms=elapsed)
                self.assertEqual(row.speedup_pct, expected)
