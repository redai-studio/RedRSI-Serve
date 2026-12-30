"""Immutable execution contracts and the scope of measurement evidence."""

import tempfile
import unittest
from dataclasses import FrozenInstanceError, asdict, fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.governance.contracts import (
    AttemptRecord, Candidate, CudaExtensionSpec, ExecutionIdentity, FileEdit,
    GateVerdict, MeasurementReceipt, PatchRequest, Snapshot,
)
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler


class ImmutableContractsTests(unittest.TestCase):
    def test_proposal_is_detached_and_reconstructs_every_legacy_field(self):
        req = PatchRequest(
            "r", "agent", "scheduler", "scope", "idea", file_path="alias.py",
            symbol_name="alias", search_code="before", replace_code="after",
            edits=[FileEdit("x.py", "fun", "old", "new"), FileEdit("y.py")],
            cuda_extension=CudaExtensionSpec("test", "cu", "cpp", ["-O2"]),
            launch_updates={"config": [{"dims": (4, 16)}]}, env_updates={"flag": None},
            prefill_launch_updates={"size": 10}, decode_launch_updates={"size": 5},
            unit_test_code="assert True", recapture_decode_graph=False,
            declared_eval_tier="hot_fast", resolved_eval_tier="cold_restart", created_ts=1.25,
        )
        before = asdict(req)
        candidate = Candidate.from_request(req)
        req.edits.clear()
        req.cuda_extension.extra_cuda_cflags.append("-O3")
        req.launch_updates["config"][0]["dims"] = ()
        with self.assertRaises(TypeError):
            candidate.request["launch_updates"]["config"][0]["dims"] = 0
        restored = candidate.to_request()
        self.assertIsInstance(restored.edits[0], FileEdit)
        self.assertIsInstance(restored.cuda_extension, CudaExtensionSpec)
        self.assertEqual(asdict(restored), before)
        restored.edits[0].search_code = "mutated"
        self.assertEqual(asdict(candidate.to_request()), before)

    def test_legacy_alias_and_existing_dedup_collisions_are_preserved(self):
        req = PatchRequest("a", "one", "r", "s", "x", file_path="/x.py", replace_code="a   b")
        other = replace(req, req_id="b", agent_id="two", file_path="x.py",
                        search_code="other", replace_code="a b")
        original = req.normalized_fingerprint()
        for proposal in (req, other):
            result = Candidate.from_request(proposal).to_request()
            self.assertEqual(result.edits, [])
            self.assertEqual(result.all_edits(), proposal.all_edits())
            self.assertEqual(result.normalized_fingerprint(), original)
        self.assertNotEqual(Candidate.from_request(req), Candidate.from_request(other))

    def test_snapshot_and_execution_identity_have_different_scopes(self):
        mutable = {"sample": [1, 2]}
        parent = Snapshot("commit", "deployment", mutable)
        mutable["sample"].clear()
        self.assertEqual(parent.metrics["sample"], (1, 2))
        identity = ExecutionIdentity("deployment", "workload", "reference", "binding")
        for field in fields(identity):
            self.assertNotEqual(identity, replace(identity, **{field.name: "other"}))
        self.assertIn(replace(identity), {identity})
        for record, field in [(parent, "revision"), (identity, "binding_id"), (GateVerdict(True), "passed")]:
            with self.assertRaises(FrozenInstanceError):
                setattr(record, field, "other")

    def test_attempt_round_trip_preserves_nulls_and_distinct_publication_results(self):
        for accepted, measured in ((True, True), (False, True), (False, False)):
            attempt = AttemptRecord(
                10, "req", "a", "r", "scope", "fingerprint", "idea", accepted, "hot_code",
                23, 20 if measured else None, 10, 11 if measured else None, 15.0,
                measured, True, 2.55, "" if accepted else "reason", "sha" if accepted else "",
                {"by_stage": {0: [1, {"ok": True}]}}, finished_ts=56.5,
            )
            evidence = MeasurementReceipt.from_attempt(attempt)
            self.assertNotIn("accepted", evidence.metrics)
            self.assertIsNone(evidence.identity)
            self.assertEqual(evidence.to_attempt(), attempt)
            attempt.eval_telemetry["by_stage"].clear()
            self.assertTrue(evidence.to_attempt().eval_telemetry["by_stage"][0][1]["ok"])
            with self.assertRaises(TypeError):
                evidence.metrics["eval_telemetry"]["by_stage"][0][1]["ok"] = False
        with self.assertRaises(ValueError):
            MeasurementReceipt({"latency_ms": 10}).to_attempt()


def _measurement_board(case, parent, launch):
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    board = SharedOptimizationBoard(Path(tmp.name), "model", "cpu", 1)
    board.set_baseline(parent, 100, 1000, {}, launch)
    return board


class CandidateIdentityTests(unittest.TestCase):
    """Only identical executable proposals may suppress another measurement."""

    def setUp(self):
        self.board = _measurement_board(self, "parent", {})
        self.req = PatchRequest("first", "a", "kernel", "layer", "idea")

    def record(self, req):
        return self.board.record_attempt(req, accepted=False, apply_mode="hot_code",
                                         measurement_terminal="performance_rejected", after_ms=102)

    def test_search_context_selects_a_different_occurrence(self):
        edit = FileEdit("layer.py", "run", "return slow(x)", "return fast(x)")
        first = replace(self.req, edits=[edit])
        second = replace(first, edits=[replace(edit, search_code="return fallback(x)")])
        self.record(first)
        self.assertIsNone(self.board.check_duplicate(second))

    def test_indentation_and_literal_spaces_are_executable(self):
        first = replace(self.req, file_path="a.py", search_code="pass",
                        replace_code="if ready:\n    step()\nfinish('x  y')")
        self.record(first)
        for code in ["if ready:\n    step()\n    finish('x  y')", "if ready:\n    step()\nfinish('x y')"]:
            with self.subTest(code=code):
                self.assertIsNone(self.board.check_duplicate(replace(first, replace_code=code)))

    def test_native_sources_and_flags_are_not_interchangeable(self):
        ext = CudaExtensionSpec("step", "#define SHIFT 1\nint y;", "int run();", ["-O2"])
        self.record(replace(self.req, cuda_extension=ext))
        for other in [replace(ext, cuda_source="#define SHIFT 1 int y;"),
                      replace(ext, cpp_source="long run();"), replace(ext, extra_cuda_cflags=["-O3"]),
                      replace(ext, ext_name="other")]:
            with self.subTest(ext=other):
                self.assertIsNone(self.board.check_duplicate(replace(self.req, cuda_extension=other)))

    def test_same_edit_alias_and_different_proposer_share_the_result(self):
        a = replace(self.req, file_path="a.py", search_code="x", replace_code="y",
                    launch_updates={"a": 1, "b": 2})
        b = replace(self.req, agent_id="b", req_id="second", hypothesis="new",
                    edits=a.all_edits(), launch_updates={"b": 2, "a": 1})
        self.record(a)
        self.assertIsNotNone(self.board.check_duplicate(b))


class MeasurementIdentityTests(unittest.TestCase):
    """A previous decision is evidence only for the same parent and workload."""

    def setUp(self):
        self.board = _measurement_board(self, "a", {"size": 8})
        self.req = PatchRequest("r", "agent", "schedule", "launch", "test", launch_updates={"cap": 2})
        self.engine = SimpleNamespace(reference_pack_sha256="ref", speed_requests=16, speed_concurrency=8,
                                      engine_kind="sglang", model_path=Path("/model"))
        self.scheduler = CentralGPUScheduler(self.engine, self.board)
        self.addCleanup(self.scheduler.stop, True)

    def reject(self):
        self.board.record_attempt(self.req, accepted=False, apply_mode="hot_sched",
                                  after_ms=102, measurement_terminal="performance_rejected")
        self.assertIsNotNone(self.board.check_duplicate(replace(self.req, req_id="retry")))

    def test_same_patch_is_eligible_again_on_new_commit(self):
        self.reject()
        other = replace(self.req, req_id="other", launch_updates={"size": 10})
        self.board.record_attempt(other, accepted=True, apply_mode="hot_code", after_ms=90, after_tok_s=1100, git_commit="b")
        self.assertIsNone(self.board.check_duplicate(self.req))
        self.assertIsNone(self.board.check_duplicate(other))  # Its receipt belongs to a, too.

    def test_a_cpu_rejection_does_not_blacklist_a_successor_published_during_the_check(self):
        self.engine.engine_dir = self.board.run_dir
        def stale_check(*args, **kwargs):
            self.board.current_commit = "b"
            return False, "old source did not match", {}
        with patch("redrsi_serve.orchestration.scheduler._resolve_acl_verifier", return_value=stale_check):
            self.assertFalse(self.scheduler.submit(self.req).result(timeout=3).accepted)
        self.assertIsNone(self.board.check_duplicate(self.req))

    def test_published_launch_is_part_of_the_parent(self):
        self.reject()
        self.board.current_launch = {"size": 16}
        self.assertIsNone(self.board.check_duplicate(self.req))

    def test_measurement_inputs_are_bound_after_scheduler_construction(self):
        self.reject()
        for field, new in (("reference_pack_sha256", "ref2"), ("speed_requests", 32),
                           ("speed_concurrency", 4), ("engine_kind", "vllm"), ("model_path", Path("/other"))):
            with self.subTest(field=field):
                old = getattr(self.engine, field)
                setattr(self.engine, field, new)
                self.assertIsNone(self.board.check_duplicate(self.req))
                setattr(self.engine, field, old)

    def test_transient_runtime_and_scheduler_data_do_not_change_identity(self):
        self.reject()
        self.engine.launch_cfg = {"uncommitted": 1}
        self.engine._server_dirty = True
        self.board.update_scheduler_state({"ready": ["other"]})
        self.assertIsNotNone(self.board.check_duplicate(self.req))
