"""Immutable execution contracts and the scope of measurement evidence."""

import unittest
from dataclasses import FrozenInstanceError, asdict, fields, replace

from redrsi_serve.governance.contracts import (
    AttemptRecord, Candidate, CudaExtensionSpec, ExecutionIdentity, FileEdit,
    GateVerdict, MeasurementReceipt, PatchRequest, Snapshot,
)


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
