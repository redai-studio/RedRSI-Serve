"""Candidate publication, durable attempt history and recovery."""

from unittest.mock import Mock, patch

from tests.architecture import _helpers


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
