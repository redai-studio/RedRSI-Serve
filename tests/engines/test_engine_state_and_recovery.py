"""Resident engine state, transition receipts and recovery."""

import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from redrsi_serve.engine import EngineSlot, ResidentSGLangEngine
from redrsi_serve.governance import PatchRequest
from tests._support import temp_dir


class EngineStateContractTests(unittest.TestCase):
    def setUp(self):
        self.root = temp_dir(self)

    def engine(self, kind="sglang", vendor="nvidia", disabled=False):
        with patch("redrsi_serve.engine.detect_accelerator_profile",
                   return_value=dict(vendor=vendor, name="fixture", count=2)), \
             patch("redrsi_serve.engine._detect_local_ip", return_value="127.0.0.1"), \
             patch("redrsi_serve.engine._resolve_serving_python", return_value="python3"):
            e = ResidentSGLangEngine(self.root, self.root / "model", Path("auto"),
                                     engine_kind=kind, disable_hot_runtime=disabled)
        e._hook_supported, e._vllm_control_enabled = kind == "sglang", kind == "vllm"
        e.proc = NS(pid=3, poll=lambda: None)
        e._generation_id = "epoch"
        e.launch_cfg = {"tp_size": 2, "chunked_prefill_size": 2048}
        e._send_hook_cmd = Mock(return_value=(True, dict(
            hook_active=True, generation="epoch", run_dir=str(e.run_dir),
            resolved_launch={"chunked_prefill_size": 1024}, resident_buffer_rows={"batch": 4},
            execution_capabilities={"graph": True})))
        return e

    def test_observation_reuses_handshake_and_keeps_deployment_separate(self):
        e = self.engine()
        self.assertIsInstance(e.slot, EngineSlot)
        self.assertIsNone(e.slot.inspect().identity.runtime_id)
        e.refresh_accepted_runtime_launch()
        before = e.slot.inspect(source_id="one")
        self.assertTrue(before.runtime["verified"])
        self.assertEqual(before.runtime["launch"]["single"]["chunked_prefill_size"], 1024)
        self.assertEqual(e.launch_cfg["chunked_prefill_size"], 2048)
        self.assertTrue(before.capabilities["single"]["graph"])
        e.launch_cfg["chunked_prefill_size"] = 4096
        hot = e.slot.inspect(source_id="one")
        self.assertEqual(hot.identity.hot_compatibility_id, before.identity.hot_compatibility_id)
        self.assertNotEqual(hot.identity.deployment_id, before.identity.deployment_id)
        self.assertEqual(hot.identity.runtime_id, before.identity.runtime_id)
        self.assertNotEqual(e.slot.inspect(source_id="two").identity.deployment_id, hot.identity.deployment_id)
        e.launch_cfg["tp_size"] = 4
        self.assertNotEqual(e.slot.inspect().identity.hot_compatibility_id, hot.identity.hot_compatibility_id)
        e._send_hook_cmd.assert_called_once_with({"action": "ping"}, timeout=10)
        with self.assertRaises(TypeError):
            before.runtime["launch"]["single"]["chunked_prefill_size"] = 42

    def test_stale_or_dirty_process_cannot_reuse_cached_runtime_identity(self):
        e = self.engine()
        self.assertTrue(e.slot.verify().runtime["verified"])
        self.assertEqual(e.accepted_runtime_launch, {})
        e._generation_id = "next"
        self.assertIsNone(e.slot.inspect().identity.runtime_id)
        self.assertFalse(e.slot.verify().runtime["verified"])  # reply belongs to previous generation
        e._generation_id = "epoch"
        e.slot.verify()
        e._server_dirty = True
        self.assertFalse(e.slot.inspect().capabilities["hot_update"])
        e._server_dirty = False
        e.proc = None
        self.assertFalse(e.slot.inspect().runtime["running"])
        self.assertIsNone(e.slot.verify().identity.runtime_id)
        self.assertEqual(e._send_hook_cmd.call_count, 3)

    def test_split_stage_evidence_includes_both_stages(self):
        e = self.engine()
        e.decode_host, e.router_proc = "peer", NS(pid=4, poll=lambda: None)
        launch = {"prefill": {"size": 1}, "decode": {"size": 2}}
        e._send_hook_cmd.return_value[1].update(resolved_launch_by_stage=launch,
                                                execution_capabilities_by_stage={"prefill": {}, "decode": {}})
        self.assertEqual(e.slot.verify().runtime["launch"], launch)
        e._send_hook_cmd.return_value = False, e._send_hook_cmd.return_value[1]
        self.assertFalse(e.slot.verify().runtime["verified"])

    def test_vllm_uses_every_rank_and_treats_launch_changes_as_structural(self):
        e = self.engine("vllm", "ascend")
        e.launch_cfg = {"tensor_parallel_size": 2}
        workers = [dict(ok=True, run_dir=str(e.run_dir), generation="epoch", dp_rank=0,
                        rank=i, pid=50+i, starttime=10) for i in range(2)]
        e._vllm_control = Mock(return_value={"results": workers})
        state = e.slot.verify()
        self.assertEqual(len(state.runtime["workers"]), 2)
        self.assertNotIn("launch", state.runtime)
        e.launch_cfg["chunked_prefill_size"] = 2048
        self.assertNotEqual(e.slot.inspect().identity.hot_compatibility_id, state.identity.hot_compatibility_id)
        workers.pop()
        with self.assertRaisesRegex(RuntimeError, "Incomplete vLLM worker identity"):
            e.slot.verify()
        self.assertIsNone(e.slot.inspect().identity.runtime_id)
        e._send_hook_cmd.assert_not_called()

    def test_cold_only_backends_do_not_acquire_a_hot_channel(self):
        for kind, vendor in [("vllm", "ascend"), ("sglang", "kunlun"), ("sglang", "ppu")]:
            with self.subTest(vendor=vendor):
                e = self.engine(kind, vendor, True)
                e._vllm_control = Mock()
                self.assertFalse(e.slot.verify().capabilities["hot_update"])
                req = PatchRequest("one", "a", "r", "t", "h", launch_updates={"chunked_prefill_size": 16})
                self.assertTrue(e.slot.plan(req, {}).restart)
                e._send_hook_cmd.assert_not_called()
                e._vllm_control.assert_not_called()

    def test_native_actions_do_not_publish_or_run_a_benchmark(self):
        e = self.engine()
        e._git_commit_accepted, e._run_golden_accuracy, e._run_speed_once = Mock(), Mock(), Mock()
        e.start_or_restart_server = Mock()
        req = PatchRequest("one", "a", "r", "t", "h", launch_updates={"chunked_prefill_size": 1024})
        plan = e.slot.plan(req, {})
        self.assertFalse(plan.restart)
        self.assertIsNone(e.slot.apply(plan, {}))
        e.slot.commit()
        e.slot.rollback()
        self.assertEqual([c.args[0]["action"] for c in e._send_hook_cmd.call_args_list],
                         ["hot_sched", "commit", "revert"])
        e.slot.recover()
        e.start_or_restart_server.assert_not_called()
        e.slot.rollback(dirty=True, revert_hook=False)
        e.slot.recover()
        e.start_or_restart_server.assert_called_once_with()
        e._git_commit_accepted.assert_not_called()
        e._run_golden_accuracy.assert_not_called()
        e._run_speed_once.assert_not_called()

    def test_independent_slots_do_not_reuse_another_generation_or_worktree(self):
        left, right = self.engine(), self.engine()
        right._generation_id = "other"
        self.assertTrue(left.slot.verify().runtime["verified"])
        self.assertIsNone(right.slot.verify().identity.runtime_id)
        self.assertIsNone(left.slot.inspect().identity.deployment_id)  # No clean Git tree
        right._send_hook_cmd.return_value[1]["generation"] = "other"
        self.assertTrue(right.slot.verify().runtime["verified"])
        a, b = (e.slot.inspect(source_id="frozen").identity for e in (left, right))
        self.assertEqual(a.deployment_id, b.deployment_id)
        self.assertNotEqual(a.runtime_id, b.runtime_id)
