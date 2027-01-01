"""Resident engine state, transition receipts and recovery."""

import json
import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from redrsi_serve import sglang_hot_hook as hook
from redrsi_serve.engine import EngineSlot, ResidentSGLangEngine
from redrsi_serve.governance import PatchRequest
from redrsi_serve.vllm_worker_extension import RSIWorkerExtension
from tests._support import temp_dir
from tests.architecture import _helpers as cases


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

    def test_unverified_ping_cannot_replace_the_accepted_snapshot(self):
        for failure in ("missing", "empty", "old", "drift"):
            with self.subTest(failure=failure):
                e = self.engine()
                e.refresh_accepted_runtime_launch()
                ok, info = e._send_hook_cmd.return_value
                if failure == "missing":
                    ok = False
                elif failure == "empty":
                    info["resolved_launch"] = {}
                elif failure == "drift":
                    info["rank_receipts"] = [{"resolved_launch": info["resolved_launch"]},
                                             {"resolved_launch": {"chunked_prefill_size": 8192}}]
                else:
                    info["generation"] = "old"
                e._send_hook_cmd.return_value = ok, info
                with self.assertRaises(RuntimeError):
                    e.refresh_accepted_runtime_launch()
                self.assertTrue(e._server_dirty)
                self.assertFalse(e.accepted_runtime_launch)
                self.assertIsNone(e.slot.inspect().identity.runtime_id)


class DirtyRecoveryTests(cases.VerifyPublishSplitTests):
    """A recovered resident must load the published files, never a staged successor."""

    def setUp(self):
        super().setUp()
        self.e._server_dirty = True
        self.boot = []

        def restart():
            self.boot.append(self.file.read_text())
            self.e._server_dirty = False

        self.e.start_or_restart_server = restart

    def test_parent_recovers_before_candidate_and_survives_rollback(self):
        tx = self.e.prepare(self.req, self.sources)
        self.assertIsNone(tx.result)
        self.assertEqual(self.file.read_text(), "value = 2\n")
        self.e.rollback(tx)
        self.assertEqual(self.boot, ["value = 1\n"])
        self.e._run_golden_accuracy.assert_called_once_with(record_reference=False)
        self.assertFalse(self.e._server_dirty)
        self.assertEqual(self.file.read_text(), self.boot[0])

    def test_failed_parent_check_never_stages_or_reverts_successor(self):
        self.e._run_golden_accuracy.side_effect = TimeoutError("parent check")
        self.e._stage_candidate = Mock(return_value=None)
        with patch("redrsi_serve.engine._http_json", return_value={}):
            tx = self.e.prepare(self.req, self.sources)
        self.e._stage_candidate.assert_not_called()
        self.assertEqual(tx.result["measurement_terminal"], "runtime_failed")
        self.assertTrue(self.e._server_dirty)
        self.assertFalse(self.events)
        self.assertIsNone(self.e._active_candidate)

    def test_failed_recovery_never_clears_dirty(self):
        self.e._run_golden_accuracy.side_effect = TimeoutError("no evidence")
        with self.assertRaises(TimeoutError):
            self.e.ensure_accepted_service()
        self.assertTrue(self.e._server_dirty)

    def test_structural_successor_does_not_boot_twice(self):
        self.e.requires_structural_reload.return_value = True
        tx = self.e.prepare(self.req, self.sources)
        self.assertEqual(self.boot, ["value = 2\n"])
        self.e.rollback(tx)
        self.assertTrue(self.e._server_dirty)

    def test_hot_schedule_fallback_is_a_structural_rollback(self):
        self.e._server_dirty = False
        self.e.weight_resident_only = False
        self.e._send_hook_cmd = Mock(return_value=(False, {"error": "re-allocating symmetric buffer"}))
        tx = self.e.prepare(self.req, {})
        self.assertIsNone(tx.result)
        self.e._send_hook_cmd = self.control
        self.e.rollback(tx)
        self.assertTrue(self.e._server_dirty)
        self.assertNotIn("revert", self.events)


class RuntimeRefreshTests(cases.VerifyPublishSplitTests):
    """Committed state must not be mistaken for verified resident state."""

    def setUp(self):
        super().setUp()
        self.e.accepted_runtime_launch = {"single": {"max_prefill_tokens": 1024}}
        self.e.accepted_runtime_capabilities = {"single": {"graph": True}}
        self.e.resident_buffer_rows = {"old": 8}
        self.e._generation_id = "live"
        self.e.accelerator_profile = {}
        self.req.edits = []
        self.rollback_request = PatchRequest(
            "back", "agent", "schedule", "config", "back", launch_updates={"max_prefill_tokens": 1024})

    def test_lost_refresh_after_commit_does_not_undo_publication_or_keep_stale_noop(self):
        tx = self.e.prepare(self.req, {})
        self.assertTrue(self.e.verify(tx, 100).passed)
        self.e.refresh_accepted_runtime_launch.side_effect = TimeoutError("lost ping")
        result = self.e.publish(tx)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["git_commit"], self.e.current_git_head())
        self.assertEqual(self.e.launch_cfg["max_prefill_tokens"], 2048)
        self.assertTrue(result["eval_telemetry"]["recovery_required"])
        self.assertEqual(self.e.accepted_runtime_launch, {})
        self.assertFalse(self.e.accepted_runtime_capabilities)
        self.assertFalse(self.e.resident_buffer_rows)
        self.assertFalse(self.e.is_effective_noop(self.rollback_request))
        self.assertNotIn("revert", self.events)

    def test_recovery_must_refresh_the_accepted_configuration(self):
        e = self.e
        e._server_dirty = True
        e.start_or_restart_server = Mock(side_effect=lambda: setattr(e, "_server_dirty", False))
        e.refresh_accepted_runtime_launch.side_effect = TimeoutError("unavailable")
        with self.assertRaises(TimeoutError):
            e.ensure_accepted_service()
        self.assertTrue(e._server_dirty)
        self.assertFalse(e.is_effective_noop(self.rollback_request))

    def test_hot_rollback_drift_cannot_be_reused(self):
        e = self.e
        tx = e.prepare(self.req, {})
        e._send_hook_cmd = Mock(return_value=(True, {"ok": True, "reverted": True,
            "run_dir": str(e.run_dir), "generation": "live", "resolved_launch": {"max_prefill_tokens": 2048}}))
        e.rollback(tx)
        self.assertTrue(e._server_dirty)
        self.assertFalse(e.is_effective_noop(self.rollback_request))

    def test_confirmed_rollback_is_reusable(self):
        e = self.e
        tx = e.prepare(self.req, {})
        e._send_hook_cmd = Mock(return_value=(True, {"ok": True, "reverted": True,
            "run_dir": str(e.run_dir), "generation": "live", "resolved_launch": {"max_prefill_tokens": 1024}}))
        e.rollback(tx)
        self.assertFalse(e._server_dirty)
        self.assertTrue(e.is_effective_noop(self.rollback_request))


class RankReceiptTests(unittest.TestCase):
    """Hot actions need the exact cohort, even when the transport reports success."""

    def setUp(self):
        self.e = e = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.engine_kind, e.run_dir, e._generation_id = 'sglang', temp_dir(self), 'current'
        e.decode_host, e.port, e.launch_cfg = None, 1234, {'tp_size': 2}
        e._server_dirty, e._hook_supported = False, True
        self.ranks = [0, 1]
        self.fail = None
        self.override = {}
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, OPEN_RSI_ENGINE_GENERATION='current',
                                      OPEN_RSI_V12_CMD_DIR=str(e.run_dir)))
        stack.enter_context(patch.dict(sys.modules, {'sglang.srt.runtime_context': NS(
            get_parallel=lambda: self.parallel)}))
        stack.enter_context(patch('redrsi_serve.engine._http_json', side_effect=self.dispatch))
        for action in ('_apply_hot_code', '_apply_hot_sched', '_revert_active'):
            stack.enter_context(patch.object(hook, action, side_effect=self.apply))
        stack.enter_context(patch.object(hook, '_ACTIVE_BACKUP', None))
        stack.enter_context(patch.object(hook, '_GRAPH_DIRTY', False))

    def apply(self, *args, **kwargs):
        if self.parallel.tp_rank == self.fail:
            raise RuntimeError('injected failure')
        return {'ok': True, 'rebound_symbols': ['method']}

    def dispatch(self, port, path, body, **kwargs):
        nonce = body['server_args']['__orsi_cmd_nonce__']
        cmd = json.loads((self.e.run_dir / f'orsi_cmd_{nonce}.json').read_text())
        for rank in self.ranks:
            dp, pp, tp = rank if isinstance(rank, tuple) else (0, 0, rank)
            self.parallel = NS(tp_rank=tp, pp_rank=pp, dp_rank=dp)
            if tp == 1:
                cmd = {**cmd, **self.override}
            hook._handle_orsi_command(NS(scheduler=None), cmd)
        return [True]  # SGLang HTTP only acknowledges the group leader.

    def send(self, action, timeout=0.05):
        return self.e._send_hook_cmd({'action': action}, timeout=timeout)

    def test_nonleader_error_invalidates_apply_and_rollback(self):
        self.fail = 1
        for action in ['hot_code', 'hot_sched', 'revert']:
            with self.subTest(action=action):
                ok, info = self.send(action)
                self.assertFalse(ok)
                self.assertIn('injected failure', info['error'])
                self.assertTrue(info['recovery_required'])
                self.assertEqual([(row['rank'], row['ok']) for row in info['rank_receipts']],
                                 [(0, True), (1, False)])
        self.e.slot.rollback()
        self.assertTrue(self.e._server_dirty)

    def test_missing_duplicate_and_wrong_participants_never_commit(self):
        for ranks in ([0], [0, 0], [0, 2], [0, 1, 1]):
            with self.subTest(ranks=ranks):
                self.ranks = ranks
                self.assertFalse(self.send('commit', timeout=0)[0])

    def test_stale_generation_and_stale_command_do_not_acknowledge(self):
        for key in ['generation', 'command_id']:
            with self.subTest(key=key):
                self.override = {key: 'old'}
                self.assertFalse(self.send('hot_code')[0])

    def test_ping_is_not_verified_by_a_single_rank(self):
        self.ranks = [0]
        self.assertFalse(self.send('ping', timeout=0)[0])

    def test_ping_records_each_resolved_launch_and_legacy_reply_fails_closed(self):
        with patch.object(hook, '_resolved_runtime_launch', side_effect=[{'n': 1}, {'n': 2}]):
            ok, info = self.send('ping')
        self.assertTrue(ok)
        self.assertIn('rank_receipts', info)
        self.assertEqual([r['resolved_launch'] for r in info['rank_receipts']], [{'n': 1}, {'n': 2}])

        def legacy(cmd, result):
            Path(cmd['status_file']).write_text(json.dumps({'ok': True}))

        with patch.object(hook, '_write_status', side_effect=legacy):
            self.assertFalse(self.send('ping')[0])

    def test_delayed_peer_uses_original_command_without_resending(self):
        self.ranks = [0]

        def late_peer(_):
            self.ranks = [1]
            nonce = int(next(self.e.run_dir.glob('orsi_cmd_*.json')).stem.rsplit('_', 1)[1])
            self.dispatch(0, '', {'server_args': {'__orsi_cmd_nonce__': nonce}})

        with patch('redrsi_serve.runtime.hotswap.time.sleep', side_effect=late_peer):
            ok, info = self.send('commit', timeout=1)
        self.assertTrue(ok)
        self.assertIn('rank_receipts', info)
        self.assertEqual(len({r['command_id'] for r in info['rank_receipts']}), 1)

    def test_split_stages_require_both_independent_cohorts(self):
        e = self.e
        e.decode_host = 'remote'
        e.prefill_port, e.decode_port = 1234, 1235
        e.prefill_overrides, e.decode_overrides = {}, {'tp_size': 1}
        e._sync_rel_paths_to_decode = lambda *args: None
        e._run_decode_ssh = lambda *a, **kw: NS(stdout=self.remote)
        dispatch = self.dispatch

        def transport(port, path, body, **kw):
            if port == e.prefill_port:
                return dispatch(port, path, body, **kw)
            nonce = body['server_args']['__orsi_cmd_nonce__']
            cmd = json.loads((e.run_dir / f'orsi_cmd_{nonce}.json').read_text())
            self.remote = json.dumps(dict(cmd, rank=0, dp_rank=0, pp_rank=0, ok=True)) + '\n'
            return [True]

        with patch('redrsi_serve.engine._http_json', side_effect=transport):
            ok, info = self.send('revert')
            self.assertTrue(ok)
            self.assertIn('rank_receipts_by_stage', info)
            self.assertEqual({k: len(v) for k, v in info['rank_receipts_by_stage'].items()},
                             {'prefill': 2, 'decode': 1})
            e.decode_overrides['tp_size'] = 2
            self.assertFalse(self.send('revert')[0])

    def test_worker_order_does_not_change_rank_zero_payload(self):
        self.ranks = [(1, 0, 1), (1, 0, 0), (0, 0, 1), (0, 0, 0)]
        self.e.launch_cfg['dp_size'] = 2
        ok, info = self.send('hot_code')
        self.assertTrue(ok)
        self.assertEqual(info['rebound_symbols'], ['method'])
        self.assertEqual(len(info.get('rank_receipts', ())), 4)
        self.assertTrue(self.send('revert')[0])

    def test_vllm_missing_or_foreign_worker_fails_even_with_ok_results(self):
        self.e.engine_kind, self.e._vllm_control_enabled = 'vllm', True
        self.e.launch_cfg = {'tensor_parallel_size': 2}

        def control(action, **kw):
            workers = []
            for tp in self.ranks:
                w = RSIWorkerExtension()
                w.rank, w.parallel_config = tp, NS(data_parallel_rank=0)
                cmd = dict(kw, action=action, run_dir=str(self.e.run_dir), generation='current')
                with patch.object(w, '_revert_vllm', return_value={'ok': True}):
                    row = w.orsi_control(json.dumps(cmd))
                if tp == 1:
                    row.update(self.override)
                workers.append(row)
            return {'results': workers}

        self.e._vllm_control = control
        self.assertTrue(self.send('revert')[0])
        for ranks, override in (([0], {}), ([0, 1], {'rank': 3}), ([0, 1], {'generation': 'old'}),
                                ([0, 1], {'command_id': 'old'}), ([0, 1], {'run_dir': '/other'})):
            with self.subTest(ranks=ranks, override=override):
                self.ranks, self.override = ranks, override
                self.assertFalse(self.send('revert')[0])
        self.e._vllm_control = lambda *a, **kw: {'ok': True}
        self.assertFalse(self.send('commit')[0])


class NextnGraphTests(unittest.TestCase):
    """NEXTN capture and rollback must rebuild all consumers of the target graph."""

    setup_module = 'sglang.srt.model_executor.model_runner_components.cuda_graph_setup'

    def setUp(self):
        for key, value in (('_GRAPH_DIRTY', False), ('_ACTIVE_BACKUP', None), ('_LAST_GRAPH_STAGES', [])):
            saved = patch.object(hook, key, value)
            saved.start()
            self.addCleanup(saved.stop)

    def test_public_draft_capture_after_target_on_apply_and_revert(self):
        calls = []
        self.scheduler = NS(
            tp_worker=NS(model_runner=NS(init_decode_cuda_graph=lambda: calls.append('target'))),
            draft_worker=NS(init_cuda_graphs=lambda: calls.append('draft')),
        )
        with patch.dict(sys.modules, {self.setup_module: NS(drop_elastic_cuda_graph_state=Mock())}):
            out = hook._apply_hot_sched(self.scheduler, {'updates': {}, 'recapture_decode_graph': True})
            self.assertTrue(hook._revert_active(self.scheduler)['ok'])
        self.assertEqual(calls, ['target', 'draft', 'target', 'draft'])
        self.assertIn('spec_draft', out['graph_stages_recaptured'])

    def test_public_capture_failure_cannot_fall_through_to_legacy(self):
        draft = NS(init_cuda_graphs=Mock(side_effect=RuntimeError('draft capture failed')),
                   _capture_cuda_graphs=Mock())
        with self.assertRaisesRegex(RuntimeError, 'draft capture failed'):
            hook._maybe_recapture_draft_worker_graphs(NS(draft_worker=draft))
        draft._capture_cuda_graphs.assert_not_called()
        self.assertNotIn('spec_draft', hook._LAST_GRAPH_STAGES)

    def test_legacy_and_no_draft(self):
        draft = NS(_capture_cuda_graphs=Mock())
        hook._maybe_recapture_draft_worker_graphs(None)
        hook._maybe_recapture_draft_worker_graphs(NS(draft_worker=None))
        self.assertEqual(hook._LAST_GRAPH_STAGES, [])
        hook._maybe_recapture_draft_worker_graphs(NS(draft_worker=draft))
        draft._capture_cuda_graphs.assert_called_once_with()
        self.assertEqual(hook._LAST_GRAPH_STAGES, ['spec_draft'])

    def test_prefill_capture_does_not_reuse_live_index_buffers(self):
        # SGLang shares these buffers across consecutive graph instances.
        live = [1]
        old = NS(buffers=NS(reset_index_buffers=live.clear))
        mr = NS(eager_runner=object(), prefill_cuda_graph_runner=old,
                decode_cuda_graph_runner=None, init_decode_cuda_graph=Mock())

        def capture(**kwargs):
            if live:
                raise RuntimeError('previous request mask is still in use')
            return NS(runner=old)

        native = NS(drop_elastic_cuda_graph_state=Mock(), capture_prefill_graph=capture)
        with patch.dict(sys.modules, {self.setup_module: native}):
            self.assertTrue(hook._recapture_code_graphs_cleanly(mr))
        self.assertFalse(live)

    def test_attention_update_resets_inputs_before_releasing_graphs(self):
        calls = []
        old = NS(buffers=NS(reset_index_buffers=lambda: calls.append('reset')))
        mr = NS(eager_runner=object(), prefill_cuda_graph_runner=old,
                decode_cuda_graph_runner=None, init_attention_backends=lambda: calls.append('backend'))
        native = NS(drop_elastic_cuda_graph_state=lambda **_: calls.append('drop'))
        with patch.dict(sys.modules, {self.setup_module: native}), patch.object(hook, '_call_recapture_all', return_value=True):
            hook._apply_hot_sched(NS(tp_worker=NS(model_runner=mr)),
                                  {'updates': {'linear_attn_verify_backend': 'flashinfer'}})
        self.assertEqual(calls, ['reset', 'drop', 'backend'])

    def test_draft_reuses_only_sanitized_inputs(self):
        calls = []
        draft = NS(cuda_graph_runner=NS(buffers=NS(reset_index_buffers=lambda: calls.append('draft'))),
                   cuda_graph_runner_for_draft_extend=NS(buffers=NS(reset_index_buffers=lambda: calls.append('extend'))))
        worker = NS(draft_worker=draft, init_cuda_graphs=lambda: calls.append('capture'))
        hook._maybe_recapture_draft_worker_graphs(NS(draft_worker=worker))
        self.assertEqual(calls, ['draft', 'extend', 'capture'])

    def test_release_old_draft_graphs_before_target_capture(self):
        calls = []

        def runner(name):
            return NS(backend=NS(cleanup=lambda: calls.append(name)))

        def capture(**kwargs):
            calls.append('capture target')
            return NS(runner=runner('new'))

        mr = NS(eager_runner=object(), prefill_cuda_graph_runner=runner('target prefill'),
                decode_cuda_graph_runner=runner('target verify'), init_decode_cuda_graph=Mock())
        draft_mr = NS(prefill_cuda_graph_runner=runner('draft prefill'), eager_runner=object())
        draft = NS(draft_runner=draft_mr, cuda_graph_runner=runner('draft decode'),
                   cuda_graph_runner_for_draft_extend=None)
        dw = NS(draft_worker=draft, init_cuda_graphs=lambda: calls.append('capture draft'))
        native = NS(drop_elastic_cuda_graph_state=lambda **kw: kw['decode_runner'].backend.cleanup(),
                    capture_prefill_graph=capture)
        with patch.dict(sys.modules, {self.setup_module: native}):
            self.assertTrue(hook._recapture_code_graphs_cleanly(mr, NS(draft_worker=dw)))
        self.assertCountEqual(calls[:-2], ['target prefill', 'target verify', 'draft prefill', 'draft decode'])
        self.assertEqual(calls[-2:], ['capture target', 'capture draft'])

    def test_decode_only_change_cannot_leave_a_live_prefill_on_the_draft_pool(self):
        mr = NS(eager_runner=object(), prefill_cuda_graph_runner=object())
        scheduler = NS(draft_worker=NS(init_cuda_graphs=Mock()))
        with patch.object(hook, '_recapture_code_graphs_cleanly') as all_graphs, \
                patch.object(hook, '_recapture_decode_graph_cleanly') as decode:
            hook._call_recapture_decode(mr, scheduler)
            all_graphs.assert_called_once_with(mr, scheduler=scheduler)
            decode.assert_not_called()

    def test_decode_bucket_change_also_rebuilds_shared_prefill_without_a_draft(self):
        mr = NS(eager_runner=object(), prefill_cuda_graph_runner=object())
        scheduler = NS(tp_worker=NS(model_runner=mr), draft_worker=None)
        with patch.object(hook, '_mutate_live_cuda_graph_config_in_place', return_value=True), \
                patch.object(hook, '_recapture_code_graphs_cleanly', return_value=True) as both, \
                patch.object(hook, '_recapture_decode_graph_cleanly', return_value=True) as decode:
            hook._apply_hot_sched(scheduler, {'updates': {'cuda_graph_bs_decode': [1, 2, 4, 8, 16, 20, 344]}})
            both.assert_called_once_with(mr)
            decode.assert_not_called()

    def test_decode_bucket_change_keeps_eager_prefill(self):
        mr = NS(eager_runner=object())
        with patch.object(hook, '_recapture_code_graphs_cleanly') as both, \
                patch.object(hook, '_recapture_decode_graph_cleanly') as decode:
            for runner in (None, mr.eager_runner):
                mr.prefill_cuda_graph_runner = runner
                hook._call_recapture_decode(mr, NS(draft_worker=None))
            self.assertEqual(decode.call_count, 2)
            both.assert_not_called()

    def test_kunlun_preserves_boot_graph_with_captured_prefill(self):
        mr = NS(eager_runner=object(), prefill_cuda_graph_runner=object(),
                decode_cuda_graph_runner=object(), server_args=NS(attention_backend='kunlun'))
        self.assertFalse(hook._call_recapture_decode(mr, NS(draft_worker=None)))
        self.assertEqual(hook._LAST_GRAPH_STAGES, ['kunlun_decode_graph_preserved'])
