"""Concurrent scheduling, maintenance coalescing and rollback fault contracts."""
import concurrent.futures
import pathlib
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

from redrsi_serve.board import PatchRequest, SharedOptimizationBoard
from redrsi_serve.scheduler_and_agents import CentralGPUScheduler, _QueuedItem
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve import sglang_hot_hook as hook


def req(n):
    return PatchRequest(req_id=str(n), agent_id='agent_'+str(n), role='schedule',
                        target_scope='scheduler', hypothesis='test', launch_updates={'chunked_prefill_size': 4096+n})


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name)
        self.board = SharedOptimizationBoard(root, 'test', 'cpu', 1, sol_stop_ratio=2)
        self.board.set_baseline('base', 100, 1000, {}, {})
        self.engine = types.SimpleNamespace(engine_dir=root, launch_cfg={}, gpu_count=1,
            model_path=root, gpu_name='cpu', speed_requests=1, speed_input_len=1, speed_output_len=1)
        self.scheduler = CentralGPUScheduler(self.engine, self.board)
        self.guard = patch('redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene', return_value=(True, '', {}))
        self.guard.start()

    def tearDown(self):
        self.scheduler.stop(wait=True)
        self.guard.stop()
        self.tmp.cleanup()
        hook._ACTIVE_BACKUP = None
        hook._GRAPH_DIRTY = False

    def accept(self, **kwargs):
        return dict(accepted=True, apply_mode='hot_sched', after_ms=90, after_tok_s=1111,
                    gpu_eval_sec=.01, git_commit='head'+kwargs['req'].req_id, byte_exact_passed=True)

    def test_three_agents_get_results_before_one_coalesced_profile(self):
        order = []
        self.engine.apply_verify_and_commit_or_revert = lambda **kw: (order.append('eval'+kw['req'].req_id) or self.accept(**kw))
        self.engine.collect_fast_profile_detailed = lambda **kw: (order.append('profile') or {'hotspots': []})
        futures = [self.scheduler.submit(req(i)) for i in range(3)]
        deadline = time.monotonic()+2
        while self.scheduler._ready_q.qsize()!=3 and time.monotonic()<deadline: time.sleep(.005)
        self.assertEqual(self.scheduler._ready_q.qsize(), 3)
        self.scheduler.start()
        for future in futures: self.assertTrue(future.result(timeout=2).accepted)
        self.assertEqual(order, ['eval0', 'eval1', 'eval2'])
        self.assertEqual(self.scheduler._pending_profile['coalesced_accepts'], 3)
        deadline = time.monotonic()+4
        while 'profile' not in order and time.monotonic()<deadline: time.sleep(.01)
        self.assertEqual(order, ['eval0', 'eval1', 'eval2', 'profile'])

    def test_queue_publish_does_not_release_another_agents_gpu_lock(self):
        self.board.set_gpu_lock_state(True, holder='owner', stage='accuracy')
        self.scheduler.submit(req(1))
        deadline=time.monotonic()+2
        while self.scheduler._ready_q.empty() and time.monotonic()<deadline:time.sleep(.005)
        self.scheduler._publish_queue()
        self.assertTrue(self.board.gpu_lock_live['locked'])
        self.assertEqual(self.board.gpu_lock_live['holder'], 'owner')
        self.assertEqual(self.board.gpu_lock_live['stage'], 'accuracy')

    def test_observed_cost_prioritizes_short_work_but_aging_prevents_starvation(self):
        slow=_QueuedItem(0,1,req(1),concurrent.futures.Future())
        fast=_QueuedItem(1,2,req(2),concurrent.futures.Future())
        self.scheduler._service_costs={'schedule':80,'code':4}
        for item in (slow,fast):self.scheduler._ready_q.put(item)
        self.assertIs(self.scheduler._next_ready_item(),fast)
        slow.queued_at=time.monotonic()-61
        self.scheduler._ready_q.put(_QueuedItem(0,3,req(3),concurrent.futures.Future(),kind='operator_probe'))
        self.assertIs(self.scheduler._next_ready_item(),slow)

    def test_dispatch_crash_settles_waiter_and_next_request_still_runs(self):
        self.engine.apply_verify_and_commit_or_revert=self.accept
        self.engine.collect_fast_profile_detailed=lambda **kw:{'hotspots':[]}
        real_event=self.scheduler._event
        injected=False
        def event(kind,item=None,**kw):
            nonlocal injected
            if kind=='started' and not injected:
                injected=True
                raise RuntimeError('injected dispatcher crash')
            return real_event(kind,item,**kw)
        self.scheduler._event=event
        self.scheduler.start()
        with self.assertRaisesRegex(RuntimeError,'dispatcher recovered'):
            self.scheduler.submit(req(1)).result(timeout=2)
        self.assertTrue(self.scheduler.submit(req(2)).result(timeout=4).accepted)
        self.assertTrue(self.scheduler._gpu_thread.is_alive())
        self.assertTrue(self.engine._server_dirty)

    def test_recovery_cannot_clear_dirty_state_when_numerical_gate_fails(self):
        engine=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        engine._server_dirty=True
        engine.start_or_restart_server=lambda:setattr(engine,'_server_dirty',False)
        engine._run_golden_accuracy=lambda **kw:(False,'changed output',[],b'')
        with self.assertRaisesRegex(RuntimeError,'numerical gate'):
            engine.ensure_accepted_service()
        self.assertTrue(engine._server_dirty)

    def test_graph_rollback_recaptures_before_returning_success(self):
        state={'weight':2};order=[]
        hook._ACTIVE_BACKUP={'restorers':[lambda:(state.update(weight=1),order.append('restore'))], 'graph_recaptured':True}
        hook._GRAPH_DIRTY=False
        scheduler=types.SimpleNamespace(tp_worker=types.SimpleNamespace(model_runner=object()))
        def capture(mr):
            self.assertEqual(state['weight'],1)
            order.append('capture')
            return True
        with patch.object(hook,'_recapture_code_graphs_cleanly',side_effect=capture):
            result=hook._revert_active(scheduler)
        self.assertTrue(result['ok'])
        self.assertEqual(order,['restore','capture'])
        self.assertFalse(hook._GRAPH_DIRTY)

    def test_dirty_graph_cannot_be_committed(self):
        hook._GRAPH_DIRTY=True
        self.assertFalse(hook._handle_orsi_command(types.SimpleNamespace(scheduler=types.SimpleNamespace()),
                                                  {'action':'commit'}))
        self.assertTrue(hook._GRAPH_DIRTY)

    def test_failed_capture_never_enters_collective_recovery_on_one_rank(self):
        scheduler=types.SimpleNamespace(chunked_prefill_size=8192,tp_worker=types.SimpleNamespace(model_runner=object()))
        with patch.object(hook,'_recapture_decode_graph_cleanly',side_effect=RuntimeError('capture failed')), \
             patch.object(hook,'_recapture_code_graphs_cleanly') as recapture:
            ok=hook._handle_orsi_command(types.SimpleNamespace(scheduler=scheduler),
                {'action':'hot_sched','updates':{'chunked_prefill_size':4096},'recapture_decode_graph':True})
        self.assertFalse(ok)
        self.assertEqual(scheduler.chunked_prefill_size,8192)
        recapture.assert_not_called()
        self.assertTrue(hook._GRAPH_DIRTY)
        self.assertFalse(hook._revert_active(scheduler)['ok'])


if __name__=='__main__': unittest.main()
