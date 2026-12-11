import concurrent.futures
import pathlib
import tempfile
import types
import unittest
import json
import threading

from redrsi_serve.operator_probe import validate_spec
from redrsi_serve.scheduler_and_agents import CentralGPUScheduler
from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.engine import ResidentSGLangEngine


def spec():
    return {'reference_module':'torch.nn.functional','reference_symbol':'silu',
            'candidate_source':'def candidate(x):\n    return reference(x)\n',
            'arguments':[{'tensor':{'shape':[16,4096],'dtype':'float16'}}]}


class OperatorProbeTests(unittest.TestCase):
    def test_leader_reply_waits_for_delayed_peer_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
            engine.run_dir=pathlib.Path(tmp);engine._server_dirty=False;engine.engine_kind='sglang'
            engine._hook_supported=True;engine.decode_host='';engine.gpu_count=2
            timers=[]
            def dispatch(command,**kwargs):
                prefix='operator_probe_'+command['probe_id']
                (engine.run_dir/(prefix+'.1.json')).write_text(json.dumps({'ok':True,'accuracy_passed':True}))
                timer=threading.Timer(.05,lambda:(engine.run_dir/(prefix+'.2.json')).write_text(json.dumps({'ok':True,'accuracy_passed':True})))
                timer.start();timers.append(timer)
                return True,{'ok':True}
            engine._send_hook_cmd=dispatch
            result=engine.run_operator_probe(spec())
            for timer in timers:timer.join()
            self.assertTrue(result['ok']);self.assertEqual(len(result['workers']),2)
            self.assertFalse(engine._server_dirty)

    def test_oversized_inputs_and_top_level_execution_are_rejected_before_gpu(self):
        request=spec();request['arguments'][0]['tensor']['shape']=[100000,100000]
        with self.assertRaisesRegex(ValueError,'512 MiB'):validate_spec(request)
        request=spec();request['candidate_source']='print("unexpected")\ndef candidate(x):return x'
        with self.assertRaisesRegex(ValueError,'module scope'):validate_spec(request)

    def test_probe_uses_scheduler_without_creating_an_accepted_engine_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);board=SharedOptimizationBoard(root,'model','device',1,sol_stop_ratio=2)
            board.set_baseline('base',100,1000,{}, {})
            engine=types.SimpleNamespace(run_operator_probe=lambda payload:{'ok':True,'accuracy_passed':True,'speedup':.5})
            scheduler=CentralGPUScheduler(engine,board);scheduler.start()
            try:
                result=scheduler.submit_probe('agent_kernel_norm','kernel_norm',spec()).result(timeout=3)
                self.assertEqual(result['speedup'],.5)
                self.assertEqual(board.current_commit,'base')
                self.assertEqual(len(board.accepted_ledger),0)
                self.assertEqual(len(board.rejected_ledger),0)
                self.assertTrue((root/'operator_probes.jsonl').is_file())
                self.assertFalse(board.gpu_lock_live['locked'])
            finally:scheduler.stop(wait=True)


if __name__=='__main__':unittest.main()
