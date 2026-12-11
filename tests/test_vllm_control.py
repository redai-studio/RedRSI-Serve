import json
import pathlib
import tempfile
import types
import unittest
from unittest.mock import patch

from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.profile_trace import hardware_hotspots
from redrsi_serve.vllm_worker_extension import RSIWorkerExtension


class VllmControlTests(unittest.TestCase):
    def test_native_vllm_startup_hook_is_not_shadowed_by_sglang_shim(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
            e.hook_dir=pathlib.Path(tmp)/'hooks';e.csrc_build_dir=pathlib.Path(tmp)/'compiled'
            e.custom_launch_cmd='';e.engine_kind='sglang';e._install_hot_hook_shim()
            self.assertTrue((e.hook_dir/'sitecustomize.py').exists())
            e.engine_kind='vllm';e._install_hot_hook_shim()
            self.assertFalse((e.hook_dir/'sitecustomize.py').exists())
            self.assertTrue((e.hook_dir/'orsi_vllm_worker.py').exists())
            custom=e.hook_dir/'sitecustomize.py';custom.write_text('CUSTOM_STARTUP = True\n')
            e._install_hot_hook_shim()
            self.assertEqual(custom.read_text(),'CUSTOM_STARTUP = True\n')

    def test_every_dp_and_tp_rank_must_acknowledge_current_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
            engine.run_dir=pathlib.Path(tmp)
            engine._generation_id='current'
            engine.launch_cfg={'tensor_parallel_size':2,'data_parallel_size_local':2}
            workers=[{'ok':True,'run_dir':tmp,'generation':'current','rank':tp,'dp_rank':dp} for dp in range(2) for tp in range(2)]
            engine._vllm_control=lambda *a,**k:{'results':workers[:2]}
            with self.assertRaisesRegex(RuntimeError,'Incomplete'):
                engine._verify_vllm_workers()
            engine._vllm_control=lambda *a,**k:{'results':workers}
            self.assertEqual(len(engine._verify_vllm_workers()),4)
            workers[-1]['run_dir']='old-generation'
            with self.assertRaisesRegex(RuntimeError,'Incomplete'):
                engine._verify_vllm_workers()

    def test_device_trace_does_not_treat_cpu_operator_time_as_device_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace=pathlib.Path(tmp)/'trace.json'
            trace.write_text(json.dumps({'traceEvents':[
                {'ph':'X','cat':'cpu_op','name':'aten::mm','dur':100000},
                {'ph':'X','cat':'Ascend Hardware','name':'MatMul','dur':2000},
                {'ph':'X','cat':'kernel','name':'Norm','dur':1000}]}))
            result=hardware_hotspots([trace])
            self.assertEqual(result['device_event_ms'],3)
            self.assertEqual({x['kernel'] for x in result['hotspots']},{'MatMul','Norm'})
            trace.write_text(json.dumps([
                {'ph':'X','cat':'cpu_op','name':'aten::mm','dur':100000},
                {'ph':'X','cat':'Ascend Hardware','name':'NpuMatMul','dur':5000}]))
            result=hardware_hotspots([trace])
            self.assertEqual(result['device_event_ms'],5)
            self.assertEqual(result['hotspots'][0]['kernel'],'NpuMatMul')
            trace.write_text(json.dumps([
                {'ph':'X','pid':10,'name':'DeviceMatMul','dur':7000},
                {'ph':'X','pid':11,'name':'CPU launch','dur':90000},
                {'ph':'X','pid':12,'name':'Overlap summary','dur':80000},
                {'ph':'M','pid':10,'name':'process_name','args':{'name':'Ascend Hardware'}},
                {'ph':'M','pid':11,'name':'process_name','args':{'name':'CANN'}},
                {'ph':'M','pid':12,'name':'process_name','args':{'name':'Overlap Analysis'}}]))
            result=hardware_hotspots([trace])
            self.assertEqual(result['device_event_ms'],7)
            self.assertEqual(result['hotspots'][0]['kernel'],'DeviceMatMul')


if __name__=='__main__':unittest.main()
