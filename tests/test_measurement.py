import unittest
import pathlib
import tempfile
from unittest.mock import patch
from redrsi_serve.measurement import require_complete_measurement
from redrsi_serve.engine import ResidentSGLangEngine


class MeasurementTests(unittest.TestCase):
    def test_validation_only_start_keeps_reference_gate_without_redundant_search_benchmarks(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=ResidentSGLangEngine.__new__(ResidentSGLangEngine);calls=[]
            e.prepare_workspace=lambda:{};e.start_or_restart_server=lambda:calls.append('start')
            e._lock_verified_golden_reference=lambda:calls.append('frozen_reference')
            e.refresh_accepted_runtime_launch=lambda:calls.append('runtime')
            e._run_speed_once=lambda:(_ for _ in ()).throw(AssertionError('unrequested calibration'))
            e.gpu_count=1;e.decode_host='';e.launch_cfg={};e.speed_concurrency=1;e.speed_requests=1;e.speed_output_len=32
            e.model_path=pathlib.Path(tmp);e.gpu_name='test';e.total_prefill_tokens=256;e.current_git_head=lambda:'head'
            e.engine_kind='sglang';e.topology_summary='test';e.accelerator_profile={};e.model_introspection={}
            e.slo_contract={};e.golden_acc_bytes=b'reference';e.best_probe_ms=0
            with patch('redrsi_serve.engine.compute_roofline_bounds',return_value={}):
                result=e.setup_workspace_and_start(collect_profile=False,calibrate_performance=False)
            self.assertEqual(calls,['start','frozen_reference','runtime'])
            self.assertFalse(result['performance_calibrated']);self.assertIsNone(result['baseline_ms'])

    def test_partial_batch_cannot_become_a_baseline_even_if_rate_was_rounded(self):
        valid={'latency_ms':100,'output_tok_s':1000,'error_rate':0,'errors':0}
        self.assertEqual(require_complete_measurement(valid),valid)
        for changes in ({'errors':1},{'error_rate':.01},{'latency_ms':float('nan')},{'output_tok_s':0}):
            with self.assertRaises(ValueError):require_complete_measurement({**valid,**changes})


if __name__=='__main__':unittest.main()
