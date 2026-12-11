import datetime
import pathlib
import tempfile
import unittest
from redrsi_serve.workload_observation import observe_sglang_workers


class WorkerObservationTests(unittest.TestCase):
    def test_window_rank_and_graph_samples_are_not_inferred_from_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'engine.log'
            path.write_text('\n'.join([
                '[2026-99-05 14:00:00 DP0 TP0] Prefill batch, #new-token: 99999',
                '[2026-12-05 14:00:00 DP0 TP0] Prefill batch, #new-token: 99999',
                '[2026-12-05 14:01:00 DP0 TP0] Prefill batch, #new-token: 9216, #running-req: 47, #queue-req: 60',
                '[2026-12-05 14:01:00 DP0 TP1] Prefill batch, #new-token: 9216',
                '[2026-12-05 14:01:00 DP1 TP0] Prefill batch, #new-token: 1024',
                '[2026-12-05 14:01:01 DP0 TP0] Decode batch, #running-req: 47, cuda graph: True',
                '[2026-12-05 14:01:01 DP1 TP0] Decode batch, #running-req: 4, cuda graph: False']))
            start=datetime.datetime(2026,12,5,14,0,59).timestamp()
            result=observe_sglang_workers([path],start,start+4)
            self.assertEqual(result['positive_load_max_min_ratio'],9)
            self.assertEqual(result['workers']['0']['logged_new_tokens'],9216)
            self.assertEqual(result['workers']['0']['decode_graph_true'],1)
            self.assertEqual(result['workers']['1']['decode_graph_false'],1)
            empty=observe_sglang_workers([path],start+100,start+200)
            self.assertEqual(empty['status'],'no_matching_log_samples')
            self.assertEqual(empty['workers'],{})


if __name__=='__main__':unittest.main()
