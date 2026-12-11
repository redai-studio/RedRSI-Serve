import json
import pathlib
import tempfile
import types
import unittest
from unittest.mock import patch

from redrsi_serve.reference_pack import save_pack, load_pack
from redrsi_serve.retest import summarize
from redrsi_serve.compare import trial_score
from redrsi_serve.engine import ResidentSGLangEngine


class FrozenReferenceTests(unittest.TestCase):
    def engine(self, root):
        return types.SimpleNamespace(model_path=root, current_git_head=lambda:'reference', speed_requests=2,
            speed_concurrency=2, speed_input_len=3, speed_output_len=2,
            golden_acc_inputs=[([1,2,3],2)], golden_acc_tokens=[[4,5]], golden_first_lps=[-.1],
            golden_tf_lps=[[-.1,-.2]], golden_acc_bytes=b'answer', tol_mean_p_diff=.025,
            tol_p95_p_diff=.095, tol_w_kl=.025, golden_speed_inputs=[[1,2,3],[7,8,9]],
            golden_probe_inputs=[[1,2]], total_prefill_tokens=6)

    def test_pack_load_freezes_inputs_and_tolerances(self):
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td);(root/'config.json').write_text('{}')
            e=self.engine(root); fp=root/'reference.json'; identity=save_pack(e,fp)
            e.golden_acc_tokens=[];e.tol_p95_p_diff=999
            self.assertEqual(load_pack(e,fp), identity)
            self.assertEqual(e.golden_acc_tokens,[[4,5]])
            self.assertEqual(e.tol_p95_p_diff,.095)
            e.speed_concurrency=3
            with self.assertRaisesRegex(ValueError,'workload differs'):load_pack(e,fp)

    def test_corruption_and_changed_model_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td);(root/'config.json').write_text('{}')
            e=self.engine(root);fp=root/'reference.json';save_pack(e,fp)
            (root/'config.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'different model'):load_pack(e,fp)
            (root/'config.json').write_text('{}')
            d=json.loads(fp.read_text());d['payload']['tolerances'][0]=99;fp.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,'integrity'):load_pack(e,fp)

    def test_no_claim_from_missing_arm_or_error(self):
        row=lambda arm,speed,error=0: {'cycle':0,'arm':arm,'result':{'output_tok_s':speed,'error_rate':error}}
        self.assertFalse(summarize([row('candidate',120)])['qualified'])
        self.assertFalse(summarize([row('baseline',100),row('candidate',120,1)])['qualified'])
        self.assertEqual(summarize([row('baseline',100),row('candidate',120)])['median_speedup'],1.2)

    def test_budget_score_excludes_late_acceptance(self):
        with tempfile.TemporaryDirectory() as td:
            run=pathlib.Path(td)
            (run/'search_protocol.json').write_text(json.dumps({'search_started_ts':100,'search_budget_minutes':1,
                'agent_mode':'parallel','reference_pack_sha256':'frozen'}))
            (run/'shared_board.json').write_text('{"baseline_tok_s":100}')
            rows=[{'attempt':{'accepted':True,'finished_ts':120,'after_tok_s':120}},
                  {'attempt':{'accepted':True,'finished_ts':165,'after_tok_s':200}}]
            (run/'attempts.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            score=trial_score(run)
            self.assertEqual(score['best_within_budget_tok_s'],120)
            self.assertEqual(score['late_accepts'],1)
            self.assertEqual(score['time_to_gain_sec']['10'],20)
            self.assertIsNone(score['time_to_gain_sec']['25'])

    def test_vllm_echo_uses_real_ids_and_excludes_new_generation_from_reference(self):
        e=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.engine_kind='vllm';e.launch_cfg={'model':'m'};e.model_path=pathlib.Path('/m');e.port=1
        response={'choices':[{'text':'abc','logprobs':{'tokens':['token_id:1','token_id:2','token_id:3'],
                    'token_logprobs':[None,-.2,-.3]}}],'usage':{'prompt_tokens':2,'completion_tokens':1}}
        with patch('redrsi_serve.engine._http_json',return_value=response) as http:
            value=e._infer_one(input_ids=[1,2],max_new_tokens=1,return_logprob=True,logprob_start_len=1)
            self.assertTrue(http.call_args.args[2]['return_tokens_as_token_ids'])
        self.assertEqual(value['input_ids'],[1,2]);self.assertEqual(value['input_logprobs'],[-.2])
        self.assertEqual(value['output_ids'],[3])
        response['choices'][0]['logprobs']['tokens']=['plain','text','tokens']
        with patch('redrsi_serve.engine._http_json',return_value=response):
            with self.assertRaisesRegex(ValueError,'real token IDs'):
                e._infer_one(input_ids=[1,2],max_new_tokens=1,return_logprob=True)

    def test_missing_or_nonfinite_reference_positions_cannot_pass(self):
        for candidate in ([[float('nan')]], [[]], []):
            with self.assertRaises(ValueError):
                ResidentSGLangEngine._compute_tf_divergence(candidate,[[-.1]])

    def test_candidate_cannot_downgrade_frozen_teacher_forcing_to_jaccard(self):
        e=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.golden_acc_inputs=[([10],2)];e.golden_acc_tokens=[[1,2]];e.golden_acc_bytes=b'old'
        e.golden_first_lps=[-.1];e.golden_tf_lps=[[-.1,-.1]];e._flush_cache=lambda:None
        e._infer_one=lambda **k:{'output_ids':[2,1],'output_logprobs':[-.1,-.1],'text':'changed'}
        e._query_teacher_forced_logprobs=lambda **k:None
        ok,reason,_,_=e._run_golden_accuracy()
        self.assertFalse(ok)
        self.assertIn('unavailable',reason)

if __name__=='__main__':unittest.main()
