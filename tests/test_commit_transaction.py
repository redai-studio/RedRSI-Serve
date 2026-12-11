import json
import pathlib
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

from redrsi_serve.board import PatchRequest, FileEdit
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.source_control import clone_independent


class CommitTransactionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.tmp.name)
        self.git('init','-q');self.git('config','user.email','test@example.invalid');self.git('config','user.name','Test')
        (self.root/'layer.py').write_text('value = 1\n')
        self.git('add','layer.py');self.git('commit','-qm','baseline')
        self.base=self.git('rev-parse','HEAD').strip()
        e=self.engine=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.run_dir=self.root/'runtime';e.run_dir.mkdir()
        e.engine_dir=self.root;e.launch_cfg={'chunked_prefill_size':8192};e.env_overrides={}
        e.prefill_overrides={};e.decode_overrides={};e.decode_host='';e._hook_supported=True;e._server_dirty=False
        e.best_probe_ms=100;e.slo_contract={'max_error_rate':0};e.proc=types.SimpleNamespace(poll=lambda:None);e.port=30000
        e._run_golden_accuracy=lambda **kw:(True,'fixed screen passed',[],b'')
        metrics={'latency_ms':90,'output_tok_s':111,'error_rate':0}
        e._run_probe_once=lambda:dict(metrics);e._run_speed_once=lambda:dict(metrics)
        e.refresh_accepted_runtime_launch=lambda:None;e.failure_diagnostics=lambda:{}
        self.actions=[]
        e._send_hook_cmd=lambda cmd,**kw:(self.actions.append(cmd['action']) or True,{})
        self.req=PatchRequest(req_id='transaction',agent_id='a',role='schedule',target_scope='launch::chunked_prefill_size',
                              hypothesis='test',launch_updates={'chunked_prefill_size':16384})

    def tearDown(self):
        self.tmp.cleanup()

    def git(self,*args):
        return subprocess.run(['git',*args],cwd=self.root,text=True,capture_output=True,check=True).stdout

    def run_transaction(self):
        with patch('redrsi_serve.engine._http_json',return_value={}):
            return self.engine.apply_verify_and_commit_or_revert(self.req,{},100)

    def test_only_requested_source_and_snapshots_are_committed(self):
        (self.root/'__pycache__').mkdir();(self.root/'__pycache__/layer.pyc').write_bytes(b'runtime cache')
        (self.root/'runtime.log').write_text('retained outside commit')
        (self.root/'layer.py').write_text('value = 2\n')
        self.req.edits=[FileEdit(file_path='layer.py',symbol_name='',search_code='value = 1',replace_code='value = 2')]
        self.engine._git_commit_accepted(self.req,111)
        changed=set(self.git('diff','--name-only',self.base,'HEAD').splitlines())
        self.assertEqual(changed,{'layer.py','orsi_accepted_launch.json','orsi_accepted_stage_overrides.json'})
        self.assertTrue((self.root/'runtime.log').exists())

    def test_deep_lineage_snapshot_survives_unavailable_ancestor_objects(self):
        source=self.root
        for i in range(4):
            dest=self.root/f'ancestor{i}'
            subprocess.run(['git','clone','--shared',str(source),str(dest)],check=True,capture_output=True)
            source=dest
        target=self.root/'independent'
        clone_independent(source,target)
        self.assertFalse((target/'.git/objects/info/alternates').exists())
        objects=self.root/'.git/objects';hidden=self.root/'.git/objects-hidden';objects.rename(hidden)
        try:
            result=subprocess.run(['git','show','HEAD:layer.py'],cwd=target,capture_output=True,text=True,check=True)
            self.assertEqual(result.stdout,'value = 1\n')
        finally:
            hidden.rename(objects)

    def test_git_failure_reverts_without_finalizing_resident_patch(self):
        hook=self.root/'.git/hooks/pre-commit';hook.write_text('#!/bin/sh\nexit 1\n');hook.chmod(0o755)
        result=self.run_transaction()
        self.assertFalse(result['accepted']);self.assertNotIn('commit',self.actions);self.assertIn('revert',self.actions)
        self.assertEqual(self.git('rev-parse','HEAD').strip(),self.base)
        self.assertEqual(self.engine.launch_cfg['chunked_prefill_size'],8192)
        self.assertEqual(self.git('diff','--cached','--name-only'),'')
        self.assertFalse((self.root/'orsi_accepted_launch.json').exists())

    def test_failed_worker_finalize_restores_git_and_requires_runtime_recovery(self):
        def control(cmd,**kw):
            self.actions.append(cmd['action'])
            return cmd['action']!='commit',{'error':'one worker failed acknowledgement'}
        self.engine._send_hook_cmd=control
        result=self.run_transaction()
        self.assertFalse(result['accepted']);self.assertTrue(result['eval_telemetry']['recovery_required'])
        self.assertEqual(self.git('rev-parse','HEAD').strip(),self.base)
        self.assertEqual(self.git('diff','--cached','--name-only'),'')
        self.assertTrue(self.git('rev-parse','refs/orsi/rejected/transaction').strip())
        self.assertFalse((self.root/'orsi_accepted_launch.json').exists())

    def test_empty_overrides_are_persisted_and_foreign_index_is_preserved(self):
        self.engine.env_overrides={'SETTING':'1'};self.engine._git_commit_accepted(self.req,111)
        self.engine.env_overrides={};self.engine._git_commit_accepted(self.req,112)
        self.assertEqual(json.loads((self.root/'orsi_accepted_stage_overrides.json').read_text())['env'],{})
        (self.root/'foreign.txt').write_text('foreign staged work');self.git('add','foreign.txt')
        with self.assertRaisesRegex(RuntimeError,'pre-existing staged'):
            self.engine._git_commit_accepted(self.req,113)
        self.assertEqual(self.git('diff','--cached','--name-only').strip(),'foreign.txt')


if __name__=='__main__':unittest.main()
