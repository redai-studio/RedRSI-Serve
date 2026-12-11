import pathlib
import tempfile
import unittest
from redrsi_serve.diagnostics import summarize_log, terminal_startup_failure
from redrsi_serve.investigator import InvestigationToolbox


class DiagnosticsTests(unittest.TestCase):
    def test_real_agent_search_aliases_and_scope_are_honored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);(root/'tests').mkdir();(root/'python/managers').mkdir(parents=True)
            (root/'tests/test_args.py').write_text('max_prefill_tokens = 1\n')
            code=root/'python/managers/schedule_policy.py';code.write_text('max_prefill_tokens = 8192\nchunked_prefill_size = 4096\n')
            tool=InvestigationToolbox(engine_dir=root,runtime_snapshot={})
            result,fresh=tool.execute_tool('search_codebase',{'query':'max_prefill_tokens','max_results':40})
            self.assertTrue(fresh);self.assertEqual(result['matches'][0]['file'],'python/managers/schedule_policy.py')
            result,fresh=tool.execute_tool('search_codebase',{'pattern':'max_prefill_tokens|chunked_prefill_size',
                'glob':'**/managers/schedule_policy.py','max_results':60})
            self.assertEqual(result['match_count'],2)
            self.assertTrue(all(m['file']=='python/managers/schedule_policy.py' for m in result['matches']))
            result,fresh=tool.execute_tool('read_file_range',{'file_path':str(code),'start_line':2})
            self.assertTrue(fresh);self.assertIn('chunked_prefill_size',result['content'])
            result,_=tool.execute_tool('search_codebase',{'query':'x','glob':'../*.py'})
            self.assertFalse(result['ok'])
            with tempfile.TemporaryDirectory() as external:
                outside=pathlib.Path(external)/'secret.py';outside.write_text('max_prefill_tokens = 2')
                (root/'linked.py').symlink_to(outside)
                result,_=tool.execute_tool('search_codebase',{'query':'max_prefill_tokens'})
                self.assertNotIn('linked.py',[m['file'] for m in result['matches']])

    def test_worker_failure_does_not_require_launcher_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'startup.log'
            path.write_text('WARNING: optional kernel unavailable\nValueError: caught capability probe\n')
            self.assertEqual(terminal_startup_failure(path),'')
            with path.open('a') as f:
                f.write("(EngineCore_DP1) ERROR RuntimeError: Worker failed with error 'backend does not implement operation'\n")
            self.assertIn('does not implement operation',terminal_startup_failure(path))

    def test_early_loader_error_survives_long_repeated_rank_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'engine.log'
            path.write_text('Traceback (most recent call last):\nOSError: libdependency.so missing\n'+
                            'worker wrapper detail\n'*5000+'RuntimeError: Engine initialization failed\n')
            result=summarize_log(path)
            self.assertIn('libdependency.so missing',result)
            self.assertIn('Engine initialization failed',result)
            self.assertLess(len(result),26001)

    def test_only_registered_diagnostics_are_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);engine=root/'engine';engine.mkdir()
            log=root/'engine.log';log.write_text('first\nsecond\nthird\n')
            toolbox=InvestigationToolbox(engine_dir=engine,runtime_snapshot={},diagnostic_files={'startup':log})
            result,fresh=toolbox.execute_tool('read_diagnostic',{'name':'startup','start_line':2,'count':1})
            self.assertTrue(fresh);self.assertEqual(result['content'],'2: second')
            result,fresh=toolbox.execute_tool('read_diagnostic',{'name':'../engine.log'})
            self.assertFalse(fresh);self.assertFalse(result['ok'])


if __name__=='__main__':unittest.main()
