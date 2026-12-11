import concurrent.futures
import json
import pathlib
import tempfile
import threading
import types
import unittest

from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.direct_goal import DirectGoalRunner
from redrsi_serve.engine import ResidentSGLangEngine


class DirectControlTests(unittest.TestCase):
    def test_operator_probe_stop_cancels_pending_probe(self):
        from redrsi_serve.operator_probe import queued_probe_callback
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            board = SharedOptimizationBoard(root / 'run', 'm', 'test', 1)
            board.set_baseline('base', 100, 1000, {}, {})
            spec = {
                'probe_kind': 'operator_compare',
                'reference_module': 'torch',
                'reference_symbol': 'sin',
                'candidate_source': 'def candidate(x): return x.sin()',
                'arguments': [{'tensor': {'shape': [4], 'dtype': 'float32'}}],
            }
            stop = threading.Event()
            future = concurrent.futures.Future()

            def enqueue(*args):
                stop.set()
                return future

            scheduler = types.SimpleNamespace(submit_probe=enqueue)
            result = queued_probe_callback(scheduler, board, 'spec', 'kernel_attn', {}, stop)(spec)
            self.assertFalse(result['ok'])
            self.assertTrue(future.cancelled())

    def test_direct_goal_blocks_context_schema_and_probe_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            eng = root / 'engine'
            eng.mkdir()
            board = SharedOptimizationBoard(root / 'run', 'm', 'H800', 8)
            board.set_environment_metadata(
                {'chunked_prefill_size': {'is_bool': False, 'choices': None}},
                {'vendor': 'nvidia', 'count': 8},
                {'arch_summary': {'architectures': ['Qwen3ForCausalLM']}},
                profiler_report={'stage_waterfall': {'prefill_ms': 10}, 'live_python_hotpaths': [{'file_path': 'x.py'}]},
            )
            board.set_baseline(
                'base',
                100.0,
                1000.0,
                {'tp_size': 8},
                {'sol_max_output_tok_s': 4500.0, 'total_sol_ms': 22.0},
                hotspots=[{'kernel': 'k1', 'share_pct': 50.0}],
            )
            captured_prompts = []

            def fake_llm(sys_p, usr_p, **kw):
                captured_prompts.append(json.loads(usr_p))
                return {'action': 'tool', 'tool': 'request_micro_probe', 'args': {}}, 1.0, 20.0

            probe_called = []
            scheduler = types.SimpleNamespace(submit_probe=lambda *a, **k: probe_called.append(True))
            runner = DirectGoalRunner('direct', types.SimpleNamespace(chat_json_with_stats=fake_llm), scheduler, board, eng)
            runner.run_one_workflow_round(threading.Event())

            rt = captured_prompts[0]['runtime']
            for forbidden_key in (
                'stage_waterfall', 'roofline', 'sol_ratio_pct', 'hotspots',
                'profiler_verified_python_hotpaths', 'workload_observation',
                'your_allowed_acl', 'hot_resident_launch_keys', 'valid_launch_flags_schema',
                'model_arch_summary', 'runtime_context',
            ):
                self.assertNotIn(forbidden_key, rt)
            self.assertNotIn('request_micro_probe', rt['tool_arguments'])
            self.assertNotIn('inspect_runtime_state', rt['tool_arguments'])
            self.assertEqual(probe_called, [])
            self.assertFalse(runner.history[-1]['result']['ok'])
            self.assertIn('not available in bare direct-goal mode', runner.history[-1]['result']['error'])

    def test_disable_hot_runtime_turns_off_hot_hooks_and_weight_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdl = root / 'model'
            mdl.mkdir()
            (mdl / 'config.json').write_text('{"architectures":["Qwen3ForCausalLM"]}')
            eng_src = root / 'eng_src'
            (eng_src / 'python' / 'sglang' / 'srt' / 'weight_cache').mkdir(parents=True)
            (eng_src / 'python' / 'sglang' / 'srt' / 'weight_cache' / 'daemon.py').write_text('# stub\n')
            eng = ResidentSGLangEngine(
                run_dir=root / 'run',
                model_path=mdl,
                source_engine_dir=eng_src,
                engine_kind='sglang',
                weight_resident_only=True,
                disable_hot_runtime=True,
                skip_runtime_profiling=True,
            )
            self.assertFalse(eng.weight_resident_only)
            self.assertFalse(eng._has_hot_code_channel())
            self.assertFalse(eng._supports_sglang_ipc_weight_cache({'tp_size': 1}))
            eng._install_hot_hook_shim()
            self.assertFalse((eng.hook_dir / 'sitecustomize.py').exists())
            self.assertEqual(eng.build_env()['OPEN_RSI_V12_HOT_HOOK'], '0')

    def test_free_tool_loop_uses_same_transaction_evaluator(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            eng = root / 'engine'
            eng.mkdir()
            (eng / 'layer.py').write_text('def f(x): return x\n')
            board = SharedOptimizationBoard(root / 'run', 'm', 'test', 1)
            board.set_baseline('base', 100, 1000, {}, {})
            actions = iter([
                {'action': 'tool', 'tool': 'read_file_range', 'args': {'path': 'layer.py', 'start_line': 1}},
                {'action': 'submit', 'target_scope': 'layer.f', 'hypothesis': 'combined change',
                 'edits': [{'file_path': 'layer.py', 'symbol_name': 'f', 'search_code': 'return x', 'replace_code': 'return x + 0'}],
                 'launch_updates': {'chunked_prefill_size': 8192}},
                {'action': 'finish', 'summary': 'finished control test'},
            ])
            llm = types.SimpleNamespace(chat_json_with_stats=lambda *a, **k: (next(actions), 1, 10))
            seen = []

            def submit(req):
                seen.append(req)
                f = concurrent.futures.Future()
                f.set_result(board.record_attempt(
                    req, accepted=False, apply_mode='structural_reload', reject_reason='no gain',
                    eval_telemetry={'rebound_call_counts': {'secret': 5}},
                ))
                return f

            runner = DirectGoalRunner('direct', llm, types.SimpleNamespace(submit=submit), board, eng)
            stop = threading.Event()
            runner.run_one_workflow_round(stop)
            self.assertIn('def f', runner.history[-1]['result']['content'])
            runner.run_one_workflow_round(stop)
            self.assertEqual(seen[0].role, 'global_coordinator')
            self.assertEqual(len(seen[0].edits), 1)
            self.assertEqual(seen[0].launch_updates, {'chunked_prefill_size': 8192})
            self.assertNotIn('eval_telemetry', runner.history[-1]['result'])
            runner.run_one_workflow_round(stop)
            self.assertTrue(board.should_stop()[0])


if __name__ == '__main__':
    unittest.main()
