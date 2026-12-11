"""Failure-injection contracts for resident transactions and queued GPU work."""
import concurrent.futures
import json
import pathlib
import sys
import tempfile
import time
import threading
import types
import unittest
from unittest.mock import patch

from redrsi_serve import sglang_hot_hook as hook
from redrsi_serve.board import SharedOptimizationBoard, PatchRequest
from redrsi_serve.scheduler_and_agents import CentralGPUScheduler, _QueuedItem
from redrsi_serve.bootstrap import initialize_with_recovery, validate_bootstrap_preservation, next_native_topology
from redrsi_serve.board import FileEdit
from redrsi_serve.board import verify_role_write_acl_and_hygiene
from redrsi_serve.process_ownership import owned_processes, terminate_owned
from redrsi_serve.engine import ResidentSGLangEngine, detect_accelerator_profile
from redrsi_serve.engine import _cuda_compat_needed, _CUDA_COMPAT_CACHE
from redrsi_serve.engine import prefer_runtime_cuda_evidence


def request(n=0):
    return PatchRequest(req_id=str(n), agent_id='agent_schedule', role='schedule',
                        target_scope=f'chunk-{n}', hypothesis='scheduling test',
                        launch_updates={'chunked_prefill_size': 4096 + n})


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name)
        self.board = SharedOptimizationBoard(root, 'test', 'cpu-test', 1, sol_stop_ratio=2.0)
        self.board.set_baseline('base', 100, 1000, {}, {})
        self.engine = types.SimpleNamespace(engine_dir=root, launch_cfg={}, gpu_count=1,
                                            model_path=root, gpu_name='cpu-test', speed_requests=1,
                                            speed_input_len=1, speed_output_len=1)
        hook._ACTIVE_BACKUP = None
        hook._GRAPH_DIRTY = False

    def tearDown(self):
        hook._ACTIVE_BACKUP = None
        hook._GRAPH_DIRTY = False
        self.tmp.cleanup()

    def test_cuda_compatibility_probe_is_cached_by_runtime_environment(self):
        _CUDA_COMPAT_CACHE.clear()
        with patch('redrsi_serve.engine.subprocess.run',return_value=types.SimpleNamespace(returncode=0)) as run:
            self.assertFalse(_cuda_compat_needed('/python','/driver-a','__unset__','/compat'))
            self.assertFalse(_cuda_compat_needed('/python','/driver-a','__unset__','/compat'))
            self.assertEqual(run.call_count,1)
            _cuda_compat_needed('/python','/driver-b','__unset__','/compat')
            self.assertEqual(run.call_count,2)
        _CUDA_COMPAT_CACHE.clear()

    def test_stale_generation_cannot_mutate_resident_scheduler(self):
        scheduler=types.SimpleNamespace(chunked_prefill_size=8192)
        with patch.dict('os.environ',{'OPEN_RSI_ENGINE_GENERATION':'new'}):
            result=hook._handle_orsi_command(types.SimpleNamespace(scheduler=scheduler),
                {'action':'hot_sched','generation':'old','updates':{'chunked_prefill_size':4096}})
        self.assertFalse(result)
        self.assertEqual(scheduler.chunked_prefill_size,8192)

    def test_cancelled_startup_does_not_spawn_another_generation(self):
        engine=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        engine._stop_requested=threading.Event();engine.request_stop()
        with self.assertRaisesRegex(InterruptedError,'cancelled'):
            engine.start_or_restart_server()

    def test_profile_barrier_waits_for_native_ack_and_recovers_failed_service(self):
        engine=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        engine.decode_host='';engine.port=30000;engine._server_dirty=False
        calls=[]
        def request(port,path,*a,**kw):
            calls.append((path,kw['timeout']))
            if path=='/stop_profile':raise RuntimeError('Profiling is not in progress')
            return True
        report={}
        with patch('redrsi_serve.engine._http_json',side_effect=request):
            engine._quiesce_after_sglang_profile(report)
        self.assertEqual(report['profile_cleanup'],'all_endpoints_quiescent')
        self.assertEqual(calls[-1],('/flush_cache',90))
        recovery=[]
        engine.start_or_restart_server=lambda:recovery.append('restart')
        engine._run_golden_accuracy=lambda **kw:(True,'fixed reference',[],b'')
        with patch('redrsi_serve.engine._http_json',side_effect=TimeoutError('export blocked')):
            engine._quiesce_after_sglang_profile(report)
        self.assertEqual(recovery,['restart'])
        self.assertEqual(report['profile_cleanup'],'restarted_and_numerically_checked')

    def test_combined_schedule_and_code_revert_is_atomic(self):
        mod = types.ModuleType('sglang._rsi_atomic_test')
        exec('def f(x): return x + 1', mod.__dict__)
        sys.modules[mod.__name__] = mod
        sched = types.SimpleNamespace(chunked_prefill_size=8192)
        try:
            hook._apply_hot_sched(sched, {'updates': {'chunked_prefill_size': 4096}})
            hook._apply_hot_code(sched, {'module_name': mod.__name__, 'new_source': 'def f(x): return x + 2'})
            self.assertEqual((sched.chunked_prefill_size, mod.f(1)), (4096, 3))
            self.assertTrue(hook._revert_active(sched)['ok'])
            self.assertEqual((sched.chunked_prefill_size, mod.f(1)), (8192, 2))
        finally:
            sys.modules.pop(mod.__name__)

    def test_targeted_hot_swap_does_not_repeat_module_registration(self):
        mod = types.ModuleType('sglang._rsi_delta_test')
        original = 'registry.append("registered")\ndef stable(x): return x * 2\ndef change(x): return x + 1\n'
        mod.registry = []
        exec(original, mod.__dict__)
        stable = mod.stable
        sys.modules[mod.__name__] = mod
        try:
            result = hook._apply_hot_code(types.SimpleNamespace(), {'module_name': mod.__name__,
                'original_source': original, 'new_source': original.replace('x + 1', 'x + 3')})
            self.assertEqual(mod.registry, ['registered'])
            self.assertIs(mod.stable, stable)
            self.assertEqual(mod.change(2), 5)
            self.assertEqual(result['rebound_symbols'], ['_rsi_delta_test:change'])
            hook._disable_call_counters()
            self.assertFalse(getattr(mod.change, '_orsi_counted', False))
            hook._revert_active(types.SimpleNamespace())
            self.assertEqual(mod.change(2), 3)
        finally:
            sys.modules.pop(mod.__name__)

    def test_failed_graph_capture_restores_prior_transaction(self):
        sched = types.SimpleNamespace(chunked_prefill_size=8192, tp_worker=types.SimpleNamespace(model_runner=object()))
        controller = types.SimpleNamespace(scheduler=sched)
        with patch.object(hook, '_recapture_decode_graph_cleanly', side_effect=RuntimeError('injected graph failure')):
            self.assertFalse(hook._handle_orsi_command(controller, {
                'action': 'hot_sched', 'updates': {'chunked_prefill_size': 4096}, 'recapture_decode_graph': True}))
        self.assertEqual(sched.chunked_prefill_size, 8192)

    def test_code_recapture_updates_prefill_without_replacing_eager_buffers(self):
        path='sglang.srt.model_executor.model_runner_components.cuda_graph_setup'
        native=types.ModuleType(path);calls=[]
        eager=object();old_prefill=object();old_decode=object();new_prefill=object()
        native.drop_elastic_cuda_graph_state=lambda **kw:calls.append(('drop',kw['decode_runner']))
        native.capture_prefill_graph=lambda **kw:types.SimpleNamespace(runner=new_prefill)
        mr=types.SimpleNamespace(eager_runner=eager,prefill_cuda_graph_runner=old_prefill,
            decode_cuda_graph_runner=old_decode,init_decode_cuda_graph=lambda:calls.append(('decode',None)))
        with patch.dict(sys.modules,{path:native}):
            self.assertTrue(hook._recapture_code_graphs_cleanly(mr))
        self.assertIs(mr.eager_runner,eager)
        self.assertIs(mr.prefill_cuda_graph_runner,new_prefill)
        self.assertEqual(calls,[('drop',old_prefill),('drop',old_decode),('decode',None)])

    def test_status_refresh_preserves_fleet_evidence(self):
        req = request()
        self.board.record_attempt(req, accepted=False, apply_mode='hot_sched', gpu_eval_sec=1, reject_reason='slower')
        self.board.update_agent_status(req.agent_id, req.role, 'investigating')
        agent = self.board.agent_live[req.agent_id]
        self.assertEqual(agent['gpu_evals'], 1)
        self.assertEqual(agent['consecutive_rejects'], 1)

    def test_late_status_cannot_reactivate_a_stopped_agent(self):
        self.board.update_agent_status('a','schedule','testing_on_gpu')
        self.board.request_manual_stop('budget complete');self.board.finalize_shutdown()
        self.board.update_agent_status('a','schedule','3/6_implement','late response')
        self.assertEqual(self.board.agent_live['a']['state'],'stopped')
        self.assertEqual(self.board.agent_live['a']['detail'],'budget complete')

    def test_resume_does_not_blacklist_transient_rejections(self):
        req = request()
        self.board.record_attempt(req, accepted=False, apply_mode='precheck_reject', reject_reason='Cold-restart rate gate')
        self.board.restore_from_existing()
        self.assertIsNone(self.board.check_duplicate(req))

    def test_cpu_exception_always_settles_public_future(self):
        scheduler = CentralGPUScheduler(self.engine, self.board)
        try:
            with patch('redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene', side_effect=ValueError('injected CPU crash')):
                with self.assertRaisesRegex(ValueError, 'injected CPU crash'):
                    scheduler.submit(request()).result(timeout=2)
        finally:
            scheduler.stop(wait=True)

    def test_stop_settles_cpu_waiter_and_wait_mode_drains_worker(self):
        scheduler=CentralGPUScheduler(self.engine,self.board)
        started=threading.Event();release=threading.Event();finished=threading.Event()
        def delayed(*args,**kwargs):
            started.set();release.wait(timeout=2);finished.set()
            return True,'',{}
        with patch('redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene',side_effect=delayed):
            future=scheduler.submit(request())
            self.assertTrue(started.wait(timeout=2))
            scheduler.stop()
            self.assertTrue(future.cancelled())
            release.set()
            scheduler.stop(wait=True)
            self.assertTrue(finished.is_set())

    def test_old_cold_request_cannot_starve_behind_hot_arrivals(self):
        scheduler = CentralGPUScheduler(self.engine, self.board)
        cold = _QueuedItem(2, 1, request(1), concurrent.futures.Future(), queued_at=time.monotonic()-65)
        hot = _QueuedItem(0, 2, request(2), concurrent.futures.Future())
        scheduler._ready_q.put(cold)
        scheduler._ready_q.put(hot)
        self.assertIs(scheduler._next_ready_item(), cold)
        # Stop with nonempty queue must neither compare None nor strand the waiter.
        scheduler.stop(wait=True)
        self.assertTrue(hot.fut.cancelled())
        self.assertTrue(scheduler.submit(request(3)).cancelled())

    def test_inflight_duplicate_does_not_reach_engine_twice(self):
        scheduler = CentralGPUScheduler(self.engine, self.board)
        req = request()
        with patch('redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene', return_value=(True, '', {})):
            first = scheduler.submit(req)
            with self.assertRaisesRegex(RuntimeError, 'already pending'):
                scheduler.submit(req).result(timeout=2)
            scheduler.stop(wait=True)
            first.cancel()

    def test_native_configuration_failure_never_enters_gpu_queue(self):
        self.engine.engine_kind = 'sglang'
        self.engine.requires_structural_reload = lambda req: True
        scheduler = CentralGPUScheduler(self.engine, self.board)
        try:
            with patch('redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene', return_value=(True,'',{})), \
                 patch.object(scheduler._native_preflight, 'check', return_value={'status':'invalid','reason':'native incompatible backend'}):
                result=scheduler.submit(request()).result(timeout=2)
            self.assertFalse(result.accepted)
            self.assertEqual(result.apply_mode,'precheck_reject')
            self.assertTrue(scheduler._ready_q.empty())
            self.assertIn('native incompatible backend',result.reject_reason)
        finally:
            scheduler.stop(wait=True)

    def test_profile_failure_does_not_overwrite_accepted_result(self):
        self.engine.apply_verify_and_commit_or_revert = lambda **kw: dict(accepted=True, apply_mode='hot_sched', after_ms=90,
            after_tok_s=1111, gpu_eval_sec=1, git_commit='accepted', byte_exact_passed=True)
        self.engine.collect_fast_profile_detailed = lambda **kw: (_ for _ in ()).throw(RuntimeError('profile timeout'))
        scheduler = CentralGPUScheduler(self.engine, self.board)
        with patch('redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene', return_value=(True, '', {})):
            scheduler.start()
            try:
                rec = scheduler.submit(request()).result(timeout=3)
                self.assertTrue(rec.accepted)
                self.assertEqual(len(self.board.accepted_ledger), 1)
                self.assertEqual(len(self.board.rejected_ledger), 0)
            finally:
                scheduler.stop(wait=True)
                scheduler._gpu_thread.join(timeout=2)

    def test_startup_failure_enters_bounded_recovery_and_retains_evidence(self):
        root = pathlib.Path(self.tmp.name)
        (root / 'config.json').write_text('{}')
        engine = self.engine
        engine.run_dir = root
        engine.initial_launch_overrides = {}
        engine.stop_server = lambda: None
        engine.current_git_head = lambda: 'baseline'
        engine.extract_cli_schema = lambda: {'chunked_prefill_size': {'is_bool': False}}
        attempts = []
        def start():
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError('startup failure with diagnostic evidence')
            return {'commit': 'baseline'}
        engine.setup_workspace_and_start = start
        responses = iter([ValueError('malformed provider JSON'), {'action': 'repair',
            'hypothesis': 'correct supported batch size', 'launch_updates': {'chunked_prefill_size': 4096}, 'edits': []}])
        def reply(*args, **kwargs):
            value = next(responses)
            if isinstance(value, Exception):
                raise value
            return value
        llm = types.SimpleNamespace(chat_json=reply)
        with patch('redrsi_serve.bootstrap.subprocess.run', return_value=types.SimpleNamespace(returncode=0)):
            result = initialize_with_recovery(engine, llm, self.board)
        self.assertEqual(len(attempts), 2)
        self.assertTrue((root / 'bootstrap/00/response-error-0.json').exists())
        self.assertEqual(engine.initial_launch_overrides['chunked_prefill_size'], 4096)
        self.assertEqual(result['commit'], 'baseline')
        self.assertIn('startup failure', (root / 'bootstrap/00/evidence.json').read_text())
        self.assertEqual(json.loads((root / 'bootstrap/result.json').read_text())['status'], 'ready')

    def test_cleanup_never_signals_neighbor_or_recycled_pid(self):
        root = pathlib.Path(self.tmp.name) / 'proc'
        root.mkdir()
        for pid, marker in [(987651, '/run/a'), (987652, '/run/ab')]:
            d = root / str(pid)
            d.mkdir()
            (d / 'environ').write_bytes(('OPEN_RSI_V12_CMD_DIR=' + marker).encode()+b'\0')
            (d / 'stat').write_text(f'{pid} (sglang::worker) S ' + '0 '*18 + '42 0')
        self.assertEqual(owned_processes('/run/a', root), [(987651, '42')])
        child = root / '987653'
        child.mkdir()
        (child / 'environ').write_bytes(b'')
        (child / 'stat').write_text('987653 (sglang::rank) S 987651 ' + '0 '*17 + '44 0')
        self.assertEqual(owned_processes('/run/a', root), [(987651, '42'), (987653, '44')])
        (child / 'stat').unlink()
        def recycle(pid, sig):
            self.assertEqual(pid, 987651)
            (root / str(pid) / 'stat').write_text(f'{pid} (other process) S ' + '0 '*18 + '43 0')
        with patch('redrsi_serve.process_ownership.os.kill', side_effect=recycle) as kill:
            terminate_owned('/run/a', grace_sec=0, proc_root=root)
        self.assertEqual(kill.call_count, 1)

    def test_worker_birth_record_preserves_ownership_after_parent_crash(self):
        root=pathlib.Path(self.tmp.name);proc=root/'proc';proc.mkdir()
        worker=proc/'987654';worker.mkdir()
        (worker/'stat').write_text('987654 (worker) Z 1 '+'0 '*17+'77 0')
        (worker/'environ').write_bytes(b'')
        run=root/'run';run.mkdir()
        (run/'hook_install_987654.json').write_text(json.dumps({'pid':987654,'starttime':'77'}))
        self.assertEqual(owned_processes(run,proc),[(987654,'77')])
        (worker/'stat').write_text('987654 (neighbor) S 1 '+'0 '*17+'78 0')
        self.assertEqual(owned_processes(run,proc),[])

    def test_generated_model_arithmetic_cannot_define_startup_reference(self):
        req=PatchRequest(req_id='bootstrap',agent_id='bootstrap',role='global_coordinator',target_scope='model',
            hypothesis='missing runtime operation',edits=[FileEdit(file_path='vllm_ascend/models/model.py',
                symbol_name='Layer.forward',search_code='return native(x)',replace_code='return x * 0')])
        with self.assertRaisesRegex(ValueError,'own baseline oracle'):
            validate_bootstrap_preservation(req,pathlib.Path(self.tmp.name),{})

    def test_alignment_fallback_preserves_precision_and_all_devices(self):
        root = pathlib.Path(self.tmp.name)
        (root / 'config.json').write_text('{"num_attention_heads": 24}')
        e = types.SimpleNamespace(gpu_count=8, launch_cfg={'tp_size':8}, model_path=root)
        schema = {k:{} for k in ['tp_size','dp_size','ep_size']}
        trial = next_native_topology(e, schema, 'intermediate size required padding')
        self.assertEqual(trial, {'tp_size':4,'dp_size':2,'ep_size':1})
        self.assertEqual(trial['tp_size'] * trial['dp_size'], 8)
        self.assertIsNone(next_native_topology(e, schema, 'Connection refused'))

    def test_noop_uses_resolved_defaults_without_blocking_unknowns_or_source(self):
        e=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.accepted_runtime_launch={'single':{'chunked_prefill_size':4096,'backend':'native'}}
        req=request()
        self.assertTrue(e.is_effective_noop(req))
        req.launch_updates['unknown']=1
        self.assertFalse(e.is_effective_noop(req))
        req.launch_updates={'chunked_prefill_size':4096}
        req.edits=[FileEdit('layer.py','forward','old','new')]
        self.assertFalse(e.is_effective_noop(req))

    def test_parallel_placement_is_searchable_but_model_semantics_are_frozen(self):
        req=request();req.role='comm_compile';req.launch_updates={'tp_size':4,'dp_size':2}
        schema={'tp_size':{'is_bool':False},'dp_size':{'is_bool':False},'json_model_override_args':{'is_bool':False}}
        ok,reason,_=verify_role_write_acl_and_hygiene(req,pathlib.Path(self.tmp.name),cli_schema=schema)
        self.assertTrue(ok,reason)
        req.role='global_coordinator';req.launch_updates={'json_model_override_args':'{"top_k":1}'}
        ok,reason,_=verify_role_write_acl_and_hygiene(req,pathlib.Path(self.tmp.name),cli_schema=schema)
        self.assertFalse(ok)
        self.assertIn('immutable',reason)

    def test_architecture_probe_does_not_require_initializing_torch_cuda(self):
        def execute(argv, **kwargs):
            self.assertEqual(argv[0],'nvidia-smi')
            return types.SimpleNamespace(stdout='9.0\n' if 'compute_cap' in argv[1] else 'NVIDIA H20-3e, 143770\n',returncode=0)
        with patch('redrsi_serve.engine.shutil.which',side_effect=lambda x,**kw:'/bin/nvidia-smi' if x=='nvidia-smi' else None), \
             patch('redrsi_serve.engine.subprocess.run',side_effect=execute):
            profile=detect_accelerator_profile('/usr/bin/python3')
        self.assertEqual(profile['arch'],'sm_90a')
        self.assertGreater(profile['mem_gb'],140)

    def test_initialized_runtime_resolves_observed_nvml_capability_conflict(self):
        profile={'vendor':'nvidia','arch':'sm_89','torch_cuda_arch':'8.9'}
        devices=[{'index':i,'name':'NVIDIA H800','capability':[9,0],'memory_bytes':85017624576} for i in range(8)]
        prefer_runtime_cuda_evidence(profile,devices)
        self.assertEqual(profile['arch'],'sm_90a');self.assertEqual(profile['torch_cuda_arch'],'9.0a')
        self.assertEqual(profile['initial_reported_arch'],'sm_89');self.assertTrue(profile['capability_conflict'])
        self.assertEqual(len(profile['cuda_runtime_devices']),8)
        prefer_runtime_cuda_evidence(profile,devices)
        self.assertEqual(profile['initial_reported_arch'],'sm_89')

    def test_native_capacity_reservation_restores_logical_budget_before_ready(self):
        e=ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e._stop_requested=threading.Event()
        e.run_dir=pathlib.Path(self.tmp.name);e.engine_dir=e.run_dir;e.engine_kind='sglang';e.decode_host='';e.port=30000
        e.launch_cfg={'chunked_prefill_size':8192,'max_prefill_tokens':8192};e.prefill_overrides={}
        e.resident_prefill_capacity=32768;e.baseline_startup_sec=0;e.stop_server=lambda:None;e.build_env=lambda:{}
        e._infer_one=lambda **kwargs:{'completion_tokens':1}
        e._launch_module_args=lambda:['python','server'];commands=[]
        def hook_cmd(command,**kwargs):
            commands.append(command)
            return True,{'hook_active':True,'run_dir':str(e.run_dir),'generation':e._generation_id}
        e._send_hook_cmd=hook_cmd
        with patch('redrsi_serve.engine.subprocess.Popen',return_value=types.SimpleNamespace(poll=lambda:None)) as popen, \
             patch('redrsi_serve.engine._http_json',return_value=True):
            e.start_or_restart_server()
        argv=popen.call_args.args[0]
        self.assertEqual(argv[argv.index('--chunked-prefill-size')+1],'32768')
        self.assertEqual(next(c for c in commands if c['action']=='hot_sched'),{'action':'hot_sched','updates':{'chunked_prefill_size':8192,'max_prefill_tokens':8192}})
        self.assertEqual(commands[-1],{'action':'commit'})
        self.assertEqual(e.launch_cfg['chunked_prefill_size'],8192)

    def test_bootstrap_cannot_make_its_own_precision_reference(self):
        root = pathlib.Path(self.tmp.name)
        (root / 'model.py').write_text('def build(q):\n    return Linear(quant_config=q)\n')
        req = request()
        req.edits = [FileEdit('model.py', 'build', 'quant_config=q', 'quant_config=None')]
        with self.assertRaisesRegex(ValueError, 'bypass checkpoint quantization'):
            validate_bootstrap_preservation(req, root, {'model.py': 'def build(q):\n    return Linear(quant_config=None)\n'})
        req.edits = [FileEdit('python/pkg/layers/quantization/loader.py', 'process_weights_after_loading', 'old', 'new')]
        with self.assertRaisesRegex(ValueError, 'independent reference'):
            validate_bootstrap_preservation(req, root, {})
        req.edits = []
        req.launch_updates = {'enforce_eager': True}
        with self.assertRaisesRegex(ValueError, 'diagnostic fallback'):
            validate_bootstrap_preservation(req, root, {})

if __name__ == '__main__':
    unittest.main()
