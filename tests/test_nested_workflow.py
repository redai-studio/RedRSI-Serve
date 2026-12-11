"""End-to-end unit tests for Parallel Nested 6-Step RedRSI-Serve Workflow (`test_v12_nested_workflow.py`)."""

from __future__ import annotations

import json
import pathlib
import tempfile
import threading
import unittest
from unittest.mock import patch
from typing import Any, Dict, List, Tuple

from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.nested_workflow import (
    ParallelNestedWorkflowRunner,
    ThreadSafeTaskNotes,
    inspect_source_spans,
    load_universal_workflow_policy,
    launch_implementation_from_investigation,
    compute_workload_vs_launch_diagnostics,
)
from redrsi_serve.scheduler_and_agents import CentralGPUScheduler


class _FakeResidentEngine:
    def __init__(self, engine_dir: pathlib.Path, run_dir: pathlib.Path, model_path: pathlib.Path) -> None:
        self.engine_dir = engine_dir
        self.run_dir = run_dir
        self.model_path = model_path
        self.engine_kind = "sglang"
        self.gpu_name = "NVIDIA H800"
        self.gpu_count = 8
        self.decode_host = ""
        self.speed_requests = 48
        self.speed_concurrency = 48
        self.speed_input_len = 3840
        self.speed_output_len = 192
        self.total_prefill_tokens = 48 * 3840
        self.launch_cfg: Dict[str, Any] = {"max_running_requests": 32, "chunked_prefill_size": 8192}
        self.env_overrides: Dict[str, str] = {}

    def apply_verify_and_commit_or_revert(
        self,
        req: Any,
        candidate_sources: Dict[str, str],
        current_best_ms: float,
        min_gain_pct: float,
    ) -> Dict[str, Any]:
        for rel, src in candidate_sources.items():
            (self.engine_dir / rel).write_text(src, encoding="utf-8")
        return {
            "accepted": True,
            "apply_mode": "hot_code" if candidate_sources else "hot_sched",
            "after_ms": current_best_ms * 0.92,
            "after_tok_s": 780.0,
            "probe_ms": 2100.0,
            "byte_exact_passed": True,
            "unit_test_passed": True,
            "gpu_eval_sec": 7.4,
            "git_commit": "abc1234",
            "updated_launch": {**self.launch_cfg, **(req.launch_updates or {})},
            "eval_telemetry": {
                "apply_mode": "hot_code",
                "probe_ms": 2100.0,
                "rebound_call_counts": {"sglang.srt.layers.layernorm:RMSNorm.forward_native": 64},
            },
        }

    def collect_fast_profile_detailed(self, full_batch_ms: float = 0.0) -> Dict[str, Any]:
        return {
            "hotspots": [{"kernel": "[prefill] rmsnorm_kernel", "share_pct": 18.5, "self_ms": 42.0}],
            "live_python_hotpaths": [
                {"file_path": "python/sglang/srt/layers/layernorm.py", "symbol": "forward_native", "share_pct": 18.5}
            ],
            "stage_waterfall": {
                "single_req_ttft_ms": 120.0,
                "single_req_tpot_ms": 8.0,
                "estimated_prefill_share_pct": 60.0,
                "estimated_decode_share_pct": 40.0,
                "primary_bottleneck_stage": "prefill",
            },
        }


class _ScriptedWorkflowLLM:
    """Simulates a multi-step LLM executing Investigate -> Analyze -> Implement (bad typo) -> Self-Repair -> Adopt!"""

    def __init__(self) -> None:
        self.calls: List[str] = []

    def chat_json_with_stats(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        timeout: float = 150.0,
    ) -> Tuple[Dict[str, Any], float, float]:
        self.calls.append(system_prompt)
        # 1. Investigate step 1: read_file_range
        if "Bounded Investigative Coding Agent" in system_prompt and len(self.calls) == 1:
            return (
                {
                    "action": "tool",
                    "tool": "read_file_range",
                    "args": {"path": "python/sglang/srt/layers/layernorm.py", "start_line": 1, "end_line": 30},
                },
                1.2,
                85.0,
            )
        # 2. Investigate step 2: propose_candidate
        if "Bounded Investigative Coding Agent" in system_prompt:
            return (
                {
                    "action": "propose_candidate",
                    "summary": "Fuse variance epsilon addition in RMSNorm.forward_native",
                    "inspect_targets": [{"file": "python/sglang/srt/layers/layernorm.py", "symbol": "RMSNorm.forward_native"}],
                    "open_clues": ["Check fused quantization epilogue next"],
                },
                1.1,
                88.0,
            )
        # 3. Analyze step
        if "Step 2/6: Analyze" in system_prompt:
            return (
                {
                    "summary": "Optimize RMSNorm.forward_native variance rsqrt path",
                    "target_scope": "python/sglang/srt/layers/layernorm.py::RMSNorm.forward_native",
                    "inspect_targets": [{"file": "python/sglang/srt/layers/layernorm.py", "symbol": "RMSNorm.forward_native"}],
                    "fleet_actions": [],
                },
                1.4,
                82.0,
            )
        # 4. Implement step: first attempt intentionally has non-matching `search` to trigger Step 4 CPU Self-Repair!
        if "Step 3/6: Implement" in system_prompt and "CPU 快速预检阶段被拦截" not in user_prompt:
            return (
                {
                    "summary": "Fuse RMSNorm rsqrt in forward_native",
                    "mechanism": "kernel_epilogue_prologue_fusion",
                    "target_scope": "python/sglang/srt/layers/layernorm.py::RMSNorm.forward_native",
                    "launch_overrides": {},
                    "env_overrides": {},
                    "search_replace_blocks": [
                        {
                            "file": "python/sglang/srt/layers/layernorm.py",
                            "symbol": "RMSNorm.forward_native",
                            "search": "return x * NON_EXISTENT_LINE",
                            "replace": "return x * inv_rms",
                        }
                    ],
                    "test_content": "",
                },
                1.5,
                90.0,
            )
        # 5. Step 4 Self-Repair #1: uses the exact verbatim snippet attached in the error prompt!
        return (
            {
                "summary": "Fuse RMSNorm rsqrt in forward_native",
                "mechanism": "kernel_epilogue_prologue_fusion",
                "target_scope": "python/sglang/srt/layers/layernorm.py::RMSNorm.forward_native",
                "launch_overrides": {},
                "env_overrides": {},
                "search_replace_blocks": [
                    {
                        "file": "python/sglang/srt/layers/layernorm.py",
                        "symbol": "RMSNorm.forward_native",
                        "search": "        var = x.pow(2).mean(dim=-1, keepdim=True)\n        return x * (var + self.eps).rsqrt()",
                        "replace": "        inv_rms = (x.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()\n        return x * inv_rms",
                    }
                ],
                "test_content": "",
            },
            1.3,
            92.0,
        )


class TestNestedSixStepWorkflow(unittest.TestCase):
    def test_admission_diagnostic_accounts_for_dp_without_asserting_waves(self):
        notes = compute_workload_vs_launch_diagnostics(
            concurrency=48, requests=48, input_tokens=3840,
            accepted_launch={'max_num_seqs':32, 'data_parallel_size':4})
        self.assertIn('balanced_load_estimate=12', notes[0])
        self.assertNotIn('HIGH_LEVERAGE_WAVE_ALERT', str(notes))
        self.assertIn('does NOT prove serialized waves', notes[0])

    def test_launch_shortcut_never_discards_source_or_unknown_flags(self):
        acl = {'allowed_launch_keys':['chunked_prefill_size'],
               'valid_launch_flags_schema':{'chunked_prefill_size':{}}}
        decision = {'action':'propose_candidate','summary':'runtime-supported hypothesis',
                    'implementation':{'launch_overrides':{'chunked_prefill_size':16384}}}
        self.assertIsNotNone(launch_implementation_from_investigation(decision, acl))
        for extra in ({'edits':[{'file_path':'layer.py'}]}, {'env_overrides':{'X':'1'}},
                      {'launch_overrides':{'invented':1}}, {'decode_launch_updates':{'chunked_prefill_size':1}}):
            d = {**decision,'implementation':{**decision['implementation'],**extra}}
            self.assertIsNone(launch_implementation_from_investigation(d,acl))

    def test_launch_shortcut_keeps_cpu_repair_and_gpu_transaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp); eng_dir = root/'engine'; eng_dir.mkdir()
            model = root/'model'; model.mkdir(); (model/'config.json').write_text('{}')
            board = SharedOptimizationBoard(root/'run','Generic','NVIDIA H800',8)
            board.set_baseline('base',12000,700,{'chunked_prefill_size':8192},{})
            board.cli_schema = {'chunked_prefill_size':{'choices':['8192','16384']}}
            engine = _FakeResidentEngine(eng_dir,root/'run',model)
            scheduler = CentralGPUScheduler(engine,board); scheduler.start()
            calls = []
            class LLM:
                def chat_json_with_stats(self, system, user, **kw):
                    calls.append(system)
                    if len(calls) == 1:
                        # Schema-known key, invalid enum value: still must hit
                        # the CPU gate and repair, not bypass it via shortcut.
                        return {'action':'propose_candidate','summary':'test coupled scheduling',
                                'implementation':{'launch_overrides':{'chunked_prefill_size':999}}}, .1, 10
                    return {'summary':'repaired after CPU gate',
                            'launch_overrides':{'chunked_prefill_size':16384}}, .1, 10
            runner = ParallelNestedWorkflowRunner(agent_id='schedule',role='schedule',mission='test',llm=LLM(),
                scheduler=scheduler,board=board,engine_dir=eng_dir,repo_root=pathlib.Path(__file__).resolve().parents[1],
                task_notes=ThreadSafeTaskNotes(root/'run'))
            try:
                with patch.object(runner,'_get_or_refresh_digest',return_value={}):
                    runner.run_one_workflow_round(threading.Event())
                self.assertEqual(len(calls),2)  # one decision + one CPU repair
                self.assertEqual(len(board.accepted_ledger),1)
                self.assertEqual(board.current_launch['chunked_prefill_size'],16384)
                evidence = root/'run/nested_workflows/schedule/round_001'
                self.assertTrue((evidence/'implement_repair_1.json').exists())
                self.assertEqual(json.loads((evidence/'analyze_output.json').read_text())['execution_path'],
                                 'schema_known_launch_from_investigation')
            finally:
                scheduler.stop()

    def test_dsml_tool_call_fallback_parser(self) -> None:
        from redrsi_serve.scheduler_and_agents import _extract_json_dict
        raw_dsml = (
            '<｜DSML｜function_calls>\n'
            '<｜DSML｜invoke name="read_file_range">\n'
            '<｜DSML｜parameter name="path" string="true">python/sglang/srt/layers/layernorm.py</｜DSML｜parameter>\n'
            '<｜DSML｜parameter name="start_line" string="false">1</｜DSML｜parameter>\n'
            '<｜DSML｜parameter name="end_line" string="false">80</｜DSML｜parameter>\n'
            '</｜DSML｜invoke>\n'
            '</｜DSML｜function_calls>'
        )
        parsed = _extract_json_dict(raw_dsml)
        self.assertEqual(parsed["action"], "tool")
        self.assertEqual(parsed["tool"], "read_file_range")
        self.assertEqual(parsed["args"]["start_line"], 1)

    def test_universal_policy_contains_zero_hardcoded_model_spoons(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        pol = load_universal_workflow_policy(repo_root)
        blob = json.dumps(pol, ensure_ascii=False).lower()
        for model_specific in ("llama-3", "mistral", "qwen-27b", "ds-v4.1", "hy4-flash"):
            self.assertNotIn(model_specific, blob)

    def test_end_to_end_nested_6step_workflow_with_investigator_and_cpu_self_repair(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            eng_dir = root / "engine"
            run_dir = root / "run"
            model_dir = root / "model"
            (eng_dir / "python/sglang/srt/layers").mkdir(parents=True)
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text(
                json.dumps({"model_type": "generic_moe", "architectures": ["GenericMoEForCausalLM"], "hidden_size": 4096, "num_hidden_layers": 32}),
                encoding="utf-8",
            )
            norm_fp = eng_dir / "python/sglang/srt/layers/layernorm.py"
            norm_fp.write_text(
                "class RMSNorm:\n"
                "    def __init__(self, eps: float = 1e-6):\n"
                "        self.eps = eps\n\n"
                "    def forward_native(self, x):\n"
                "        var = x.pow(2).mean(dim=-1, keepdim=True)\n"
                "        return x * (var + self.eps).rsqrt()\n",
                encoding="utf-8",
            )

            # Verify AST `inspect_source_spans` resolves exact method window
            spans = inspect_source_spans(eng_dir, [{"file": "python/sglang/srt/layers/layernorm.py", "symbol": "RMSNorm.forward_native"}])
            self.assertEqual(len(spans), 1)
            self.assertIn("def forward_native", next(iter(spans.values())))

            board = SharedOptimizationBoard(run_dir, "GenericMoE", "NVIDIA H800", 8)
            board.set_baseline(
                commit_sha="base001",
                latency_ms=12000.0,
                output_tok_s=700.0,
                launch_cfg={"max_running_requests": 32, "chunked_prefill_size": 8192},
                roofline_info={"total_sol_ms": 3000.0, "sol_max_output_tok_s": 2800.0},
                hotspots=[{"kernel": "[prefill] rmsnorm_kernel", "share_pct": 22.0, "self_ms": 50.0}],
                probe_ms=2300.0,
            )
            fake_eng = _FakeResidentEngine(eng_dir, run_dir, model_dir)
            sched = CentralGPUScheduler(fake_eng, board)  # type: ignore[arg-type]
            sched.start()
            try:
                notes = ThreadSafeTaskNotes(run_dir)
                llm = _ScriptedWorkflowLLM()
                runner = ParallelNestedWorkflowRunner(
                    agent_id="agent_kernel_norm",
                    role="kernel_norm",
                    mission="Optimize RMSNorm and activation kernels",
                    llm=llm,
                    scheduler=sched,
                    board=board,
                    engine_dir=eng_dir,
                    repo_root=repo_root,
                    task_notes=notes,
                )
                stop_ev = threading.Event()
                runner.run_one_workflow_round(stop_ev)

                # Must have executed: 2 Investigate steps + 1 Analyze + 1 Implement + 1 Self-Repair = 5 LLM calls!
                self.assertEqual(len(llm.calls), 5)
                self.assertEqual(len(board.accepted_ledger), 1)
                self.assertEqual(board.current_best_tok_s, 780.0)
                self.assertIn("inv_rms", norm_fp.read_text(encoding="utf-8"))
                # Shared TaskNotesManager must have recorded the adopted optimization!
                md = notes.render_markdown()
                self.assertIn("Adopted", md)
                self.assertIn("RMSNorm.forward_native", md)
                self.assertTrue((run_dir / "nested_workflows/agent_kernel_norm/round_001/implement_repair_1.json").is_file())
            finally:
                sched.stop()


if __name__ == "__main__":
    unittest.main()
