"""Unit tests for RedRSI-Serve v12 Concise Multi-Agent Infra-RSI System."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import types
import unittest
from typing import Any, Dict, Optional

from redrsi_serve.board import (
    CudaExtensionSpec,
    FileEdit,
    PatchRequest,
    SharedOptimizationBoard,
    compute_roofline_bounds,
    verify_role_write_acl_and_hygiene,
)
from redrsi_serve.gui import render_terminal_frame
from redrsi_serve.scheduler_and_agents import CentralGPUScheduler, _extract_json_dict
from redrsi_serve.sglang_hot_hook import _apply_hot_code, _apply_hot_sched, _revert_active


class _FakeEngine:
    def __init__(self, engine_dir: pathlib.Path, model_path: pathlib.Path) -> None:
        self.engine_dir = engine_dir
        self.model_path = model_path
        self.gpu_name = "NVIDIA H20-3e"
        self.gpu_count = 4
        self.speed_requests = 24
        self.speed_input_len = 4096
        self.speed_output_len = 96
        self.launch_cfg: Dict[str, Any] = {"chunked_prefill_size": 8192}
        self._call_idx = 0

    def apply_verify_and_commit_or_revert(
        self,
        req: PatchRequest,
        candidate_sources: Optional[Dict[str, str]],
        current_best_ms: float,
        min_gain_pct: float = 0.35,
    ) -> Dict[str, Any]:
        self._call_idx += 1
        if "GAIN" in req.hypothesis:
            new_ms = round(current_best_ms * 0.90, 2)
            return {
                "accepted": True,
                "apply_mode": "hot_code" if candidate_sources else "hot_sched",
                "unit_test_passed": True,
                "byte_exact_passed": True,
                "after_ms": new_ms,
                "after_tok_s": round(2304.0 / (new_ms / 1000.0), 2),
                "gpu_eval_sec": 1.2,
                "git_commit": f"abc000{self._call_idx}",
                "updated_launch": dict(self.launch_cfg),
            }
        return {
            "accepted": False,
            "apply_mode": "hot_code",
            "unit_test_passed": True,
            "byte_exact_passed": False,
            "gpu_eval_sec": 0.8,
            "reject_reason": "Byte-exact lossless gate failed: Golden #0 token mismatch",
        }

    def collect_fast_profile(self) -> list[Dict[str, Any]]:
        return [{"kernel": "[prefill] hy4_ihc_kernel", "self_ms": 12.4, "share_pct": 18.5, "calls": 63}]


class TestRedRSIServeV12System(unittest.TestCase):
    def test_role_write_fences_and_ast_hygiene(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = pathlib.Path(td)
            ihc_p = eng / "python/sglang/kernels/ops/layernorm/hy4_ihc.py"
            ihc_p.parent.mkdir(parents=True, exist_ok=True)
            ihc_p.write_text(
                "class UnrelatedLayer:\n"
                "    def run(self, x):\n"
                "        return x + 1\n\n"
                "def hy4_ihc(x, w):\n"
                "    y = x * w\n"
                "    return y\n",
                encoding="utf-8",
            )
            bench_p = eng / "python/sglang/srt/layers/layernorm_benchmark.py"
            bench_p.parent.mkdir(parents=True, exist_ok=True)
            bench_p.write_text("def bench(): return 1\n", encoding="utf-8")

            # 1. Valid kernel_norm edit passes
            ok, msg, src = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="r1",
                    agent_id="agent_kernel_norm",
                    role="kernel_norm",
                    target_scope="hy4_ihc",
                    hypothesis="fuse op",
                    file_path="python/sglang/kernels/ops/layernorm/hy4_ihc.py",
                    symbol_name="hy4_ihc",
                    search_code="def hy4_ihc(x, w):\n    y = x * w\n    return y",
                    replace_code="def hy4_ihc(x, w):\n    return x * w",
                ),
                eng,
            )
            self.assertTrue(ok, msg)
            self.assertIn("return x * w", src["python/sglang/kernels/ops/layernorm/hy4_ihc.py"])

            # 1b. Arbitrary-count multi-edit (e.g. 5 simultaneous edits across multiple files + launch_updates) passes!
            dfly_p = eng / "python/sglang/srt/speculative/dfly_worker_v2.py"
            dfly_p.parent.mkdir(parents=True, exist_ok=True)
            dfly_p.write_text("def a(): return 1\ndef b(): return 2\ndef c(): return 3\n", encoding="utf-8")
            sched_p = eng / "python/sglang/srt/managers/scheduler.py"
            sched_p.parent.mkdir(parents=True, exist_ok=True)
            sched_p.write_text("def s1(): return 10\ndef s2(): return 20\n", encoding="utf-8")

            ok_multi, msg_multi, srcs_multi = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="rmulti",
                    agent_id="agent_schedule",
                    role="schedule",
                    target_scope="dfly_5_edits",
                    hypothesis="5 coordinated edits + DFLY flag",
                    edits=[
                        FileEdit("python/sglang/srt/speculative/dfly_worker_v2.py", "a", "def a(): return 1", "def a(): return 11"),
                        FileEdit("python/sglang/srt/speculative/dfly_worker_v2.py", "b", "def b(): return 2", "def b(): return 22"),
                        FileEdit("python/sglang/srt/speculative/dfly_worker_v2.py", "c", "def c(): return 3", "def c(): return 33"),
                        FileEdit("python/sglang/srt/managers/scheduler.py", "s1", "def s1(): return 10", "def s1(): return 100"),
                        FileEdit("python/sglang/srt/managers/scheduler.py", "s2", "def s2(): return 20", "def s2(): return 200"),
                    ],
                    launch_updates={"speculative_algorithm": "DFLY", "speculative_dfly_block_size": 6},
                ),
                eng,
                cli_schema={
                    "speculative_algorithm": {"is_bool": False, "choices": ["EAGLE", "DFLY", "NEXTN"]},
                    "speculative_dfly_block_size": {"is_bool": False, "choices": None},
                },
            )
            self.assertTrue(ok_multi, msg_multi)
            self.assertEqual(len(srcs_multi), 2)
            self.assertIn("return 33", srcs_multi["python/sglang/srt/speculative/dfly_worker_v2.py"])
            self.assertIn("return 200", srcs_multi["python/sglang/srt/managers/scheduler.py"])

            # 1c. Invalid CLI choice rejected immediately with exact valid choices list
            ok_bad_cli, msg_bad_cli, _ = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="rcli",
                    agent_id="agent_model_layer",
                    role="model_layer",
                    target_scope="launch::dsa_paged_mqa_logits_backend",
                    hypothesis="typo choice",
                    launch_updates={"dsa_paged_mqa_logits_backend": "deep_gemm"},
                ),
                eng,
                cli_schema={"dsa_paged_mqa_logits_backend": {"is_bool": False, "choices": ["auto", "deepgemm", "cutedsl"]}},
            )
            self.assertFalse(ok_bad_cli)
            self.assertIn("deepgemm", msg_bad_cli)

            # 2. Cross-role violation (kernel_moe touching layernorm) is blocked
            ok2, msg2, _ = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="r2",
                    agent_id="agent_kernel_moe",
                    role="kernel_moe",
                    target_scope="hy4_ihc",
                    hypothesis="illegal cross-role edit",
                    file_path="python/sglang/kernels/ops/layernorm/hy4_ihc.py",
                    symbol_name="hy4_ihc",
                    search_code="def hy4_ihc(x, w):\n    y = x * w\n    return y",
                    replace_code="def hy4_ihc(x, w):\n    return x * w",
                ),
                eng,
            )
            self.assertFalse(ok2)
            self.assertIn("write-fence blocked", msg2)

            # 3. Frozen benchmark file blocked
            ok3, msg3, _ = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="r3",
                    agent_id="agent_kernel_norm",
                    role="kernel_norm",
                    target_scope="bench",
                    hypothesis="tamper benchmark",
                    file_path="python/sglang/srt/layers/layernorm_benchmark.py",
                    search_code="def bench(): return 1",
                    replace_code="def bench(): return 999",
                ),
                eng,
            )
            self.assertFalse(ok3)
            self.assertIn("frozen core", msg3)

            # 4. Immutable launch key (quantization / tp_size) blocked
            ok4, msg4, _ = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="r4",
                    agent_id="agent_schedule",
                    role="schedule",
                    target_scope="launch::quantization",
                    hypothesis="cheat with fp8",
                    launch_updates={"quantization": "fp8"},
                ),
                eng,
            )
            self.assertFalse(ok4)
            self.assertIn("immutable", msg4)

            # 5. AST symbol fence blocks mutating UnrelatedLayer when claiming hy4_ihc
            ok5, msg5, _ = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="r5",
                    agent_id="agent_kernel_norm",
                    role="kernel_norm",
                    target_scope="hy4_ihc",
                    hypothesis="collateral mutation",
                    file_path="python/sglang/kernels/ops/layernorm/hy4_ihc.py",
                    symbol_name="hy4_ihc",
                    search_code="    def run(self, x):\n        return x + 1",
                    replace_code="    def run(self, x):\n        return x + 2",
                ),
                eng,
            )
            self.assertFalse(ok5)
            self.assertIn("AST symbol fence", msg5)

    def test_hot_hook_in_place_method_and_import_rebinding_with_instant_revert(self) -> None:
        kern_mod = types.ModuleType("sglang._test_v12_kern")
        exec(
            "def fast_op(v):\n    return v + 1\n\n"
            "class LiveDecoderLayer:\n"
            "    def __init__(self, weight):\n"
            "        self.weight = weight\n"
            "    def forward(self, x):\n"
            "        return fast_op(x) * self.weight\n",
            kern_mod.__dict__,
        )
        caller_mod = types.ModuleType("sglang._test_v12_caller")
        caller_mod.fast_op = kern_mod.fast_op  # simulates `from sglang._test_v12_kern import fast_op`
        sys.modules["sglang._test_v12_kern"] = kern_mod
        sys.modules["sglang._test_v12_caller"] = caller_mod

        try:
            # Already-instantiated resident layer holding "410GB weight" (e.g. weight=10)
            resident_layer = kern_mod.LiveDecoderLayer(weight=10)
            self.assertEqual(resident_layer.forward(3), 40)
            self.assertEqual(caller_mod.fast_op(3), 4)

            class _DummySched:
                chunked_prefill_size = 8192

            sched = _DummySched()
            res = _apply_hot_code(
                sched,
                {
                    "module_name": "sglang._test_v12_kern",
                    "new_source": (
                        "def fast_op(v):\n    return v + 100\n\n"
                        "class LiveDecoderLayer:\n"
                        "    def __init__(self, weight):\n"
                        "        self.weight = weight\n"
                        "    def forward(self, x):\n"
                        "        return fast_op(x) * self.weight + 7\n"
                    ),
                    "recapture_decode_graph": False,
                },
            )
            self.assertTrue(res["ok"])
            # Existing instance keeps its resident weight=10 AND runs new forward + rebound fast_op!
            self.assertEqual(resident_layer.weight, 10)
            self.assertEqual(resident_layer.forward(3), 1037)
            self.assertEqual(caller_mod.fast_op(3), 103)

            # Revert restores exact original behavior in <1ms while preserving weight=10
            rev = _revert_active(sched)
            self.assertTrue(rev["reverted"])
            self.assertEqual(resident_layer.weight, 10)
            self.assertEqual(resident_layer.forward(3), 40)
            self.assertEqual(caller_mod.fast_op(3), 4)

            # Hot sched update & revert
            _apply_hot_sched(sched, {"updates": {"chunked_prefill_size": 16384}})
            self.assertEqual(sched.chunked_prefill_size, 16384)
            _revert_active(sched)
            self.assertEqual(sched.chunked_prefill_size, 8192)
        finally:
            sys.modules.pop("sglang._test_v12_kern", None)
            sys.modules.pop("sglang._test_v12_caller", None)

    def test_central_scheduler_board_claims_dedup_and_roofline_stop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            eng_dir = root / "engine"
            norm_fp = eng_dir / "python/sglang/srt/layers/layernorm.py"
            norm_fp.parent.mkdir(parents=True, exist_ok=True)
            norm_fp.write_text("def rms_norm(x):\n    return x\n", encoding="utf-8")

            model_dir = root / "HF-Hy4-flash"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                '{"text_config": {"num_hidden_layers": 42, "hidden_size": 3072, "intermediate_size": 13824, '
                '"moe_intermediate_size": 1536, "routed_expert_hidden_size": 1536, "n_routed_experts": 512, '
                '"num_experts_per_tok": 16, "n_shared_experts": 1, "first_k_dense_replace": 1, '
                '"q_lora_rank": 1024, "kv_lora_rank": 512, "num_attention_heads": 32, "qk_head_dim": 256, "v_head_dim": 256}}',
                encoding="utf-8",
            )

            rf = compute_roofline_bounds(model_dir, "NVIDIA H20-3e", 4, 24 * 4096, 24 * 96, 24)
            self.assertGreater(rf["sol_max_output_tok_s"], 500.0)

            board = SharedOptimizationBoard(root / "run", "HF-Hy4-flash", "NVIDIA H20-3e", 4, sol_stop_ratio=0.85)
            # Set baseline close enough to SOL that a 10% latency drop crosses 85% SOL stopping criterion
            init_ms = round(rf["total_sol_ms"] / 0.79, 2)
            board.set_baseline("111aaaa", init_ms, round(2304.0 / (init_ms / 1000.0), 2), {"chunked_prefill_size": 8192}, rf)

            # Target claim lock blocks concurrent agent on same scope
            self.assertTrue(board.try_claim("agent_kernel_norm", "kernel_norm", "layernorm::rms_norm"))
            self.assertFalse(board.try_claim("agent_other", "kernel_norm", "layernorm::rms_norm"))
            board.release_claim("agent_kernel_norm", "layernorm::rms_norm")

            fake_eng = _FakeEngine(eng_dir, model_dir)
            sched = CentralGPUScheduler(fake_eng, board)  # type: ignore[arg-type]
            sched.start()
            try:
                # Submit winning hot_sched request -> accepted & triggers Roofline SOL stop!
                req_win = PatchRequest(
                    req_id="s1",
                    agent_id="agent_schedule",
                    role="schedule",
                    target_scope="launch::chunked_prefill_size",
                    hypothesis="GAIN via 16k prefill chunk",
                    launch_updates={"chunked_prefill_size": 16384},
                )
                rec = sched.submit(req_win).result(timeout=10.0)
                self.assertTrue(rec.accepted)
                stop_now, stop_why = board.should_stop()
                self.assertTrue(stop_now)
                self.assertIn("Roofline", stop_why)

                # Render Terminal-only GUI frame cleanly (verify zero HTML/Web server residue)
                frame = render_terminal_frame(board.full_dict())
                self.assertIn("RedRSI-Serve", frame)
                self.assertIn("Roofline SOL", frame)
                gui_src = (pathlib.Path(__file__).resolve().parents[1] / "redrsi_serve/gui.py").read_text(encoding="utf-8")
                self.assertNotIn("<!DOCTYPE html>", gui_src)
            finally:
                sched.stop()

    def test_extract_deepseek_json_with_think_tags_and_prose_braces(self) -> None:
        raw = (
            "<think>\nLet me analyze currentlaunch={\"a\": 1}...\n</think>\n"
            "Note: current dict {\"unused\": true}.\n"
            "```json\n{\"target_scope\": \"launch::chunked_prefill_size\", \"launch_updates\": {\"chunked_prefill_size\": 16384}}\n```"
        )
        parsed = _extract_json_dict(raw)
        self.assertEqual(parsed["target_scope"], "launch::chunked_prefill_size")

    def test_scenario_isolated_kb_and_universal_950dt_introspection(self) -> None:
        from redrsi_serve.board import introspect_model_and_engine
        from redrsi_serve.scheduler_and_agents import AGENT_TEAM_SPECS, build_system_prompt_for_role
        from redrsi_serve.skills_kb import RoleSkillsAndKnowledgeBase, compute_scenario_id

        repo_root = pathlib.Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run_d = root / "run"

            # 1. Zero external Skills & strict scenario isolation (scen_a never leaks into scen_b)
            scen_a = compute_scenario_id("sglang", "Model-A", "NVIDIA H20-3e", 4)
            scen_b = compute_scenario_id("vllm", "Qwen3-MoE", "Ascend 950DT", 8)
            kb_a = RoleSkillsAndKnowledgeBase(repo_root=repo_root, run_dir=run_d, scenario_id=scen_a)
            ctx0, skills0, hits0 = kb_a.build_role_context("comm_compile", "Model-A")
            self.assertEqual(skills0, [])
            self.assertEqual(hits0, 0)
            self.assertEqual(ctx0, "")

            kb_a.record_accepted_experience("comm_compile", "Model-A", "launch::ep_size", 6.5, 510.0, "EP=4 win", {"ep_size": 4})
            ctx_a, _, hits_a = kb_a.build_role_context("comm_compile", "Model-A")
            self.assertEqual(hits_a, 1)
            self.assertIn("launch::ep_size", ctx_a)

            kb_b = RoleSkillsAndKnowledgeBase(repo_root=repo_root, run_dir=run_d, scenario_id=scen_b)
            ctx_b, skills_b, hits_b = kb_b.build_role_context("comm_compile", "Qwen3-MoE")
            self.assertEqual(skills_b, [])
            self.assertEqual(hits_b, 0)
            self.assertEqual(ctx_b, "")

            # 2. Universal introspection on a heterogeneous `vllm_ascend` + `Ascend 950DT` + `Qwen3MoeForCausalLM` repo
            ascend_eng = root / "vllm_ascend_repo"
            for rel, code in {
                "vllm_ascend/models/qwen3_moe.py": (
                    "from vllm_ascend.attention.mla_v1 import AscendMLAImpl\n"
                    "from vllm_ascend.ops.fused_moe.layer import AscendFusedMoE\n"
                    "from vllm_ascend.ops.layernorm import RMSNorm, SiluAndMul\n"
                    "class Qwen3MoeForCausalLM:\n"
                    "    pass\n"
                ),
                "vllm_ascend/attention/mla_v1.py": "class AscendMLAImpl:\n    def forward(self, q): return q\n",
                "vllm_ascend/ops/fused_moe/layer.py": "class AscendFusedMoE:\n    def forward(self, x): return x\n",
                "vllm_ascend/ops/layernorm.py": "class RMSNorm: pass\nclass SiluAndMul: pass\ndef unused_gelu(x): return x\n",
                "vllm_ascend/compilation/aclgraph_runner.py": "class ACLGraphRunner: pass\n",
            }.items():
                fp = ascend_eng / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(code, encoding="utf-8")

            qwen_model = root / "Qwen3-235B-FP8"
            qwen_model.mkdir()
            (qwen_model / "config.json").write_text(
                '{"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", '
                '"num_hidden_layers": 48, "hidden_size": 4096, "moe_intermediate_size": 1536, '
                '"num_local_experts": 128, "num_experts_per_tok": 8, '
                '"quantization_config": {"quant_method": "fp8"}}',
                encoding="utf-8",
            )

            intro = introspect_model_and_engine(qwen_model, ascend_eng)
            self.assertIn("vllm_ascend/models/qwen3_moe.py", intro["role_files"]["model_layer"])
            self.assertIn("vllm_ascend/attention/mla_v1.py", intro["role_files"]["kernel_attn"])
            self.assertIn("vllm_ascend/ops/fused_moe/layer.py", intro["role_files"]["kernel_moe"])
            self.assertIn("vllm_ascend/ops/layernorm.py", intro["role_files"]["kernel_norm"])
            self.assertEqual(
                intro["imported_symbols"]["vllm_ascend/ops/layernorm.py"],
                ["RMSNorm", "SiluAndMul"],
            )

            rf_950 = compute_roofline_bounds(qwen_model, "Ascend 950DT", 8, 64 * 2048, 64 * 256, 64)
            self.assertEqual(rf_950["bytes_per_weight"], 1.0)
            self.assertIn("950DT", rf_950["dominant_bound"])

            # Verify ACL permits editing `vllm_ascend` MoE & `enable_npugraph_ex` on 950DT
            ok_npu, msg_npu, _ = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="npu1",
                    agent_id="agent_comm_compile",
                    role="comm_compile",
                    target_scope="aclgraph+npugraph_ex",
                    hypothesis="enable ACLGraph on 950DT",
                    edits=[
                        FileEdit(
                            "vllm_ascend/compilation/aclgraph_runner.py",
                            "ACLGraphRunner",
                            "class ACLGraphRunner: pass",
                            "class ACLGraphRunner:\n    enabled = True",
                        )
                    ],
                    launch_updates={"enable_npugraph_ex": True},
                ),
                ascend_eng,
                cli_schema={"enable_npugraph_ex": {"is_bool": True, "choices": None}},
            )
            self.assertTrue(ok_npu, msg_npu)

            # 3. Verify rendered prompts contain ZERO hardcoded model/GPU/flag biases
            forbidden_biases = ("H20", "Hy4", "hunyuan", "DFLY", "cutlass", "sm_90a", "enable_flashinfer_allreduce_fusion")
            for spec in AGENT_TEAM_SPECS:
                p_txt = build_system_prompt_for_role(
                    agent_id=spec["agent_id"],
                    role=spec["role"],
                    role_label=spec["role"],
                    mission=spec["mission"],
                    model_name="Qwen3-235B-FP8",
                    tp_size=8,
                    gpu_name="Ascend 950DT",
                    accel_profile={"vendor": "ascend", "arch": "Ascend_950DT"},
                    allowed_launch_keys=["enable_npugraph_ex"] if spec["role"] == "comm_compile" else [],
                    allow_cuda_ext=(spec["role"] != "schedule"),
                )
                for fb in forbidden_biases:
                    self.assertNotIn(fb, p_txt, f"Hardcoded bias {fb!r} leaked into {spec['agent_id']} prompt!")

            # 4. Seamless board restore_from_existing
            b1 = SharedOptimizationBoard(run_d, "Qwen3-235B-FP8", "Ascend 950DT", 8)
            b1.set_baseline("303484f3", 37000.0, 440.5, {"tensor_parallel_size": 8}, {"total_sol_ms": 11000.0, "sol_max_output_tok_s": 1396.0})
            b2 = SharedOptimizationBoard(run_d, "Qwen3-235B-FP8", "Ascend 950DT", 8)
            self.assertTrue(b2.restore_from_existing())
            self.assertEqual(b2.baseline_tok_s, 440.5)

    def test_full_coverage_roles_call_counter_and_coordinator_autoscaling(self) -> None:
        from redrsi_serve.scheduler_and_agents import AgentTeamManager, OpenAICompatibleLLMClient
        from redrsi_serve.sglang_hot_hook import _collect_runtime_stats
        from redrsi_serve.skills_kb import RoleSkillsAndKnowledgeBase

        with tempfile.TemporaryDirectory() as td:
            eng = pathlib.Path(td) / "engine"
            run_d = pathlib.Path(td) / "run"
            comm_p = eng / "python/sglang/srt/layers/communication/disagg_ar_fusion.py"
            comm_p.parent.mkdir(parents=True, exist_ok=True)
            comm_p.write_text("def symm_buffer(rows):\n    return rows\n", encoding="utf-8")
            sched_p = eng / "python/sglang/srt/managers/scheduler.py"
            sched_p.parent.mkdir(parents=True, exist_ok=True)
            sched_p.write_text("def step(x):\n    return x\n", encoding="utf-8")
            frozen_p = eng / "python/sglang/srt/entrypoints/http_server.py"
            frozen_p.parent.mkdir(parents=True, exist_ok=True)
            frozen_p.write_text("def serve(): pass\n", encoding="utf-8")

            # 1. `comm_compile` now covers `layers/communication/disagg_ar_fusion.py`
            ok_c, msg_c, _ = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="rc1",
                    agent_id="agent_comm_compile",
                    role="comm_compile",
                    target_scope="disagg_ar_fusion::symm_buffer",
                    hypothesis="resize symm buffer",
                    edits=[FileEdit("python/sglang/srt/layers/communication/disagg_ar_fusion.py", "symm_buffer", "def symm_buffer(rows):\n    return rows", "def symm_buffer(rows):\n    return rows * 2")],
                ),
                eng,
            )
            self.assertTrue(ok_c, msg_c)

            # 2. `global_coordinator` spans multiple layers + 1P1D stage updates, while still blocked from frozen http_server.py
            ok_gc, msg_gc, _ = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="rgc1",
                    agent_id="agent_global_coordinator",
                    role="global_coordinator",
                    target_scope="cross_layer_prefill_scale",
                    hypothesis="co-design scheduler + symm_buffer",
                    edits=[
                        FileEdit("python/sglang/srt/layers/communication/disagg_ar_fusion.py", "symm_buffer", "def symm_buffer(rows):\n    return rows", "def symm_buffer(rows):\n    return rows * 2"),
                        FileEdit("python/sglang/srt/managers/scheduler.py", "step", "def step(x):\n    return x", "def step(x):\n    return x + 1"),
                    ],
                    prefill_launch_updates={"chunked_prefill_size": 32768},
                ),
                eng,
                cli_schema={"chunked_prefill_size": {"is_bool": False, "choices": None}},
            )
            self.assertTrue(ok_gc, msg_gc)

            ok_frozen, _, _ = verify_role_write_acl_and_hygiene(
                PatchRequest(
                    req_id="rgc_bad",
                    agent_id="agent_global_coordinator",
                    role="global_coordinator",
                    target_scope="http_server",
                    hypothesis="touch frozen",
                    edits=[FileEdit("python/sglang/srt/entrypoints/http_server.py", "serve", "def serve(): pass", "def serve(): return 1")],
                ),
                eng,
            )
            self.assertFalse(ok_frozen)

            # 3. Call counter tracks live invocations accurately
            mod_name = "sglang_dummy_counted_mod"
            mod = types.ModuleType(mod_name)
            exec("def hot_fn(v):\n    return v + 1\ndef dead_fn(v):\n    return v - 1\n", mod.__dict__)
            sys.modules[mod_name] = mod
            try:
                fake_sched = types.SimpleNamespace(tp_worker=None, server_args=types.SimpleNamespace(disaggregation_mode="prefill"))
                _apply_hot_code(
                    fake_sched,
                    {
                        "modules": [{"module_name": mod_name, "new_source": "def hot_fn(v):\n    return v + 10\ndef dead_fn(v):\n    return v - 10\n"}],
                        "recapture_decode_graph": False,
                    },
                )
                self.assertEqual(mod.hot_fn(5), 15)
                self.assertEqual(mod.hot_fn(6), 16)
                stats = _collect_runtime_stats(fake_sched)
                self.assertEqual(stats["call_counts"][f"{mod_name}:hot_fn"], 2)
                self.assertEqual(stats["call_counts"][f"{mod_name}:dead_fn"], 0)
                _revert_active(fake_sched)
            finally:
                sys.modules.pop(mod_name, None)

            # 4. Coordinator dynamic autoscaling (`remove` low-yield + `spawn` reinforcement) & anti-premature-pruning
            board = SharedOptimizationBoard(run_d, "TestModel", "NVIDIA H800", 8)
            fake_eng = _FakeEngine(eng, run_d)
            sched = CentralGPUScheduler(fake_eng, board)  # type: ignore[arg-type]
            kb = RoleSkillsAndKnowledgeBase(repo_root=eng, run_dir=run_d, scenario_id="test_dyn")
            mgr = AgentTeamManager(OpenAICompatibleLLMClient(api_base="http://127.0.0.1:9/v1"), sched, board, eng, kb)
            for r_name in ("schedule", "comm_compile", "model_layer", "kernel_attn", "kernel_norm", "global_coordinator"):
                w_stub = types.SimpleNamespace(agent_id=f"agent_{r_name}", role=r_name, stop=lambda: None)
                mgr.workers[f"agent_{r_name}"] = w_stub  # type: ignore[assignment]
                board.update_agent_status(f"agent_{r_name}", r_name, "rejected_rethinking")

            # Sole specialist with only 3 GPU evals MUST NOT be pruned prematurely
            board.agent_live["agent_kernel_norm"]["submissions"] = 3
            board.agent_live["agent_kernel_norm"]["gpu_evals"] = 3
            board.agent_live["agent_kernel_norm"]["accepts"] = 0
            early_notes = mgr.apply_coordinator_fleet_actions([
                {"op": "remove", "agent_id": "agent_kernel_norm", "reason": "premature"},
            ])
            self.assertEqual(len(early_notes), 0)
            self.assertIn("agent_kernel_norm", mgr.workers)

            # Once genuinely saturated (>=8 real GPU evals, 0 accepts), coordinator CAN prune it
            board.agent_live["agent_kernel_norm"]["gpu_evals"] = 8
            notes = mgr.apply_coordinator_fleet_actions([
                {"op": "remove", "agent_id": "agent_kernel_norm", "reason": "0/8 win rate"},
            ])
            self.assertEqual(len(notes), 1)
            self.assertNotIn("agent_kernel_norm", mgr.workers)
            self.assertIn("agent_global_coordinator", mgr.workers)

            # 5. Temporary Cold-restart rate gate MUST NOT poison `_seen_fingerprints` or `consecutive_gpu_no_gain`
            cold_req = PatchRequest(
                req_id="spec-cold1",
                agent_id="agent_spec_graph",
                role="spec_graph",
                target_scope="launch::speculative_algorithm",
                hypothesis="Enable DFLY speculative decoding",
                launch_updates={"speculative_algorithm": "DFLY"},
            )
            board.record_attempt(
                cold_req,
                accepted=False,
                apply_mode="precheck_reject",
                reject_reason="Cold-restart rate gate (temporary cooldown — NOT blacklisted)",
            )
            self.assertIsNone(board.check_duplicate(cold_req))
            self.assertEqual(board.consecutive_gpu_no_gain, 0)

            # 6. `ResidentSGLangEngine._dict_to_cli_flags` must never emit `----decode-overrides--` for internal `_`-prefixed keys
            from redrsi_serve.engine import ResidentSGLangEngine
            flags = ResidentSGLangEngine._dict_to_cli_flags({"cuda_graph_max_bs": 64, "__decode_overrides__": {"cuda_graph_max_bs_decode": 32}})
            self.assertEqual(flags, ["--cuda-graph-max-bs", "64"])


if __name__ == "__main__":
    unittest.main()
