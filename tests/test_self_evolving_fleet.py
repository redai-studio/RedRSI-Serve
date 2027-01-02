"""Unit tests for v13 Self-Evolving Fleet Autoscaler, Workflow Evolution & Hot-Swap AST Fixes."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from redrsi_serve.board import FileEdit, PatchRequest, SharedOptimizationBoard
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.sglang_hot_hook import _ColdImportRequiredError, _changed_module_code
from redrsi_serve.workflow_evolution import WorkflowAndFleetEvolver


class _DummyWorker:
    def __init__(self, agent_id: str, role: str) -> None:
        self.agent_id = agent_id
        self.role = role
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class _DummyTeamManager:
    def __init__(self, workers: dict[str, _DummyWorker], max_spec: int = 6, min_spec: int = 2) -> None:
        import threading
        self._lock = threading.Lock()
        self.workers = dict(workers)
        self.MAX_SPECIALISTS = max_spec
        self.MIN_SPECIALISTS = min_spec
        self.spawn_calls: list[dict] = []
        self.remove_calls: list[tuple[str, str]] = []

    def remove_agent_online(self, agent_id: str, reason: str = "", force: bool = False) -> dict:
        w = self.workers.get(agent_id)
        if w is None:
            return {"ok": False}
        spec_cnt = sum(1 for x in self.workers.values() if x.role != "global_coordinator")
        if spec_cnt <= self.MIN_SPECIALISTS:
            return {"ok": False, "error": "floor"}
        self.workers.pop(agent_id, None)
        w.stop()
        self.remove_calls.append((agent_id, reason))
        return {"ok": True, "removed_agent_id": agent_id, "role": w.role}

    def spawn_agent_online(self, payload: dict, reason: str = "") -> dict:
        spec_cnt = sum(1 for x in self.workers.values() if x.role != "global_coordinator")
        if spec_cnt >= self.MAX_SPECIALISTS:
            return {"ok": False, "error": "cap"}
        role = str(payload["role"])
        aid = str(payload.get("agent_id") or f"agent_{role}_new")
        if aid in self.workers:
            aid = aid + "_2"
        self.workers[aid] = _DummyWorker(aid, role)
        self.spawn_calls.append({"agent_id": aid, "role": role, "reason": reason})
        return {"ok": True, "agent_id": aid, "role": role}


class TestV13SelfEvolvingSystem(unittest.TestCase):
    def test_hot_hook_allows_modified_imports_and_docstrings(self) -> None:
        orig = (
            '"""Original docstring."""\n'
            "from typing import List\n\n"
            "def compute(x: List[int]) -> int:\n"
            "    return sum(x)\n"
        )
        updated = (
            '"""Updated docstring."""\n'
            "from typing import List, Optional\n"
            "_CACHE = {}\n\n"
            "def compute(x: List[int], bias: Optional[int] = None) -> int:\n"
            "    return sum(x) + (bias or 0)\n"
        )
        code_obj = _changed_module_code(orig, updated, "dummy_mod.py")
        ns: dict = {}
        exec(code_obj, ns)
        self.assertIn("compute", ns)
        self.assertEqual(ns["compute"]([1, 2, 3], 4), 10)

    def test_hot_hook_flags_deleted_definition_as_cold_import_required(self) -> None:
        orig = "def foo():\n    return 1\n\ndef bar():\n    return 2\n"
        deleted = "def foo():\n    return 1\n"
        with self.assertRaises(_ColdImportRequiredError):
            _changed_module_code(orig, deleted, "dummy_mod.py")

    def test_evolver_blocks_readonly_spawns_and_blacklists_dead_symbols(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ev = WorkflowAndFleetEvolver(pathlib.Path(td), min_agents=2, max_agents=5)
            ok1, _ = ev.validate_spawn_request({"role": "comm_compile", "mission": "Capture verbatim source, do not edit"})
            self.assertFalse(ok1)
            ok2, _ = ev.validate_spawn_request({"role": "comm_compile", "mission": "Fuse residual into TP all_reduce"})
            self.assertTrue(ok2)

            ev.record_attempt_outcome(
                agent_id="agent_spec_graph",
                role="spec_graph",
                target_scope="python/sglang/srt/cuda_graph_runner.py::unused_helper",
                accepted=False,
                speedup_pct=0.0,
                after_tok_s=None,
                reject_reason="Dead-branch fast reject",
                eval_telemetry={"rebound_call_counts": {"cuda_graph_runner:unused_helper": 0}},
                current_commit="abc1234",
            )
            block_msg = ev.check_dead_symbol_preflight([
                FileEdit(file_path="python/sglang/srt/cuda_graph_runner.py", symbol_name="unused_helper", search_code="a", replace_code="b")
            ])
            self.assertIsNotNone(block_msg)
            self.assertIn("Dead-Symbol Guardrail", block_msg or "")

    def test_evolver_prunes_ineffective_and_backfills_missing_within_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_dir = pathlib.Path(td)
            board = SharedOptimizationBoard(run_dir=run_dir, model_name="Qwen-27B", gpu_name="H800", tp_size=8)
            board.model_introspection = {"arch_summary": {"architectures": ["Qwen"], "n_routed_experts": 64}}
            board.hotspots = [{"name": "ncclKernel_AllReduce_RING_LL", "share_pct": 38.0}]
            board.update_agent_status("agent_kernel_norm", "kernel_norm", "idle", "")
            board.agent_live["agent_kernel_norm"]["consecutive_rejects"] = 4
            board.agent_live["agent_kernel_norm"]["accepts"] = 0
            board.update_agent_status("agent_schedule", "schedule", "idle", "")
            board.update_agent_status("agent_model_layer", "model_layer", "idle", "")

            tm = _DummyTeamManager(
                {
                    "agent_kernel_norm": _DummyWorker("agent_kernel_norm", "kernel_norm"),
                    "agent_schedule": _DummyWorker("agent_schedule", "schedule"),
                    "agent_model_layer": _DummyWorker("agent_model_layer", "model_layer"),
                },
                max_spec=4,
                min_spec=2,
            )
            ev = WorkflowAndFleetEvolver(run_dir, min_agents=2, max_agents=4)
            actions = ev.autoscale_fleet(team_mgr=tm, board=board, scheduler=None, force=True)
            self.assertTrue(any("removed agent_kernel_norm" in a for a in actions))
            self.assertTrue(any("backfilled" in a and "comm_compile" in a for a in actions))
            self.assertGreaterEqual(len(tm.workers), 2)
            self.assertLessEqual(len(tm.workers), 4)

    def test_vllm_out_of_graph_python_uses_hot_code_channel(self) -> None:
        eng = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        eng.engine_kind = "vllm"
        eng._vllm_control_enabled = True
        eng._hook_supported = False
        eng.model_introspection = {}

        req_hot = PatchRequest(
            req_id="r1",
            agent_id="agent_comm_compile",
            role="comm_compile",
            target_scope="vllm_ascend/distributed/device_communicators/pyhccl.py::all_reduce",
            hypothesis="optimize pyhccl",
            edits=[FileEdit(file_path="vllm_ascend/distributed/device_communicators/pyhccl.py", symbol_name="all_reduce", search_code="a", replace_code="b")],
        )
        self.assertTrue(eng._has_hot_code_channel())
        self.assertFalse(eng.requires_structural_reload(req_hot))

        req_in_graph = PatchRequest(
            req_id="r2",
            agent_id="agent_model_layer",
            role="model_layer",
            target_scope="vllm/models/deepseek_v41/model.py::forward",
            hypothesis="edit graphed model forward via Tier-1 hot_graph recapture",
            edits=[FileEdit(file_path="vllm/models/deepseek_v41/model.py", symbol_name="forward", search_code="a", replace_code="b")],
        )
        self.assertFalse(eng.requires_structural_reload(req_in_graph))
        self.assertTrue(eng._needs_decode_graph_recapture(req_in_graph))

        req_cold = PatchRequest(
            req_id="r3",
            agent_id="agent_coordinator",
            role="global_coordinator",
            target_scope="vllm/entrypoints/openai/api_server.py::run_server",
            hypothesis="parent HTTP entrypoint requires cold restart",
            edits=[FileEdit(file_path="vllm/entrypoints/openai/api_server.py", symbol_name="run_server", search_code="a", replace_code="b")],
        )
        self.assertTrue(eng.requires_structural_reload(req_cold))

    def test_v14_macro_backend_acls_and_offline_diagnostics(self) -> None:
        from redrsi_serve.board import allowed_launch_keys_for_role
        from redrsi_serve.nested_workflow import compute_workload_vs_launch_diagnostics

        schema = {
            "moe_runner_backend": {"is_bool": False},
            "decode_attention_backend": {"is_bool": False},
            "linear_attn_prefill_backend": {"is_bool": False},
            "disaggregation_mode": {"is_bool": False},
            "num_continuous_decode_steps": {"is_bool": False},
            "enable_dp_lm_head": {"is_bool": True},
            "additional_config": {"is_bool": False},
        }
        self.assertIn("moe_runner_backend", allowed_launch_keys_for_role("kernel_moe", schema))
        self.assertIn("decode_attention_backend", allowed_launch_keys_for_role("kernel_attn", schema))
        self.assertIn("linear_attn_prefill_backend", allowed_launch_keys_for_role("kernel_attn", schema))
        self.assertIn("disaggregation_mode", allowed_launch_keys_for_role("comm_compile", schema))
        self.assertIn("enable_dp_lm_head", allowed_launch_keys_for_role("comm_compile", schema))
        self.assertIn("num_continuous_decode_steps", allowed_launch_keys_for_role("schedule", schema))
        self.assertIn("additional_config", allowed_launch_keys_for_role("spec_graph", schema))

        diags = compute_workload_vs_launch_diagnostics(
            concurrency=128,
            requests=128,
            input_tokens=4096,
            accepted_launch={"max_running_requests": 48},
            is_1p1d=True,
            workload_mode="offline",
            gpu_count=8,
            single_gpu_mem_gb=268.0,
            arch_summary={
                "n_routed_experts": 384,
                "kv_lora_rank": 512,
                "model_weight_gb": 1500.0,
                "bundled_speculative_config": {"num_nextn_predict_layers": 3, "dspark_block_size": 5},
            },
            vendor="nvidia",
        )
        joined = "\n".join(diags)
        self.assertIn("MACRO_TOPOLOGY_OPPORTUNITY", joined)
        self.assertIn("OFFLINE_2NODE_SYMMETRIC_POOL_OPPORTUNITY", joined)
        self.assertIn("CHECKPOINT_SPECULATIVE_HEAD_AVAILABLE", joined)

    def test_stage_shares_and_dense_model_moe_exclusion(self) -> None:
        from redrsi_serve.workflow_evolution import _stage_shares

        self.assertEqual(
            _stage_shares({"single_req_ttft_ms": 12.0, "single_req_tpot_ms": 4.0,
                           "estimated_prefill_share_pct": 72.5, "estimated_decode_share_pct": 27.5}),
            (72.5, 27.5),
        )
        # Failed single-req probe (0.0 ms) must not trust clamped estimated_* shares
        self.assertEqual(
            _stage_shares({"single_req_ttft_ms": 0.0, "single_req_tpot_ms": 0.0,
                           "estimated_prefill_share_pct": 95.0, "estimated_decode_share_pct": 5.0,
                           "prefill_share_pct": 0.0, "decode_share_pct": 100.0}),
            (0.0, 100.0),
        )

        with tempfile.TemporaryDirectory() as td:
            run_dir = pathlib.Path(td)
            board = SharedOptimizationBoard(run_dir=run_dir, model_name="Qwen-Dense", gpu_name="H800", tp_size=4)
            board.model_introspection = {"arch_summary": {"architectures": ["Qwen2ForCausalLM"], "n_routed_experts": 0}}
            board.hotspots = [{"name": "cutlass_gemm_bf16", "share_pct": 42.0}]
            board.update_agent_status("agent_schedule", "schedule", "idle", "")
            board.update_agent_status("agent_model_layer", "model_layer", "idle", "")
            tm = _DummyTeamManager(
                {
                    "agent_schedule": _DummyWorker("agent_schedule", "schedule"),
                    "agent_model_layer": _DummyWorker("agent_model_layer", "model_layer"),
                },
                max_spec=4,
                min_spec=2,
            )
            ev = WorkflowAndFleetEvolver(run_dir, min_agents=2, max_agents=4)
            ev.autoscale_fleet(team_mgr=tm, board=board, scheduler=None, force=True)
            self.assertNotIn("kernel_moe", {w.role for w in tm.workers.values()})

    def test_hotspot_token_matching_and_peak_share_mission_hint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ev = WorkflowAndFleetEvolver(pathlib.Path(td), min_agents=2, max_agents=5)
            ranked = dict(
                (role, (score, reason))
                for role, score, reason in ev.compute_bottleneck_role_demand(
                    {
                        "hotspots": [
                            {"name": "flash_fwd_splitkv_kernel", "share_pct": 40.0},
                            {"name": "rotary_embedding_kernel", "share_pct": 3.0},
                            {"name": "quant_flat_kernel", "share_pct": 15.0},
                            {"name": "compact_indices_kernel", "share_pct": 12.0},
                            {"name": "flashinfer_rmsnorm_kernel", "share_pct": 10.0},
                            {"name": "zero_share_attn_kernel", "share_pct": 0.0},
                        ],
                    },
                    n_experts=0,
                )
            )
            # kernel_attn accumulates 40% + 3% (ignoring quant_flat_kernel, flashinfer_rmsnorm, and 0% share)
            attn_score, attn_reason = ranked["kernel_attn"]
            self.assertAlmostEqual(attn_score, 20.0 + (40.0 + 3.0) * 1.3, places=2)
            self.assertIn("flash_fwd_splitkv_kernel", attn_reason)
            # kernel_norm matches quant_flat_kernel (quant) and flashinfer_rmsnorm_kernel (rms), not compact_indices
            norm_score, norm_reason = ranked["kernel_norm"]
            self.assertAlmostEqual(norm_score, 16.0 + (15.0 + 10.0) * 1.25, places=2)
            self.assertIn("quant_flat_kernel", norm_reason)


if __name__ == "__main__":
    unittest.main()
