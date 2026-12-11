"""Unit tests for v14.7 Minimal Vanilla Baseline, RAG/Bucket Workloads, and KV-Cliff / Idle-GPU Priors."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.nested_workflow import compute_workload_vs_launch_diagnostics


class TestMinimalBaselineAndPriors(unittest.TestCase):
    def _make_dummy_model(self, root: pathlib.Path, size_gb: float = 0.0, heads: int = 32) -> pathlib.Path:
        mdir = root / "dummy_model"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / "config.json").write_text(
            json.dumps({"num_attention_heads": heads, "max_position_embeddings": 32768}),
            encoding="utf-8",
        )
        # Create sparse file or mocked stat if size_gb > 0
        if size_gb > 0:
            sf = mdir / "model-00001.safetensors"
            with sf.open("wb") as f:
                f.truncate(int(size_gb * (1024 ** 3)))
        return mdir

    @mock.patch("redrsi_serve.engine.detect_accelerator_profile")
    def test_minimal_baseline_sglang_strips_pretuned_flags_and_picks_tp_min(self, mock_acc: mock.MagicMock) -> None:
        mock_acc.return_value = {
            "vendor": "nvidia",
            "count": 8,
            "name": "NVIDIA H800",
            "mem_gb": 80.0,
            "arch": "sm_90a",
            "visible_env": "CUDA_VISIBLE_DEVICES",
            "native_ext_backend": "nvcc_cuda",
        }
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_dummy_model(root, size_gb=29.0, heads=32)
            eng = ResidentSGLangEngine(
                run_dir=root / "run_sgl",
                model_path=mdir,
                source_engine_dir=root / "src",
                engine_kind="sglang",
                speed_requests=32,
                speed_concurrency=32,
                speed_input_len=512,
                speed_output_len=768,
                minimal_baseline=True,
            )
            cfg = eng._build_default_launch_cfg({})
            self.assertEqual(cfg["tp_size"], 1)
            self.assertNotIn("chunked_prefill_size", cfg)
            self.assertNotIn("max_prefill_tokens", cfg)
            self.assertNotIn("max_running_requests", cfg)
            self.assertNotIn("cuda_graph_bs", cfg)
            self.assertNotIn("mem_fraction_static", cfg)

    @mock.patch("redrsi_serve.engine.detect_accelerator_profile")
    def test_minimal_baseline_vllm_168gb_on_4x96gb_picks_tp2_no_mem_override(self, mock_acc: mock.MagicMock) -> None:
        mock_acc.return_value = {
            "vendor": "ascend",
            "count": 4,
            "name": "Ascend950DT",
            "mem_gb": 96.0,
            "arch": "Ascend950DT",
            "visible_env": "ASCEND_RT_VISIBLE_DEVICES",
            "native_ext_backend": "cpp_ascend",
        }
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_dummy_model(root, size_gb=168.0, heads=24)
            eng = ResidentSGLangEngine(
                run_dir=root / "run_vllm",
                model_path=mdir,
                source_engine_dir=root / "src",
                engine_kind="vllm",
                speed_requests=32,
                speed_concurrency=16,
                minimal_baseline=True,
            )
            cfg = eng._build_default_launch_cfg({})
            self.assertEqual(cfg["tensor_parallel_size"], 2)
            self.assertNotIn("gpu_memory_utilization", cfg)
            self.assertNotIn("max_num_seqs", cfg)
            self.assertNotIn("max_num_batched_tokens", cfg)

    @mock.patch("redrsi_serve.engine.detect_accelerator_profile")
    def test_rag_shared_prefix_and_custom_buckets_workloads(self, mock_acc: mock.MagicMock) -> None:
        mock_acc.return_value = {
            "vendor": "nvidia",
            "count": 8,
            "name": "NVIDIA H800",
            "mem_gb": 80.0,
            "arch": "sm_90a",
            "visible_env": "CUDA_VISIBLE_DEVICES",
            "native_ext_backend": "nvcc_cuda",
        }
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            mdir = self._make_dummy_model(root, size_gb=0.0)
            eng_rag = ResidentSGLangEngine(
                run_dir=root / "run_rag",
                model_path=mdir,
                source_engine_dir=root / "src",
                engine_kind="vllm",
                speed_requests=20,
                speed_concurrency=20,
                speed_input_len=3584,
                speed_output_len=256,
                shared_prefix_tokens=3072,
            )
            eng_rag._build_deterministic_inputs()
            shared_hits = sum(
                1 for seq in eng_rag.golden_speed_inputs
                if seq[:3072] == eng_rag.golden_speed_inputs[0][:3072]
            )
            self.assertGreaterEqual(shared_hits, 12)

            eng_bkt = ResidentSGLangEngine(
                run_dir=root / "run_bkt",
                model_path=mdir,
                source_engine_dir=root / "src",
                engine_kind="sglang",
                speed_requests=16,
                speed_concurrency=16,
                speed_input_len=2560,
                input_len_buckets="1024,2048,3072,4096",
            )
            eng_bkt._build_deterministic_inputs()
            self.assertEqual([len(x) for x in eng_bkt.golden_speed_inputs[:4]], [1024, 2048, 3072, 4096])

    def test_idle_gpu_and_kv_cliff_diagnostics(self) -> None:
        notes = compute_workload_vs_launch_diagnostics(
            concurrency=16,
            requests=32,
            input_tokens=3840,
            accepted_launch={"tensor_parallel_size": 2, "gpu_memory_utilization": 0.90, "max_model_len": 32768},
            gpu_count=4,
            single_gpu_mem_gb=96.0,
            workload_observation={"workers": {"0": {"max_logged_queue": 10}}},
        )
        joined = "\n".join(notes)
        self.assertIn("IDLE_ACCELERATOR_SCALING_OPPORTUNITY", joined)
        self.assertIn("KV_ADMISSION_CLIFF_EXPERIENCE", joined)

    def test_dashboard_exclusive_gpu_eval_and_queued_badge(self) -> None:
        from redrsi_serve.web_dashboard import _normalize_cluster_payload
        raw = {
            "fetched_ts": 1000.0,
            "run_dir": "/tmp/r",
            "board": {
                "status": "running",
                "baseline_tok_s": 500.0,
                "current_best_tok_s": 565.0,
                "gpu_lock": {"locked": True, "holder": "agent_global_coordinator", "stage": "hot_apply"},
                "agents": [
                    {"agent_id": "agent_bootstrap", "role": "global_coordinator", "stage": "bootstrap_complete"},
                    {"agent_id": "agent_global_coordinator", "role": "global_coordinator", "stage": "testing_on_gpu"},
                    {"agent_id": "agent_schedule", "role": "schedule", "stage": "5/6_queued_gpu"},
                    {"agent_id": "agent_spec_graph", "role": "spec_graph", "stage": "5/6_queued_gpu"},
                    {"agent_id": "agent_kernel_attn", "role": "kernel_attn", "stage": "3/6_fused_synth"},
                ],
            },
        }
        norm = _normalize_cluster_payload({"id": "c6", "label": "8xH20"}, raw)
        states = {a["agent_id"]: a["state"] for a in norm["agents"]}
        self.assertNotIn("agent_bootstrap", states)
        self.assertEqual(states["agent_global_coordinator"], "gpu_eval")
        self.assertEqual(states["agent_schedule"], "queued")
        self.assertEqual(states["agent_spec_graph"], "queued")
        self.assertEqual(states["agent_kernel_attn"], "working")

    def test_fast_eval_blocks_kernel_cold_flag_and_prioritizes_hot_over_aged_cold(self) -> None:
        import concurrent.futures, types
        from redrsi_serve.board import PatchRequest, SharedOptimizationBoard
        from redrsi_serve.scheduler_and_agents import CentralGPUScheduler, _QueuedItem
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            board = SharedOptimizationBoard(root, "m", "gpu", 8)
            board.set_baseline("base", 100.0, 500.0, {}, {})
            eng = types.SimpleNamespace(
                engine_dir=root, launch_cfg={}, gpu_count=8, model_path=root, gpu_name="H20",
                speed_requests=32, speed_input_len=2048, speed_output_len=256,
                _hook_supported=True, baseline_startup_sec=260.0,
                requires_structural_reload=lambda r: bool(r.launch_updates),
            )
            sched = CentralGPUScheduler(eng, board)
            sched.team_mgr_ref = types.SimpleNamespace(agent_mode="parallel")
            try:
                with mock.patch("redrsi_serve.scheduler_and_agents.verify_role_write_acl_and_hygiene", return_value=(True, "", {})):
                    bad_req = PatchRequest(
                        req_id="k1", agent_id="agent_kernel_attn", role="kernel_attn",
                        target_scope="launch::dsa_prefill_backend", hypothesis="bad cold flag",
                        launch_updates={"dsa_prefill_backend": "triton_sparse_mla"},
                    )
                    rec = sched.submit(bad_req).result(timeout=3)
                    self.assertFalse(rec.accepted)
                    self.assertEqual(rec.apply_mode, "precheck_reject")
                    self.assertIn("Fast-Eval Enforcement", rec.reject_reason)

                # Right after a cold eval (_hot_evals_since_cold == 0), aged cold item MUST NOT jump ahead of hot item!
                sched._hot_evals_since_cold = 0
                cold_it = _QueuedItem(2, 1, bad_req, concurrent.futures.Future())
                cold_it.queued_at -= 300.0
                hot_req = PatchRequest(req_id="h1", agent_id="agent_schedule", role="schedule", target_scope="sched", hypothesis="hot")
                hot_it = _QueuedItem(0, 2, hot_req, concurrent.futures.Future())
                sched._ready_q.put(cold_it)
                sched._ready_q.put(hot_it)
                picked = sched._next_ready_item()
                self.assertIs(picked, hot_it)
            finally:
                sched.stop(wait=True)


if __name__ == "__main__":
    unittest.main()
