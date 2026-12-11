"""Unit tests for Deterministic SGLang Engine Taxonomy, Submission-Time Tier Verifier,
and Native SGLang Source Hot-Reload Patcher (`redrsi_serve/engine_taxonomy.py`).
"""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from redrsi_serve.board import FileEdit, PatchRequest
from redrsi_serve.engine_taxonomy import (
    SGLANG_TIER0_HOT_FAST_KEYS,
    SGLANG_TIER1_HOT_GRAPH_KEYS,
    TIER_COLD_RESTART,
    TIER_HOT_FAST,
    TIER_HOT_GRAPH,
    classify_engine_modification,
    patch_sglang_source_for_hot_reload,
    verify_submission_eval_tier_contract,
)


class TestSGLangEngineTaxonomy(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.engine_dir = pathlib.Path(self._tmp.name)
        (self.engine_dir / "python/sglang/srt/managers").mkdir(parents=True)
        (self.engine_dir / "python/sglang/srt/models").mkdir(parents=True)
        (self.engine_dir / "python/sglang/srt/entrypoints").mkdir(parents=True)
        (self.engine_dir / "python/sglang/srt/mem_cache").mkdir(parents=True)
        (self.engine_dir / "python/sglang/srt/layers/attention").mkdir(parents=True)

        (self.engine_dir / "python/sglang/srt/managers/scheduler.py").write_text(
            "class Scheduler:\n"
            "    def __init__(self):\n"
            "        self.x = 1\n\n"
            "    def get_next_batch_to_run(self):\n"
            "        return self.x\n",
            encoding="utf-8",
        )
        (self.engine_dir / "python/sglang/srt/models/qwen3_5.py").write_text(
            "class Qwen3_5DecoderLayer:\n"
            "    def __init__(self):\n"
            "        self.scale = 1.0\n\n"
            "    def forward(self, x):\n"
            "        return x * self.scale\n\n"
            "    def load_weights(self, weights):\n"
            "        return len(weights)\n",
            encoding="utf-8",
        )
        (self.engine_dir / "python/sglang/srt/layers/attention/triton_backend.py").write_text(
            "class TritonAttnBackend:\n"
            "    def forward_extend(self, q, k, v):\n"
            "        return q\n\n"
            "    def forward_decode(self, q, k, v):\n"
            "        return q\n",
            encoding="utf-8",
        )
        (self.engine_dir / "python/sglang/srt/entrypoints/http_server.py").write_text(
            "def generate_request(req):\n    return req\n",
            encoding="utf-8",
        )
        (self.engine_dir / "python/sglang/srt/mem_cache/memory_pool.py").write_text(
            "class ReqToTokenPool:\n"
            "    def __init__(self, size, max_context_len):\n"
            "        self.size = size\n"
            "        self._alloc_size = size + 1\n"
            "        self.max_context_len = max_context_len\n"
            "        self.free_slots = list(range(1, size + 1))\n\n"
            "    def available_size(self):\n"
            "        return len(self.free_slots)\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_tier0_and_tier1_launch_keys_classified_deterministically(self) -> None:
        for k in ("chunked_prefill_size", "schedule_policy", "enable_prefill_delayer", "stream_interval", "enable_mixed_chunk"):
            self.assertIn(k, SGLANG_TIER0_HOT_FAST_KEYS)
            req = PatchRequest(req_id="t0", agent_id="a", role="schedule", target_scope=k, hypothesis="h", launch_updates={k: 1024 if "size" in k else True})
            cls_res = classify_engine_modification(req, self.engine_dir)
            self.assertEqual(cls_res.tier, TIER_HOT_FAST)
            self.assertFalse(cls_res.recapture_decode_graph)

        for k in ("cuda_graph_max_bs_decode", "disable_cuda_graph_padding", "disable_decode_cuda_graph", "triton_attention_num_kv_splits"):
            self.assertIn(k, SGLANG_TIER1_HOT_GRAPH_KEYS)
            req = PatchRequest(req_id="t1", agent_id="a", role="spec_graph", target_scope=k, hypothesis="h", launch_updates={k: 32})
            cls_res = classify_engine_modification(req, self.engine_dir)
            self.assertEqual(cls_res.tier, TIER_HOT_GRAPH)
            self.assertTrue(cls_res.recapture_decode_graph)

        for k in ("tp_size", "dp_size", "speculative_algorithm", "dsa_prefill_backend", "mem_fraction_static"):
            req = PatchRequest(req_id="t3", agent_id="a", role="global_coordinator", target_scope=k, hypothesis="h", launch_updates={k: 2})
            cls_res = classify_engine_modification(req, self.engine_dir)
            self.assertEqual(cls_res.tier, TIER_COLD_RESTART)

    def test_max_running_requests_dynamic_pool_envelope(self) -> None:
        # 1. Within captured decode max_bs -> Tier 0 hot_fast (<0.1s)
        ctx_plain = {
            "capabilities": {
                "single": {
                    "req_pool_size": 32,
                    "req_pool_expandable": True,
                    "decode_graph_capture_bs": [1, 2, 4, 8, 16, 32],
                    "prefill_graph_backend": "disabled",
                }
            }
        }
        req_down = PatchRequest(req_id="r1", agent_id="a", role="schedule", target_scope="mrr", hypothesis="h", launch_updates={"max_running_requests": 24})
        c1 = classify_engine_modification(req_down, self.engine_dir, runtime_context=ctx_plain)
        self.assertEqual(c1.tier, TIER_HOT_FAST)

        # 2. Above captured max_bs on expandable ReqToTokenPool -> Tier 1 hot_graph (~4s, 0s weight reload!)
        req_up = PatchRequest(req_id="r2", agent_id="a", role="schedule", target_scope="mrr", hypothesis="h", launch_updates={"max_running_requests": 64})
        c2 = classify_engine_modification(req_up, self.engine_dir, runtime_context=ctx_plain)
        self.assertEqual(c2.tier, TIER_HOT_GRAPH)
        self.assertTrue(c2.recapture_decode_graph)

        # 3. Above pool size on non-expandable HybridReqToTokenPool -> Tier 3 cold_restart
        ctx_hybrid = {
            "capabilities": {
                "single": {
                    "req_pool_size": 32,
                    "req_pool_expandable": False,
                    "decode_graph_capture_bs": [1, 2, 4, 8, 16, 32],
                }
            }
        }
        c3 = classify_engine_modification(req_up, self.engine_dir, runtime_context=ctx_hybrid)
        self.assertEqual(c3.tier, TIER_COLD_RESTART)

    def test_source_file_and_ast_symbol_classification(self) -> None:
        # Out-of-graph scheduler runtime method -> Tier 0 hot_fast
        sched_new = (
            "class Scheduler:\n"
            "    def __init__(self):\n"
            "        self.x = 1\n\n"
            "    def get_next_batch_to_run(self):\n"
            "        return self.x + 1\n"
        )
        req_sched = PatchRequest(
            req_id="s1", agent_id="a", role="schedule", target_scope="sched", hypothesis="h",
            edits=[FileEdit(file_path="python/sglang/srt/managers/scheduler.py", symbol_name="Scheduler.get_next_batch_to_run")],
            declared_eval_tier="hot_fast",
        )
        cs = classify_engine_modification(req_sched, self.engine_dir, candidate_sources={"python/sglang/srt/managers/scheduler.py": sched_new})
        self.assertEqual(cs.tier, TIER_HOT_FAST)
        self.assertFalse(cs.recapture_decode_graph)

        # In-graph model forward -> Tier 1 hot_graph
        model_new = (
            "class Qwen3_5DecoderLayer:\n"
            "    def __init__(self):\n"
            "        self.scale = 1.0\n\n"
            "    def forward(self, x):\n"
            "        return x * (self.scale * 1.0)\n\n"
            "    def load_weights(self, weights):\n"
            "        return len(weights)\n"
        )
        req_mod = PatchRequest(
            req_id="m1", agent_id="a", role="model_layer", target_scope="qwen", hypothesis="h",
            edits=[FileEdit(file_path="python/sglang/srt/models/qwen3_5.py", symbol_name="Qwen3_5DecoderLayer.forward")],
            declared_eval_tier="hot_graph",
        )
        cm = classify_engine_modification(req_mod, self.engine_dir, candidate_sources={"python/sglang/srt/models/qwen3_5.py": model_new})
        self.assertEqual(cm.tier, TIER_HOT_GRAPH)
        self.assertTrue(cm.recapture_decode_graph)

        # Prefill-only forward_extend when prefill graph disabled -> Tier 0 hot_fast (skips decode graph recapture!)
        attn_prefill_new = (
            "class TritonAttnBackend:\n"
            "    def forward_extend(self, q, k, v):\n"
            "        return q.contiguous()\n\n"
            "    def forward_decode(self, q, k, v):\n"
            "        return q\n"
        )
        req_pref = PatchRequest(
            req_id="p1", agent_id="a", role="kernel_attn", target_scope="attn", hypothesis="h",
            edits=[FileEdit(file_path="python/sglang/srt/layers/attention/triton_backend.py")],
        )
        cp = classify_engine_modification(
            req_pref,
            self.engine_dir,
            candidate_sources={"python/sglang/srt/layers/attention/triton_backend.py": attn_prefill_new},
            runtime_context={"capabilities": {"single": {"prefill_graph_backend": "disabled"}}},
        )
        self.assertEqual(cp.tier, TIER_HOT_FAST)
        self.assertFalse(cp.recapture_decode_graph)

        # Constructor `__init__` or `http_server.py` -> Tier 3 cold_restart
        model_init_new = (
            "class Qwen3_5DecoderLayer:\n"
            "    def __init__(self):\n"
            "        self.scale = 2.0\n\n"
            "    def forward(self, x):\n"
            "        return x * self.scale\n\n"
            "    def load_weights(self, weights):\n"
            "        return len(weights)\n"
        )
        ci = classify_engine_modification(req_mod, self.engine_dir, candidate_sources={"python/sglang/srt/models/qwen3_5.py": model_init_new})
        self.assertEqual(ci.tier, TIER_COLD_RESTART)

        req_http = PatchRequest(
            req_id="h1", agent_id="a", role="global_coordinator", target_scope="http", hypothesis="h",
            edits=[FileEdit(file_path="python/sglang/srt/entrypoints/http_server.py")],
            declared_eval_tier="hot_fast",
        )
        ch = classify_engine_modification(
            req_http, self.engine_dir, candidate_sources={"python/sglang/srt/entrypoints/http_server.py": "def generate_request(req):\n    return None\n"}
        )
        self.assertEqual(ch.tier, TIER_COLD_RESTART)
        ok_contract, err_contract = verify_submission_eval_tier_contract(req_http, ch, require_explicit_declaration=True)
        self.assertFalse(ok_contract)
        self.assertIn("REQUIRES `cold_restart`", err_contract)

    def test_submission_contract_requires_explicit_declaration_for_workflow_agents(self) -> None:
        req_missing = PatchRequest(
            req_id="x1", agent_id="a", role="schedule", target_scope="cp", hypothesis="h",
            launch_updates={"chunked_prefill_size": 4096},
            declared_eval_tier="",
        )
        cls_res = classify_engine_modification(req_missing, self.engine_dir)
        ok, err = verify_submission_eval_tier_contract(req_missing, cls_res, require_explicit_declaration=True)
        self.assertFalse(ok)
        self.assertIn("Missing `eval_mode` declaration", err)

    def test_patch_sglang_source_for_hot_reload_is_valid_and_idempotent(self) -> None:
        (self.engine_dir / "python/sglang/srt/arg_groups").mkdir(parents=True, exist_ok=True)
        (self.engine_dir / "python/sglang/srt/weight_cache").mkdir(parents=True, exist_ok=True)
        (self.engine_dir / "python/sglang/srt/arg_groups/model_path_hook.py").write_text(
            "def hook(cfg):\n"
            '    if cfg.weight_cache_mode != "off" and cfg.speculative_algorithm is not None:\n'
            '        raise ValueError("blocked")\n',
            encoding="utf-8",
        )
        (self.engine_dir / "python/sglang/srt/weight_cache/ipc_loader.py").write_text(
            "class IpcModelLoader:\n"
            "    def _fetch(self, result, engine_config, logger):\n"
            "        if True:\n"
            '            if result.get("status") != "ok":\n'
            '                daemon_config = result.get("daemon_config", {})\n'
            '                raise RuntimeError("mismatch")\n',
            encoding="utf-8",
        )
        r1 = patch_sglang_source_for_hot_reload(self.engine_dir)
        self.assertEqual(r1["count"], 3)
        r2 = patch_sglang_source_for_hot_reload(self.engine_dir)
        self.assertEqual(r2["count"], 0)
        patched_txt = (self.engine_dir / "python/sglang/srt/mem_cache/memory_pool.py").read_text(encoding="utf-8")
        self.assertIn("def orsi_expand_in_place", patched_txt)
        self.assertIn(".resize_(", patched_txt)
        mph_txt = (self.engine_dir / "python/sglang/srt/arg_groups/model_path_hook.py").read_text(encoding="utf-8")
        self.assertIn('cfg.weight_cache_mode == "daemon"', mph_txt)
        ipc_txt = (self.engine_dir / "python/sglang/srt/weight_cache/ipc_loader.py").read_text(encoding="utf-8")
        self.assertIn("return None", ipc_txt)

    def test_live_attention_and_linear_attn_backends_upgraded_to_tier1_hot_graph(self) -> None:
        for k in (
            "attention_backend",
            "prefill_attention_backend",
            "decode_attention_backend",
            "linear_attn_backend",
            "linear_attn_prefill_backend",
            "linear_attn_decode_backend",
            "linear_attn_verify_backend",
        ):
            self.assertIn(k, SGLANG_TIER1_HOT_GRAPH_KEYS)
            req = PatchRequest(
                req_id=f"ab_{k}", agent_id="a", role="kernel_attn", target_scope=k, hypothesis="h",
                launch_updates={k: "triton"}, declared_eval_tier="hot_graph",
            )
            cls_res = classify_engine_modification(req, self.engine_dir)
            self.assertEqual(cls_res.tier, TIER_HOT_GRAPH)
            self.assertTrue(cls_res.recapture_decode_graph)
            ok, _ = verify_submission_eval_tier_contract(req, cls_res, require_explicit_declaration=True)
            self.assertTrue(ok)

        req_cont = PatchRequest(
            req_id="cds", agent_id="a", role="schedule", target_scope="cds", hypothesis="h",
            launch_updates={"num_continuous_decode_steps": 2}, declared_eval_tier="hot_fast",
        )
        cls_cont = classify_engine_modification(req_cont, self.engine_dir)
        self.assertEqual(cls_cont.tier, TIER_HOT_FAST)
        self.assertFalse(cls_cont.recapture_decode_graph)

    def test_decorated_and_line_shifted_methods_detected_accurately(self) -> None:
        import functools
        from redrsi_serve.sglang_hot_hook import _callables_semantically_identical

        def fake_no_grad(fn):
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                return fn(*args, **kwargs)
            return wrapper

        ns1, ns2, ns3 = {}, {}, {}
        exec(
            "def dec(f):\n"
            "    import functools\n"
            "    @functools.wraps(f)\n"
            "    def w(*a, **k): return f(*a, **k)\n"
            "    return w\n"
            "@dec\n"
            "def forward(x): return x + 1\n"
            "def helper(xs): return [y * 2 for y in xs]\n",
            ns1,
        )
        # Shift line numbers by +3 lines AND change `forward` while keeping `helper` (with nested comprehension!) identical
        exec(
            "\n\n\n"
            "def dec(f):\n"
            "    import functools\n"
            "    @functools.wraps(f)\n"
            "    def w(*a, **k): return f(*a, **k)\n"
            "    return w\n"
            "@dec\n"
            "def forward(x): return x + 2\n"
            "def helper(xs): return [y * 2 for y in xs]\n",
            ns2,
        )
        self.assertFalse(_callables_semantically_identical(ns1["forward"], ns2["forward"]))
        self.assertTrue(_callables_semantically_identical(ns1["helper"], ns2["helper"]))

    def test_static_vs_dynamic_workflow_ablation_slot_cap_and_freeze(self) -> None:
        from unittest.mock import MagicMock
        from redrsi_serve.board import SharedOptimizationBoard
        from redrsi_serve.scheduler_and_agents import AgentTeamManager

        b = SharedOptimizationBoard(run_dir=self.engine_dir, model_name="Qwen-27B", gpu_name="H800", tp_size=8)
        b.topology_summary = "8x NVIDIA H800"
        b.model_introspection = {"arch_summary": {"architectures": ["Qwen3_5ForConditionalGeneration"], "n_routed_experts": 128}}

        mgr = AgentTeamManager(
            llm=MagicMock(),
            scheduler=MagicMock(),
            board=b,
            engine_dir=self.engine_dir,
            skills_kb=MagicMock(),
            min_specialists=4,
            max_specialists=4,
            evolver=None,
            agent_mode="parallel",
            initial_roles=["kernel_attn", "kernel_moe", "kernel_norm", "model_layer"],
            static_workflow_lock=True,
        )
        spawned_roles = []
        mgr._spawn_worker = lambda spec, hot_plugged=False: spawned_roles.append(spec["role"])  # type: ignore[assignment]
        mgr._ds_poller = MagicMock()
        mgr.start_initial_team()
        self.assertEqual(spawned_roles, ["kernel_attn", "kernel_moe", "kernel_norm", "model_layer", "global_coordinator"])

        sp_res = mgr.spawn_agent_online({"role": "spec_graph"})
        self.assertFalse(sp_res["ok"])
        rm_res = mgr.remove_agent_online("agent_kernel_norm")
        self.assertFalse(rm_res["ok"])

    def test_vllm_and_vllm_ascend_3tier_hotswap_and_16x950dt_topology(self) -> None:
        import os
        import sys
        import types
        from redrsi_serve.engine import ResidentSGLangEngine
        from redrsi_serve.vllm_worker_extension import RSIWorkerExtension

        (self.engine_dir / "vllm_ascend/ops").mkdir(parents=True, exist_ok=True)
        (self.engine_dir / "vllm/v1/sample").mkdir(parents=True, exist_ok=True)
        (self.engine_dir / "vllm/v1/core/sched").mkdir(parents=True, exist_ok=True)

        qsa_fp = self.engine_dir / "vllm_ascend/ops/qwen_vl_qsa.py"
        qsa_fp.write_text(
            "class QwenVlQsaLayer:\n"
            "    def __init__(self):\n"
            "        self.scale = 1.0\n\n"
            "    def forward(self, x):\n"
            "        return x * self.scale\n",
            encoding="utf-8",
        )
        samp_fp = self.engine_dir / "vllm/v1/sample/sampler.py"
        samp_fp.write_text("def sample_tokens(logits):\n    return logits\n", encoding="utf-8")
        core_fp = self.engine_dir / "vllm/v1/core/sched/scheduler.py"
        core_fp.write_text("class Scheduler:\n    def schedule(self): return []\n", encoding="utf-8")

        # 1. Out-of-graph worker file (`v1/sample/sampler.py`) -> Tier 0 hot_fast (<0.2s)
        req_samp = PatchRequest(
            req_id="vs1", agent_id="a", role="model_layer", target_scope="sampler", hypothesis="h",
            edits=[FileEdit(file_path="vllm/v1/sample/sampler.py")], declared_eval_tier="hot_fast",
        )
        cs = classify_engine_modification(
            req_samp, self.engine_dir, engine_kind="vllm",
            candidate_sources={"vllm/v1/sample/sampler.py": "def sample_tokens(logits):\n    return logits + 0.0\n"},
            runtime_context={"capabilities": {"workers": [{"enforce_eager": False, "graph_mode": "FULL_AND_PIECEWISE"}]}},
        )
        self.assertEqual(cs.tier, TIER_HOT_FAST)
        self.assertFalse(cs.recapture_decode_graph)

        # 2. In-graph Ascend operator (`vllm_ascend/ops/qwen_vl_qsa.py`) with ACLGraph active -> Tier 1 hot_graph (~5s)
        req_qsa = PatchRequest(
            req_id="vq1", agent_id="a", role="kernel_attn", target_scope="qsa", hypothesis="h",
            edits=[FileEdit(file_path="vllm_ascend/ops/qwen_vl_qsa.py")], declared_eval_tier="hot_graph",
        )
        cq_graph = classify_engine_modification(
            req_qsa, self.engine_dir, engine_kind="vllm",
            candidate_sources={"vllm_ascend/ops/qwen_vl_qsa.py": "class QwenVlQsaLayer:\n    def __init__(self):\n        self.scale = 1.0\n\n    def forward(self, x):\n        return x * (self.scale * 1.0)\n"},
            runtime_context={"capabilities": {"workers": [{"enforce_eager": False, "graph_mode": "FULL_AND_PIECEWISE"}]}},
        )
        self.assertEqual(cq_graph.tier, TIER_HOT_GRAPH)
        self.assertTrue(cq_graph.recapture_decode_graph)

        # 3. Same operator when `cudagraph_mode=NONE` / `enforce_eager=True` -> Tier 0 hot_fast (<0.2s, 0s recapture!)
        cq_eager = classify_engine_modification(
            req_qsa, self.engine_dir, engine_kind="vllm",
            candidate_sources={"vllm_ascend/ops/qwen_vl_qsa.py": "class QwenVlQsaLayer:\n    def __init__(self):\n        self.scale = 1.0\n\n    def forward(self, x):\n        return x * (self.scale * 1.0)\n"},
            runtime_context={"capabilities": {"workers": [{"enforce_eager": False, "graph_mode": "CUDAGraphMode.NONE"}]}},
        )
        self.assertEqual(cq_eager.tier, TIER_HOT_FAST)
        self.assertFalse(cq_eager.recapture_decode_graph)

        # 4. Separate EngineCore process (`v1/core/sched/scheduler.py`) or `__init__` -> Tier 3 cold_restart
        req_core = PatchRequest(
            req_id="vc1", agent_id="a", role="schedule", target_scope="core", hypothesis="h",
            edits=[FileEdit(file_path="vllm/v1/core/sched/scheduler.py")], declared_eval_tier="hot_fast",
        )
        cc = classify_engine_modification(
            req_core, self.engine_dir, engine_kind="vllm",
            candidate_sources={"vllm/v1/core/sched/scheduler.py": "class Scheduler:\n    def schedule(self): return [1]\n"},
        )
        self.assertEqual(cc.tier, TIER_COLD_RESTART)
        ok_c, err_c = verify_submission_eval_tier_contract(req_core, cc, require_explicit_declaration=True)
        self.assertFalse(ok_c)

        # 5. Test RSIWorkerExtension in-place ACLGraph clear + recapture + revert
        fake_mod = types.ModuleType("_orsi_test_vllm_qsa")
        exec("def qsa_op(x):\n    return x + 1\n", fake_mod.__dict__)
        sys.modules["_orsi_test_vllm_qsa"] = fake_mod
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "redrsi_serve"))
        try:
            class FakeACLWrapper:
                def __init__(self):
                    self.concrete_aclgraph_entries = {"bs1": object(), "bs4": object()}
                    self.first_run_finished = True

            acl_w = FakeACLWrapper()
            fake_acl_mod = types.ModuleType("vllm_ascend.compilation.acl_graph")
            fake_acl_mod._acl_graph_wrappers = {acl_w}  # type: ignore[attr-defined]
            sys.modules["vllm_ascend.compilation.acl_graph"] = fake_acl_mod

            captures = []

            class DummyWorker(RSIWorkerExtension):
                def __init__(self):
                    self.model_config = types.SimpleNamespace(enforce_eager=False)
                    self.compilation_config = types.SimpleNamespace(cudagraph_mode="FULL_DECODE_ONLY", mode=0)
                    self.model_runner = types.SimpleNamespace(
                        model=None,
                        capture_model=lambda: captures.append(fake_mod.qsa_op(10)),
                    )

            w = DummyWorker()
            res_hot = w._hot_code_vllm({
                "modules": [{
                    "module_name": "_orsi_test_vllm_qsa",
                    "original_source": "def qsa_op(x):\n    return x + 1\n",
                    "new_source": "def qsa_op(x):\n    return x + 5\n",
                }],
                "recapture_decode_graph": True,
            })
            self.assertTrue(res_hot["ok"])
            self.assertTrue(res_hot["graph_recaptured"])
            self.assertEqual(len(acl_w.concrete_aclgraph_entries), 0)
            self.assertEqual(captures, [15])

            res_rev = w._revert_vllm()
            self.assertTrue(res_rev["ok"])
            self.assertEqual(captures, [15, 11])
        finally:
            sys.modules.pop("_orsi_test_vllm_qsa", None)
            sys.modules.pop("vllm_ascend.compilation.acl_graph", None)

        # 6. Test 4-node 16xAscend 950DT worker verification (`4 nodes x 4 NPUs = 16 distinct ranks`)
        eng = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        eng.run_dir = self.engine_dir
        eng._generation_id = "gen16"
        eng.gpu_count = 4
        eng.peer_hosts = ["192.0.2.11", "192.0.2.12", "192.0.2.13"]
        eng.launch_cfg = {"tensor_parallel_size": 4, "data_parallel_size": 4, "data_parallel_size_local": 1}
        workers_16 = [
            {"ok": True, "run_dir": str(self.engine_dir), "generation": "gen16", "dp_rank": dp, "rank": tp}
            for dp in range(4) for tp in range(4)
        ]
        eng._vllm_control = lambda *a, **k: {"results": workers_16[:4]}  # type: ignore[assignment]
        with self.assertRaisesRegex(RuntimeError, "Incomplete vLLM worker identity"):
            eng._verify_vllm_workers()
        eng._vllm_control = lambda *a, **k: {"results": workers_16}  # type: ignore[assignment]
        self.assertEqual(len(eng._verify_vllm_workers()), 16)


if __name__ == "__main__":
    unittest.main()
