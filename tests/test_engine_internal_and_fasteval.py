"""Unit tests for Engine-Internal Fence, Tiered Fast-Eval Gates, and Out-of-the-Box Deliverable Export."""

from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

from redrsi_serve.board import FileEdit, PatchRequest, SharedOptimizationBoard, verify_role_write_acl_and_hygiene
from redrsi_serve.deliverable import export_out_of_the_box_deliverable
from redrsi_serve.engine import ResidentSGLangEngine


class TestEngineInternalAndFastEval(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.eng = self.root / "engine"
        (self.eng / "python/sglang/srt/layers").mkdir(parents=True)
        norm_fp = self.eng / "python/sglang/srt/layers/layernorm.py"
        norm_fp.write_text(
            "def forward_norm(x, eps=1e-6):\n"
            "    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "init", "-q"], cwd=self.eng, check=True)
        subprocess.run(["git", "config", "user.email", "test@openrsi.local"], cwd=self.eng, check=True)
        subprocess.run(["git", "config", "user.name", "RedRSI-Serve"], cwd=self.eng, check=True)
        subprocess.run(["git", "add", "."], cwd=self.eng, check=True)
        subprocess.run(["git", "commit", "-qm", "base"], cwd=self.eng, check=True)
        self.base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.eng, text=True).strip()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_engine_internal_only_blocks_cli_flags_and_allows_engine_code(self) -> None:
        cli_req = PatchRequest(
            req_id="r1",
            agent_id="agent_schedule",
            role="schedule",
            target_scope="launch::chunked_prefill_size",
            hypothesis="Change CLI flag",
            launch_updates={"chunked_prefill_size": 16384},
        )
        ok_cli, err_cli, _ = verify_role_write_acl_and_hygiene(cli_req, self.eng, engine_internal_only=True)
        self.assertFalse(ok_cli)
        self.assertIn("Engine-Internal Optimization Mode", err_cli)

        code_req = PatchRequest(
            req_id="r2",
            agent_id="agent_kernel_norm",
            role="kernel_norm",
            target_scope="python/sglang/srt/layers/layernorm.py::forward_norm",
            hypothesis="Optimize norm square",
            edits=[
                FileEdit(
                    file_path="python/sglang/srt/layers/layernorm.py",
                    symbol_name="forward_norm",
                    search_code="    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()",
                    replace_code="    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()",
                )
            ],
        )
        ok_code, _, cand_sources = verify_role_write_acl_and_hygiene(code_req, self.eng, engine_internal_only=True)
        self.assertTrue(ok_code)
        self.assertIn("python/sglang/srt/layers/layernorm.py", cand_sources)

    def _make_stub_engine(self) -> ResidentSGLangEngine:
        e = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.run_dir = self.root / "run"
        e.run_dir.mkdir(exist_ok=True)
        e.engine_dir = self.eng
        e.python_bin = "python3"
        e.engine_kind = "sglang"
        e.launch_cfg = {"chunked_prefill_size": 8192}
        e.env_overrides = {}
        e.prefill_overrides = {}
        e.decode_overrides = {}
        e.decode_host = ""
        e.model_introspection = {}
        e._hook_supported = True
        e._server_dirty = False
        e.best_probe_ms = 100.0
        e.best_wave_ms = 200.0
        e.speed_concurrency = 32
        e.speed_output_len = 128
        e.golden_probe_inputs = [[1, 2, 3, 4]] * 8
        e.golden_speed_inputs = [[1, 2, 3, 4]] * 32
        e.slo_contract = {"max_error_rate": 0.0}
        e.proc = types.SimpleNamespace(poll=lambda: None)
        e.port = 30000
        e._run_golden_accuracy = lambda **kw: (True, "lossless_verified(prob_diff=0.0000)", [], b"")
        e._run_speed_subset = lambda inputs, concurrency=2, max_tokens_override=8: {"latency_ms": 10.0, "output_tok_s": 500.0, "error_rate": 0.0}
        e._run_probe_once = lambda: {"latency_ms": 95.0, "output_tok_s": 500.0, "error_rate": 0.0}
        e.refresh_accepted_runtime_launch = lambda: None
        e.failure_diagnostics = lambda: {}
        return e

    def test_dead_branch_and_matched_wave_gates_skip_expensive_full_benchmark(self) -> None:
        e = self._make_stub_engine()
        full_calls = []
        e._run_speed_once = lambda: (full_calls.append(1) or {"latency_ms": 900.0, "output_tok_s": 1000.0, "error_rate": 0.0})

        # Case 1: Rebound symbol has 0 calls -> instant reject before full benchmark!
        def hook_zero(cmd, **kw):
            if cmd["action"] == "get_stats":
                return True, {"call_counts": {"sglang.srt.layers.layernorm:forward_norm": 0}}
            return True, {"rebound_symbols": ["sglang.srt.layers.layernorm:forward_norm"]}

        e._send_hook_cmd = hook_zero
        req = PatchRequest(
            req_id="dead1",
            agent_id="agent_kernel_norm",
            role="kernel_norm",
            target_scope="python/sglang/srt/layers/layernorm.py::forward_norm",
            hypothesis="Dead path",
            edits=[
                FileEdit(
                    file_path="python/sglang/srt/layers/layernorm.py",
                    symbol_name="forward_norm",
                    search_code="    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt()",
                    replace_code="    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()",
                )
            ],
        )
        new_src = {"python/sglang/srt/layers/layernorm.py": "def forward_norm(x, eps=1e-6):\n    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()\n"}
        with patch("redrsi_serve.engine._http_json", return_value={}):
            res_dead = e.apply_verify_and_commit_or_revert(req, new_src, current_best_ms=1000.0)
        self.assertFalse(res_dead["accepted"])
        self.assertIn("Dead-branch fast reject", res_dead["reject_reason"])
        self.assertEqual(len(full_calls), 0)

        # Case 2: Active symbol (calls=32), but MatchedWave Rung-1 is +10% slower -> reject before full benchmark!
        def hook_live(cmd, **kw):
            if cmd["action"] == "get_stats":
                return True, {"call_counts": {"sglang.srt.layers.layernorm:forward_norm": 32}}
            return True, {"rebound_symbols": ["sglang.srt.layers.layernorm:forward_norm"]}

        e._send_hook_cmd = hook_live
        e._run_matched_wave_screen = lambda: {"latency_ms": 225.0, "output_tok_s": 400.0, "error_rate": 0.0}
        with patch("redrsi_serve.engine._http_json", return_value={}):
            res_slow = e.apply_verify_and_commit_or_revert(req, new_src, current_best_ms=1000.0)
        self.assertFalse(res_slow["accepted"])
        self.assertIn("MatchedWave Rung-1 screen rejected", res_slow["reject_reason"])
        self.assertEqual(len(full_calls), 0)

        # Case 3: Active symbol AND fast MatchedWave (185ms vs 200ms) -> runs 1 full benchmark & commits!
        e._run_matched_wave_screen = lambda: {"latency_ms": 185.0, "output_tok_s": 560.0, "error_rate": 0.0}
        with patch("redrsi_serve.engine._http_json", return_value={}):
            res_win = e.apply_verify_and_commit_or_revert(req, new_src, current_best_ms=1000.0)
        self.assertTrue(res_win["accepted"])
        self.assertEqual(len(full_calls), 1)
        self.assertEqual(e.best_wave_ms, 185.0)

        # Verify Out-of-the-Box Deliverable applies cleanly onto a fresh clone of `base_sha`!
        board = SharedOptimizationBoard(e.run_dir, "TestModel", "NVIDIA H800", 8)
        board.engine_internal_only = True
        board.set_baseline(
            commit_sha=self.base_sha,
            latency_ms=1000.0,
            output_tok_s=900.0,
            launch_cfg=e.launch_cfg,
            roofline_info={"total_sol_ms": 300.0, "sol_max_output_tok_s": 3000.0},
            hotspots=[],
        )
        board.record_attempt(
            req,
            accepted=True,
            apply_mode="hot_code",
            after_ms=900.0,
            after_tok_s=1000.0,
            byte_exact_passed=True,
            gpu_eval_sec=14.2,
            git_commit=res_win["git_commit"],
            eval_telemetry=res_win["eval_telemetry"],
        )
        rep = export_out_of_the_box_deliverable(e, board)
        self.assertEqual(rep["changed_engine_files"], ["python/sglang/srt/layers/layernorm.py"])
        fresh_clone = self.root / "fresh_engine"
        subprocess.run(["git", "clone", "-q", str(self.eng), str(fresh_clone)], check=True)
        subprocess.run(["git", "checkout", "-q", self.base_sha], cwd=fresh_clone, check=True)
        subprocess.run(["bash", str(e.run_dir / "deliverable/apply_patch.sh"), str(fresh_clone)], check=True)
        self.assertIn("x.square()", (fresh_clone / "python/sglang/srt/layers/layernorm.py").read_text())


if __name__ == "__main__":
    unittest.main()
