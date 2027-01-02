"""Tests for `./redrsi-serve doctor`, `AGENTS.md`, and 3-way ablation scenario discovery."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from redrsi_serve.doctor import collect_doctor_report, format_doctor_report


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestDoctorAndReproducibility(unittest.TestCase):
    def test_doctor_zero_gpu_host_recommends_demo(self) -> None:
        report = collect_doctor_report(
            env={},
            accelerator_profile={"vendor": "generic", "count": 1, "name": "Generic Accelerator", "arch": "generic"},
            installed_packages={"torch": False, "sglang": False, "vllm": False, "vllm_ascend": False},
            lock_path=pathlib.Path("/tmp/nonexistent-redrsi-test-lock-0"),
        )
        self.assertEqual(report["recommended_mode"], "0-gpu-demo")
        self.assertTrue(report["ready_for"]["zero_gpu_demo"])
        self.assertFalse(report["ready_for"]["live_rsi"])
        self.assertIn("gpu_or_npu_accelerator", report["missing_for_live_rsi"])
        self.assertIn("OPENAI_BASE_URL", report["missing_for_live_rsi"])
        self.assertGreaterEqual(len(report["available_scenarios"]), 8)

        txt_en = format_doctor_report(report, lang="en")
        txt_zh = format_doctor_report(report, lang="zh")
        self.assertIn("RedRSI-Serve Preflight Doctor", txt_en)
        self.assertIn("RedRSI-Serve 环境自检", txt_zh)

    def test_doctor_gpu_host_ready_and_placeholder_key_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = pathlib.Path(td) / "Qwen-27B"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
            (mdir / "model-00001.safetensors").write_bytes(b"stub")

            # Placeholder key must be rejected for cloud URL
            bad = collect_doctor_report(
                model_path=str(mdir),
                env={
                    "OPENAI_BASE_URL": "https://api.deepseek.com/v1",
                    "OPENAI_API_KEY": "sk-your-api-key",
                    "OPENAI_MODEL": "deepseek-chat",
                },
                accelerator_profile={"vendor": "nvidia", "count": 8, "name": "NVIDIA H800", "mem_gb": 80.0, "arch": "sm_90a"},
                installed_packages={"torch": True, "sglang": True, "vllm": False, "vllm_ascend": False},
                lock_path=pathlib.Path(td) / "no.lock",
            )
            self.assertFalse(bad["llm_api"]["configured"])
            self.assertIn("OPENAI_API_KEY", bad["missing_for_live_rsi"])

            # Valid cloud key -> ready for live_rsi
            ok = collect_doctor_report(
                model_path=str(mdir),
                env={
                    "OPENAI_BASE_URL": "https://api.deepseek.com/v1",
                    "OPENAI_API_KEY": "sk-live-test-token-123456",
                    "OPENAI_MODEL": "deepseek-chat",
                },
                accelerator_profile={"vendor": "nvidia", "count": 8, "name": "NVIDIA H800", "mem_gb": 80.0, "arch": "sm_90a"},
                installed_packages={"torch": True, "sglang": True, "vllm": False, "vllm_ascend": False},
                lock_path=pathlib.Path(td) / "no.lock",
            )
            self.assertTrue(ok["ready_for"]["live_rsi"])
            self.assertEqual(ok["recommended_mode"], "live_rsi")
            self.assertEqual(ok["engines"]["recommended_engine_kind"], "sglang")
            self.assertEqual(ok["missing_for_live_rsi"], [])
            self.assertNotIn("sk-live-test-token-123456", json.dumps(ok))

            # Local OpenAI-compatible server works without real API key; Ascend selects vllm
            asc = collect_doctor_report(
                model_path=str(mdir),
                env={
                    "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1",
                    "OPENAI_API_KEY": "EMPTY",
                    "OPENAI_MODEL": "local-solver",
                },
                accelerator_profile={"vendor": "ascend", "count": 16, "name": "Ascend 910C", "mem_gb": 64.0, "arch": "Ascend_910C"},
                installed_packages={"torch": True, "sglang": False, "vllm": True, "vllm_ascend": True},
                lock_path=pathlib.Path(td) / "no.lock",
            )
            self.assertTrue(asc["ready_for"]["live_rsi"])
            self.assertEqual(asc["engines"]["recommended_engine_kind"], "vllm")

            # Ascend with SGLang only selects sglang and blanks unavailable bundle commands; dual-engine keeps vllm
            asc_sgl = collect_doctor_report(
                model_path=str(mdir),
                env={
                    "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1",
                    "OPENAI_API_KEY": "EMPTY",
                    "OPENAI_MODEL": "local-solver",
                },
                accelerator_profile={"vendor": "ascend", "count": 2, "name": "Ascend 950DT", "mem_gb": 64.0, "arch": "Ascend_950DT"},
                installed_packages={"torch": True, "sglang": True, "vllm": False, "vllm_ascend": False},
                lock_path=pathlib.Path(td) / "no.lock",
            )
            self.assertTrue(asc_sgl["ready_for"]["live_rsi"])
            self.assertFalse(asc_sgl["ready_for"]["ablation_3way"])
            self.assertEqual(asc_sgl["engines"]["recommended_engine_kind"], "sglang")
            self.assertEqual(asc_sgl["recommended_commands"]["prepare_hotswap_engine"], "")
            self.assertEqual(asc_sgl["recommended_commands"]["ablation_3way"], "")
            self.assertIn("--engine-kind sglang", asc_sgl["recommended_commands"]["live_rsi_start"])
            self.assertIn("sglang", format_doctor_report(asc_sgl, lang="en"))

            asc_dual = collect_doctor_report(
                model_path=str(mdir),
                env={
                    "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1",
                    "OPENAI_API_KEY": "EMPTY",
                    "OPENAI_MODEL": "local-solver",
                },
                accelerator_profile={"vendor": "ascend", "count": 16, "name": "Ascend 910C", "mem_gb": 64.0, "arch": "Ascend_910C"},
                installed_packages={"torch": True, "sglang": True, "vllm": True, "vllm_ascend": True},
                lock_path=pathlib.Path(td) / "no.lock",
            )
            self.assertEqual(asc_dual["engines"]["recommended_engine_kind"], "vllm")
            self.assertTrue(asc_dual["ready_for"]["ablation_3way"])

            from unittest import mock
            from redrsi_serve.orchestration.llm_client import load_dotenv_if_present
            import os

            env_path = pathlib.Path(td) / ".redrsi.env"
            env_path.write_text('export REDRSI_TEST_DOTENV_KEY="sk-live#1"  # prod key\n', encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("REDRSI_TEST_DOTENV_KEY", None)
                load_dotenv_if_present([pathlib.Path(td)])
                self.assertEqual(os.environ.get("REDRSI_TEST_DOTENV_KEY"), "sk-live#1")

    def test_doctor_cli_json_and_help(self) -> None:
        p_help = subprocess.run(
            [sys.executable, "-m", "redrsi_serve.run", "doctor", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_help.returncode, 0, p_help.stderr)

        p_json = subprocess.run(
            [sys.executable, "-m", "redrsi_serve.run", "doctor", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_json.returncode, 0, p_json.stderr)
        payload = json.loads(p_json.stdout)
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertIn("recommended_commands", payload)
        self.assertIn("ready_for", payload)

    def test_3way_ablation_resolves_release_scenarios(self) -> None:
        spec = importlib.util.spec_from_file_location("run_3way_ablation", REPO_ROOT / "engines" / "run_3way_ablation.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        scenarios = mod.list_scenarios()
        self.assertIn("sglang-8xH800-Qwen-27B", scenarios)
        resolved = mod.resolve_bundle_dir("sglang-8xH800-Qwen-27B")
        self.assertTrue((resolved / "start_server.sh").is_file())

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "engines" / "run_3way_ablation.py"), "--list"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("sglang-8xH800-Qwen-27B", proc.stdout)
        self.assertEqual(set(mod.SCENARIO_BENCHMARK_PROFILES.keys()), set(scenarios))
        self.assertEqual(
            mod.SCENARIO_BENCHMARK_PROFILES["vllm-ascend-16xAscend950DT-Qwen-VL"]["reproduction_tier"],
            "synthetic_proxy",
        )
        for name in scenarios:
            if name != "vllm-ascend-16xAscend950DT-Qwen-VL":
                self.assertEqual(mod.SCENARIO_BENCHMARK_PROFILES[name]["reproduction_tier"], "strict_controlled")

    def test_all_shell_scripts_and_patch_hunk_headers_valid(self) -> None:
        import re

        sh_files = [
            REPO_ROOT / "redrsi-serve",
            *sorted((REPO_ROOT / "engines").rglob("*.sh")),
        ]
        for sf in sh_files:
            res = subprocess.run(["bash", "-n", str(sf)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"Bash syntax error in {sf}:\n{res.stderr}")

        hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
        for pf in sorted((REPO_ROOT / "engines").rglob("*.patch")):
            lines = pf.read_text(encoding="utf-8").splitlines()
            i = 0
            while i < len(lines):
                m = hunk_re.match(lines[i])
                if not m:
                    i += 1
                    continue
                old_exp = int(m.group(2)) if m.group(2) is not None else 1
                new_exp = int(m.group(4)) if m.group(4) is not None else 1
                old_c = new_c = 0
                j = i + 1
                while j < len(lines) and not lines[j].startswith(("diff --git ", "--- ", "+++ ", "@@ ")):
                    if lines[j].startswith("+"):
                        new_c += 1
                    elif lines[j].startswith("-"):
                        old_c += 1
                    elif not lines[j].startswith("\\"):
                        old_c += 1
                        new_c += 1
                    j += 1
                self.assertEqual((old_c, new_c), (old_exp, new_exp), f"Corrupt hunk in {pf}:{i+1} {lines[i]}")
                i = j

    def test_agents_md_and_readme_one_click_interface(self) -> None:
        agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
        for token in ("./redrsi-serve doctor --json", "./redrsi-serve demo --once", "engines/run_3way_ablation.py", "shared_board.json"):
            self.assertIn(token, agents_md)
        for fn in ("README.md", "README_zh.md"):
            txt = (REPO_ROOT / fn).read_text(encoding="utf-8")
            self.assertIn("AGENTS.md", txt)
            self.assertIn("./redrsi-serve doctor", txt)
            self.assertNotIn("<YOUR_GIT_REPO_URL>", txt)
            self.assertNotIn("<仓库_GIT_地址>", txt)

    def test_layered_subpackages_and_static_observatory_asset(self) -> None:
        from redrsi_serve.board import PatchRequest, SharedOptimizationBoard, compute_roofline_bounds
        from redrsi_serve.engine import ResidentSGLangEngine, detect_accelerator_profile
        from redrsi_serve.governance import PatchRequest as GovPatchRequest
        from redrsi_serve.governance import compute_roofline_bounds as gov_roofline
        from redrsi_serve.orchestration import AgentTeamManager, CentralGPUScheduler, OpenAICompatibleLLMClient
        from redrsi_serve.runtime import (
            EngineEvaluationMixin,
            EngineHotSwapMixin,
            EngineLifecycleMixin,
            EngineProfilingMixin,
            EngineWorkspaceMixin,
        )
        from redrsi_serve.scheduler_and_agents import (
            AgentTeamManager as FacadeTeamManager,
            CentralGPUScheduler as FacadeScheduler,
            OpenAICompatibleLLMClient as FacadeLLMClient,
        )

        # Facade exports must reference exact canonical implementations
        self.assertIs(PatchRequest, GovPatchRequest)
        self.assertIs(compute_roofline_bounds, gov_roofline)
        self.assertIs(FacadeScheduler, CentralGPUScheduler)
        self.assertIs(FacadeTeamManager, AgentTeamManager)
        self.assertIs(FacadeLLMClient, OpenAICompatibleLLMClient)
        self.assertTrue(
            issubclass(
                ResidentSGLangEngine,
                (
                    EngineWorkspaceMixin,
                    EngineLifecycleMixin,
                    EngineEvaluationMixin,
                    EngineHotSwapMixin,
                    EngineProfilingMixin,
                ),
            )
        )
        self.assertTrue(callable(detect_accelerator_profile))
        self.assertTrue((REPO_ROOT / "redrsi_serve" / "data" / "observatory.html").is_file())
        self.assertTrue((REPO_ROOT / "docs" / "ARCHITECTURE.md").is_file())


if __name__ == "__main__":
    unittest.main()
