#!/usr/bin/env python3
"""Automated 3-Way Controlled Lossless Speedup Ablation Runner (`releases/run_3way_ablation.py`).

Evaluates a `releases/<scenario>/` bundle across three controlled configurations under identical client load:
  1. `minimal`        -> Minimal Runnable Deployment + Vanilla Unpatched Engine (`T0`)
  2. `vanilla-engine` -> Unified Optimal Deployment + Vanilla Unpatched Engine (`T1`)
  3. `full`           -> Unified Optimal Deployment + RedRSI-Serve Patched Engine (`T2`)

Outputs:
  - `(a) speedup_vs_minimal_deploy` = `T2 / T0` (Deployment + Engine combined speedup)
  - `(b) speedup_vs_vanilla_engine` = `T2 / T1` (Pure Engine speedup under identical CLI flags)
  - `lossless_verified`             = deterministic `temperature=0.0` Golden Accuracy parity check
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List


ENGINES_DIR = pathlib.Path(__file__).resolve().parent
RELEASES_DIR = ENGINES_DIR / "releases"

# Scenario-matched benchmark profiles aligned with Technical Report Tables 3 & 4.
# Users may still override any parameter explicitly via --requests / --concurrency / --input-tokens / --output-tokens.
SCENARIO_BENCHMARK_PROFILES: Dict[str, Dict[str, Any]] = {
    "sglang-8xH800-Qwen-27B": {
        "requests": 48,
        "concurrency": 48,
        "input_tokens": 3840,
        "output_tokens": 192,
        "reproduction_tier": "strict_controlled",
        "paper_ref": "Table 3 Online Serving: 1069.6 -> 5059.3 tok/s (4.73x)",
    },
    "vllm-8xH800-Qwen-27B": {
        "requests": 48,
        "concurrency": 48,
        "input_tokens": 3840,
        "output_tokens": 192,
        "reproduction_tier": "strict_controlled",
        "paper_ref": "Table 3 Online Serving: 991.1 -> 1294.7 tok/s (1.31x)",
    },
    "sglang-8xH800-Qwen-Next": {
        "requests": 48,
        "concurrency": 48,
        "input_tokens": 3840,
        "output_tokens": 192,
        "reproduction_tier": "strict_controlled",
        "paper_ref": "Table 3 Online: 1436.6 -> 2742.9 tok/s (1.91x) | Table 4 Batch: 1.79x",
    },
    "sglang-4xH20-Hy4-Flash": {
        "requests": 48,
        "concurrency": 48,
        "input_tokens": 3840,
        "output_tokens": 192,
        "reproduction_tier": "strict_controlled",
        "paper_ref": "Table 3 Online: 717.8 -> 949.2 tok/s (1.32x) | Table 4 Batch: 1.44x",
    },
    "sglang-8xH20-DS-V4.1": {
        "requests": 48,
        "concurrency": 48,
        "input_tokens": 3840,
        "output_tokens": 192,
        "reproduction_tier": "strict_controlled",
        "paper_ref": "Table 3 Online: 709.5 -> 898.6 tok/s (1.27x) | Table 4 Batch: 504.3 -> 1026.1 tok/s (2.03x)",
    },
    "sglang-8xGPU-HM-DS-V4.1": {
        "requests": 128,
        "concurrency": 128,
        "input_tokens": 3840,
        "output_tokens": 256,
        "reproduction_tier": "strict_controlled",
        "paper_ref": "Table 4 High-Concurrency Batch: 1125.9 -> 4605.9 tok/s (4.10x)",
    },
    "vllm-ascend-16xAscend910C-DS-V4.1": {
        "requests": 48,
        "concurrency": 32,
        "input_tokens": 3840,
        "output_tokens": 192,
        "reproduction_tier": "strict_controlled",
        "paper_ref": "Table 3 Online: 85.1 -> 228.8 tok/s (2.69x, 3.01x 24h) | Table 4 Batch: 4.46x",
    },
    "vllm-ascend-16xAscend950DT-Qwen-VL": {
        "requests": 16,
        "concurrency": 8,
        "input_tokens": 16384,
        "output_tokens": 256,
        "reproduction_tier": "synthetic_proxy",
        "paper_ref": "Fig. 13 4-Node 12P:4D Multimodal Serving: 0.50 -> 9.60 QPS (19.2x) | Table 4 Batch: 1.46x",
        "note": (
            "Runs a single-pool long-context synthetic benchmark for standalone verification; "
            "the full 0.50 -> 9.60 QPS setup uses 4-node 12P:4D disaggregation."
        ),
    },
}


def list_scenarios() -> List[str]:
    if not RELEASES_DIR.is_dir():
        return []
    return sorted(
        d.name
        for d in RELEASES_DIR.iterdir()
        if d.is_dir() and (d / "start_server.sh").is_file()
    )


def resolve_bundle_dir(scenario: str) -> pathlib.Path:
    for cand in (RELEASES_DIR / scenario, ENGINES_DIR / scenario, pathlib.Path(scenario)):
        if (cand / "start_server.sh").is_file():
            return cand
    avail = ", ".join(list_scenarios()) or "(none found)"
    raise FileNotFoundError(
        f"Missing launcher for scenario {scenario!r}. Available scenarios: {avail}"
    )


def _cleanup_inference_procs(port: int) -> None:
    my_pid = os.getpid()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        proc_root = pathlib.Path("/proc")
        if proc_root.is_dir():
            for entry in proc_root.iterdir():
                if not entry.name.isdigit() or int(entry.name) == my_pid:
                    continue
                with contextlib.suppress(OSError, ProcessLookupError):
                    cmd = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore")
                    if not cmd or "run_3way_ablation" in cmd or "openrsi" in cmd or "redrsi_serve" in cmd:
                        continue
                    if any(k in cmd for k in ("sglang.launch_server", "sglang::", "vllm.entrypoints", "VLLM::", "EngineCore")):
                        os.kill(int(entry.name), sig)
        time.sleep(1.5)
    time.sleep(2.0)


def _wait_ready(port: int, proc: subprocess.Popen, log_path: pathlib.Path, timeout_s: int = 900) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{tail}")
        with contextlib.suppress(Exception):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
        time.sleep(2.0)
    tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
    raise TimeoutError(f"Server startup timed out after {timeout_s}s:\n{tail}")


def run_mode(
    scenario: str,
    mode: str,
    model_path: str,
    port: int,
    requests: int,
    concurrency: int,
    input_tokens: int,
    output_tokens: int,
    golden_path: pathlib.Path,
) -> Dict[str, Any]:
    bundle_dir = resolve_bundle_dir(scenario)
    start_sh = bundle_dir / "start_server.sh"

    _cleanup_inference_procs(port)
    env = os.environ.copy()
    env["MODE"] = mode
    env["PORT"] = str(port)
    if model_path:
        env["MODEL_PATH"] = model_path

    log_path = pathlib.Path(f"/tmp/ablation_{scenario}_{mode}.server.log")
    print(f"[{scenario}] Starting MODE={mode} on port {port} (log={log_path}) ...", flush=True)
    t_boot0 = time.monotonic()
    with log_path.open("w") as lf:
        proc = subprocess.Popen(
            ["bash", str(start_sh)],
            cwd=str(bundle_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        _wait_ready(port, proc, log_path)
        boot_s = round(time.monotonic() - t_boot0, 2)
        print(f"[{scenario}] MODE={mode} ready in {boot_s}s; running lossless + throughput check ...", flush=True)

        out_mode_json = pathlib.Path(f"/tmp/ablation_{scenario}_{mode}.metrics.json")
        cmd = [
            sys.executable,
            str(ENGINES_DIR / "verify_lossless.py"),
            "--endpoint", f"http://127.0.0.1:{port}",
            "--requests", str(requests),
            "--concurrency", str(concurrency),
            "--input-tokens", str(input_tokens),
            "--output-tokens", str(output_tokens),
            "--output-json", str(out_mode_json),
        ]
        if mode == "minimal":
            cmd.extend(["--save-golden", str(golden_path)])
        elif golden_path.is_file():
            cmd.extend(["--compare-golden", str(golden_path)])

        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
        if r.returncode != 0:
            raise RuntimeError(f"verify_lossless failed on {mode}: {(r.stderr or r.stdout)[-1000:]}")
        data = json.loads(out_mode_json.read_text(encoding="utf-8"))
        data["boot_s"] = boot_s
        print(
            f"[{scenario}] MODE={mode} DONE -> output_tok_s={data['benchmark']['output_tok_s']}, "
            f"lossless={data['accuracy']['lossless_passed']}",
            flush=True,
        )
        return data
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        time.sleep(2.0)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        _cleanup_inference_procs(port)


def main() -> None:
    p = argparse.ArgumentParser(description="Run 3-Way Controlled Lossless Ablation for a RedRSI-Serve Scenario Bundle")
    p.add_argument("--list", action="store_true", help="List available scenario bundles under engines/releases/ and exit")
    p.add_argument("--scenario", default="", help="Scenario bundle name under engines/releases/ (e.g. sglang-8xH800-Qwen-27B)")
    p.add_argument("--model-path", default="", help="Local model checkpoint directory path")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--requests", type=int, default=0, help="Override request count (0 = use scenario's paper-matched preset)")
    p.add_argument("--concurrency", type=int, default=0, help="Override concurrency (0 = use scenario's paper-matched preset)")
    p.add_argument("--input-tokens", type=int, default=0, help="Override input token length (0 = use scenario's paper-matched preset)")
    p.add_argument("--output-tokens", type=int, default=0, help="Override output token length (0 = use scenario's paper-matched preset)")
    p.add_argument("--output-json", default="", help="Output JSON report path")
    args = p.parse_args()

    if args.list:
        for name in list_scenarios():
            prof = SCENARIO_BENCHMARK_PROFILES.get(name) or {}
            tier = prof.get("reproduction_tier", "strict_controlled")
            ref = prof.get("paper_ref", "")
            print(f"{name:<38} [{tier}]  {ref}".rstrip())
        return
    if not args.scenario or not args.output_json:
        p.error("--scenario and --output-json are required unless --list is specified")

    bundle_name = resolve_bundle_dir(args.scenario).name
    preset = SCENARIO_BENCHMARK_PROFILES.get(bundle_name, {})
    eff_requests = int(args.requests or preset.get("requests") or 48)
    eff_concurrency = int(args.concurrency or preset.get("concurrency") or 48)
    eff_input_tokens = int(args.input_tokens or preset.get("input_tokens") or 3840)
    eff_output_tokens = int(args.output_tokens or preset.get("output_tokens") or 192)
    if preset.get("note"):
        print(f"[{bundle_name}] NOTE: {preset['note']}", flush=True)

    golden_path = pathlib.Path(f"/tmp/golden_{bundle_name}.json")
    golden_path.unlink(missing_ok=True)

    results: Dict[str, Any] = {
        "scenario": args.scenario,
        "resolved_bundle": bundle_name,
        "reproduction_tier": preset.get("reproduction_tier", "strict_controlled"),
        "paper_reference": preset.get("paper_ref", ""),
        "reproduction_note": preset.get("note", ""),
        "model_path": args.model_path,
        "workload": {
            "requests": eff_requests,
            "concurrency": eff_concurrency,
            "input_tokens": eff_input_tokens,
            "output_tokens": eff_output_tokens,
        },
        "modes": {},
    }
    for m in ("minimal", "vanilla-engine", "full"):
        results["modes"][m] = run_mode(
            scenario=args.scenario,
            mode=m,
            model_path=args.model_path,
            port=args.port,
            requests=eff_requests,
            concurrency=eff_concurrency,
            input_tokens=eff_input_tokens,
            output_tokens=eff_output_tokens,
            golden_path=golden_path,
        )

    t0 = float(results["modes"]["minimal"]["benchmark"]["output_tok_s"])
    t1 = float(results["modes"]["vanilla-engine"]["benchmark"]["output_tok_s"])
    t2 = float(results["modes"]["full"]["benchmark"]["output_tok_s"])
    results["summary"] = {
        "minimal_tok_s": t0,
        "vanilla_engine_tok_s": t1,
        "full_openrsi_tok_s": t2,
        "speedup_a_vs_minimal_deploy": round(t2 / max(1e-6, t0), 3),
        "speedup_b_vs_vanilla_engine": round(t2 / max(1e-6, t1), 3),
        "lossless_passed": bool(
            results["modes"]["vanilla-engine"]["accuracy"]["lossless_passed"]
            and results["modes"]["full"]["accuracy"]["lossless_passed"]
        ),
    }
    out_p = pathlib.Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ABLATION_SUMMARY:" + json.dumps(results["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
