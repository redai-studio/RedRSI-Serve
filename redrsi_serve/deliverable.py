"""Out-of-the-Box (`开箱即用`) Engine Optimization Deliverable Exporter (`deliverable.py`).

Generates a self-contained, directly deployable artifact directory `<run_dir>/deliverable/`:
- `engine.patch`: pure git diff of inference-engine internal source/kernel changes (`base_commit..current_commit`),
  excluding internal RedRSI-Serve JSON bookkeeping files.
- `apply_patch.sh`: idempotent verification + apply script (`git apply --check && git apply`).
- `start_server.sh`: exact reproducible launch command for the target topology (single-node or 1P1D).
- `VERIFICATION_REPORT.json` & `README.md`: baseline vs optimized throughput, speedup %, lossless accuracy
  evidence (`prob_diff`, `w_kl`, `error_rate`), and accepted commit ledger.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shlex
import subprocess
import time
from typing import Any, Dict, List


def export_out_of_the_box_deliverable(engine: Any, board: Any) -> Dict[str, Any]:
    """Export an out-of-the-box engine patch & deployment bundle under `<run_dir>/deliverable/`."""
    run_dir: pathlib.Path = pathlib.Path(board.run_dir)
    out_dir = run_dir / "deliverable"
    out_dir.mkdir(parents=True, exist_ok=True)

    engine_dir: pathlib.Path = pathlib.Path(engine.engine_dir)
    base_commit = str(getattr(board, "base_commit", "") or "").strip()
    cur_commit = str(getattr(board, "current_commit", "") or "").strip()

    patch_text = ""
    changed_files: List[str] = []
    if base_commit and cur_commit and engine_dir.is_dir():
        diff_cmd = [
            "git",
            "diff",
            "--binary",
            base_commit,
            cur_commit,
            "--",
            ".",
            ":!orsi_accepted_launch.json",
            ":!orsi_accepted_stage_overrides.json",
        ]
        r_diff = subprocess.run(diff_cmd, cwd=engine_dir, capture_output=True, text=True, check=False)
        if r_diff.returncode == 0:
            patch_text = r_diff.stdout or ""
        r_names = subprocess.run(
            [
                "git",
                "diff",
                "--name-only",
                base_commit,
                cur_commit,
                "--",
                ".",
                ":!orsi_accepted_launch.json",
                ":!orsi_accepted_stage_overrides.json",
            ],
            cwd=engine_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if r_names.returncode == 0:
            changed_files = [ln.strip() for ln in (r_names.stdout or "").splitlines() if ln.strip()]

    patch_fp = out_dir / "engine.patch"
    patch_fp.write_text(patch_text, encoding="utf-8")

    apply_sh = out_dir / "apply_patch.sh"
    apply_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'TARGET_ENGINE_DIR="${1:-.}"\n'
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'if [ ! -s "${SCRIPT_DIR}/engine.patch" ]; then\n'
        '  echo "[RedRSI-Serve] engine.patch is empty (launch-only configuration); nothing to patch."\n'
        "  exit 0\n"
        "fi\n"
        'git -C "${TARGET_ENGINE_DIR}" apply --check "${SCRIPT_DIR}/engine.patch"\n'
        'git -C "${TARGET_ENGINE_DIR}" apply "${SCRIPT_DIR}/engine.patch"\n'
        'echo "[RedRSI-Serve] Successfully applied lossless engine.patch to ${TARGET_ENGINE_DIR}"\n',
        encoding="utf-8",
    )
    apply_sh.chmod(0o755)

    # Reconstruct clean launch command without internal RedRSI-Serve hook vars
    py_bin = str(getattr(engine, "python_bin", "python3") or "python3")
    eng_kind = str(getattr(engine, "engine_kind", "sglang") or "sglang")
    entry_mod = "vllm.entrypoints.openai.api_server" if eng_kind == "vllm" else "sglang.launch_server"
    launch_cfg = dict(getattr(engine, "launch_cfg", None) or getattr(board, "current_launch", None) or {})
    flags_fn = getattr(engine, "_dict_to_cli_flags", None)
    cli_flags = flags_fn(launch_cfg) if callable(flags_fn) else []
    env_exports = "\n".join(
        f"export {shlex.quote(str(k))}={shlex.quote(str(v))}"
        for k, v in sorted((getattr(engine, "env_overrides", None) or {}).items())
    )
    cmd_line = " ".join(shlex.quote(x) for x in [py_bin, "-m", entry_mod, *cli_flags])

    start_sh = out_dir / "start_server.sh"
    start_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"# RedRSI-Serve Verified Out-of-the-Box Startup Script ({board.model_name} @ {board.topology_summary})\n"
        + (env_exports + "\n" if env_exports else "")
        + f"exec {cmd_line}\n",
        encoding="utf-8",
    )
    start_sh.chmod(0o755)

    b_dict = board.full_dict()
    acc_items = [dataclasses.asdict(a) for a in getattr(board, "accepted_ledger", [])]
    report: Dict[str, Any] = {
        "generated_at": time.time(),
        "model_name": board.model_name,
        "engine_kind": eng_kind,
        "topology_summary": board.topology_summary,
        "engine_internal_only": bool(getattr(board, "engine_internal_only", False)),
        "base_commit": base_commit,
        "optimized_commit": cur_commit,
        "baseline_tok_s": board.baseline_tok_s,
        "optimized_tok_s": board.current_best_tok_s,
        "cumulative_speedup_pct": b_dict.get("cumulative_speedup_pct", 0.0),
        "baseline_full_ms": board.baseline_ms,
        "optimized_full_ms": board.current_best_ms,
        "changed_engine_files": changed_files,
        "patch_file": str(patch_fp),
        "accepted_optimizations": [
            {
                "seq_id": a.get("seq_id"),
                "agent_id": a.get("agent_id"),
                "role": a.get("role"),
                "apply_mode": a.get("apply_mode"),
                "target_scope": a.get("target_scope"),
                "hypothesis": a.get("hypothesis"),
                "after_tok_s": a.get("after_tok_s"),
                "speedup_pct": a.get("speedup_pct"),
                "gpu_eval_sec": a.get("gpu_eval_sec"),
                "git_commit": a.get("git_commit"),
                "accuracy_check": (a.get("eval_telemetry") or {}).get("accuracy_check"),
            }
            for a in acc_items
        ],
    }
    (out_dir / "VERIFICATION_REPORT.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    readme_lines = [
        f"# RedRSI-Serve Out-of-the-Box Engine Optimization Package (`{board.model_name}`)",
        "",
        f"- **Topology**: `{board.topology_summary}` (`{eng_kind}`)",
        f"- **Throughput**: `{board.baseline_tok_s:.2f} -> {board.current_best_tok_s:.2f} tok/s` (**`{b_dict.get('cumulative_speedup_pct', 0.0):+.2f}%`**)",
        f"- **Changed Engine Files ({len(changed_files)})**: `{changed_files}`",
        "",
        "## Quick Apply & Launch",
        "```bash",
        "bash apply_patch.sh /path/to/engine_repo",
        "PYTHONPATH=/path/to/engine_repo/python bash start_server.sh",
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    return report
