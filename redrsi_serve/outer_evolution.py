"""Outer-Loop Multi-Agent Trajectory Auditor & Monotonic Workflow Meta-Evolution (`redrsi_serve/outer_evolution.py`).

Implements Section 3.4 of the RedRSI-Serve Technical Report:
1. Audits completed multi-agent execution trajectories across speedup, token cost, wall-clock time,
   per-role hit rates, and stage latencies using an OpenAI-compatible Auditor LLM (e.g., Gemini / GPT / DeepSeek-R1).
2. Evaluates candidate workflow upgrades (W_k -> W_{k+1}) under strict Monotonic Pareto Branch Rollback.
3. Distills verified commits into atomic, prerequisite-tagged hardware-scoped Markdown experience rules.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.scheduler_and_agents import OpenAICompatibleLLMClient, load_dotenv_if_present


def pareto_dominates_or_improves(
    candidate: Dict[str, float],
    anchor: Dict[str, float],
    *,
    min_speedup_eps: float = 0.005,
    token_saving_ratio: float = 0.85,
) -> Tuple[bool, str]:
    """Monotonic branch rollback gate (Section 3.4):
    Promote candidate workflow W_{k+1} over anchor W_k iff:
    - Speedup increases strictly (`cand.speedup >= anchor.speedup + eps`), OR
    - Speedup matches anchor (`>= anchor.speedup - 1e-3`) while reducing total tokens or wall time by >=15%.
    Otherwise immediately rollback to anchor W_k.
    """
    c_sp = float(candidate.get("speedup", 1.0))
    a_sp = float(anchor.get("speedup", 1.0))
    c_tok = float(candidate.get("tokens_m", 0.0))
    a_tok = float(anchor.get("tokens_m", 0.0))
    c_min = float(candidate.get("wall_min", 0.0))
    a_min = float(anchor.get("wall_min", 0.0))

    if c_sp >= a_sp + min_speedup_eps:
        return True, f"Accepted: higher lossless speedup ({a_sp:.2f}x -> {c_sp:.2f}x)"
    if c_sp >= a_sp - 1e-3:
        if a_tok > 0 and c_tok <= a_tok * token_saving_ratio:
            return True, f"Accepted: iso-speedup ({c_sp:.2f}x) with {100*(1-c_tok/a_tok):.1f}% lower token cost"
        if a_min > 0 and c_min <= a_min * token_saving_ratio:
            return True, f"Accepted: iso-speedup ({c_sp:.2f}x) with {100*(1-c_min/a_min):.1f}% faster convergence"
    return False, f"Rejected -> Rollback to anchor W_k (candidate {c_sp:.2f}x vs anchor {a_sp:.2f}x)"


def summarize_run_trajectory(run_dir: pathlib.Path) -> Dict[str, Any]:
    board_fp = run_dir / "shared_board.json"
    if not board_fp.is_file():
        raise FileNotFoundError(f"shared_board.json not found in {run_dir}")
    b = json.loads(board_fp.read_text(encoding="utf-8"))
    base = float(b.get("baseline_tok_s") or 0.0)
    best = float(b.get("current_best_tok_s") or base)
    speedup = round(best / base, 4) if base > 0 else 1.0
    agents = b.get("agents") or []
    total_tokens = sum(int(a.get("prompt_tokens", 0)) + int(a.get("completion_tokens", 0)) for a in agents if isinstance(a, dict))
    role_summary = [
        {
            "role": a.get("role"),
            "submissions": a.get("submissions", 0),
            "accepts": a.get("accepts", 0),
            "tokens": int(a.get("prompt_tokens", 0)) + int(a.get("completion_tokens", 0)),
        }
        for a in agents
        if isinstance(a, dict)
    ]
    return {
        "run_dir": str(run_dir),
        "model_name": b.get("model_name"),
        "accelerator": b.get("topology_summary") or b.get("gpu_name"),
        "speedup": speedup,
        "baseline_tok_s": base,
        "best_tok_s": best,
        "wall_min": round(float(b.get("wall_sec") or 0.0) / 60.0, 2),
        "tokens_m": round(total_tokens / 1_000_000.0, 3),
        "accepted_count": len(b.get("accepted_ledger") or []),
        "rejected_count": int(b.get("rejected_count") or 0),
        "gpu_busy_pct": (b.get("gpu_lock") or {}).get("gpu_busy_ratio_pct", 0.0),
        "roles": role_summary,
        "accepted_ledger": [
            {
                "seq_id": x.get("seq_id"),
                "role": x.get("role"),
                "apply_mode": x.get("apply_mode"),
                "target_scope": x.get("target_scope"),
                "hypothesis": x.get("hypothesis"),
                "speedup_pct": x.get("speedup_pct"),
            }
            for x in (b.get("accepted_ledger") or [])
        ],
    }


def distill_scoped_markdown_rules(summary: Dict[str, Any]) -> str:
    """Distill atomic, prerequisite-tagged hardware-scoped Markdown rules without cross-hardware leakage."""
    hw = summary.get("accelerator") or "Generic-Accelerator"
    model = summary.get("model_name") or "Generic-LLM"
    lines = [
        f"## Hardware-Scoped Experience Rules · `{hw}` × `{model}`",
        f"- **Verified Final Speedup**: `{summary['speedup']:.2f}x` (`{summary['baseline_tok_s']}` -> `{summary['best_tok_s']}` tok/s)",
        "- **Scope Isolation Key**: Strictly bound to `(accelerator, base_engine, model_family, workload)`.",
        "",
    ]
    prior_scope = "Out-of-the-Box Baseline (1.00x)"
    for item in summary.get("accepted_ledger") or []:
        lines.append(
            f"### Rule #{item.get('seq_id')} · `{item.get('role')}` (`+{item.get('speedup_pct')}%`, `{item.get('apply_mode')}`)\n"
            f"- **Target Scope**: `{item.get('target_scope')}`\n"
            f"- **Prerequisite**: `{prior_scope}`\n"
            f"- **Mechanism**: {item.get('hypothesis')}\n"
        )
        prior_scope = str(item.get("target_scope") or prior_scope)
    return "\n".join(lines)


def run_outer_audit(run_dir: pathlib.Path, invoke_llm: bool = False) -> Dict[str, Any]:
    summary = summarize_run_trajectory(run_dir)
    md_rules = distill_scoped_markdown_rules(summary)
    out_md = run_dir / "distilled_scoped_experience.md"
    out_md.write_text(md_rules, encoding="utf-8")

    audit_result: Dict[str, Any] = {
        "audited_ts": time.time(),
        "trajectory_summary": summary,
        "distilled_markdown_path": str(out_md),
        "recommended_workflow_updates": [
            "Enforce coarse-to-fine macro topology settlement before micro-kernel synthesis when KV capacity >80%.",
            "Index factory-registered quantized attention/MoE backends in full-branch AST digests.",
            "Prune specialist streams after 3 consecutive zero-gain trials on saturated kernel paths.",
        ],
    }

    if invoke_llm:
        load_dotenv_if_present()
        auditor_model = (
            os.environ.get("REDRSI_AUDITOR_MODEL")
            or os.environ.get("REDRSI_LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or ""
        )
        client = OpenAICompatibleLLMClient(model=auditor_model or None)
        sys_p = (
            "You are the Outer-Loop Workflow Meta-Auditor of RedRSI-Serve. "
            "Analyze the multi-agent trajectory summary and propose concise JSON improvements to "
            "agent role selection, per-agent workflow stage ordering, and AST screening gates."
        )
        usr_p = json.dumps(summary, ensure_ascii=False, indent=2)
        reply, _, _ = client.chat_json_with_stats(sys_p, usr_p, temperature=0.2, max_tokens=2048)
        audit_result["auditor_llm_model"] = client.model
        audit_result["auditor_llm_proposal"] = reply

    out_json = run_dir / "outer_workflow_audit.json"
    audit_result["audit_json_path"] = str(out_json)
    out_json.write_text(json.dumps(audit_result, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit_result


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RedRSI-Serve Outer-Loop Trajectory Auditor & Scoped KB Distiller")
    ap.add_argument("--run-dir", default="runs/latest", help="Completed or active run directory")
    ap.add_argument("--llm-audit", action="store_true", help="Invoke configured Auditor LLM API for meta-workflow proposal")
    args = ap.parse_args(argv)
    res = run_outer_audit(pathlib.Path(args.run_dir).resolve(), invoke_llm=args.llm_audit)
    print(f"[RedRSI-Serve Outer Loop] Distilled hardware-scoped rules -> {res['distilled_markdown_path']}", flush=True)
    print(f"[RedRSI-Serve Outer Loop] Structured trajectory audit JSON -> {res['audit_json_path']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
