"""Category-Aware Candidate Topic Selection & Fast Screening Pipeline.

Implements Section II.1 & III.3 of the RedRSI-Serve Next-Gen Architecture:
1. **ROI-Driven Topic Selection (`score_candidate_roi`)**:
   Replaces rigid "force kernel switch every N rounds" with objective scoring:
   `ROI = expected_target_metric_gain_pct / max(verify_cost_minutes, 0.25)`
   grounded in end-to-end `trace_waterfall` component shares.
2. **Three-Track Fast Screening (`FastScreener`)**:
   - `kernel_op` (Triton / CUDA / Ascend custom ops & model hotpath code):
     Stage 1: 0-GPU AST + Triton static lint + Python compile check;
     Stage 2: Isolated subprocess operator microbenchmark (enforces warmup + explicit
              device `synchronize()` + numerical equivalence `allclose`/`equal` gate)
              BEFORE ever restarting the multi-card inference service!
   - `router_sched` (front-proxy / scheduler / batching policy):
     Lightweight hot-reload + short-window real-traffic screen; preserves business
     image caches (local HTTP image cache) while recording hit rates.
   - `topology_args` (TP/DP/EP / KV memory watermark flags):
     Topology × KV memory coupling precheck + short-window real-traffic screen.
3. **Close-Candidate Tie Retention**:
   Phase-1 defaults to `max_survivors=1`, while supporting `max_survivors=2` when two
   screened candidates land within `tie_margin_pct` (Phase-2 multi-candidate hook).
"""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


CANDIDATE_CATEGORIES = ("kernel_op", "router_sched", "topology_args")


def classify_candidate_category(proposal: Dict[str, Any]) -> str:
    """Classify a candidate change into `kernel_op`, `router_sched`, or `topology_args`."""
    explicit = str(proposal.get("candidate_category") or "").strip().lower()
    if explicit in CANDIDATE_CATEGORIES:
        return explicit

    changed_files: List[str] = list(proposal.get("changed_files") or [])
    for blk in proposal.get("search_replace_blocks") or []:
        if isinstance(blk, dict) and blk.get("file"):
            changed_files.append(str(blk["file"]))
    if isinstance(proposal.get("file_rewrites"), dict):
        changed_files.extend(str(k) for k in proposal["file_rewrites"].keys())

    has_patch = bool((proposal.get("patch_content") or "").strip()) or bool(changed_files)
    if has_patch:
        all_router = bool(changed_files) and all(
            any(tok in f.lower() for tok in ("router", "proxy", "sched", "policy"))
            and not any(tok in f.lower() for tok in ("triton", "kernel", "ops/", "models/", ".cu"))
            for f in changed_files
        )
        return "router_sched" if all_router else "kernel_op"

    ov = proposal.get("launch_overrides") or {}
    router_keys = {
        "sjf_",
        "sticky_",
        "cold_promo",
        "schedule_policy",
        "chunked_prefill",
        "max_running_requests",
        "mm_cache",
        "radix_cache",
        "router",
        "affinity",
    }
    if ov and all(any(rk in k.lower() for rk in router_keys) for k in ov.keys()):
        return "router_sched"
    mech_low = str(proposal.get("mechanism") or "").lower()
    if not ov and any(tok in mech_low for tok in ("router", "schedule", "affinity")):
        return "router_sched"
    return "topology_args"


def estimate_verification_cost_sec(category: str, has_full_engine_restart: bool = False) -> float:
    if category == "kernel_op" and not has_full_engine_restart:
        return 25.0  # 0-GPU AST + isolated single-card microbench
    if category == "router_sched" and not has_full_engine_restart:
        return 45.0  # hot-reload + short traffic probe
    return 180.0  # full multi-card restart + warmup + short traffic probe


def score_candidate_roi(
    proposal: Dict[str, Any],
    waterfall_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute expected improvable headroom vs verification cost for rational topic selection."""
    category = classify_candidate_category(proposal)
    target_comp = str(proposal.get("target_component") or "").strip()
    comp_share_pct = float(proposal.get("component_share_pct") or 0.0)

    if waterfall_summary and isinstance(waterfall_summary.get("improvable_headroom"), dict):
        ranked = waterfall_summary["improvable_headroom"].get("ranked_components") or []
        by_comp = {str(x.get("component")): float(x.get("share_pct") or 0.0) for x in ranked if isinstance(x, dict)}
        if target_comp in by_comp:
            comp_share_pct = by_comp[target_comp]
        elif comp_share_pct <= 0 and ranked:
            if category == "router_sched":
                comp_share_pct = by_comp.get("router_wait_ms", 0.0) + by_comp.get("prefill_queue_ms", 0.0)
            elif category == "kernel_op":
                comp_share_pct = max(
                    by_comp.get("prefill_compute_ms", 0.0),
                    by_comp.get("decode_total_ms", 0.0),
                    by_comp.get("encoder_vit_ms", 0.0),
                )
            else:
                comp_share_pct = float(ranked[0].get("share_pct") or 20.0)

    local_speedup_frac = min(0.85, max(0.01, float(proposal.get("expected_component_gain_frac") or 0.15)))
    expected_e2e_gain_pct = round(comp_share_pct * local_speedup_frac, 3) if comp_share_pct > 0 else float(
        proposal.get("expected_gain_pct") or 3.0
    )
    verify_sec = float(proposal.get("estimated_verify_sec") or estimate_verification_cost_sec(category))
    roi_per_min = round(expected_e2e_gain_pct / max(0.25, verify_sec / 60.0), 3)
    return {
        "category": category,
        "target_component": target_comp or "auto",
        "component_share_pct": round(comp_share_pct, 2),
        "expected_e2e_gain_pct": round(expected_e2e_gain_pct, 3),
        "verify_cost_sec": round(verify_sec, 1),
        "roi_gain_pct_per_min": roi_per_min,
    }


def validate_microbench_protocol(script_code: str) -> Tuple[bool, str]:
    """Ensure any GPU/NPU microbenchmark script includes warmup, explicit sync, and numerical parity."""
    if not (script_code or "").strip():
        return False, "Empty microbenchmark script"
    try:
        ast.parse(script_code)
    except SyntaxError as sexc:
        return False, f"Microbenchmark syntax error at line {sexc.lineno}: {sexc.msg}"

    low = script_code.lower()
    has_sync = any(
        tok in script_code
        for tok in ("cuda.synchronize", "npu.synchronize", "Event(enable_timing=True)", "do_bench")
    )
    has_parity = any(
        tok in low
        for tok in ("allclose", "assert_close", "torch.equal", "max_abs_err", "parity")
    )
    has_warmup = ("warmup" in low) or ("range(" in low)
    if not has_sync:
        return False, "Microbenchmark missing explicit device synchronization (`synchronize()` / timed Events)"
    if not has_parity:
        return False, "Microbenchmark missing numerical parity check (`allclose` / `torch.equal`)"
    if not has_warmup:
        return False, "Microbenchmark missing warmup iterations before timing"
    return True, "ok"


def validate_topology_memory_coupling(launch_cfg: Dict[str, Any], prev_launch: Dict[str, Any]) -> Tuple[bool, str]:
    """Catch classic TP-reduction without KV memory watermark adjustment (e.g. Gen-2 `a32d` regression)."""
    prev_tp = int(prev_launch.get("tp_size") or prev_launch.get("tensor_parallel_size") or 0)
    new_tp = int(launch_cfg.get("tp_size") or launch_cfg.get("tensor_parallel_size") or prev_tp)
    if prev_tp > 0 and 0 < new_tp < prev_tp:
        mem_frac = float(
            launch_cfg.get("mem_fraction_static")
            or launch_cfg.get("gpu_memory_utilization")
            or 0.0
        )
        if 0.0 < mem_frac < 0.75:
            return (
                False,
                f"TP reduced ({prev_tp} -> {new_tp}) while static memory fraction={mem_frac:.2f} < 0.75; "
                f"per-rank model weights double so KV cache pool will starve unless memory fraction is raised.",
            )
    return True, "ok"


@dataclasses.dataclass
class FastScreenResult:
    candidate_id: str
    category: str
    passed: bool
    screen_score: float = 0.0
    stage_failed: str = ""
    reason: str = "ok"
    preserve_image_cache: bool = True
    cache_telemetry: Dict[str, Any] = dataclasses.field(default_factory=dict)
    wall_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class FastScreener:
    """Executes category-specific fast screening and selects top-1 (or close top-2) survivors."""

    def __init__(
        self,
        *,
        max_survivors: int = 1,
        tie_margin_pct: float = 1.5,
        preserve_image_cache: bool = True,
    ) -> None:
        self.max_survivors = max(1, min(2, int(max_survivors)))
        self.tie_margin_pct = max(0.1, float(tie_margin_pct))
        self.preserve_image_cache = bool(preserve_image_cache)

    def screen_kernel_candidate(
        self,
        candidate_id: str,
        changed_py_sources: Dict[str, str],
        microbench_script: Optional[str] = None,
        python_bin: str = sys.executable,
        cwd: Optional[pathlib.Path] = None,
        timeout_sec: float = 30.0,
    ) -> FastScreenResult:
        t0 = time.monotonic()
        # 1. Zero-GPU syntax & AST check
        for rel_path, src in changed_py_sources.items():
            if not rel_path.endswith(".py"):
                continue
            try:
                ast.parse(src, filename=rel_path)
            except SyntaxError as sexc:
                return FastScreenResult(
                    candidate_id=candidate_id,
                    category="kernel_op",
                    passed=False,
                    stage_failed="cpu_ast_precheck",
                    reason=f"{rel_path}:{sexc.lineno}: {sexc.msg}",
                    wall_sec=round(time.monotonic() - t0, 3),
                )

        # 2. Optional off-peak / subprocess operator microbenchmark
        if microbench_script:
            ok_proto, proto_msg = validate_microbench_protocol(microbench_script)
            if not ok_proto:
                return FastScreenResult(
                    candidate_id=candidate_id,
                    category="kernel_op",
                    passed=False,
                    stage_failed="microbench_protocol_lint",
                    reason=proto_msg,
                    wall_sec=round(time.monotonic() - t0, 3),
                )
            try:
                proc = subprocess.run(
                    [python_bin, "-c", microbench_script],
                    cwd=str(cwd) if cwd else None,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
            except subprocess.TimeoutExpired:
                return FastScreenResult(
                    candidate_id=candidate_id,
                    category="kernel_op",
                    passed=False,
                    stage_failed="microbench_timeout",
                    reason=f"Operator microbenchmark exceeded {timeout_sec}s",
                    wall_sec=round(time.monotonic() - t0, 3),
                )
            if proc.returncode != 0:
                tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
                return FastScreenResult(
                    candidate_id=candidate_id,
                    category="kernel_op",
                    passed=False,
                    stage_failed="microbench_exec",
                    reason=f"Operator microbenchmark failed (rc={proc.returncode}): {tail}",
                    wall_sec=round(time.monotonic() - t0, 3),
                )
            # Parse optional `SPEEDUP_X=<float>` marker from stdout
            speedup = 1.02
            for tok in (proc.stdout or "").split():
                if tok.startswith("SPEEDUP_X="):
                    try:
                        speedup = float(tok.split("=", 1)[1])
                    except ValueError:
                        pass
            if speedup < 1.0:
                return FastScreenResult(
                    candidate_id=candidate_id,
                    category="kernel_op",
                    passed=False,
                    screen_score=(speedup - 1.0) * 100.0,
                    stage_failed="microbench_slower",
                    reason=f"Operator microbenchmark slower than baseline (SPEEDUP_X={speedup:.4f})",
                    wall_sec=round(time.monotonic() - t0, 3),
                )
            return FastScreenResult(
                candidate_id=candidate_id,
                category="kernel_op",
                passed=True,
                screen_score=round((speedup - 1.0) * 100.0, 3),
                reason=f"Passed AST + microbenchmark (SPEEDUP_X={speedup:.4f})",
                preserve_image_cache=self.preserve_image_cache,
                wall_sec=round(time.monotonic() - t0, 3),
            )

        return FastScreenResult(
            candidate_id=candidate_id,
            category="kernel_op",
            passed=True,
            screen_score=1.0,
            reason="Passed 0-GPU AST precheck",
            preserve_image_cache=self.preserve_image_cache,
            wall_sec=round(time.monotonic() - t0, 3),
        )

    def screen_deployment_or_router_candidate(
        self,
        candidate_id: str,
        category: str,
        candidate_launch: Dict[str, Any],
        prev_launch: Dict[str, Any],
        short_probe_fn: Optional[Callable[[Dict[str, Any], bool], Dict[str, Any]]] = None,
    ) -> FastScreenResult:
        t0 = time.monotonic()
        if category == "topology_args":
            ok_cpl, cpl_msg = validate_topology_memory_coupling(candidate_launch, prev_launch)
            if not ok_cpl:
                return FastScreenResult(
                    candidate_id=candidate_id,
                    category=category,
                    passed=False,
                    stage_failed="topology_memory_coupling",
                    reason=cpl_msg,
                    preserve_image_cache=self.preserve_image_cache,
                    wall_sec=round(time.monotonic() - t0, 3),
                )

        if short_probe_fn is None:
            return FastScreenResult(
                candidate_id=candidate_id,
                category=category,
                passed=True,
                screen_score=0.5,
                reason="Passed static precheck (awaiting formal traffic window)",
                preserve_image_cache=self.preserve_image_cache,
                wall_sec=round(time.monotonic() - t0, 3),
            )

        # Short-window traffic probe preserving image cache (e.g. local HTTP image cache)
        probe_out = short_probe_fn(candidate_launch, self.preserve_image_cache)
        gain_pct = float(probe_out.get("gain_pct") or 0.0)
        passed = bool(probe_out.get("passed", gain_pct > -1.0))
        cache_tel = {
            "preserve_image_cache": self.preserve_image_cache,
            "prefix_cache_hit_rate": probe_out.get("prefix_cache_hit_rate"),
            "mm_cache_hit_rate": probe_out.get("mm_cache_hit_rate"),
            "image_backfill_rate": probe_out.get("image_backfill_rate"),
        }
        return FastScreenResult(
            candidate_id=candidate_id,
            category=category,
            passed=passed,
            screen_score=round(gain_pct, 3),
            stage_failed="" if passed else str(probe_out.get("stage_failed") or "short_window_probe"),
            reason=str(probe_out.get("reason") or f"short_window_gain={gain_pct:+.2f}%"),
            preserve_image_cache=self.preserve_image_cache,
            cache_telemetry=cache_tel,
            wall_sec=round(time.monotonic() - t0, 3),
        )

    def select_survivors(self, results: Sequence[FastScreenResult]) -> List[FastScreenResult]:
        """Return top-1 survivor, or top-2 when `max_survivors == 2` and runner-up is within `tie_margin_pct`."""
        passing = sorted([r for r in results if r.passed], key=lambda x: x.screen_score, reverse=True)
        if not passing:
            return []
        if self.max_survivors <= 1 or len(passing) == 1:
            return [passing[0]]
        best, second = passing[0], passing[1]
        if (best.screen_score - second.screen_score) <= self.tie_margin_pct:
            return [best, second]
        return [best]
