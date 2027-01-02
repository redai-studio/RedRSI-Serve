"""Multi-Tier In-Place Hot-Swap Routing and Transactional Commit/Rollback Engine."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import glob
import gzip
import hashlib
import json
import math
import os
import pathlib
import random
import secrets
import shlex
import shutil
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.agent_session_bench import MultiTurnAgentSessionSuite
from redrsi_serve.async_benchmark import run_requests
from redrsi_serve.board import (
    CudaExtensionSpec,
    PatchRequest,
    compute_roofline_bounds,
    introspect_model_and_engine,
)
from redrsi_serve.device_observer import runtime_span
from redrsi_serve.diagnostics import summarize_log
from redrsi_serve.engine_taxonomy import (
    SGLANG_TIER0_HOT_FAST_KEYS,
    SGLANG_TIER1_HOT_GRAPH_KEYS,
    TIER_COLD_RESTART,
    TIER_HOT_FAST,
    TIER_HOT_GRAPH,
    classify_engine_modification,
    patch_sglang_source_for_hot_reload,
)
from redrsi_serve.governance.contracts import GateVerdict, MeasurementReceipt, thaw
from redrsi_serve.governance.gate import Gate
from redrsi_serve.runtime.evaluation import byte_exact_evidence, evaluate_full_batch
from redrsi_serve.native_environment import merge_paths, native_environment
from redrsi_serve.process_ownership import owned_processes, terminate_owned
from redrsi_serve.publication import Publication
from redrsi_serve.profile_trace import export_ascend_traces, hardware_hotspots
from redrsi_serve.reference_pack import load_pack, save_pack
from redrsi_serve.runtime.hardware import (
    _ADMIN_KEY,
    _DECODE_ONLY_KEYS,
    _NO_PROXY_OPENER,
    _PREFILL_ONLY_KEYS,
    HOT_GRAPH_SCHED_KEYS,
    HOT_SCHED_KEYS,
    _cuda_compat_needed,
    _detect_local_ip,
    _detect_rdma_ib_devices,
    _find_cuda_compat,
    _http_json,
    _http_json_url,
    _resolve_engine_hook,
    _resolve_serving_python,
    detect_accelerator_profile,
    detect_engine_kind,
    prefer_runtime_cuda_evidence,
)
from redrsi_serve.runtime.slot import SlotUpdate
from redrsi_serve.runtime.workspace import WorkspaceSnapshot
from redrsi_serve.source_control import clone_independent
from redrsi_serve.workload_observation import observe_sglang_workers


@dataclass(eq=False)
class CandidateTransaction:
    """Single-slot staging handle. Only a successful publish changes accepted state."""
    update: SlotUpdate
    saved: WorkspaceSnapshot
    started: float
    receipt: Optional[MeasurementReceipt] = None
    verdict: Optional[GateVerdict] = None
    telemetry: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    committed_candidate: str = ""
    hot_commit_attempted: bool = False
    publication: Optional[Publication] = None
    byte_exact_passed: Optional[bool] = None


def _sglang_ranks(cfg):
    tp, pp, dp = (int(cfg.get(k) or 1) for k in ("tp_size", "pp_size", "dp_size"))
    if cfg.get("enable_dp_attention") or int(cfg.get("attn_dp_size") or 1) > 1:
        dp = 1  # attention DP is partitioned within the TP group
    return {(d, p, t) for d in range(dp) for p in range(pp) for t in range(tp)}


def _rank_result(cmd, workers, expected, transport_ok=True):
    """Only a complete set of acknowledgements owned by this command may succeed."""
    by_rank = {}
    errors = []
    for row in workers:
        if not isinstance(row, dict):
            detail = str(row).strip()[:160]
            errors.append(f"Malformed worker receipt ({detail})" if detail else "Malformed worker receipt")
            continue
        key = tuple(row.get(k) for k in ("dp_rank", "pp_rank", "rank"))
        if not all(type(i) is int for i in key) or key not in expected or key in by_rank:
            errors.append(f"Unexpected or duplicate rank {key}")
            continue
        if any(row.get(k) != cmd[k] for k in ("action", "command_id", "generation", "run_dir")):
            errors.append(f"Stale or foreign receipt for rank {key}")
            continue
        by_rank[key] = row
    missing = expected - by_rank.keys()
    if missing:
        errors.append(f"Missing rank receipts {sorted(missing)}")
    ordered = [by_rank[k] for k in sorted(by_rank)]
    bad = [row for row in ordered if row.get("ok") is not True or row.get("recovery_required")]
    untouched = bool(ordered) and not errors and all(row.get("server_untouched") for row in ordered)
    for row in bad:
        errors.append(f"TP{row['rank']}: {row.get('error') or row.get('errors') or 'worker failed'}")
    info = dict((bad or ordered or [{}])[0])
    fields = ("rank", "dp_rank", "pp_rank", "ok", "error", "command_id", "generation")
    if cmd["action"] == "ping":
        fields += ("resolved_launch",)
    info["rank_receipts"] = [{k: row.get(k) for k in fields} for row in ordered]
    if errors or not transport_ok or not ordered:
        info.update(ok=False, error="; ".join(errors) or "Transport failure",
                    recovery_required=not untouched, server_untouched=untouched)
        return False, info
    return True, info


class EngineHotSwapMixin:
    """Routes validated edits across Tier-1/2/3 hot-updates and enforces monotonic git transactions."""


    def _has_hot_code_channel(self) -> bool:
        if getattr(self, "disable_hot_runtime", False):
            return False
        return bool(getattr(self, "_hook_supported", False) or (getattr(self, "engine_kind", "") == "vllm" and getattr(self, "_vllm_control_enabled", False)))

    def _send_hook_cmd(self, cmd: Dict[str, Any], timeout: float = 120.0) -> Tuple[bool, Dict[str, Any]]:
        act = str(cmd.get("action") or "")
        collective = act in {"hot_code", "hot_sched", "commit", "revert", "ping"}
        if collective:
            cmd = dict(cmd, generation=self._generation_id, run_dir=str(self.run_dir),
                       command_id=secrets.token_hex(16))
        if getattr(self, "engine_kind", "") == "vllm" and getattr(self, "_vllm_control_enabled", False):
            resp = self._vllm_control(act, timeout=min(timeout, 65.0), **{k: v for k, v in cmd.items() if k != "action"})
            if collective:
                workers = resp.get("results") if isinstance(resp, dict) else None
                return _rank_result(cmd, workers if isinstance(workers, list) else [], self._vllm_expected_ranks())
            if isinstance(resp, dict) and "results" in resp:
                workers = [w for w in (resp.get("results") or []) if isinstance(w, dict)]
                ok_all = bool(workers) and all(bool(w.get("ok")) for w in workers)
                first_bad = next((w for w in workers if not w.get("ok")), None)
                base_info = dict(first_bad if first_bad is not None else (workers[0] if workers else {}))
                if any(isinstance(w.get("call_counts"), dict) for w in workers):
                    merged_cc: Dict[str, int] = {}
                    merged_ec: Dict[str, int] = {}
                    for w in workers:
                        for k, v in (w.get("call_counts") or {}).items():
                            merged_cc[k] = max(merged_cc.get(k, 0), int(v or 0))
                        for k, v in (w.get("eager_call_counts") or {}).items():
                            merged_ec[k] = max(merged_ec.get(k, 0), int(v or 0))
                    base_info["call_counts"] = merged_cc
                    base_info["eager_call_counts"] = merged_ec
                return ok_all, base_info
            return bool(isinstance(resp, dict) and resp.get("ok")), (resp if isinstance(resp, dict) else {})

        nonce = secrets.randbelow(2_000_000_000)
        cmd_name = f"orsi_cmd_{nonce}.json"
        status_name = f"hook_status_{nonce}.json"
        cmd_p = self.run_dir / cmd_name
        status_p = self.run_dir / status_name
        status_p.unlink(missing_ok=True)
        cmd_json = json.dumps({**cmd, "status_file": str(status_p),'generation':self._generation_id}, ensure_ascii=False)
        cmd_p.write_text(cmd_json, encoding="utf-8")

        def call_stage(port, overrides, host=None, remote=False):
            deadline = time.monotonic() + timeout
            kwargs = {"host": host} if host else {}
            reply = _resolve_engine_hook('_http_json', _http_json)(
                port, "/set_internal_state", {"server_args": {"__orsi_cmd_nonce__": nonce}},
                timeout=timeout, admin=True, **kwargs)
            updated = bool(reply) and (not isinstance(reply, list) or all(reply))
            expected = _sglang_ranks({**self.launch_cfg, **overrides}) if collective else set()
            # HTTP acknowledges the leader. Drain outstanding peers within the same deadline.
            if remote:
                path = shlex.quote(str(status_p))
                left = max(0, deadline - time.monotonic())
                wait = (f"n={int(left * 50)}; while [ $n -gt 0 ] && "
                        f"[ $(wc -l < {path} 2>/dev/null || echo 0) -lt {len(expected)} ]; "
                        "do sleep .02; n=$((n-1)); done; ") if expected else ""
                raw = self._run_decode_ssh(
                    f"{wait}cat {path} 2>/dev/null; rm -f {shlex.quote(str(cmd_p))} {path}",
                    timeout=left + 10).stdout or ""
            else:
                while True:
                    raw = status_p.read_text(encoding="utf-8") if status_p.is_file() else ""
                    if raw.count("\n") >= len(expected) or (raw and not raw.endswith("\n")) or time.monotonic() >= deadline:
                        break
                    time.sleep(.005)
            if collective:
                try:
                    workers = [json.loads(line) for line in raw.split("\n") if line]
                except ValueError:
                    workers = []
                return _rank_result(cmd, workers, expected, updated)
            info = json.loads(raw) if raw.strip() else {}
            return bool(updated and info.get("ok")), info

        try:
            if not self.decode_host:
                return call_stage(self.port, {})
            self._sync_rel_paths_to_decode(self.run_dir, [cmd_name])
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f_p = pool.submit(call_stage, self.prefill_port, self.prefill_overrides, "127.0.0.1")
                f_d = pool.submit(call_stage, self.decode_port, self.decode_overrides, self.decode_host, True)
                ok_p, info_p = f_p.result()
                ok_d, info_d = f_d.result()
            merged_info = dict(info_d if not ok_d else info_p)
            if collective:
                merged_info["rank_receipts_by_stage"] = {"prefill": info_p["rank_receipts"],
                                                         "decode": info_d["rank_receipts"]}
                if not (ok_p and ok_d) and not (info_p.get("server_untouched") and info_d.get("server_untouched")):
                    merged_info.update(ok=False, recovery_required=True, server_untouched=False)
            if cmd.get('action')=='hot_code':
                merged_info['graph_stages_recaptured']=sorted(set(info_p.get('graph_stages_recaptured',[])+info_d.get('graph_stages_recaptured',[])))
                merged_info['graph_stages_by_node']={'prefill':info_p.get('graph_stages_recaptured',[]),
                                                     'decode':info_d.get('graph_stages_recaptured',[])}
            if cmd.get("action") == "ping":
                ok_p = ok_p and info_p.get("run_dir") == str(self.run_dir)
                ok_d = ok_d and info_d.get("run_dir") == str(self.run_dir)
                ok_p = ok_p and info_p.get('generation')==self._generation_id
                ok_d = ok_d and info_d.get('generation')==self._generation_id
                merged_info["resolved_launch_by_stage"] = {"prefill": info_p.get("resolved_launch") or {},
                                                           "decode": info_d.get("resolved_launch") or {}}
                merged_info["execution_capabilities_by_stage"] = {
                    "prefill":info_p.get("execution_capabilities") or {},
                    "decode":info_d.get("execution_capabilities") or {}}
            merged_info["hook_active"] = bool(info_p.get("hook_active", True) and info_d.get("hook_active", True))
            if isinstance(info_p.get("call_counts"), dict) or isinstance(info_d.get("call_counts"), dict):
                cp = dict(info_p.get("call_counts") or {})
                cd = dict(info_d.get("call_counts") or {})
                merged_info["call_counts"] = {k: int(cp.get(k, 0)) + int(cd.get(k, 0)) for k in (set(cp) | set(cd))}
                merged_info["prefill_call_counts"] = cp
                merged_info["decode_call_counts"] = cd
            return bool(ok_p and ok_d), merged_info
        finally:
            cmd_p.unlink(missing_ok=True)
            status_p.unlink(missing_ok=True)

    def _file_to_module_name(self, rel_path: str) -> str:
        rel = rel_path.strip().lstrip("/")
        if rel.startswith("python/"):
            rel = rel[len("python/"):]
        if rel.endswith(".py"):
            rel = rel[:-3]
        return rel.replace("/", ".")

    def _runtime_context_dict(self) -> Dict[str, Any]:
        return {
            "capabilities": getattr(self, "accepted_runtime_capabilities", {}) or {},
            "resident_buffer_rows": getattr(self, "resident_buffer_rows", {}) or {},
        }

    def _needs_decode_graph_recapture(self, req: PatchRequest, candidate_sources: Optional[Dict[str, str]] = None) -> bool:
        if req.recapture_decode_graph is not None:
            return bool(req.recapture_decode_graph)
        if getattr(req, "resolved_eval_tier", "") == TIER_HOT_FAST:
            return False
        if getattr(req, "resolved_eval_tier", "") == TIER_HOT_GRAPH:
            return True
        cls_res = classify_engine_modification(
            req,
            getattr(self, "engine_dir", pathlib.Path(".")),
            engine_kind=getattr(self, "engine_kind", "sglang"),
            candidate_sources=candidate_sources,
            runtime_context=self._runtime_context_dict(),
            hot_channel_active=self._has_hot_code_channel(),
        )
        return cls_res.recapture_decode_graph

    def _allows_bf16_ulp(self, req: PatchRequest) -> bool:
        if req.launch_updates or req.cuda_extension is not None or self.decode_host:
            return True
        qm = str(((self.model_introspection or {}).get("arch_summary") or {}).get("quant_method") or "").lower()
        if qm and qm != "unquantized_bf16_or_fp16":
            return True
        rels = [e.file_path.lower() for e in req.all_edits() if e.file_path]
        if rels and all(any(k in r for k in ("radix_cache.py", "scheduler.py", "schedule_batch.py", "forward_batch_info.py")) for r in rels):
            return False
        return True

    def requires_structural_reload(self, req: PatchRequest, candidate_sources: Optional[Dict[str, str]] = None) -> bool:
        if not self._has_hot_code_channel():
            return True
        if getattr(req, "resolved_eval_tier", "") == TIER_COLD_RESTART:
            return True
        cls_res = classify_engine_modification(
            req,
            getattr(self, "engine_dir", pathlib.Path(".")),
            engine_kind=getattr(self, "engine_kind", "sglang"),
            candidate_sources=candidate_sources,
            runtime_context=self._runtime_context_dict(),
            hot_channel_active=self._has_hot_code_channel(),
        )
        return cls_res.tier == TIER_COLD_RESTART

    def _invalidate_runtime(self):
        self._server_dirty = True
        self.slot.invalidate()
        self.accepted_runtime_launch = {}
        self.accepted_runtime_capabilities = {}
        self.resident_buffer_rows = {}

    def _read_resident_launch(self):
        ok, info = self._send_hook_cmd({"action": "ping"}, timeout=10)
        if not self.slot.observe_sglang(ok, info):
            self._invalidate_runtime()
            raise RuntimeError("No consistent launch evidence for the current resident generation")
        return info.get("resolved_launch_by_stage") or {"single": info["resolved_launch"]}, info

    def refresh_accepted_runtime_launch(self) -> None:
        if getattr(self, "disable_hot_runtime", False):
            self.accepted_runtime_launch = {"single": dict(self.launch_cfg)}
            self.accepted_runtime_capabilities = {"hot_update": False}
            return
        if self.engine_kind=='vllm' and self._vllm_control_enabled:
            workers=self._verify_vllm_workers()
            self.accepted_runtime_launch={'single':dict(self.launch_cfg)}
            loaded={item['class']:item for worker in workers for item in worker.get('loaded_module_types',[])}
            self.accepted_runtime_capabilities={
                'workers':[{k:v for k,v in worker.items() if k!='loaded_module_types'} for worker in workers],
                'loaded_module_types':list(loaded.values()),'hot_update':True}
            prefer_runtime_cuda_evidence(self.accelerator_profile,[w['cuda_runtime_device'] for w in workers if w.get('cuda_runtime_device')])
            return
        if not self._hook_supported:
            return
        self.accepted_runtime_launch, info = self._read_resident_launch()
        self.accepted_runtime_capabilities = info.get("execution_capabilities_by_stage") or {
            "single":info.get("execution_capabilities") or {}}
        prefer_runtime_cuda_evidence(self.accelerator_profile,[d for stage in self.accepted_runtime_capabilities.values()
            if isinstance(stage,dict) for d in stage.get('cuda_runtime_devices',[])])
        self.resident_buffer_rows = info.get("resident_buffer_rows") or {}

    def is_effective_noop(self, req: PatchRequest) -> bool:
        if getattr(self, "_server_dirty", False) or req.all_edits() or req.env_updates or req.cuda_extension:
            return False
        checks = []
        stages = self.accepted_runtime_launch
        for key, value in (req.launch_updates or {}).items():
            known = [d[key] for d in stages.values() if key in d]
            checks.append(bool(known) and all(v == value for v in known))
        for stage, updates in [('prefill', req.prefill_launch_updates), ('decode', req.decode_launch_updates)]:
            current = stages.get(stage) or stages.get('single') or {}
            checks.extend(k in current and current[k] == v for k, v in (updates or {}).items())
        return bool(checks) and all(checks)

    def _eval_phase(self, name: str) -> None:
        now = time.monotonic()
        if getattr(self, "_phase_name", ""):
            old = self._phase_name
            self._phase_times[old] = self._phase_times.get(old, 0.0) + now - self._phase_started
        self._phase_name, self._phase_started = name, now
        callback = getattr(self, 'eval_phase_callback', None)
        if callback is not None:
            callback(name)

    def apply_verify_and_commit_or_revert(self, req, candidate_sources, current_best_ms, min_gain_pct=0.35):
        previous = getattr(self, "_active_candidate", None)
        try:
            return self._apply_verify_and_commit_or_revert(req, candidate_sources, current_best_ms, min_gain_pct)
        finally:
            # A process-level interruption can bypass the ordinary Exception handlers.
            if previous is None and getattr(self, "_active_candidate", None) is not None:
                self._active_candidate = None
                self._finish_phases(None)

    def _require_active(self, tx):
        if tx is None or getattr(self, "_active_candidate", None) is not tx:
            raise RuntimeError("Candidate does not own this slot")

    def _finish_phases(self, result):
        self._eval_phase("")
        timeline = getattr(self, "device_timeline", None)
        if timeline is not None:
            # A failed commit can still follow a complete matched measurement.
            terminal = (result or {}).get("measurement_terminal")
            timeline.finish_candidate((result or {}).get("accepted") or
                                      terminal in ("performance_rejected", "commit_failed") or
                                      (terminal == "interrupted" and result.get("after_ms") is not None))

    def _finish_candidate(self, tx, result):
        self._active_candidate = None
        result["byte_exact_passed"] = tx.byte_exact_passed
        tx.result = result
        self._finish_phases(result)
        req = tx.update.request
        telemetry = result.setdefault("eval_telemetry", {})
        telemetry["declared_eval_tier"] = getattr(req, "declared_eval_tier", "") or ""
        telemetry["resolved_eval_tier"] = getattr(req, "resolved_eval_tier", "") or ""
        telemetry["phases_sec"] = {k: round(v, 4) for k, v in self._phase_times.items()}
        telemetry["measurement_scope"] = "full_workload" if result.get("after_ms") is not None else "screening_only"
        telemetry["recovery_required"] = bool(self._server_dirty)
        return result

    def _restore(self, tx, *, dirty=None, revert_hook=True):
        self._eval_phase("rollback")
        if tx.publication:
            # The Git process can move HEAD before returning a status.
            tx.publication.inspect_head()
            if tx.publication.head != tx.publication.data["parent"]:
                tx.committed_candidate = tx.publication.head
        self._restore_candidate(tx.saved, tx.update.request, tx.update.sources, tx.committed_candidate,
                                reset_index=tx.publication is not None)
        if tx.publication:
            tx.publication.path.unlink(missing_ok=True)
        self.slot.rollback(dirty=tx.update.restart if dirty is None else dirty, revert_hook=revert_hook)
        # A revert acknowledgement alone does not identify the restored settings.
        previous = getattr(self, "accepted_runtime_launch", {})
        if (previous and tx.update.launch_keys and revert_hook and not self._server_dirty
                and self.engine_kind == "sglang" and self._hook_supported):
            try:
                observed, _ = self._read_resident_launch()
                if any(observed.get(stage, {}).get(key) != cfg.get(key)
                       for stage, cfg in previous.items() for key in tx.update.launch_keys):
                    self._invalidate_runtime()
            except Exception:
                self._invalidate_runtime()

    def rollback(self, tx: CandidateTransaction):
        """Discard a prepared or locally verified candidate without publishing it."""
        self._require_active(tx)
        try:
            self._restore(tx)
        except Exception as exc:
            return self._failed_candidate(tx, exc)
        result = {
            "accepted": False, "apply_mode": tx.update.mode, "measurement_terminal": "interrupted",
            "reject_reason": "Candidate discarded before publication",
            "gpu_eval_sec": round(time.monotonic() - tx.started, 2),
        }
        if tx.receipt is not None:
            result.update(after_ms=tx.receipt.metrics["latency_ms"], after_tok_s=tx.receipt.metrics["output_tok_s"],
                          unit_test_passed=True, eval_telemetry=tx.telemetry)
        return self._finish_candidate(tx, result)

    def prepare(self, req: PatchRequest, candidate_sources) -> CandidateTransaction:
        """Stage and apply one candidate. A failed preparation returns a closed handle."""
        if getattr(self, "_active_candidate", None) is not None:
            raise RuntimeError("Slot already has a candidate")
        self._phase_name = ""
        self._phase_times = {}
        self._eval_phase("prepare")
        try:
            started = time.monotonic()
            sources = dict(candidate_sources or {})
            saved = self._snapshot_candidate(sources)
            update = self.slot.plan(req, sources)
        except BaseException:
            self._finish_phases(None)
            raise

        tx = self._active_candidate = CandidateTransaction(update, saved, started)
        prior_recovery_sec = 0.0
        try:
            # A restarted parent imports from disk, including any staged source.
            if self._server_dirty and not update.restart:
                rec_t0 = time.monotonic()
                self._eval_phase("recover_accepted_service")
                self.ensure_accepted_service()
                prior_recovery_sec = round(time.monotonic() - rec_t0, 2)
                tx.started = time.monotonic()  # Recovery belongs to the previous candidate.

            self._eval_phase("apply_files_and_unit_test")
            error = self._stage_candidate(req, sources)
            if error:
                self._restore(tx, dirty=self._server_dirty, revert_hook=False)
                self._finish_candidate(tx, {
                    "accepted": False, "apply_mode": "unit_test_reject",
                    "unit_test_passed": False,
                    "gpu_eval_sec": round(time.monotonic() - tx.started, 2), "reject_reason": error,
                })
                return tx

            failure = self.slot.apply(update, saved.files)
            if failure:
                self._restore(tx, dirty=failure.recovery_required, revert_hook=not failure.server_untouched)
                result = {
                    "measurement_terminal": "apply_failed", "accepted": False, "apply_mode": update.mode,
                    "unit_test_passed": True,
                    "gpu_eval_sec": round(time.monotonic() - tx.started, 2), "reject_reason": failure.reason,
                }
                if failure.server_untouched is not None:
                    result["eval_telemetry"] = {"prior_recovery_sec": prior_recovery_sec,
                                                "server_untouched": failure.server_untouched}
                self._finish_candidate(tx, result)
        except Exception as exc:
            self._failed_candidate(tx, exc)
        return tx

    def verify(self, tx: CandidateTransaction, current_best_ms: float,
               min_gain_pct: float = 0.35) -> Optional[GateVerdict]:
        """Leave a pass staged. Execution errors close the transaction without a gate verdict."""
        self._require_active(tx)
        if tx.verdict is not None:
            raise RuntimeError("Candidate was already verified")
        self._apply_verify_and_commit_or_revert(tx.update.request, tx.update.sources, current_best_ms,
                                                min_gain_pct, prepared=tx)
        return tx.verdict

    def _reject(self, tx, verdict, telemetry):
        self._restore(tx)
        elapsed = time.monotonic() - tx.started
        # The historical diagnostics include time spent reverting the rejected update.
        if verdict.terminal == "dead_branch_rejected":
            reason = f"Dead-branch fast reject ({round(elapsed, 1)}s): {verdict.reason}"
            verdict = GateVerdict(False, reason, verdict.terminal)
        elif verdict.terminal == "wave_rejected" and "best_wave_ms" in telemetry:
            reason = f"MatchedWave Rung-1 screen rejected in {round(elapsed, 1)}s {verdict.reason}"
            verdict = GateVerdict(False, reason, verdict.terminal)
        tx.verdict = verdict
        result = {
            "measurement_terminal": verdict.terminal, "accepted": False, "apply_mode": tx.update.mode,
            "unit_test_passed": True,
            "gpu_eval_sec": round(elapsed, 2), "reject_reason": verdict.reason,
            "eval_telemetry": telemetry,
        }
        if verdict.terminal == "performance_rejected":
            result.update(after_ms=tx.receipt.metrics["latency_ms"], after_tok_s=tx.receipt.metrics["output_tok_s"])
        return self._finish_candidate(tx, result)

    def _apply_verify_and_commit_or_revert(
        self, req: PatchRequest, candidate_sources: Optional[Dict[str, str]],
        current_best_ms: float, min_gain_pct: float = 0.35, *, prepared=None,
    ):
        """Run the same checks for staged and immediate publication."""
        tx = prepared if prepared is not None else self.prepare(req, candidate_sources)
        if tx.result is not None:
            return tx.result
        update = tx.update
        sources_map, all_launch_keys = update.sources, update.launch_keys
        needs_structural_restart, apply_mode = update.restart, update.mode
        rebound_syms, graph_stages = update.rebound_symbols, update.graph_stages
        try:
            self._eval_phase("accuracy")
            # Step 3: Parallel fixed-reference accuracy gate.
            acc_ok, acc_reason, tokens, packed = self._run_golden_accuracy(
                record_reference=False, allow_bf16_ulp=self._allows_bf16_ulp(req)
            )
            tx.byte_exact_passed = byte_exact_evidence(self, acc_reason, tokens, packed)
            if not acc_ok:
                verdict = GateVerdict(False, f"Lossless accuracy gate failed: {acc_reason}", "accuracy_rejected")
                return self._reject(tx, verdict, {"accuracy_check": acc_reason, "rebound_symbols": rebound_syms})

            # Step 3B: Untimed JIT Warmup (<1s) whenever source/C++ code was swapped so Triton/CuTe/Inductor
            #          PTX->SASS compilation is NEVER charged against the 2.5s FastProbe window!
            self._eval_phase("untimed_warmup")
            jit_warmup_ms = 0.0
            if sources_map or req.cuda_extension is not None:
                tw = time.perf_counter()
                self._run_speed_subset(
                    [self.golden_probe_inputs[0], self.golden_probe_inputs[3]],
                    concurrency=2,
                    max_tokens_override=8,
                )
                jit_warmup_ms = round((time.perf_counter() - tw) * 1000.0, 1)
                if self._has_hot_code_channel():
                    with contextlib.suppress(Exception):
                        self._send_hook_cmd({"action": "reset_stats"}, timeout=8.0)

            # Step 4A: Short diagnostic workload (different from the full benchmark; non-ranking error-rate check).
            # Detach Python call-counter wrappers immediately AFTER FastProbe so functions triggered only by
            # FastProbe's batch/concurrency shape are recorded before Gate 4B dead-branch inspection, while
            # performance-gated runs (Gate 4C Matched-Wave and Step 5 Full Benchmark) incur zero counter overhead.
            self._eval_phase("fast_probe")
            probe_res = self._run_probe_once()
            if self._has_hot_code_channel() and sources_map:
                ok_stats, stats_info = self._send_hook_cmd({"action": "freeze_stats"}, timeout=8.0)
                if not ok_stats:
                    raise RuntimeError(f"Cannot detach diagnostic counters before measurement: {stats_info}")

            def _gather_eval_telemetry(full_res: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
                call_counts: Dict[str, int] = {}
                eager_counts: Dict[str, int] = {}
                mem_gb = 0.0
                if self._has_hot_code_channel() and sources_map:
                    with contextlib.suppress(Exception):
                        _, st_info = self._send_hook_cmd({"action": "get_stats"}, timeout=8.0)
                        call_counts = dict(st_info.get("call_counts") or {})
                        eager_counts = dict(st_info.get("eager_call_counts") or {})
                        mem_gb = float(st_info.get("mem_allocated_gb") or 0.0)
                dead_syms = [s for s, c in call_counts.items() if c == 0]
                tel: Dict[str, Any] = {
                    "apply_mode": apply_mode,
                    "accuracy_check": acc_reason,
                    "jit_warmup_ms": jit_warmup_ms,
                    "probe_ms": probe_res["latency_ms"],
                    "best_probe_ms": self.best_probe_ms,
                    "probe_performance_gate": False,
                    "probe_scope": "short-input diagnostic; full-workload ranking unqualified",
                    "probe_tok_s": probe_res["output_tok_s"],
                    "probe_p50_ms": probe_res.get("e2e_p50_ms", 0.0),
                    "probe_p95_ms": probe_res.get("e2e_p95_ms", 0.0),
                    "rebound_symbols": rebound_syms,
                    "graph_stages_recaptured":graph_stages,
                    "rebound_call_counts": call_counts,
                    "eager_probe_call_counts": eager_counts,
                    "dead_code_warning": (
                        f"WARNING: Rebound Python symbol(s) {dead_syms} executed 0 times across BOTH graph capture and runtime evaluation (inactive backend / dead branch)!"
                        if (call_counts and len(dead_syms) == len(call_counts))
                        else ""
                    ),
                    "mem_allocated_gb": mem_gb,
                }
                if full_res is not None:
                    tel.update({
                        "full_ms": full_res["latency_ms"],
                        "best_full_ms": current_best_ms,
                        "full_tok_s": full_res["output_tok_s"],
                        "full_p50_ms": full_res.get("e2e_p50_ms", 0.0),
                        "full_p95_ms": full_res.get("e2e_p95_ms", 0.0),
                        "worker_observation":full_res.get("worker_observation"),
                    })
                return tel

            gate = Gate(current_best_ms, float(self.slo_contract["max_error_rate"]), min_gain_pct)
            probe_verdict = gate.probe(probe_res)
            if not probe_verdict.passed:
                return self._reject(tx, probe_verdict, _gather_eval_telemetry())

            # Gate 4B: Instant Dead-Branch Reject (<4s) if ALL rebound symbols executed 0 times!
            if sources_map and self._has_hot_code_channel():
                pre_tel = _gather_eval_telemetry()
                if pre_tel.get("dead_code_warning"):
                    verdict = GateVerdict(False, pre_tel["dead_code_warning"], "dead_branch_rejected")
                    return self._reject(tx, verdict, pre_tel)

            # Gate 4C: Matched-Wave Rung-1 Screen (~3-8s) BEFORE expensive cold-restart full_workload_warmup!
            wave_res: Optional[Dict[str, float]] = None
            best_wave = float(getattr(self, "best_wave_ms", 0.0) or 0.0)
            bypass_wave_gate = any(
                k in all_launch_keys
                for k in (
                    "max_running_requests", "max_num_seqs", "chunked_prefill_size", "cuda_graph_max_bs_decode",
                    "speculative_algorithm", "speculative_config", "speculative_num_steps", "speculative_num_draft_tokens",
                    "dp_size", "data_parallel_size", "ep_size", "enable_expert_parallel", "tp_size", "tensor_parallel_size",
                    "disaggregation_mode",
                )
            )
            if (
                not getattr(self, "disable_hot_runtime", False)
                and best_wave > 0
                and best_wave < current_best_ms * 0.85
                and not bypass_wave_gate
                and getattr(self, "golden_speed_inputs", None)
            ):
                if needs_structural_restart:
                    self._eval_phase("wave_untimed_warmup")
                    self._run_matched_wave_screen()
                self._eval_phase("matched_wave_screen")
                wave_res = self._run_matched_wave_screen()
                wave_slo = gate.wave_slo(wave_res)
                if not wave_slo.passed:
                    tel = _gather_eval_telemetry()
                    tel["wave_ms"] = wave_res["latency_ms"]
                    return self._reject(tx, wave_slo, tel)
                wave_speed = gate.wave_speed(wave_res, best_wave)
                if not wave_speed.passed:
                    tel = _gather_eval_telemetry()
                    tel["wave_ms"] = wave_res["latency_ms"]
                    tel["best_wave_ms"] = best_wave
                    return self._reject(tx, wave_speed, tel)

            if needs_structural_restart and wave_res is None and getattr(self, "golden_speed_inputs", None):
                # Fast 16-token micro-warmup (~2-3s) instead of repeating a 30-60s full benchmark warmup!
                self._eval_phase('full_workload_warmup')
                micro_n = min(len(self.golden_speed_inputs), max(8, self.speed_concurrency))
                warmup = self._run_speed_subset(self.golden_speed_inputs[:micro_n], self.speed_concurrency, max_tokens_override=16)
                warmup_dir = self.run_dir / 'eval_warmups'
                warmup_dir.mkdir(exist_ok=True)
                (warmup_dir / (hashlib.sha256(req.req_id.encode()).hexdigest()[:16] + '.json')).write_text(
                    json.dumps({'req_id': req.req_id, 'scope': 'fast 16-tok micro-warmup', 'result': warmup}, indent=2)
                )

            self._eval_phase("full_benchmark")
            def measure():
                with runtime_span(self, "formal_window"):
                    return self._run_speed_once()

            tx.receipt = evaluate_full_batch(measure)
            tel = _gather_eval_telemetry(thaw(tx.receipt.metrics))
            if wave_res is not None:
                tel["wave_ms"] = wave_res["latency_ms"]
                tel["best_wave_ms"] = best_wave
            verdict = gate.decide(tx.receipt)
            if not verdict.passed:
                if verdict.terminal == "performance_rejected" and tel.get("dead_code_warning"):
                    verdict = GateVerdict(False, verdict.reason + " | " + tel["dead_code_warning"], verdict.terminal)
                return self._reject(tx, verdict, tel)
            tx.verdict, tx.telemetry = verdict, tel
        except Exception as exc:
            return self._failed_candidate(tx, exc)

        if prepared is None:
            return self.publish(tx)

    def publish(self, tx: CandidateTransaction) -> Dict[str, Any]:
        """Publish verified evidence once, in Git → resident acknowledgement → accepted state order."""
        self._require_active(tx)
        if not tx.verdict or not tx.verdict.passed or tx.receipt is None:
            raise RuntimeError("Publication requires a passing measurement")
        try:
            self._eval_phase("commit")
            cand_tok_s = tx.receipt.metrics["output_tok_s"]
            tel = tx.telemetry
            needs_ack = not tx.update.restart and self._has_hot_code_channel()
            result = {
                "accepted": True, "apply_mode": tx.update.mode,
                "unit_test_passed": True, "byte_exact_passed": tx.byte_exact_passed,
                "after_ms": tx.receipt.metrics["latency_ms"], "after_tok_s": cand_tok_s,
                "probe_ms": tel["probe_ms"] if tel["probe_ms"] > 0 else self.best_probe_ms,
                "gpu_eval_sec": round(time.monotonic() - tx.started, 2),
                "updated_launch": dict(self.launch_cfg), "eval_telemetry": tel,
            }
            board = getattr(self, "_publication_board", None)
            if board is not None and (self.engine_dir / ".git").exists():
                self._require_clean_index()
                tx.publication = Publication.begin(board, self, tx, result, needs_ack)
            commit_sha = self._git_commit_accepted(tx.update.request, cand_tok_s)
            if commit_sha != tx.saved.head:
                tx.committed_candidate = commit_sha
            result["git_commit"] = commit_sha
            if needs_ack:
                tx.hot_commit_attempted = True
                self.slot.commit()
            if tx.publication:
                result["gpu_eval_sec"] = round(time.monotonic() - tx.started, 2)
                tx.publication.confirm(board)
            self._server_dirty = False
            self.best_probe_ms = result["probe_ms"]
            if tel.get("wave_ms", 0) > 0:
                self.best_wave_ms = min(tel["best_wave_ms"], tel["wave_ms"])
            try:
                self.refresh_accepted_runtime_launch()
            except Exception as exc:
                # Publication is already final. Invalidate observations, never undo the commit.
                self._invalidate_runtime()
                tel["runtime_refresh_error"] = type(exc).__name__
            result["gpu_eval_sec"] = round(time.monotonic() - tx.started, 2)
        except Exception as exc:
            return self._failed_candidate(tx, exc)
        return self._finish_candidate(tx, result)

    def _failed_candidate(self, tx, exc):
        failed_phase = self._phase_name
        if failed_phase == "recover_accepted_service":
            return self._finish_candidate(tx, {
                "accepted": False, "apply_mode": tx.update.mode,
                "measurement_terminal": "interrupted" if isinstance(exc, InterruptedError) else "runtime_failed",
                "reject_reason": f"Parent recovery failed before staging: {str(exc)[:180]}",
                "gpu_eval_sec": 0.0,
            })
        server_alive = False
        if not tx.update.restart:
            with contextlib.suppress(Exception):
                if self.proc is not None and self.proc.poll() is None:
                    _resolve_engine_hook('_http_json', _http_json)(self.port, "/health", timeout=3.0)
                    if self.decode_host:
                        _resolve_engine_hook('_http_json', _http_json)(self.prefill_port, "/health", timeout=3.0, host="127.0.0.1")
                        _resolve_engine_hook('_http_json', _http_json)(self.decode_port, "/health", timeout=3.0, host=self.decode_host)
                    server_alive = True
        rollback_error = ''
        try:
            self._restore(tx, dirty=(not server_alive or tx.hot_commit_attempted), revert_hook=server_alive)
        except Exception as rollback_exc:
            self._server_dirty = True
            rollback_error = f'{type(rollback_exc).__name__}: {rollback_exc}'
        result = {
            "measurement_terminal": (
                "interrupted" if isinstance(exc, InterruptedError) else
                "commit_failed" if failed_phase == "commit" else "runtime_failed"
            ),
            "accepted": False,
            "apply_mode": tx.update.mode,
            "unit_test_passed": True,
            "gpu_eval_sec": round(time.monotonic() - tx.started, 2),
            "reject_reason": f"Runtime exception ({'rollback incomplete' if rollback_error else 'rolled back'}): {str(exc)[:180]}",
            "eval_telemetry": {"diagnostics": self.failure_diagnostics(), "rollback_error":rollback_error,
                               "recovery_required":self._server_dirty},
        }
        return self._finish_candidate(tx, result)
