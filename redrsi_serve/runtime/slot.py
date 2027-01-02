"""One resident deployment. No scheduling, benchmark or publication policy."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

from redrsi_serve.governance.contracts import PatchRequest, freeze
from redrsi_serve.runtime.hardware import HOT_GRAPH_SCHED_KEYS, HOT_SCHED_KEYS


@dataclass(frozen=True)
class EngineIdentity:
    hot_compatibility_id: str
    deployment_id: Optional[str]
    runtime_id: Optional[str]


@dataclass(frozen=True)
class EngineState:
    identity: EngineIdentity
    runtime: Mapping[str, Any]
    capabilities: Mapping[str, Any]


@dataclass
class SlotUpdate:
    """One native transition. A backend can fall back to a structural reload."""
    request: PatchRequest
    sources: Mapping[str, str]
    launch_keys: frozenset
    mode: str
    restart: bool
    recapture: bool
    rebound_symbols: list = field(default_factory=list)
    graph_stages: list = field(default_factory=list)


@dataclass(frozen=True)
class ApplyFailure:
    reason: str
    recovery_required: bool
    server_untouched: Optional[bool] = None


@runtime_checkable
class EngineSlot(Protocol):
    """Native engine boundary, independent of the backing hook transport."""

    def inspect(self, *, source_id: Optional[str] = None) -> EngineState: ...
    def plan(self, req: PatchRequest, sources: Mapping[str, str]) -> SlotUpdate: ...
    def apply(self, update: SlotUpdate, originals: Mapping) -> Optional[ApplyFailure]: ...
    def verify(self) -> EngineState: ...
    def commit(self) -> None: ...
    def rollback(self, *, dirty: bool = False, revert_hook: bool = True) -> None: ...
    def recover(self) -> None: ...


def _digest(*parts):
    raw = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _clean_source_id(directory):
    """Never label an uncommitted worktree with its parent tree ID."""
    if not (directory / ".git").exists():
        return None
    try:
        def git(*args):
            return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=directory,
                                           stderr=subprocess.DEVNULL, text=True).strip()

        if not git("status", "--porcelain"):
            return git("rev-parse", "HEAD^{tree}")
    except (OSError, subprocess.CalledProcessError):
        return None
    return None


class ResidentEngineSlot:
    """Wrap the existing SGLang and vLLM transports, including their cold-only modes."""

    def __init__(self, engine):
        self.engine = engine
        self._observation = None

    def _process(self):
        e = self.engine
        return (str(e.run_dir), e._generation_id, getattr(getattr(e, "proc", None), "pid", None),
                getattr(getattr(e, "router_proc", None), "pid", None))

    def invalidate(self):
        self._observation = None

    def observe_sglang(self, ok, info):
        # In split mode the existing transport already checks BOTH generations.
        e = self.engine
        self._observation = None
        if (ok and info.get("hook_active", True) and info.get("run_dir") == str(e.run_dir)
                and info.get("generation") == e._generation_id):
            runtime = {"scope": "stage_rank0" if e.decode_host else "rank0",
                       "launch": info.get("resolved_launch_by_stage") or {"single": info.get("resolved_launch", {})},
                       "resident_buffer_rows": info.get("resident_buffer_rows", {}),
                       "decode_graph_captured": info.get("decode_graph_captured")}
            receipts = info.get("rank_receipts_by_stage") or {"single": info.get("rank_receipts", [])}
            for stage, launch in runtime["launch"].items():
                if not isinstance(launch, dict) or not launch:
                    return False
                for row in receipts.get(stage, []):
                    peer = row.get("resolved_launch")
                    if not peer or any(peer.get(k) != launch.get(k) for k in HOT_SCHED_KEYS | HOT_GRAPH_SCHED_KEYS):
                        return False
            caps = info.get("execution_capabilities_by_stage") or {"single": info.get("execution_capabilities", {})}
            self._observation = self._process(), copy.deepcopy(runtime), copy.deepcopy(caps)
        return self._observation is not None

    def observe_vllm(self, workers):
        # Called only after the existing full rank and generation checks.
        ranks = sorted(workers, key=lambda w: (w.get("dp_rank") or 0, w.get("rank") or 0))
        runtime = {"scope": "workers", "workers": [
            {k: w.get(k) for k in ("dp_rank", "rank", "pid", "starttime", "device", "graph_mode")}
            for w in ranks]}
        self._observation = self._process(), runtime, {"workers": copy.deepcopy(ranks)}

    def _running(self):
        e = self.engine
        return (e.proc is not None and e.proc.poll() is None and
                (not e.decode_host or (e.router_proc is not None and e.router_proc.poll() is None)))

    def inspect(self, *, source_id=None):
        e = self.engine
        profile = e.accelerator_profile
        visible = profile.get("visible_env")
        binding = (profile.get("vendor"), e.gpu_count, os.environ.get(visible) if visible else None,
                   e.decode_host, e.peer_hosts)
        hot = e._has_hot_code_channel()
        changeable = HOT_SCHED_KEYS | HOT_GRAPH_SCHED_KEYS if hot and e.engine_kind == "sglang" else ()
        configs = (e.launch_cfg, e.prefill_overrides, e.decode_overrides)
        cold = [{k: v for k, v in config.items() if k not in changeable} for config in configs]
        static = (e.engine_kind, str(e.model_path), binding, e.env_overrides, e.python_bin,
                  e.custom_launch_cmd, e.disable_hot_runtime, e.resident_prefill_capacity)
        compatible = _digest(static, cold, hot)
        source_id = source_id or _clean_source_id(e.engine_dir)
        exact = _digest(static, source_id, configs) if source_id else None
        proc = self._process()
        running = self._running()
        valid = bool(running and hot and not e._server_dirty and e._generation_id
                     and self._observation and self._observation[0] == proc)
        observed, caps = self._observation[1:] if valid else ({}, {})
        identity = EngineIdentity(compatible, exact, _digest(proc, observed) if valid else None)
        runtime = dict(observed, running=running, generation=e._generation_id, verified=valid,
                       recovery_required=e._server_dirty)
        return EngineState(identity, freeze(runtime), freeze(dict(caps, hot_update=hot and valid)))

    def verify(self):
        """Explicit native handshake. Never promote observed values to accepted configuration."""
        e = self.engine
        self._observation = None
        if self._running() and not e._server_dirty and e._has_hot_code_channel():
            if e.engine_kind == "vllm":
                e._verify_vllm_workers()
            else:
                self.observe_sglang(*e._send_hook_cmd({"action": "ping"}, timeout=10))
        return self.inspect()

    def plan(self, req, sources):
        e = self.engine
        keys = frozenset(req.launch_updates or {}).union(req.prefill_launch_updates or {},
                                                        req.decode_launch_updates or {})
        restart = e.requires_structural_reload(req, candidate_sources=sources)
        recapture = (e._needs_decode_graph_recapture(req, candidate_sources=sources)
                     if not sources else bool(keys & HOT_GRAPH_SCHED_KEYS))
        mode = ("structural_reload" if restart else "hot_cuda_cpp" if req.cuda_extension is not None
                else "hot_code" if sources else "hot_sched")
        return SlotUpdate(req, sources, keys, mode, restart, recapture)

    def apply(self, update, originals):
        e, req = self.engine, update.request
        self._observation = None
        for config, changes in ((e.launch_cfg, req.launch_updates),
                                (e.prefill_overrides, req.prefill_launch_updates),
                                (e.decode_overrides, req.decode_launch_updates)):
            for key, value in (changes or {}).items():
                if value is None:
                    config.pop(key, None)
                else:
                    config[key] = value
        for key, value in (req.env_updates or {}).items():
            if value is None:
                e.env_overrides.pop(str(key), None)
            else:
                e.env_overrides[str(key)] = str(value)

        e._eval_phase("cold_restart" if update.restart else "hot_apply")
        if update.restart:
            e.start_or_restart_server()
            return None
        if update.launch_keys:
            ok, info = e._send_hook_cmd({
                "action": "hot_sched", "updates": req.launch_updates or {},
                "prefill_updates": dict(req.prefill_launch_updates or {}),
                "decode_updates": dict(req.decode_launch_updates or {}),
                "recapture_decode_graph": update.recapture and not update.sources,
            }, timeout=90.0)
            if not ok:
                error = str(info.get("error") or "")
                if ("above boot-allocated symmetric multicast buffer" in error or
                        "re-allocating symmetric" in error) and not e.weight_resident_only:
                    update.restart = True
                    update.mode = "structural_reload"
                    e._eval_phase("cold_restart")
                    e.start_or_restart_server()
                    return None
                else:
                    return ApplyFailure(f"Hot sched update failed: {error}", True)
        if update.sources:
            modules = [{"file_path": path, "module_name": e._file_to_module_name(path), "new_source": source,
                        "original_source": originals[(e.engine_dir / path).resolve()].decode("utf-8")}
                       for path, source in update.sources.items()]
            ok, info = e._send_hook_cmd({
                "action": "hot_code", "modules": modules,
                "recapture_decode_graph": e._needs_decode_graph_recapture(req) or update.recapture,
            }, timeout=120.0)
            if ok:
                update.rebound_symbols = list(info.get("rebound_symbols") or [])
                update.graph_stages = info.get("graph_stages_recaptured") or []
            elif info.get("needs_cold_restart") and info.get("server_untouched") and not e.weight_resident_only:
                update.restart = True
                update.mode = "structural_reload"
                e._eval_phase("cold_restart")
                e.start_or_restart_server()
            else:
                untouched = bool(info.get("server_untouched"))
                dirty = bool(info.get("recovery_required", not untouched))
                hint = str(info.get("traceback") or "")[-300:].strip()
                return ApplyFailure(f"Hot code swap failed: {info.get('error')} {hint}".strip(), dirty, untouched)
        return None

    def commit(self):
        ok, info = self.engine._send_hook_cmd({"action": "commit"}, timeout=15.0)
        if not ok:
            raise RuntimeError(f"Hot commit was not acknowledged: {info}")

    def rollback(self, *, dirty=False, revert_hook=True):
        e = self.engine
        if dirty:
            e._server_dirty = True
        elif revert_hook and e._has_hot_code_channel():
            self._observation = None
            ok, _ = e._send_hook_cmd({"action": "revert"}, timeout=120.0)
            if not ok:
                e._server_dirty = True

    def recover(self):
        if self.engine._server_dirty:
            self._observation = None
            self.engine.start_or_restart_server()
