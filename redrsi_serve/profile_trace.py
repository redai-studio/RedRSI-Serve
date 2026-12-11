"""Read device events from exported Chrome traces without mixing CPU operators."""

from __future__ import annotations

import collections
import gzip
import json
import pathlib
import subprocess
import time
from typing import Any, Counter, Dict, Iterable, List, Mapping


_MAX_TRACE_BYTES = 200 * 1024 * 1024
_DEVICE_CATEGORIES = frozenset({"kernel", "ascend hardware", "npu", "ai_core", "aicore"})
_GRAPH_CONTAINERS = frozenset({"MODEL_WAIT_COMPLETE", "CUDAGRAPHLAUNCH"})


def _is_sync_event(name: str) -> bool:
    return name.upper().replace("_", " ").startswith(("NOTIFY WAIT", "EVENT WAIT"))


def _classify_event_kind(name: str) -> str:
    if _is_sync_event(name):
        return "synchronization_wait"
    if name.upper() in _GRAPH_CONTAINERS:
        return "graph_replay_container"
    return "device_event"


def _load_trace_events(path: pathlib.Path) -> List[Any]:
    opener = gzip.open(path, "rt") if path.suffix == ".gz" else path.open()
    with opener as handle:
        document = json.load(handle)
    # torch_npu emits trace_view.json as a bare event list, whereas
    # torch/CUDA exports a traceEvents object.
    if isinstance(document, dict):
        return document.get("traceEvents", [])
    if isinstance(document, list):
        return document
    return []


def export_ascend_traces(
    trace_root: object,
    prefix: str,
    python_bin: str,
    env: Mapping[str, str],
    timeout: float = 90,
    max_rank_samples: int = 4,
) -> Dict[str, Any]:
    """Parse native raw traces outside multiprocessing-daemon engine workers.

    Only representative ranks are decoded to bound CPU cost. Record every
    selection so sampled profiles cannot be mistaken for all-rank coverage.
    The caller owns the evaluation lock; no measurements overlap this work.
    """
    from redrsi_serve.process_ownership import terminate_owned

    root_path = pathlib.Path(str(trace_root))
    raw = sorted(root_path.glob(f"{prefix}*_ascend_pt"))
    if not raw:
        return {"status": "not_applicable", "raw_directories": []}

    representatives = [path for path in raw if "_tp0_" in path.name] or raw
    selected = representatives[:max_rank_samples]
    pending = [path for path in selected if not list(path.rglob("trace_view.json"))]
    record: Dict[str, Any] = {
        "status": "already_exported",
        "raw_directories": [str(path) for path in raw],
        "selected_directories": [str(path) for path in selected],
        "sampling_scope": (
            "representative TP0 ranks where named; not all-rank or full-workload attribution"
        ),
    }
    if not pending:
        return record

    job = root_path / f"offline-analysis-{prefix}"
    job.mkdir(exist_ok=True)
    child_env = dict(env)
    child_env.update(OPEN_RSI_V12_CMD_DIR=str(job), OPEN_RSI_V12_HOT_HOOK="0")

    # A real script, rather than -c/stdin, is required by multiprocessing spawn.
    script = (
        "import json, sys\n"
        "from torch_npu.profiler.profiler import analyse\n"
        'if __name__ == "__main__":\n'
        "    for path in json.loads(sys.argv[1]):\n"
        "        analyse(path, max_process_number=1)\n"
    )
    program = job / "analyse.py"
    program.write_text(script)

    start = time.monotonic()
    log_path = job / "analysis.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [python_bin, str(program), json.dumps([str(path) for path in pending])],
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            code = proc.wait(timeout=timeout)
            record.update(status="exported" if code == 0 else "failed", returncode=code)
        except subprocess.TimeoutExpired:
            record["status"] = "timeout"
        finally:
            # Includes analyser descendants and reaps any orphaned children.
            # A separate ownership marker cannot terminate model workers.
            terminate_owned(job, grace_sec=1)
            proc.wait(timeout=5)

    record.update(wall_sec=round(time.monotonic() - start, 3), log=str(log_path))
    missing = [str(path) for path in selected if not list(path.rglob("trace_view.json"))]
    if missing:
        record["missing_exports"] = missing
        if record["status"] == "exported":
            record["status"] = "failed_no_export"
    (job / "result.json").write_text(json.dumps(record, indent=2))
    return record


def hardware_hotspots(paths: Iterable[pathlib.Path]) -> Dict[str, Any]:
    """Aggregate device-side kernel and collective durations from Chrome trace files."""
    totals: Counter[str] = collections.Counter()
    calls: Counter[str] = collections.Counter()
    used_files: List[str] = []

    for path in paths:
        if path.stat().st_size > _MAX_TRACE_BYTES:
            continue
        try:
            events = _load_trace_events(path)
            device_pids = {
                event.get("pid")
                for event in events
                if isinstance(event, dict)
                and event.get("ph") == "M"
                and event.get("name") == "process_name"
                and str((event.get("args") or {}).get("name", "")).lower() == "ascend hardware"
            }
            found = False
            for event in events:
                if not isinstance(event, dict):
                    continue
                category = str(event.get("cat", "")).lower()
                # CANN Text traces often omit cat entirely. Their process
                # metadata identifies the hardware track; CPU CANN/overlap/
                # communication summaries must not be double-counted.
                is_device_event = (
                    event.get("pid") in device_pids or category in _DEVICE_CATEGORIES
                )
                if event.get("ph") != "X" or not is_device_event:
                    continue
                duration_ms = float(event.get("dur", 0)) / 1000.0
                if duration_ms <= 0:
                    continue
                name = str(event.get("name", ""))
                totals[name] += duration_ms
                calls[name] += 1
                found = True
            if found:
                used_files.append(str(path))
        except (OSError, ValueError, TypeError):
            continue

    total_ms = sum(totals.values())
    sync_ms = sum(dur for name, dur in totals.items() if _is_sync_event(name))
    active_ms = max(total_ms - sync_ms, 1e-9)

    non_sync = [item for item in totals.most_common() if not _is_sync_event(item[0])][:22]
    sync_top = [item for item in totals.most_common() if _is_sync_event(item[0])][:3]
    ordered = sorted(non_sync + sync_top, key=lambda kv: kv[1], reverse=True)

    hotspots = [
        {
            "kernel": name,
            "self_ms": round(duration, 3),
            "share_pct": round(duration / max(total_ms, 1e-9) * 100.0, 3),
            "active_compute_comm_share_pct": (
                0.0 if _is_sync_event(name) else round(duration / active_ms * 100.0, 3)
            ),
            "calls": calls[name],
            "event_kind": _classify_event_kind(name),
        }
        for name, duration in ordered
    ]
    return {
        "hotspots": hotspots,
        "trace_files": used_files,
        "device_event_ms": round(total_ms, 3),
        "active_compute_comm_ms": round(max(total_ms - sync_ms, 0.0), 3),
        "scope": (
            "sum of recorded device-event durations; not end-to-end wall-time attribution. "
            "active_compute_comm_share_pct normalizes over non-wait kernels/collectives/graph-replays "
            "(MODEL_WAIT_COMPLETE / cudaGraphLaunch wraps all ACLGraph/CUDAGraph-captured decode ops)."
        ),
    }
