"""Passive sampled worker evidence from native SGLang logs.

These observations guide investigation. They do not change a measurement or
prove complete graph coverage, hardware utilization or exact request routing.
"""

from __future__ import annotations

import datetime
import pathlib
import re
from typing import Any, Dict, Iterable, List, Tuple


_TAIL_SCAN_BYTES = 32 * 1024 * 1024
_HEADER_RE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)([^\]]*)\]")
_TP_RE = re.compile(r"\bTP(\d+)\b")
_DP_RE = re.compile(r"\bDP(\d+)\b")
_NEW_TOKEN_RE = re.compile(r"#new-token:\s*(\d+)")
_GRAPH_TRUE_RE = re.compile(r"cuda graph:\s*True\b")
_GRAPH_FALSE_RE = re.compile(r"cuda graph:\s*False\b")
_QUEUE_GAUGES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"#running-req:\s*(\d+)"), "max_logged_running"),
    (re.compile(r"#queue-req:\s*(\d+)"), "max_logged_queue"),
)


def _read_log_tail(path: pathlib.Path, max_bytes: int = _TAIL_SCAN_BYTES) -> Tuple[str, bool]:
    with path.open("rb") as handle:
        handle.seek(0, 2)
        size = handle.tell()
        offset = max(0, size - max_bytes)
        handle.seek(offset)
        text = handle.read().decode(errors="replace")
    return text, offset > 0


def _empty_worker_stats() -> Dict[str, int]:
    return {
        "prefill_log_events": 0,
        "logged_new_tokens": 0,
        "decode_log_events": 0,
        "decode_graph_true": 0,
        "decode_graph_false": 0,
        "max_logged_running": 0,
        "max_logged_queue": 0,
    }


def observe_sglang_workers(
    paths: Iterable[object],
    started_ts: float,
    finished_ts: float,
    *,
    single_replica: bool = False,
) -> Dict[str, Any]:
    """Summarize TP0 prefill/decode batch telemetry sampled inside `[started_ts, finished_ts]`."""
    stats: Dict[str, Dict[str, int]] = {}
    used_files: List[str] = []
    truncated = False

    for raw_path in paths:
        path = pathlib.Path(str(raw_path))
        try:
            text, was_truncated = _read_log_tail(path)
        except OSError:
            continue
        truncated = truncated or was_truncated

        found = False
        for line in text.splitlines():
            if "Prefill batch" not in line and "Decode batch" not in line:
                continue
            header = _HEADER_RE.match(line)
            if not header:
                continue
            # Native logs and controller share the process-local timezone.
            try:
                timestamp = datetime.datetime.strptime(
                    header.group(1), "%Y-%m-%d %H:%M:%S"
                ).timestamp()
            except (ValueError, OverflowError):
                continue
            if not started_ts <= timestamp <= finished_ts:
                continue

            meta = header.group(2)
            tp_match = _TP_RE.search(meta)
            dp_match = _DP_RE.search(meta)
            if tp_match and tp_match.group(1) != "0":
                continue
            if not dp_match and not single_replica:
                continue

            rank = dp_match.group(1) if dp_match else "0"
            item = stats.setdefault(rank, _empty_worker_stats())

            if "Prefill batch" in line:
                item["prefill_log_events"] += 1
                tok_match = _NEW_TOKEN_RE.search(line)
                if tok_match:
                    item["logged_new_tokens"] += int(tok_match.group(1))
            else:
                item["decode_log_events"] += 1
                if _GRAPH_TRUE_RE.search(line):
                    item["decode_graph_true"] += 1
                if _GRAPH_FALSE_RE.search(line):
                    item["decode_graph_false"] += 1

            for pattern, key in _QUEUE_GAUGES:
                gauge_match = pattern.search(line)
                if gauge_match:
                    item[key] = max(item[key], int(gauge_match.group(1)))
            found = True

        if found:
            used_files.append(str(path))

    loads = [entry["logged_new_tokens"] for entry in stats.values() if entry["logged_new_tokens"] > 0]
    load_ratio = round(max(loads) / min(loads), 3) if len(loads) > 1 else None
    return {
        "status": "sampled_native_logs" if stats else "no_matching_log_samples",
        "window_start_ts": started_ts,
        "window_end_ts": finished_ts,
        "workers": stats,
        "files": used_files,
        "positive_load_max_min_ratio": load_ratio,
        "tail_scan_truncated": truncated,
        "scope": (
            "TP0 log samples at 1s resolution, using controller local timezone. "
            "Boundary events may be absent; workload imbalance is observed, not its cause. "
            "Decode graph samples are not complete coverage or device utilization."
        ),
    }
