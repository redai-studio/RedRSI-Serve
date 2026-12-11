"""Compact causal error evidence while retaining full logs for targeted reads."""

from __future__ import annotations

import collections
import pathlib
import re
from typing import Deque, List, Set


_FATAL_STARTUP_MARKERS = (
    "RuntimeError: Worker failed with error ",
    "RuntimeError: Engine core initialization failed",
    "EngineCore failed to start.",
)
_ERROR_LINE_RE = re.compile(r"\b(?:[A-Za-z_]*Error|Exception):\s*.*")
_MAX_STARTUP_SCAN_BYTES = 1024 * 1024
_MAX_LINE_CHARS = 1800
_MAX_SUMMARY_CHARS = 26000


def terminal_startup_failure(path: pathlib.Path) -> str:
    """Recognize fatal worker startup reports even if the launcher stays alive.

    Ordinary warnings and caught/import-probe errors are deliberately ignored.
    This is called only while waiting for a newly launched server to be ready.
    """
    try:
        with path.open("rb") as handle:
            handle.seek(0, 2)
            size = handle.tell()
            handle.seek(max(0, size - _MAX_STARTUP_SCAN_BYTES))
            text = handle.read().decode(errors="replace")
    except OSError:
        return ""

    for line in text.splitlines():
        if any(marker in line for marker in _FATAL_STARTUP_MARKERS):
            return line.strip()[:_MAX_LINE_CHARS]
    return ""


def summarize_log(path: pathlib.Path) -> str:
    """Extract first traceback, deduplicated error chain, and tail lines from a log file."""
    tail: Deque[str] = collections.deque(maxlen=45)
    first_trace: List[str] = []
    errors: List[str] = []
    seen: Set[str] = set()
    capturing = 0

    with path.open(errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")[:_MAX_LINE_CHARS]
            tail.append(line)
            if not first_trace and "Traceback (most recent call last)" in line:
                capturing = 90
            if capturing:
                first_trace.append(line)
                capturing -= 1
            match = _ERROR_LINE_RE.search(line)
            if match:
                err_text = match.group(0)
                if err_text not in seen:
                    seen.add(err_text)
                    errors.append(err_text)

    head_errors = errors[:12]
    selected = head_errors + [err for err in errors[-4:] if err not in head_errors]
    sections = [
        "ROOT/CHAINED ERRORS IN LOG ORDER:\n" + "\n".join(selected),
        "FIRST TRACEBACK:\n" + "\n".join(first_trace),
        "FINAL LOG LINES:\n" + "\n".join(tail),
    ]
    return "\n".join(sections)[:_MAX_SUMMARY_CHARS]
