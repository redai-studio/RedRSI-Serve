"""Small, isolated fixtures shared by the CPU test suites."""

import tempfile
from pathlib import Path

from redrsi_serve.board import SharedOptimizationBoard


def temp_dir(case):
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    return Path(tmp.name)


def make_board(case, **options):
    return SharedOptimizationBoard(temp_dir(case), "model", "cpu", 1, **options)


def fast_scheduler(scheduler):
    """Keep real queue dispatch and wake an idle test worker promptly on shutdown."""
    get = scheduler._ready_q.get

    def poll(block=True, timeout=None):
        if block and timeout is not None:
            timeout = min(timeout, 0.01)
        return get(block, timeout)

    scheduler._ready_q.get = poll
    return scheduler
