"""Small, isolated fixtures shared by the CPU test suites."""

import atexit
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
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


@lru_cache(maxsize=1)
def _git_tools():
    return Path(subprocess.check_output(["git", "--exec-path"], text=True).strip())


def use_toolchain_git(case):
    """Resolve Apple's Git launcher once for fixtures that spawn many Git commands."""
    if sys.platform == "darwin" and shutil.which("git") == "/usr/bin/git":
        tools = _git_tools()
        if (tools / "git").is_file():
            previous = os.environ["PATH"]
            case.addCleanup(os.environ.__setitem__, "PATH", previous)
            os.environ["PATH"] = str(tools) + os.pathsep + previous


# Only the initial, immutable Git metadata is reusable. Each test owns its
# files, index, object database and refs, including every subsequent commit.
_templates = {}


def init_git(root, message):
    """Seed an independent checkout from the files a test put in root."""
    files = tuple((p.relative_to(root), p.read_bytes()) for p in sorted(root.rglob("*"))
                  if p.is_file())
    key = message, files
    if key not in _templates:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

        git("init", "-q", "--template=")
        git("config", "user.email", "test@example.invalid")
        git("config", "user.name", "Test")
        git("add", "-A")
        git("commit", "-qm", message)
        head = git("rev-parse", "HEAD")
        template = tempfile.TemporaryDirectory()
        atexit.register(template.cleanup)
        shutil.copytree(root / ".git", template.name, dirs_exist_ok=True)
        _templates[key] = template, head
        return head
    template, head = _templates[key]
    shutil.copytree(template.name, root / ".git")
    return head
