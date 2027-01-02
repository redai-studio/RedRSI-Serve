"""Self-contained source snapshots for long-running experiment lineages."""
import os
import pathlib
import re
import subprocess
import tempfile
import threading


def clone_independent(source, destination, *, no_checkout=False):
    # --shared chains eventually hit Git's alternate-object nesting limit and
    # depend on every ancestor's GC/lifetime. Pack transfer resolves the source
    # once and leaves the new run with its own complete object database.
    command=['git','clone','--no-local']
    if no_checkout:
        command.append('--no-checkout')
    command.extend([str(source),str(destination)])
    result=subprocess.run(command,capture_output=True,text=True,timeout=180)
    if result.returncode:
        raise RuntimeError(f'Independent source clone failed: {result.stderr[-2400:]}')


_source_lock = threading.Lock()


def published_source_dir(engine_dir: pathlib.Path, run_dir: pathlib.Path, commit: str) -> pathlib.Path:
    """Share a complete read view of the board revision across concurrent agents."""
    if not (engine_dir / ".git").exists():
        return engine_dir  # Standalone callers without a managed Git workspace.
    if not re.fullmatch(r"[0-9a-f]{4,64}", commit or ""):
        raise ValueError("Published engine commit required")
    root = run_dir / "published_sources"
    snapshot = root / commit
    if snapshot.is_dir():
        return snapshot
    with _source_lock:
        if snapshot.is_dir():
            return snapshot
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            # A private index leaves the evaluator's staging area and HEAD untouched.
            tree = pathlib.Path(tmp).resolve() / "tree"
            tree.mkdir()
            env = {**os.environ, "GIT_INDEX_FILE": str(tree.parent / "index")}
            for args in (["read-tree", commit + "^{commit}"],
                         ["checkout-index", "--all", f"--prefix={tree}/"]):
                subprocess.run(["git", *args], cwd=engine_dir, env=env, capture_output=True,
                               check=True, timeout=180)
            tree.rename(snapshot)
    return snapshot
