"""Matched-budget, repeated same-DeepSeek search-arm comparison.

Latin-square order; one immutable numerical/workload pack; no cross-run notes.
Late results remain archived but cannot inflate the fixed-budget score.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time
from typing import Any, Dict, List, Optional


_ARMS = ("serial", "parallel", "direct")
_GAIN_THRESHOLDS_PCT = (10, 25, 50)


def trial_score(run: pathlib.Path) -> Dict[str, Any]:
    """Score a completed search arm strictly within its pre-registered wall-clock budget."""
    protocol = json.loads((run / "search_protocol.json").read_text())
    board = json.loads((run / "shared_board.json").read_text())
    start = protocol["search_started_ts"]
    deadline = start + protocol["search_budget_minutes"] * 60

    attempts_path = run / "attempts.jsonl"
    entries = (
        [json.loads(line)["attempt"] for line in attempts_path.read_text().splitlines()]
        if attempts_path.exists()
        else []
    )
    accepted = [row for row in entries if row["accepted"] and row["finished_ts"] <= deadline]
    baseline = board["baseline_tok_s"]
    best = max([baseline] + [row["after_tok_s"] for row in accepted])

    thresholds: Dict[str, Optional[float]] = {}
    for pct in _GAIN_THRESHOLDS_PCT:
        hits = [
            row["finished_ts"] - start
            for row in accepted
            if row["after_tok_s"] >= baseline * (1 + pct / 100)
        ]
        thresholds[str(pct)] = min(hits) if hits else None

    return {
        "agent_mode": protocol["agent_mode"],
        "baseline_tok_s": baseline,
        "best_within_budget_tok_s": best,
        "speedup_within_budget": best / baseline,
        "time_to_gain_sec": thresholds,
        "reference_pack_sha256": protocol["reference_pack_sha256"],
        "search_budget_minutes": protocol["search_budget_minutes"],
        "accepted_within_budget": len(accepted),
        "attempts": len(entries),
        "late_accepts": sum(row["accepted"] and row["finished_ts"] > deadline for row in entries),
        "quality_scope": "fixed numerical screen; independent end-task qualification pending",
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run matched-budget Latin-square arm comparison")
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine-src", required=True)
    parser.add_argument("--baseline-launch", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--python-bin", required=True)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument(
        "--reference-pack",
        help="Reuse an existing immutable pack; each arm validates its provenance",
    )
    return parser


def _write_status(root: pathlib.Path, status: str, **extra: Any) -> None:
    tmp = root / "status.tmp"
    tmp.write_text(json.dumps({"status": status, "ts": time.time(), **extra}, indent=2))
    tmp.replace(root / "status.json")


def _build_arm_command(
    args: argparse.Namespace,
    run_dir: pathlib.Path,
    launch: Dict[str, Any],
    arm: str,
    reference: Optional[pathlib.Path],
) -> List[str]:
    command = [
        args.python_bin,
        "-u",
        "-m",
        "redrsi_serve.run",
        "start",
        "--foreground",
        "--model",
        args.model,
        "--engine-src",
        args.engine_src,
        "--python-bin",
        args.python_bin,
        "--run-dir",
        str(run_dir),
        "--launch-json",
        json.dumps(launch),
        "--agent-mode",
        arm,
        "--max-minutes",
        str(args.minutes),
        "--sol-stop-ratio",
        "2",
        "--allow-cold-restart",
        "--speed-requests",
        str(args.requests),
        "--speed-concurrency",
        str(args.concurrency),
    ]
    if reference is not None:
        command.extend(["--reference-pack", str(reference)])
    return command


def main() -> None:
    args = _build_parser().parse_args()
    root = pathlib.Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "cohort.pid").write_text(str(os.getpid()))

    launch = json.loads(pathlib.Path(args.baseline_launch).read_text())
    reference = pathlib.Path(args.reference_pack).resolve() if args.reference_pack else None
    if reference is not None and not reference.is_file():
        raise FileNotFoundError(reference)

    results: List[Dict[str, Any]] = []
    manifest = {
        "arms": list(_ARMS),
        "replicates": args.replicates,
        "minutes": args.minutes,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "model": args.model,
        "engine_source": args.engine_src,
        "launch": launch,
        "initial_reference_pack": str(reference) if reference else None,
        "scope": "user-selected formal comparison: same-DeepSeek free goal vs serial and parallel workflows",
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    try:
        for replicate in range(args.replicates):
            offset = replicate % len(_ARMS)
            order = _ARMS[offset:] + _ARMS[:offset]
            for arm in order:
                run_dir = root / f"r{replicate}-{arm}"
                if run_dir.exists():
                    raise RuntimeError("Output identity already used; do not overwrite a prior comparison")
                run_dir.mkdir()

                command = _build_arm_command(args, run_dir, launch, arm, reference)
                trial_started = time.time()
                log_path = run_dir / "cohort-controller.log"
                with log_path.open("wb") as log:
                    child = subprocess.Popen(
                        command, stdin=subprocess.DEVNULL, stdout=log, stderr=log
                    )
                    _write_status(
                        root,
                        "running",
                        replicate=replicate,
                        arm=arm,
                        child_pid=child.pid,
                        run=str(run_dir),
                    )
                    code = child.wait()

                if code != 0:
                    # Failed trials remain visible and count toward reliability.
                    # Do not silently retry until a favorable result appears,
                    # and do not cancel independent remaining trial arms.
                    results.append(
                        {
                            "agent_mode": arm,
                            "replicate": replicate,
                            "state": "failed",
                            "exit_code": code,
                            "wall_sec": time.time() - trial_started,
                            "log": str(log_path),
                        }
                    )
                    (root / "results.json").write_text(json.dumps(results, indent=2))
                    _write_status(
                        root,
                        "trial_failed_continuing",
                        replicate=replicate,
                        arm=arm,
                        results=results,
                    )
                    continue

                if reference is None:
                    reference = run_dir / "reference_pack.json"
                    if not reference.is_file():
                        raise RuntimeError("Initial reference pack missing")

                score = trial_score(run_dir)
                score.update(
                    replicate=replicate,
                    state="completed",
                    wall_sec=time.time() - trial_started,
                )
                results.append(score)

                hashes = {
                    row["reference_pack_sha256"]
                    for row in results
                    if row.get("state") == "completed"
                }
                if len(hashes) > 1:
                    raise RuntimeError("Reference drift across comparison arms")
                (root / "results.json").write_text(json.dumps(results, indent=2))

        failed = sum(row.get("state") == "failed" for row in results)
        final_status = "completed_with_failures" if failed else "completed"
        _write_status(root, final_status, results=results, failed_trials=failed)
    except Exception as exc:
        _write_status(root, "failed", error=f"{type(exc).__name__}: {exc}", results=results)
        raise


if __name__ == "__main__":
    main()
