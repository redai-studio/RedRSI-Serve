"""Matched full-dataset text-task checks, separate from timed performance.

No LLM judge, no answer-conditioned generation, no sample deletion or best-of
selection. This records task evidence; it does not certify all model abilities.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping
import decimal
import fcntl
import hashlib
import json
import numbers
import os
import pathlib
import re
import signal
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from redrsi_serve.async_benchmark import post_json
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.process_ownership import enable_child_subreaper, reap_zombie_children
from redrsi_serve.retest import _json_at, _live
from redrsi_serve.source_control import clone_independent


INSTRUCTION = (
    "Solve the problem step by step. Finish with a line containing "
    "#### followed by only the final numeric answer."
)
_NUMERIC_ANSWER_RE = re.compile(r"####\s*([-+]?[0-9][0-9,.]*)")


def encode_question(tokenizer: Any, question: str) -> List[int]:
    """Apply chat template and normalize tokenizer outputs into a single integer token list."""
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{question}\n\n{INSTRUCTION}"}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    # Native tokenizer versions may return a list, tensor or BatchEncoding even
    # for one chat. Normalize only this one input; never discard a batch row.
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if (
        isinstance(encoded, (list, tuple))
        and len(encoded) == 1
        and isinstance(encoded[0], (list, tuple))
    ):
        encoded = encoded[0]
    if (
        not isinstance(encoded, (list, tuple))
        or not encoded
        or any(not isinstance(tok, numbers.Integral) or isinstance(tok, bool) for tok in encoded)
    ):
        raise ValueError(
            "Tokenizer must return exactly one nonempty integer token sequence per question"
        )
    return [int(tok) for tok in encoded]


def numeric_answer(text: Any) -> Optional[str]:
    """Extract and canonicalize the final numeric answer after `####`."""
    matches = _NUMERIC_ANSWER_RE.findall(str(text))
    if not matches:
        return None
    try:
        value = decimal.Decimal(matches[-1].replace(",", "").rstrip("."))
        return str(value.normalize()) if value.is_finite() else None
    except decimal.InvalidOperation:
        return None


def score_response(response: Dict[str, Any], expected: str) -> Dict[str, Any]:
    """Score one deterministic model response against an exact canonical numeric reference."""
    info = response.get("meta_info") or {}
    finish = info.get("finish_reason") or {}
    reason = finish.get("type") if isinstance(finish, dict) else str(finish)
    text = response.get("text") or ""
    predicted = numeric_answer(text)
    truncated = reason in ("length", "max_tokens")
    return {
        "correct": bool(predicted is not None and predicted == expected and not truncated),
        "predicted": predicted,
        "expected": expected,
        "truncated": truncated,
        "finish_reason": finish,
        "completion_tokens": info.get("completion_tokens"),
        "text": text,
    }


async def evaluate(
    engine: Any,
    inputs: Sequence[List[int]],
    expected: Sequence[str],
    destination: pathlib.Path,
    concurrency: int,
    max_tokens: int,
    progress: Callable[[int, int], None],
) -> Dict[str, Any]:
    """Evaluate all tokenized prompts under bounded concurrency and stream JSONL evidence."""
    semaphore = asyncio.Semaphore(concurrency)
    completed = 0
    rows: List[Dict[str, Any]] = []

    async def run_one(index: int, token_ids: List[int]) -> None:
        nonlocal completed
        async with semaphore:
            started = time.time()
            try:
                response = await post_json(
                    "127.0.0.1",
                    engine.port,
                    "/generate",
                    {
                        "input_ids": token_ids,
                        "sampling_params": {
                            "temperature": 0.0,
                            "max_new_tokens": max_tokens,
                            "ignore_eos": False,
                        },
                        "return_logprob": False,
                    },
                    timeout=300,
                )
                row = score_response(response, expected[index])
                row["error"] = ""
            except Exception as exc:
                row = {
                    "correct": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "expected": expected[index],
                }
            row.update(index=index, started_ts=started, finished_ts=time.time())
            rows.append(row)
            with destination.open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            completed += 1
            if completed % 32 == 0 or completed == len(inputs):
                progress(completed, len(inputs))

    await asyncio.gather(*(run_one(i, ids) for i, ids in enumerate(inputs)))
    correct_count = sum(row["correct"] for row in rows)
    return {
        "samples": len(rows),
        "correct": correct_count,
        "errors": sum(bool(row["error"]) for row in rows),
        "truncated": sum(bool(row.get("truncated")) for row in rows),
        "missing_final_marker": sum(
            not row.get("predicted") and not row["error"] for row in rows
        ),
        "accuracy": correct_count / len(inputs),
    }


def paired_scores(root: pathlib.Path, cycles: int, count: int) -> List[Dict[str, Any]]:
    """Compute per-cycle paired baseline vs. candidate regressions and improvements."""
    result: List[Dict[str, Any]] = []
    expected_ids = set(range(count))

    for cycle in range(cycles):
        arms = {
            arm: {
                row["index"]: row
                for row in map(
                    json.loads,
                    (root / f"cycle{cycle}-{arm}" / "responses.jsonl").read_text().splitlines(),
                )
            }
            for arm in ("baseline", "candidate")
        }
        if any(set(rows) != expected_ids for rows in arms.values()):
            raise ValueError("Missing or shifted quality sample IDs")

        baseline_rows, candidate_rows = arms["baseline"], arms["candidate"]
        base_correct = sum(row["correct"] for row in baseline_rows.values())
        cand_correct = sum(row["correct"] for row in candidate_rows.values())
        result.append(
            {
                "cycle": cycle,
                "baseline_correct": base_correct,
                "candidate_correct": cand_correct,
                "delta_percentage_points": 100.0 * (cand_correct - base_correct) / count,
                "regressed_ids": [
                    idx
                    for idx in baseline_rows
                    if baseline_rows[idx]["correct"] and not candidate_rows[idx]["correct"]
                ],
                "improved_ids": [
                    idx
                    for idx in baseline_rows
                    if not baseline_rows[idx]["correct"] and candidate_rows[idx]["correct"]
                ],
            }
        )
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paired cold-repeat text-task quality retest")
    for name in ("source-run", "baseline-launch", "dataset", "output", "python-bin"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--cold-repeats", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=2048)
    return parser


def _write_status(root: pathlib.Path, state: str, **fields: Any) -> None:
    tmp = root / "status.tmp"
    tmp.write_text(json.dumps({"state": state, "ts": time.time(), **fields}, indent=2))
    tmp.replace(root / "status.json")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    enable_child_subreaper()
    if min(args.cold_repeats, args.concurrency, args.max_tokens) < 1:
        parser.error("Repetitions, concurrency and token limit must be positive")

    root = pathlib.Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "protocol.json").exists():
        raise RuntimeError("Quality identity already used; preserve prior evidence")
    (root / "validator.pid").write_text(str(os.getpid()))

    active_engine: List[Optional[ResidentSGLangEngine]] = [None]

    def handle_sigterm(signum: int, _frame: Any) -> None:
        if active_engine[0] is not None:
            active_engine[0].request_stop()
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, handle_sigterm)

    try:
        source = pathlib.Path(args.source_run)
        pid = int((source / "daemon.pid").read_text())
        if _live(pid, source):
            raise RuntimeError("Source optimization still active")

        board = json.loads((source / "shared_board.json").read_text())
        repo = source / "engine"
        if not board.get("accepted_ledger"):
            raise RuntimeError("No accepted candidate")

        launch = {
            "baseline": json.loads(pathlib.Path(args.baseline_launch).read_text()),
            "candidate": _json_at(repo, board["current_commit"], "orsi_accepted_launch.json"),
        }
        stages = _json_at(repo, board["current_commit"], "orsi_accepted_stage_overrides.json", {})
        model = pathlib.Path(launch["baseline"].get("model_path") or launch["baseline"]["model"])

        raw = pathlib.Path(args.dataset).read_bytes()
        dataset = [json.loads(line) for line in raw.splitlines() if line.strip()]
        expected_raw = [numeric_answer(row["answer"]) for row in dataset]
        if not dataset or any(ans is None for ans in expected_raw):
            raise ValueError("Dataset contains missing numeric references")
        expected = [str(ans) for ans in expected_raw]

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(model), trust_remote_code=True, local_files_only=True
        )
        inputs = [encode_question(tokenizer, row["question"]) for row in dataset]
        packed = json.dumps(inputs, separators=(",", ":")).encode()
        (root / "input_ids.json").write_bytes(packed)

        protocol = {
            "dataset_sha256": hashlib.sha256(raw).hexdigest(),
            "samples": len(dataset),
            "input_ids_sha256": hashlib.sha256(packed).hexdigest(),
            "source_run": str(source),
            "commits": {
                "baseline": board["base_commit"],
                "candidate": board["current_commit"],
            },
            "launches": launch,
            "stage_overrides": stages,
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "cold_repeats": args.cold_repeats,
            "order": "AB,BA,AB alternating",
            "temperature": 0,
            "ignore_eos": False,
            "instruction": INSTRUCTION,
            "profiling_during_validation": False,
            "chat_template_sha256": hashlib.sha256(
                str(tokenizer.chat_template).encode()
            ).hexdigest(),
            "score": "last #### numeric answer, Decimal-equivalent; truncated/error/missing-marker outputs fail",
            "scope": "entire supplied text-math split, descriptive paired task-quality evidence; not multimodal certification",
        }
        (root / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2))

        with open("/tmp/redrsi-serve-accelerator.lock", "a+") as lease:
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            seeds: Dict[str, pathlib.Path] = {}
            for arm, commit in protocol["commits"].items():
                seeds[arm] = root / f"{arm}_seed"
                clone_independent(repo, seeds[arm])
                subprocess.run(
                    ["git", "checkout", "--detach", commit],
                    cwd=seeds[arm],
                    capture_output=True,
                    check=True,
                )

            reference: Optional[pathlib.Path] = None
            summaries: List[Dict[str, Any]] = []
            for cycle in range(args.cold_repeats):
                arm_order = ("baseline", "candidate") if cycle % 2 == 0 else ("candidate", "baseline")
                for arm in arm_order:
                    run_dir = root / f"cycle{cycle}-{arm}"
                    _write_status(root, "starting", cycle=cycle, arm=arm)
                    engine = ResidentSGLangEngine(
                        run_dir,
                        model,
                        seeds[arm],
                        python_bin=args.python_bin,
                        initial_launch_overrides=launch[arm],
                        reference_pack=str(reference) if reference else "",
                        strict_measurement=True,
                    )
                    active_engine[0] = engine
                    if arm == "candidate":
                        engine.prefill_overrides = stages.get("prefill") or {}
                        engine.decode_overrides = stages.get("decode") or {}
                        engine.env_overrides = stages.get("env") or {}
                    try:
                        info = engine.setup_workspace_and_start(
                            collect_profile=False, calibrate_performance=False
                        )
                        if reference is None:
                            reference = run_dir / "reference_pack.json"
                        (run_dir / "initialization.json").write_text(json.dumps(info, indent=2))
                        engine._flush_cache()
                        score = asyncio.run(
                            evaluate(
                                engine,
                                inputs,
                                expected,
                                run_dir / "responses.jsonl",
                                args.concurrency,
                                args.max_tokens,
                                lambda done, total: _write_status(
                                    root,
                                    "evaluating",
                                    cycle=cycle,
                                    arm=arm,
                                    completed=done,
                                    total=total,
                                ),
                            )
                        )
                        score.update(cycle=cycle, arm=arm)
                        summaries.append(score)
                        (root / "scores.json").write_text(json.dumps(summaries, indent=2))
                    finally:
                        engine.stop_server()
                        reap_zombie_children()
                        active_engine[0] = None

            paired = paired_scores(root, args.cold_repeats, len(dataset))
            (root / "paired_results.json").write_text(json.dumps(paired, indent=2))
            _write_status(root, "completed", scores=summaries, paired=paired)
    except BaseException as exc:
        _write_status(root, "failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
