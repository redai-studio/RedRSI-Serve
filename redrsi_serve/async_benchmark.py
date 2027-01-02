"""Bounded HTTP inference concurrency without a Python thread per request."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import time
from typing import Any, Counter, Dict, List, Optional, Sequence, Tuple


async def _read_chunked_body(reader: asyncio.StreamReader) -> bytes:
    chunks: List[bytes] = []
    while True:
        size_line = await reader.readline()
        size = int(size_line.split(b";", 1)[0].strip(), 16)
        if not size:
            while (await reader.readline()) not in (b"\r\n", b""):
                pass
            break
        chunks.append(await reader.readexactly(size))
        if await reader.readexactly(2) != b"\r\n":
            raise ValueError("Malformed HTTP chunk delimiter")
    return b"".join(chunks)


async def post_json(
    host: str,
    port: int,
    path: str,
    payload: Dict[str, Any],
    timeout: float = 240,
) -> Any:
    """Send one HTTP/1.1 JSON POST over raw asyncio streams with bounded timeout."""

    async def exchange() -> Any:
        reader, writer = await asyncio.open_connection(host, port)
        try:
            body = json.dumps(payload).encode()
            headers = (
                f"POST {path} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Accept-Encoding: identity\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
            writer.write(headers + body)
            await writer.drain()

            raw_headers = await reader.readuntil(b"\r\n\r\n")
            lines = raw_headers.decode("latin1").split("\r\n")
            status = int(lines[0].split()[1])
            fields = {
                key.strip().lower(): value.strip().lower()
                for line in lines[1:]
                if ":" in line
                for key, value in [line.split(":", 1)]
            }

            if "chunked" in fields.get("transfer-encoding", ""):
                response = await _read_chunked_body(reader)
            elif "content-length" in fields:
                response = await reader.readexactly(int(fields["content-length"]))
            else:
                response = await reader.read()

            if not 200 <= status < 300:
                raise RuntimeError(f"Inference HTTP status {status}")
            return json.loads(response)
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=1)

    return await asyncio.wait_for(exchange(), timeout=timeout)


def _build_inference_request(
    engine_kind: str,
    model_id: str,
    prompt_ids: Any,
    req_out_len: int,
) -> Tuple[str, Dict[str, Any]]:
    if engine_kind == "sglang":
        return "/generate", {
            "input_ids": prompt_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": req_out_len,
                "ignore_eos": True,
            },
            "return_logprob": False,
        }
    return "/v1/completions", {
        "model": model_id,
        "prompt": prompt_ids,
        "max_tokens": req_out_len,
        "temperature": 0.0,
        "ignore_eos": True,
    }


def _prefix_cache_counts(engine_kind: str, metadata: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """Return comparable (prompt, cached) counters, preserving an explicit zero."""
    prompt = metadata.get("prompt_tokens")
    if engine_kind == "sglang":
        cached = metadata.get("cached_tokens")
    else:
        details = metadata.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if type(prompt) is not int or type(cached) is not int:
        return None
    if prompt <= 0 or not 0 <= cached <= prompt:
        return None
    return prompt, cached


async def run_requests(
    inputs: Sequence[Any],
    concurrency: int,
    output_len: int,
    port: int,
    engine_kind: str,
    model_id: str = "",
    host: str = "127.0.0.1",
    timeout: float = 600,
) -> Tuple[List[Tuple[int, float, bool]], float, Dict[str, Any]]:
    """Dispatch deterministic fixed-length generation requests under bounded concurrency.

    prefix_cache.hit_rate is token-weighted over reported_requests only.
    Check coverage against dispatched_requests before claiming a cold run.
    """
    semaphore = asyncio.Semaphore(max(1, concurrency))
    active = 0
    peak = 0
    errors: Counter[str] = collections.Counter()
    cache_reports = prompt_tokens = cached_tokens = 0

    async def send_one(item: Any) -> Tuple[int, float, bool]:
        nonlocal active, peak, cache_reports, prompt_tokens, cached_tokens
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], int):
            prompt_ids, req_out_len = item
        else:
            prompt_ids, req_out_len = item, output_len

        async with semaphore:
            active += 1
            peak = max(peak, active)
            started = time.perf_counter()
            try:
                path, payload = _build_inference_request(
                    engine_kind, model_id, prompt_ids, req_out_len
                )
                response = await post_json(host, port, path, payload, timeout=timeout)
                metadata = response.get("meta_info" if engine_kind == "sglang" else "usage") or {}
                tokens = int(metadata.get("completion_tokens") or 0)
                latency_ms = (time.perf_counter() - started) * 1000.0
                if tokens != req_out_len:
                    errors["incomplete_output"] += 1
                else:
                    counts = _prefix_cache_counts(engine_kind, metadata)
                    if counts is not None:
                        cache_reports += 1
                        prompt_tokens += counts[0]
                        cached_tokens += counts[1]
                return tokens, latency_ms, tokens == req_out_len
            except Exception as exc:
                errors[type(exc).__name__] += 1
                return 0, (time.perf_counter() - started) * 1000.0, False
            finally:
                active -= 1

    started = time.perf_counter()
    rows = await asyncio.gather(*(send_one(item) for item in inputs))
    elapsed = max(0.001, time.perf_counter() - started)
    telemetry = {
        "client": "asyncio_http1",
        "peak_inflight": peak,
        "dispatched_requests": len(inputs),
        "error_types": dict(errors),
        "concurrency_limit": concurrency,
        "prefix_cache": {
            "reported_requests": cache_reports,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "hit_rate": cached_tokens / prompt_tokens if prompt_tokens else None,
        },
    }
    return list(rows), elapsed, telemetry


def summarize_batch(inputs, rows, dt, out_len, client_info, started_ts, finished_ts):
    """Preserve whole-batch drain time, per-request lengths and Red rounding."""
    tot_out = sum(r[0] for r in rows)
    tot_in = sum(len(x[0]) if (isinstance(x, tuple) and len(x) == 2) else len(x) for x in inputs)
    errs = sum(0 if r[2] else 1 for r in rows)
    e2es = sorted(r[1] for r in rows)
    p95_idx = min(len(e2es) - 1, int(len(e2es) * 0.95)) if e2es else 0
    return {
        "latency_ms": round(dt * 1000.0, 2),
        "drain_sec": round(dt, 3),
        "qps": round(max(0, len(rows) - errs) / dt, 3),
        "output_tok_s": round(tot_out / dt, 2),
        "total_tok_s": round((tot_in + tot_out) / dt, 2),
        "e2e_p50_ms": round(e2es[len(e2es) // 2], 1) if e2es else 0.0,
        "e2e_p95_ms": round(e2es[p95_idx], 1) if e2es else 0.0,
        "tpot_est_ms": round((e2es[len(e2es) // 2] / max(1, out_len)), 2) if e2es else 0.0,
        "error_rate": errs / max(1, len(rows)),
        "errors":errs,
        "requests":len(rows),
        "client_telemetry":client_info,
        "window_start_ts":started_ts,"window_end_ts":finished_ts,
    }
