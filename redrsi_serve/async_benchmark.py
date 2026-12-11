"""Bounded HTTP inference concurrency without a Python thread per request."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import time
from typing import Any, Counter, Dict, List, Sequence, Tuple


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
    """Dispatch deterministic fixed-length generation requests under bounded concurrency."""
    semaphore = asyncio.Semaphore(max(1, concurrency))
    active = 0
    peak = 0
    errors: Counter[str] = collections.Counter()

    async def send_one(item: Any) -> Tuple[int, float, bool]:
        nonlocal active, peak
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
                if tokens != req_out_len:
                    errors["incomplete_output"] += 1
                return tokens, (time.perf_counter() - started) * 1000.0, tokens == req_out_len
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
    }
    return list(rows), elapsed, telemetry
