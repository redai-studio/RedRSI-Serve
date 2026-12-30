"""Synthetic Multi-Turn Multimodal Tool-Calling `agent_session` Evaluator (`agent_session_bench.py`).

Implements a deterministic synthetic multi-turn multimodal agent-session (`in_session_think_ms=0`)
benchmark & numerical gate with locally cached multi-resolution images served over localhost HTTP:
- Locally caches deterministic multi-resolution PNG images under `<run_dir>/local_image_cache/` and
  serves them via an embedded daemon `ThreadingHTTPServer` on `127.0.0.1:<ephemeral_port>` so vision
  encoders (`Qwen-VL`, `InternVL`, etc.), multimodal static caches, and async HTTP image loaders
  are exercised end-to-end with zero external network jitter.
- Replays synthetic multi-turn tool-calling sessions (`search_documents`, `search_multimodal`,
  `read_document`, `extract_image_ocr`, `read_discussions`, etc.) with a shared ~34K `<Identity>` prefix,
  session context, raw `12K-20K` `role="tool"` observations, and next-turn compact tool-result summaries
  (`"[invoked ... tool]"`) over streaming `/v1/chat/completions` (`stream=True`).
- Directly measures and optimizes multi-turn `Agent TTFT`:
      Agent_TTFT(session) = sum_{i=1..K-1} E2E_ms(turn_i) + Stream_TTFT_ms(turn_K)
  and reports `latency_ms = Agent_TTFT_P90_ms` (lower is better) alongside `per_turn_ttft_mean_ms`,
  `per_turn_tpot_mean_ms`, and `per_turn_itl_p99_ms` (Prefill-preempts-Decode stall indicator).
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import http.server
import json
import math
import pathlib
import struct
import threading
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Dict, List, Optional, Tuple


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def percentile_linear(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (float(p) / 100.0)
    f = int(math.floor(k))
    c = min(len(s) - 1, f + 1)
    return s[f] + (k - f) * (s[c] - s[f])


def session_score(expected_tokens: int, agent_ttft_p90: float) -> float:
    """The session objective is inverse P90 TTFT, independent of wall throughput."""
    return round((float(max(1, expected_tokens)) * 1000.0) / max(1.0, agent_ttft_p90), 2)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def build_deterministic_rgb_png(
    width: int,
    height: int,
    base_rgb: Tuple[int, int, int],
    *,
    accent_rgb: Optional[Tuple[int, int, int]] = None,
    solid: bool = False,
) -> bytes:
    """Create a valid 8-bit RGB PNG without external Pillow dependencies."""
    r0, g0, b0 = (max(0, min(255, int(c))) for c in base_rgb)
    if solid or accent_rgb is None:
        row = b"\x00" + bytes((r0, g0, b0)) * width
        raw = row * height
    else:
        r1, g1, b1 = (max(0, min(255, int(c))) for c in accent_rgb)
        rows: List[bytes] = []
        band_w = max(16, width // 8)
        band_h = max(16, height // 8)
        px_a = bytes((r0, g0, b0))
        px_b = bytes((r1, g1, b1))
        row_even = bytearray(b"\x00")
        row_odd = bytearray(b"\x00")
        for x in range(width):
            even_cell = ((x // band_w) % 2) == 0
            row_even.extend(px_a if even_cell else px_b)
            row_odd.extend(px_b if even_cell else px_a)
        row_even_b = bytes(row_even)
        row_odd_b = bytes(row_odd)
        for y in range(height):
            rows.append(row_even_b if ((y // band_h) % 2) == 0 else row_odd_b)
        raw = b"".join(rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, 6))
        + _png_chunk(b"IEND", b"")
    )


class _QuietStaticHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class LocalImageCacheServer:
    """Serves locally cached PNG/JPEG assets on `127.0.0.1:<port>` for zero-jitter multimodal replay."""

    DEFAULT_SPECS: Tuple[Tuple[str, int, int, Tuple[int, int, int], Optional[Tuple[int, int, int]], bool], ...] = (
        ("golden_solid_red_224.png", 224, 224, (220, 30, 30), None, True),
        ("sample_vision_img_0.png", 448, 448, (215, 92, 78), (242, 210, 185), False),
        ("sample_vision_img_1.png", 560, 420, (74, 138, 204), (225, 236, 248), False),
        ("sample_vision_img_2.png", 512, 512, (88, 168, 118), (228, 244, 230), False),
        ("sample_vision_img_3.png", 640, 480, (176, 116, 198), (240, 226, 246), False),
        ("sample_vision_img_4.png", 504, 672, (212, 158, 66), (248, 238, 210), False),
        ("sample_vision_img_5.png", 672, 504, (64, 156, 168), (218, 242, 244), False),
    )

    def __init__(self, cache_dir: pathlib.Path, host: str = "127.0.0.1") -> None:
        self.cache_dir = cache_dir.resolve()
        self.host = host
        self._httpd: Optional[http.server.ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0

    def ensure_started(self) -> int:
        if self._httpd is not None and self.port > 0:
            return self.port
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for fname, w, h, rgb0, rgb1, solid in self.DEFAULT_SPECS:
            fp = self.cache_dir / fname
            if not fp.is_file() or fp.stat().st_size < 64:
                fp.write_bytes(
                    build_deterministic_rgb_png(w, h, rgb0, accent_rgb=rgb1, solid=solid)
                )
        handler_cls = functools.partial(_QuietStaticHandler, directory=str(self.cache_dir))
        httpd = http.server.ThreadingHTTPServer((self.host, 0), handler_cls)
        httpd.daemon_threads = True
        self.port = int(httpd.server_address[1])
        t = threading.Thread(target=httpd.serve_forever, name="orsi-local-img-cache", daemon=True)
        t.start()
        self._httpd = httpd
        self._thread = t
        return self.port

    def url_for(self, filename: str) -> str:
        port = self.ensure_started()
        return f"http://{self.host}:{port}/{filename}"

    def close(self) -> None:
        if self._httpd is not None:
            with contextlib.suppress(Exception):
                self._httpd.shutdown()
                self._httpd.server_close()
            self._httpd = None
            self.port = 0


def build_agent_tools_schema() -> List[Dict[str, Any]]:
    tool_names = (
        ("search_documents", "Retrieve top-k technical documents, summaries, and timestamps from the knowledge index."),
        ("search_multimodal", "Jointly query visual features and document text snippets from cached multimodal items."),
        ("read_document", "Read full document content, metadata tags, and cited references by document ID."),
        ("extract_image_ocr", "Extract structured OCR text, tables, and chart labels from an input image."),
        ("query_specifications", "Look up structured hardware or product specifications, benchmarks, and parameters."),
        ("read_discussions", "Fetch paginated user feedback and technical review threads for an item."),
        ("get_forecast", "Query multi-day regional weather and environmental forecast metrics."),
        ("search_authors", "Look up contributor profiles and historical benchmark reports."),
        ("aggregate_findings", "Aggregate positive/negative evidence distributions across retrieved reports."),
        ("list_evaluations", "Retrieve long-horizon evaluation summaries and reliability notes."),
        ("get_schedule", "Query calendar milestones, release schedules, and maintenance windows."),
        ("match_visual_items", "Match visually similar reference charts or diagrams from the local image cache."),
    )
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query keywords or target entity ID"},
                        "top_k": {"type": "integer", "description": "Maximum number of items to return (1-20)"},
                        "sort_by": {"type": "string", "enum": ["relevance", "likes", "latest"]},
                    },
                    "required": ["query"],
                },
            },
        }
        for name, desc in tool_names
    ]


def _make_audit_lines(tag: str, n_lines: int, seed_offset: int = 0) -> str:
    return "".join(
        f"[{tag}-{i:04d}] Reference evidence record #{(i + seed_offset) * 37 % 9973:04d}: "
        f"verified measurement complete, consistency score 9.{(i + seed_offset) % 9 + 1}, status nominal.\n"
        for i in range(n_lines)
    )


def _build_collapsed_tool_history(session_idx: int, n_rounds: int) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = []
    for r in range(n_rounds):
        tc_id = f"call_hist_s{session_idx}_r{r + 1}"
        msgs.append({
            "role": "user",
            "content": (
                f"<RuntimeContext> session={session_idx} turn={r + 1} entry=agent_session </RuntimeContext> "
                f"<UserInput> Prior query(S{session_idx}-R{r + 1})：Verify key prerequisites and constraints for plan group {r + 1}. </UserInput>"
            ),
        })
        msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": tc_id,
                "type": "function",
                "function": {
                    "name": "search_documents",
                    "arguments": json.dumps(
                        {"query": f"plan_constraints S{session_idx} R{r + 1}", "top_k": 10},
                        ensure_ascii=False,
                    ),
                },
            }],
        })
        msgs.append({
            "role": "tool",
            "tool_call_id": tc_id,
            "content": "[invoked search_documents tool]",
        })
        msgs.append({
            "role": "assistant",
            "content": (
                f"Summary for prior step (S{session_idx}-R{r + 1}): verified benchmark records confirm alignment "
                "on core throughput targets, tail-latency bounds, and long-horizon stability." * 3
            ),
        })
    return msgs


async def _stream_chat_completion_sse(
    host: str,
    port: int,
    payload: Dict[str, Any],
    *,
    timeout: float = 240.0,
) -> Dict[str, Any]:
    """Low-overhead asyncio HTTP/1.1 SSE client measuring exact `ttft_ms`, `e2e_ms`, and `itls_ms`."""

    async def _exchange() -> Dict[str, Any]:
        t0 = time.perf_counter()
        first_token_ts: Optional[float] = None
        first_sse_event_ts: Optional[float] = None
        last_token_ts: Optional[float] = None
        itls_ms: List[float] = []
        text_parts: List[str] = []
        chunk_events = 0
        sse_events = 0
        usage_completion_tokens = 0

        reader, writer = await asyncio.open_connection(host, port)
        try:
            req_obj = dict(payload)
            req_obj["stream"] = True
            req_obj.setdefault("stream_options", {"include_usage": True})
            body = json.dumps(req_obj, ensure_ascii=False).encode("utf-8")
            hdr = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Accept: text/event-stream\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(hdr + body)
            await writer.drain()

            raw_headers = await reader.readuntil(b"\r\n\r\n")
            header_lines = raw_headers.decode("latin1", errors="replace").split("\r\n")
            status_parts = header_lines[0].split()
            status_code = int(status_parts[1]) if len(status_parts) >= 2 and status_parts[1].isdigit() else 500
            if not (200 <= status_code < 300):
                err_body = (await reader.read(1024)).decode("utf-8", errors="replace")
                return {
                    "ok": False,
                    "ttft_ms": 0.0,
                    "e2e_ms": (time.perf_counter() - t0) * 1000.0,
                    "itls_ms": [],
                    "out_tokens": 0,
                    "text": "",
                    "error": f"HTTP_{status_code}:{err_body[:160]}",
                }

            headers_map = {
                k.strip().lower(): v.strip().lower()
                for ln in header_lines[1:]
                if ":" in ln
                for k, v in [ln.split(":", 1)]
            }
            is_chunked = "chunked" in headers_map.get("transfer-encoding", "")

            def _process_sse_line(raw_ln: bytes) -> bool:
                nonlocal first_token_ts, first_sse_event_ts, last_token_ts, chunk_events, sse_events, usage_completion_tokens
                ln = raw_ln.strip()
                if not ln or not ln.startswith(b"data:"):
                    return False
                data = ln[5:].strip()
                if data == b"[DONE]":
                    return True
                try:
                    obj = json.loads(data)
                except Exception:
                    return False
                sse_events += 1
                if first_sse_event_ts is None:
                    first_sse_event_ts = time.perf_counter()
                usage = obj.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    usage_completion_tokens = int(usage["completion_tokens"])
                choices = obj.get("choices") or []
                if not choices:
                    return False
                delta = choices[0].get("delta") or {}
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or ""
                t_calls = delta.get("tool_calls")
                if c_txt or r_txt or t_calls:
                    now = time.perf_counter()
                    if first_token_ts is None:
                        first_token_ts = now
                    elif last_token_ts is not None:
                        itls_ms.append((now - last_token_ts) * 1000.0)
                    last_token_ts = now
                    chunk_events += 1
                    if r_txt:
                        text_parts.append(str(r_txt))
                    if c_txt:
                        text_parts.append(str(c_txt))
                    if t_calls:
                        text_parts.append(json.dumps(t_calls, ensure_ascii=False))
                return False

            if is_chunked:
                line_buf = bytearray()
                done = False
                while not done:
                    sz_line = await reader.readline()
                    if not sz_line:
                        break
                    sz_hex = sz_line.split(b";", 1)[0].strip()
                    if not sz_hex:
                        continue
                    chunk_sz = int(sz_hex, 16)
                    if chunk_sz == 0:
                        break
                    chunk_bytes = await reader.readexactly(chunk_sz)
                    await reader.readexactly(2)  # trailing \r\n
                    line_buf.extend(chunk_bytes)
                    while b"\n" in line_buf:
                        idx_nl = line_buf.index(b"\n")
                        one_ln = bytes(line_buf[:idx_nl])
                        del line_buf[: idx_nl + 1]
                        if _process_sse_line(one_ln):
                            done = True
                            break
            else:
                while True:
                    one_ln = await reader.readline()
                    if not one_ln:
                        break
                    if _process_sse_line(one_ln):
                        break

            end_ts = time.perf_counter()
            e2e_ms = (end_ts - t0) * 1000.0
            eff_first_ts = first_token_ts if first_token_ts is not None else first_sse_event_ts
            ttft_ms = ((eff_first_ts - t0) * 1000.0) if eff_first_ts is not None else e2e_ms
            req_max_toks = int(payload.get("max_tokens") or 0)
            out_toks = usage_completion_tokens or (chunk_events if chunk_events > 0 else 0)
            full_txt = "".join(text_parts)
            # Note: under streaming tool-call parsers + `ignore_eos=True`, if an entire short turn is buffered
            # inside structured tool tags before closing, `usage.completion_tokens` still
            # proves all tokens were decoded cleanly even though `delta` held back buffered tool chars.
            if (eff_first_ts is None and out_toks == 0) or (req_max_toks >= 8 and out_toks == 0 and sse_events == 0):
                return {
                    "ok": False,
                    "ttft_ms": ttft_ms,
                    "e2e_ms": e2e_ms,
                    "itls_ms": itls_ms,
                    "out_tokens": out_toks,
                    "text": full_txt,
                    "error": "empty_sse_stream",
                }
            if "!!!!" in full_txt or "\x00" in full_txt or full_txt.count("\ufffd") > 4:
                return {
                    "ok": False,
                    "ttft_ms": ttft_ms,
                    "e2e_ms": e2e_ms,
                    "itls_ms": itls_ms,
                    "out_tokens": out_toks,
                    "text": full_txt,
                    "error": "corrupted_output_nan_or_utf8",
                }
            return {
                "ok": True,
                "ttft_ms": ttft_ms,
                "e2e_ms": e2e_ms,
                "itls_ms": itls_ms,
                "out_tokens": out_toks if usage_completion_tokens else max(out_toks, req_max_toks),
                "text": full_txt,
                "error": "",
            }
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)

    return await asyncio.wait_for(_exchange(), timeout=timeout)


class MultiTurnAgentSessionSuite:
    """Synthetic multi-turn multimodal `agent_session` evaluator with local image cache."""

    def __init__(
        self,
        run_dir: pathlib.Path,
        spec_arg: str = "multimodal_agent",
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.spec_arg = (spec_arg or "multimodal_agent").strip()
        self.cfg: Dict[str, Any] = {
            "name": "multiturn_multimodal_agent_local_cache",
            "shared_sys_lines": 1360,          # ~34K shared <Identity> prefix
            "history_collapsed_rounds": 6,     # ~3.2K compact collapsed tool history -> ~37.8K base Turn-1 ISL
            "raw_tool_lines_turn2": 640,       # ~16K raw tool observation on Turn 2 (~54K total ISL)
            "raw_tool_lines_turn3": 580,       # ~14.5K raw tool observation on Turn 3 after Turn-2 history compaction
            "raw_tool_lines_turn4": 500,       # ~12.5K raw tool observation on Turn 4 (5-turn P90 session)
            "inter_turn_decode_tokens": 144,   # synthetic multi-turn tool-call + reasoning decode OSL
            "final_turn_decode_tokens": 64,    # final non-tool answer turn measuring exact Stream_TTFT(turn_K)
            "session_turn_counts": [3, 4, 4, 3, 4, 5],
            "session_arrival_offsets_sec": [0.0, 0.42, 0.84, 2.20, 2.62, 3.04],
            "multimodal_session_indices": [0, 2, 4, 5],
            "seed_shared_prefix_before_timed_window": True,
        }
        if self.spec_arg and self.spec_arg.lower() not in ("multimodal_agent", "default"):
            spec_p = pathlib.Path(self.spec_arg)
            if spec_p.is_file():
                loaded = json.loads(spec_p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.cfg.update(loaded)

        self.image_server = LocalImageCacheServer(self.run_dir / "local_image_cache")
        self.tools = build_agent_tools_schema()
        self.shared_sys_prompt = (
            "<Identity> You are a technical research and multi-step multimodal analysis assistant. "
            "Ground all answers strictly in retrieved technical documents, chart OCR outputs, and evaluation records.\n"
            + _make_audit_lines("SYS34K", int(self.cfg["shared_sys_lines"]), seed_offset=0)
            + "</Identity>"
        )
        self.golden_turn2_ref_text: str = ""

    def close(self) -> None:
        self.image_server.close()

    def _post_chat_sync(
        self,
        host: str,
        port: int,
        payload: Dict[str, Any],
        timeout: float = 120.0,
    ) -> Dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def verify_multiturn_multimodal_golden(
        self,
        *,
        port: int,
        model_id: str,
        host: str = "127.0.0.1",
        record_reference: bool = False,
        allow_bf16_ulp: bool = True,
    ) -> Tuple[bool, str]:
        """2-turn multimodal (`Qwen-VL` / vision encoder) + compact tool-collapse prefix-cache (`extend_prefix_len > 0`) gate."""
        red_url = self.image_server.url_for("golden_solid_red_224.png")
        sys_4k = (
            "<Identity> You are a helpful multimodal AI assistant.\n"
            + _make_audit_lines("GLDSYS", 150, seed_offset=7)
            + "</Identity>"
        )
        raw_tool_4k = "Retrieved evidence:\n" + _make_audit_lines("GLDTOOL", 155, seed_offset=19)
        base_prefix: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_4k},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": red_url}},
                    {"type": "text", "text": "Retrieve the reference protocol first, then inspect the attached calibration image."},
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_gld_1",
                    "type": "function",
                    "function": {"name": "search_documents", "arguments": "{\"query\": \"轻度脱水补液规范\"}"},
                }],
            },
        ]
        turn1_msgs = base_prefix + [
            {"role": "tool", "tool_call_id": "call_gld_1", "content": raw_tool_4k},
            {"role": "assistant", "content": "已读取检索证据并缓存上下文。"},
            {"role": "user", "content": "回复收到即可。"},
        ]
        turn2_collapsed_msgs = base_prefix + [
            {"role": "tool", "tool_call_id": "call_gld_1", "content": "[invoked search_documents tool]"},
            {"role": "assistant", "content": "已读取检索证据并缓存上下文。"},
            {
                "role": "user",
                "content": "不要调用任何工具：第一轮那张纯色图片是什么颜色？并写出 17 * 23 的结果数字。",
            },
        ]
        try:
            _ = self._post_chat_sync(
                host,
                port,
                {
                    "model": model_id,
                    "messages": turn1_msgs,
                    "temperature": 0.0,
                    "max_tokens": 6,
                },
                timeout=90.0,
            )
            r2 = self._post_chat_sync(
                host,
                port,
                {
                    "model": model_id,
                    "messages": turn2_collapsed_msgs,
                    "temperature": 0.0,
                    "max_tokens": 48,
                },
                timeout=90.0,
            )
            # Second consecutive small-suffix warm replay (`extend_prefix_len > 0`) to catch stateful buffer/SSM poisoning
            turn3_recheck_msgs = turn2_collapsed_msgs + [
                {"role": "assistant", "content": "参考图为红色，17 * 23 = 391。"},
                {"role": "user", "content": "再确认一次：第一轮纯色图是什么颜色？17 * 23 等于多少？直接写出颜色与数字。"},
            ]
            r3 = self._post_chat_sync(
                host,
                port,
                {
                    "model": model_id,
                    "messages": turn3_recheck_msgs,
                    "temperature": 0.0,
                    "max_tokens": 48,
                },
                timeout=90.0,
            )
        except Exception as exc:
            return False, f"Multimodal multi-turn golden HTTP failure: {exc}"

        ch0 = ((r2.get("choices") or [{}])[0]) or {}
        msg = ch0.get("message") or {}
        ch3 = ((r3.get("choices") or [{}])[0]) or {}
        msg3 = ch3.get("message") or {}
        combined = (
            (msg.get("reasoning_content") or "")
            + "\n"
            + (msg.get("content") or "")
            + "\n||T3||\n"
            + (msg3.get("reasoning_content") or "")
            + "\n"
            + (msg3.get("content") or "")
        ).strip()
        if not combined or "!!!!" in combined or "\x00" in combined or combined.count("\ufffd") > 3:
            return False, f"Multimodal Turn-2 output corrupted or NaN: {combined[:140]!r}"
        if len(set(combined)) < 5:
            return False, f"Multimodal Turn-2 repetition collapse: {combined[:140]!r}"

        if record_reference or not self.golden_turn2_ref_text:
            self.golden_turn2_ref_text = combined
            return True, "multiturn_mm_golden_locked"

        if combined == self.golden_turn2_ref_text:
            return True, "multiturn_mm_byte_exact"

        if not allow_bf16_ulp:
            return (
                False,
                f"Host/scheduler edit altered Turn-2 prefix-restore greedy output: "
                f"got={combined[:80]!r} vs ref={self.golden_turn2_ref_text[:80]!r}",
            )

        # Under BF16/FP8 kernel reduction reordering, check semantic invariants (red color + 391) or high character overlap
        ref_has_red = ("红" in self.golden_turn2_ref_text) or ("red" in self.golden_turn2_ref_text.lower())
        got_has_red = ("红" in combined) or ("red" in combined.lower())
        if ref_has_red and not got_has_red:
            return False, f"Vision regression on Turn-2 cached image: expected red, got {combined[:120]!r}"
        ref_has_391 = "391" in self.golden_turn2_ref_text
        got_has_391 = "391" in combined
        if ref_has_391 and not got_has_391:
            return False, f"Mamba/KV Turn-2 prefix-restore math regression: expected 391, got {combined[:120]!r}"
        ref_bigrams = {self.golden_turn2_ref_text[i : i + 2] for i in range(max(0, len(self.golden_turn2_ref_text) - 1))}
        got_bigrams = {combined[i : i + 2] for i in range(max(0, len(combined) - 1))}
        if ref_bigrams:
            jac = len(ref_bigrams & got_bigrams) / max(1, len(ref_bigrams | got_bigrams))
            if jac < 0.28:
                return False, f"Turn-2 prefix-restore text diverged (bigram_jaccard={jac:.2f} < 0.28)"
        return True, "multiturn_mm_lossless_verified"

    def _build_session_turns(
        self,
        session_idx: int,
        num_turns: int,
        *,
        inter_osl: int,
        final_osl: int,
        use_multimodal: bool,
    ) -> List[Tuple[Dict[str, Any], bool]]:
        """Build `num_turns` sequential `/v1/chat/completions` payloads for one MultiTurnAgent session.

        Returns list of `(payload_dict, is_final_turn)`. Each turn > 1 either appends a raw
        `12K-16K` tool observation or collapses the previous raw tool observation into
        `"[调用了 ... 工具]"` before adding the next tool step / final user synthesis question.
        """
        user_mem = (
            f"\n<SessionProfile> Profile#{session_idx + 101}: prioritize reproducible throughput metrics, tail-latency compliance, and hardware efficiency. </SessionProfile>"
        )
        hist = _build_collapsed_tool_history(session_idx, int(self.cfg["history_collapsed_rounds"]))
        img_url_a = self.image_server.url_for(f"sample_vision_img_{session_idx % 6}.png")
        img_url_b = self.image_server.url_for(f"sample_vision_img_{(session_idx + 3) % 6}.png")

        q1_text = (
            f"<RuntimeContext> session={session_idx} turn=1 </RuntimeContext> "
            f"<UserInput> Retrieve and compare technical benchmark metrics, latency trade-offs, and chart parameters for configuration group #{session_idx + 1}. </UserInput>"
        )
        u1_content: Any = (
            [
                {"type": "image_url", "image_url": {"url": img_url_a}},
                {"type": "text", "text": q1_text},
            ]
            if use_multimodal
            else q1_text
        )

        base_msgs: List[Dict[str, Any]] = [{"role": "system", "content": self.shared_sys_prompt + user_mem}] + hist
        turn_specs: List[Tuple[List[Dict[str, Any]], int, bool]] = []

        # Turn 1: initial user question (+ local cached image on multimodal sessions)
        m_t1 = base_msgs + [{"role": "user", "content": u1_content}]
        turn_specs.append((m_t1, inter_osl if num_turns > 1 else final_osl, num_turns == 1))
        if num_turns == 1:
            return self._wrap_payloads(session_idx, turn_specs)

        # Turn 2: append assistant `search_documents` tool call + ~16K raw tool result
        tc1_id = f"call_live_s{session_idx}_t1"
        raw_tool_1 = "Retrieved technical documents and benchmark evidence:\n" + _make_audit_lines(
            f"RAW_S{session_idx}_T1", int(self.cfg["raw_tool_lines_turn2"]), seed_offset=session_idx * 31 + 3
        )
        t1_call_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": tc1_id,
                "type": "function",
                "function": {
                    "name": "search_documents",
                    "arguments": json.dumps({"query": f"config_group_{session_idx + 1} benchmark comparison", "top_k": 15}, ensure_ascii=False),
                },
            }],
        }
        m_t2 = m_t1 + [
            t1_call_msg,
            {"role": "tool", "tool_call_id": tc1_id, "content": raw_tool_1},
        ]
        if num_turns == 2:
            turn_specs.append((m_t2, final_osl, True))
            return self._wrap_payloads(session_idx, turn_specs)
        turn_specs.append((m_t2, inter_osl, False))

        # Compact Turn 2's 16K tool body -> `[invoked search_documents tool]` to exercise prefix-cache checkpoints
        m_after_t2_collapsed = m_t1 + [
            t1_call_msg,
            {"role": "tool", "tool_call_id": tc1_id, "content": "[invoked search_documents tool]"},
            {"role": "assistant", "content": f"Completed stage-1 retrieval for session #{session_idx}; selected 3 candidate technical reports for detailed inspection."},
        ]

        if num_turns == 3:
            m_t3_final = m_after_t2_collapsed + [{
                "role": "user",
                "content": "Do not call any tool. Summarize the retrieved findings by target workload, trade-offs, and recommended configuration.",
            }]
            turn_specs.append((m_t3_final, final_osl, True))
            return self._wrap_payloads(session_idx, turn_specs)

        # Turn 3 (for 4- and 5-turn sessions): `read_document` with ~14.5K raw tool body (+ 2nd image on MM sessions)
        tc2_id = f"call_live_s{session_idx}_t2"
        u2_follow: Any = (
            [
                {"type": "image_url", "image_url": {"url": img_url_b}},
                {"type": "text", "text": "Inspect this supplementary chart and read the full candidate technical report sections."},
            ]
            if use_multimodal
            else "Read the full candidate technical report sections and specification details."
        )
        t2_call_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": tc2_id,
                "type": "function",
                "function": {
                    "name": "read_document",
                    "arguments": json.dumps({"query": f"doc_detail_{session_idx}_top3", "top_k": 8}, ensure_ascii=False),
                },
            }],
        }
        raw_tool_2 = "Full technical document text and parameter tables:\n" + _make_audit_lines(
            f"RAW_S{session_idx}_T2", int(self.cfg["raw_tool_lines_turn3"]), seed_offset=session_idx * 53 + 11
        )
        m_t3_prefix = m_after_t2_collapsed + [{"role": "user", "content": u2_follow}, t2_call_msg]
        m_t3 = m_t3_prefix + [{"role": "tool", "tool_call_id": tc2_id, "content": raw_tool_2}]
        turn_specs.append((m_t3, inter_osl, False))

        m_after_t3_collapsed = m_t3_prefix + [
            {"role": "tool", "tool_call_id": tc2_id, "content": "[invoked read_document tool]"},
            {"role": "assistant", "content": f"Completed full-text and table cross-check for session #{session_idx}."},
        ]

        if num_turns == 4:
            m_t4_final = m_after_t3_collapsed + [{
                "role": "user",
                "content": "Do not call any tool. Provide the final structured recommendation, constraints checklist, and efficiency ranking.",
            }]
            turn_specs.append((m_t4_final, final_osl, True))
            return self._wrap_payloads(session_idx, turn_specs)

        # Turn 4 (for 5-turn tail session): `read_discussions` ~12.5K raw tool body, then Turn 5 collapsed final synthesis!
        tc3_id = f"call_live_s{session_idx}_t3"
        t3_call_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": tc3_id,
                "type": "function",
                "function": {
                    "name": "read_discussions",
                    "arguments": json.dumps({"query": f"long_horizon_notes_{session_idx}", "top_k": 12}, ensure_ascii=False),
                },
            }],
        }
        raw_tool_3 = "Long-horizon reliability notes and evaluation logs:\n" + _make_audit_lines(
            f"RAW_S{session_idx}_T3", int(self.cfg["raw_tool_lines_turn4"]), seed_offset=session_idx * 71 + 29
        )
        m_t4_prefix = m_after_t3_collapsed + [
            {"role": "user", "content": "Also check the long-horizon stability and regression audit threads."},
            t3_call_msg,
        ]
        m_t4 = m_t4_prefix + [{"role": "tool", "tool_call_id": tc3_id, "content": raw_tool_3}]
        turn_specs.append((m_t4, inter_osl, False))

        m_t5_final = m_t4_prefix + [
            {"role": "tool", "tool_call_id": tc3_id, "content": "[invoked read_discussions tool]"},
            {"role": "assistant", "content": "Long-horizon stability audit notes verified."},
            {"role": "user", "content": "Do not call any tool. Synthesize all three retrieval stages and charts into a concise final engineering summary."},
        ]
        turn_specs.append((m_t5_final, final_osl, True))
        return self._wrap_payloads(session_idx, turn_specs)

    def _wrap_payloads(
        self,
        session_idx: int,
        turn_specs: List[Tuple[List[Dict[str, Any]], int, bool]],
    ) -> List[Tuple[Dict[str, Any], bool]]:
        out: List[Tuple[Dict[str, Any], bool]] = []
        for msgs, osl, is_final in turn_specs:
            out.append((
                {
                    "messages": msgs,
                    "tools": self.tools,
                    "max_tokens": int(osl),
                    "ignore_eos": True,
                    "temperature": 0.0,
                    "session_id": f"redrsi_agent_sess_{session_idx}",
                },
                is_final,
            ))
        return out

    async def _run_sessions_async(
        self,
        *,
        host: str,
        port: int,
        model_id: str,
        session_plan: List[Tuple[int, int, float, bool]],
        inter_osl: int,
        final_osl: int,
        seed_shared_prefix: bool,
        timeout: float = 300.0,
    ) -> Dict[str, Any]:
        self.image_server.ensure_started()
        if seed_shared_prefix:
            # Pre-seed shared ~34K `<Identity>` system prefix into Radix / prefix cache before timed window
            seed_payload = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": self.shared_sys_prompt + "\n<SessionProfile> warmup_seed </SessionProfile>"},
                    {"role": "user", "content": "Reply OK"},
                ],
                "tools": self.tools,
                "max_tokens": 4,
                "ignore_eos": True,
                "temperature": 0.0,
            }
            seed_res = await _stream_chat_completion_sse(host, port, seed_payload, timeout=120.0)
            if not seed_res["ok"]:
                return {
                    "latency_ms": 999999.0,
                    "output_tok_s": 0.01,
                    "error_rate": 1.0,
                    "errors": 1,
                    "requests": 1,
                    "seed_error": seed_res["error"],
                }

        prepared_sessions: List[Tuple[int, float, List[Tuple[Dict[str, Any], bool]]]] = []
        for s_idx, n_turns, offset_s, is_mm in session_plan:
            turns = self._build_session_turns(
                s_idx,
                n_turns,
                inter_osl=inter_osl,
                final_osl=final_osl,
                use_multimodal=is_mm,
            )
            for p_dict, _ in turns:
                p_dict["model"] = model_id
            prepared_sessions.append((s_idx, offset_s, turns))

        t_bench_start = time.perf_counter()

        async def _exec_one_session(
            s_idx: int,
            offset_s: float,
            turns: List[Tuple[Dict[str, Any], bool]],
        ) -> Dict[str, Any]:
            if offset_s > 0:
                await asyncio.sleep(offset_s)
            prev_e2e_sum_ms = 0.0
            final_ttft_ms = 0.0
            turn_rows: List[Dict[str, Any]] = []
            for t_i, (payload, is_final) in enumerate(turns):
                res = await _stream_chat_completion_sse(host, port, payload, timeout=timeout)
                out_toks = int(res["out_tokens"])
                ttft_ms = float(res["ttft_ms"])
                e2e_ms = float(res["e2e_ms"])
                tpot_ms = ((e2e_ms - ttft_ms) / max(1, out_toks - 1)) if (res["ok"] and out_toks > 1) else 0.0
                turn_rows.append({
                    "session_id": s_idx,
                    "turn_idx": t_i,
                    "ok": bool(res["ok"]),
                    "ttft_ms": ttft_ms,
                    "e2e_ms": e2e_ms,
                    "tpot_ms": tpot_ms,
                    "itls_ms": res["itls_ms"],
                    "out_tokens": out_toks,
                    "is_final": is_final,
                    "error": res["error"],
                })
                if not res["ok"]:
                    return {
                        "session_id": s_idx,
                        "ok": False,
                        "agent_ttft_ms": 0.0,
                        "turns": turn_rows,
                    }
                if is_final:
                    final_ttft_ms = ttft_ms
                else:
                    prev_e2e_sum_ms += e2e_ms
            return {
                "session_id": s_idx,
                "ok": True,
                "agent_ttft_ms": prev_e2e_sum_ms + final_ttft_ms,
                "turns": turn_rows,
            }

        session_results = await asyncio.gather(
            *(_exec_one_session(s_idx, off_s, turns) for s_idx, off_s, turns in prepared_sessions)
        )
        wall_dt = max(0.001, time.perf_counter() - t_bench_start)

        all_turns = [tr for sr in session_results for tr in sr["turns"]]
        ok_turns = [tr for tr in all_turns if tr["ok"]]
        err_turns = [tr for tr in all_turns if not tr["ok"]]
        ok_sessions = [sr for sr in session_results if sr["ok"]]
        agent_ttfts = [float(sr["agent_ttft_ms"]) for sr in ok_sessions]

        tot_out_tokens = sum(int(tr["out_tokens"]) for tr in ok_turns)
        all_itls = [itl for tr in ok_turns for itl in tr["itls_ms"]]
        turn_ttfts = [float(tr["ttft_ms"]) for tr in ok_turns]
        turn_e2es = [float(tr["e2e_ms"]) for tr in ok_turns]
        inter_tpots = [float(tr["tpot_ms"]) for tr in ok_turns if not tr["is_final"] and tr["out_tokens"] > 1]

        agent_ttft_p90 = percentile_linear(agent_ttfts, 90.0) if agent_ttfts else (wall_dt * 1000.0)
        agent_ttft_p50 = percentile_linear(agent_ttfts, 50.0) if agent_ttfts else 0.0
        agent_ttft_mean = (sum(agent_ttfts) / len(agent_ttfts)) if agent_ttfts else 0.0

        # Strictly monotonic inverse-latency throughput score (`fixed_expected_tokens * 1000 / agent_ttft_p90_ms`)
        # so RedRSI-Serve's `latency_ms` minimization AND `output_tok_s` speedup_pct reporting align 1-to-1 with Agent TTFT P90!
        expected_tokens = sum(
            int(p["max_tokens"])
            for _, _, turns in prepared_sessions
            for p, _ in turns
        )
        effective_score_tok_s = session_score(expected_tokens, agent_ttft_p90)

        return {
            "latency_ms": round(agent_ttft_p90, 2),
            "agent_ttft_p90_ms": round(agent_ttft_p90, 2),
            "agent_ttft_p50_ms": round(agent_ttft_p50, 2),
            "agent_ttft_mean_ms": round(agent_ttft_mean, 2),
            "agent_ttfts_all_ms": [round(x, 1) for x in agent_ttfts],
            "drain_sec": round(wall_dt, 3),
            "qps": round(len(ok_turns) / wall_dt, 3),
            "output_tok_s": effective_score_tok_s,
            "wall_output_tok_s": round(tot_out_tokens / wall_dt, 2),
            "total_tok_s": round(tot_out_tokens / wall_dt, 2),
            "e2e_p50_ms": round(percentile_linear(turn_e2es, 50.0), 1),
            "e2e_p95_ms": round(percentile_linear(turn_e2es, 95.0), 1),
            "turn_ttft_mean_ms": round(sum(turn_ttfts) / max(1, len(turn_ttfts)), 1),
            "turn_ttft_p90_ms": round(percentile_linear(turn_ttfts, 90.0), 1),
            "tpot_est_ms": round(sum(inter_tpots) / max(1, len(inter_tpots)), 2),
            "turn_tpot_p90_ms": round(percentile_linear(inter_tpots, 90.0), 2),
            "turn_itl_p99_ms": round(percentile_linear(all_itls, 99.0), 2),
            "error_rate": len(err_turns) / max(1, len(all_turns)),
            "errors": len(err_turns),
            "requests": len(all_turns),
            "completed_sessions": len(ok_sessions),
            "client_telemetry": {
                "client": "asyncio_sse_agent_session",
                "sessions": len(prepared_sessions),
                "completed_sessions": len(ok_sessions),
                "total_turns": len(all_turns),
                "local_image_cache_port": self.image_server.port,
                "errors_sample": [tr["error"] for tr in err_turns[:3]],
            },
        }

    def run_probe(self, *, port: int, model_id: str, host: str = "127.0.0.1") -> Dict[str, Any]:
        """Short ~5s 2-session diagnostic probe exercising multimodal + tool-collapse."""
        plan = [
            (0, 3, 0.0, True),
            (1, 3, 0.25, False),
        ]
        started_ts = time.time()
        res = asyncio.run(
            self._run_sessions_async(
                host=host,
                port=port,
                model_id=model_id,
                session_plan=plan,
                inter_osl=96,
                final_osl=64,
                seed_shared_prefix=True,
                timeout=180.0,
            )
        )
        res["window_start_ts"] = started_ts
        res["window_end_ts"] = time.time()
        return res

    def run_wave_screen(self, *, port: int, model_id: str, host: str = "127.0.0.1") -> Dict[str, Any]:
        """Fast Rung-1 ~7s 2-session 3-turn screen before full 6-session evaluation."""
        plan = [
            (0, 3, 0.0, True),
            (1, 3, 0.38, False),
        ]
        started_ts = time.time()
        res = asyncio.run(
            self._run_sessions_async(
                host=host,
                port=port,
                model_id=model_id,
                session_plan=plan,
                inter_osl=112,
                final_osl=64,
                seed_shared_prefix=True,
                timeout=240.0,
            )
        )
        res["window_start_ts"] = started_ts
        res["window_end_ts"] = time.time()
        return res

    def run_full_suite(self, *, port: int, model_id: str, host: str = "127.0.0.1") -> Dict[str, Any]:
        """Full ~16-20s 6-session staggered MultiTurnAgent multi-turn multimodal `Agent TTFT P90` benchmark."""
        turn_counts = list(self.cfg["session_turn_counts"])
        offsets = list(self.cfg["session_arrival_offsets_sec"])
        mm_set = set(int(x) for x in self.cfg["multimodal_session_indices"])
        plan = [
            (
                i,
                int(turn_counts[i]),
                float(offsets[i] if i < len(offsets) else i * 0.45),
                (i in mm_set),
            )
            for i in range(len(turn_counts))
        ]
        started_ts = time.time()
        res = asyncio.run(
            self._run_sessions_async(
                host=host,
                port=port,
                model_id=model_id,
                session_plan=plan,
                inter_osl=int(self.cfg["inter_turn_decode_tokens"]),
                final_osl=int(self.cfg["final_turn_decode_tokens"]),
                seed_shared_prefix=bool(self.cfg.get("seed_shared_prefix_before_timed_window", True)),
                timeout=300.0,
            )
        )
        res["window_start_ts"] = started_ts
        res["window_end_ts"] = time.time()
        return res
