from __future__ import annotations

import http.server
import json
import pathlib
import threading
import time
import urllib.request

from redrsi_serve.agent_session_bench import (
    MultiTurnAgentSessionSuite,
    LocalImageCacheServer,
    percentile_linear,
)


class _MockChatCompletionHandler(http.server.BaseHTTPRequestHandler):
    corrupt_turn2: bool = False

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        max_toks = max(2, min(16, int(payload.get("max_tokens") or 8)))
        is_stream = bool(payload.get("stream", False))
        msgs = payload.get("messages") or []
        is_collapsed_t2 = any(
            isinstance(m, dict)
            and m.get("role") == "tool"
            and m.get("content") == "[调用了 search_request 工具]"
            for m in msgs
        )

        # Verify local cached image URL is reachable whenever present
        for m in msgs:
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        url = (part.get("image_url") or {}).get("url") or ""
                        if url.startswith("http://127.0.0.1:"):
                            with urllib.request.urlopen(url, timeout=5) as img_resp:
                                png_bytes = img_resp.read()
                                assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

        if not is_stream:
            ans = (
                "!!!!"
                if (self.__class__.corrupt_turn2 and is_collapsed_t2)
                else "参考图是纯红色方块，算式 17 * 23 = 391。"
            )
            resp = {
                "id": "chatcmpl-mock",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}}],
                "usage": {"prompt_tokens": 128, "completion_tokens": 18, "total_tokens": 146},
            }
            out = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def _send_chunk(data_str: str) -> None:
            b = data_str.encode("utf-8")
            self.wfile.write(f"{len(b):X}\r\n".encode("ascii") + b + b"\r\n")
            self.wfile.flush()

        time.sleep(0.004)
        for i in range(max_toks):
            ev = {
                "choices": [{"index": 0, "delta": {"content": f"词{i}"}}],
            }
            if i == max_toks - 1:
                ev["usage"] = {"completion_tokens": int(payload.get("max_tokens") or max_toks)}
            _send_chunk(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n")
            time.sleep(0.001)
        _send_chunk("data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def test_local_image_cache_and_multimodal_agent_ttft_suite(tmp_path: pathlib.Path) -> None:
    assert abs(percentile_linear([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], 90.0) - 55.0) < 1e-6

    img_srv = LocalImageCacheServer(tmp_path / "imgs")
    try:
        url = img_srv.url_for("sample_vision_img_0.png")
        with urllib.request.urlopen(url, timeout=5) as r:
            raw = r.read()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) > 200
    finally:
        img_srv.close()

    spec_file = tmp_path / "fast_spec.json"
    spec_file.write_text(
        json.dumps({
            "shared_sys_lines": 16,
            "history_collapsed_rounds": 2,
            "raw_tool_lines_turn2": 12,
            "raw_tool_lines_turn3": 10,
            "raw_tool_lines_turn4": 8,
            "inter_turn_decode_tokens": 12,
            "final_turn_decode_tokens": 6,
            "session_turn_counts": [3, 4, 3, 5],
            "session_arrival_offsets_sec": [0.0, 0.01, 0.02, 0.03],
            "multimodal_session_indices": [0, 3],
        }),
        encoding="utf-8",
    )

    _MockChatCompletionHandler.corrupt_turn2 = False
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockChatCompletionHandler)
    mock_port = int(httpd.server_address[1])
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()

    suite = MultiTurnAgentSessionSuite(tmp_path / "run", str(spec_file))
    try:
        ok_ref, msg_ref = suite.verify_multiturn_multimodal_golden(
            port=mock_port, model_id="DS-V4.1", record_reference=True
        )
        assert ok_ref and msg_ref == "multiturn_mm_golden_locked"

        ok_chk, msg_chk = suite.verify_multiturn_multimodal_golden(
            port=mock_port, model_id="DS-V4.1", record_reference=False, allow_bf16_ulp=False
        )
        assert ok_chk and msg_chk == "multiturn_mm_byte_exact"

        _MockChatCompletionHandler.corrupt_turn2 = True
        ok_bad, msg_bad = suite.verify_multiturn_multimodal_golden(
            port=mock_port, model_id="DS-V4.1", record_reference=False
        )
        assert not ok_bad and "NaN" in msg_bad
        _MockChatCompletionHandler.corrupt_turn2 = False

        res = suite.run_full_suite(port=mock_port, model_id="DS-V4.1")
        assert res["error_rate"] == 0.0
        assert res["completed_sessions"] == 4
        assert res["requests"] == (3 + 4 + 3 + 5)
        assert res["agent_ttft_p90_ms"] > 0.0
        assert res["latency_ms"] == res["agent_ttft_p90_ms"]
        assert res["output_tok_s"] > 0.0
    finally:
        suite.close()
        httpd.shutdown()
        httpd.server_close()
