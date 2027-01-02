"""Zero-dependency OpenAI-compatible and Gemini transports for one solver protocol."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import CancelledError
import json
import math
import os
import pathlib
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.board import SharedOptimizationBoard


# ---------------------------------------------------------------------------
# Internal LLM Client (Reads `.orsi.env` or `ORSI_LLM_*` / `OPENAI_*` env)
# ---------------------------------------------------------------------------

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_ENV_OPENER = urllib.request.build_opener()


class ProviderResponseError(RuntimeError):
    """The service did not deliver a usable response envelope."""


class TransportTimeout(TimeoutError):
    """A timeout while reading from the solver, distinct from a measurement timeout."""


def _parse_dotenv_value(raw: str) -> str:
    """Parse one dotenv value. Quoted strings may contain `#`; unquoted `#` is a comment.

    `v.strip().strip('"')` turned `OPENAI_API_KEY="sk-..."  # production` into
    `sk-..."  # production`, which is then sent as the Bearer token.
    """
    s = raw.strip()
    if not s:
        return s
    quote = s[0]
    if quote in ("'", '"'):
        out: List[str] = []
        i = 1
        while i < len(s):
            ch = s[i]
            if quote == '"' and ch == "\\" and i + 1 < len(s):
                out.append(s[i + 1])
                i += 2
                continue
            if ch == quote:
                return "".join(out)
            out.append(ch)
            i += 1
        return "".join(out)
    comment = re.search(r"\s+#", s)
    if comment:
        s = s[: comment.start()].rstrip()
    return s


def load_dotenv_if_present(search_dirs: Optional[List[pathlib.Path]] = None) -> None:
    dirs = search_dirs or [pathlib.Path.cwd(), pathlib.Path(__file__).resolve().parents[2]]
    for d in dirs:
        for env_name in (".redrsi.env", ".env"):
            env_fp = d / env_name
            if env_fp.is_file():
                break
        else:
            continue
        if not env_fp.is_file():
            continue
        for raw in env_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            k, v = line.split("=", 1)
            k = k.strip()
            v = _parse_dotenv_value(v)
            if k and k not in os.environ:
                os.environ[k] = v


def _is_private_or_local_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return (
        host in ("localhost", "127.0.0.1", "::1")
        or host.startswith("10.")
        or host.startswith("192.168.")
        or host.startswith("172.")
        or host.endswith(".internal")
        or host.endswith(".local")
    )


def _count_usage(stats: Counter, usage: Any) -> Dict[str, Any]:
    """Count billed replies and return only validated usage fields for the audit."""
    if not isinstance(usage, dict) or not usage:
        return {}

    def count(value: Any) -> Optional[int]:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    reported = {}
    inputs = count(usage.get("prompt_tokens"))
    outputs = count(usage.get("completion_tokens"))
    if inputs is not None:
        reported["prompt_tokens"] = inputs
        stats["input_reported"] += 1
        stats["input_tokens"] += inputs
        details = usage.get("prompt_tokens_details")
        cached = count(details.get("cached_tokens")) if isinstance(details, dict) else None
        from_details = cached is not None
        if cached is None:
            cached = count(usage.get("prompt_cache_hit_tokens"))
        if cached is not None and cached <= inputs:
            if from_details:
                reported["prompt_tokens_details"] = {"cached_tokens": cached}
            else:
                reported["prompt_cache_hit_tokens"] = cached
            stats["cache_reported"] += 1
            stats["cache_eligible_tokens"] += inputs
            stats["cached_input_tokens"] += cached
    if outputs is not None:
        reported["completion_tokens"] = outputs
        stats["output_reported"] += 1
        stats["output_tokens"] += outputs
        details = usage.get("completion_tokens_details")
        reasoning = count(details.get("reasoning_tokens")) if isinstance(details, dict) else None
        if reasoning is not None and reasoning <= outputs:
            reported["completion_tokens_details"] = {"reasoning_tokens": reasoning}
            stats["reasoning_tokens"] += reasoning
    cost = usage.get("cost_usd")
    if type(cost) in (float, int) and 0 <= cost < math.inf:
        reported["cost_usd"] = cost
        stats["cost_reported"] += 1
        stats["cost_usd"] += cost
    return reported


def _gemini_request(base, key, payload):
    system, user = payload["messages"]
    body = {
        "systemInstruction": {"parts": [{"text": system["content"]}]},
        "contents": [{"role": "user", "parts": [{"text": user["content"]}]}],
        "generationConfig": {"temperature": payload["temperature"], "maxOutputTokens": payload["max_tokens"],
                             "responseMimeType": "application/json"},
    }
    model = urllib.parse.quote(payload["model"].removeprefix("models/"), safe="")
    req = urllib.request.Request(f"{base}/models/{model}:generateContent", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    req.add_unredirected_header("x-goog-api-key", key)
    return req


def _gemini_choice(body):
    candidate = (body.get("candidates") or [{}])[0]
    finish = candidate.get("finishReason")
    if finish not in ("STOP", "MAX_TOKENS"):
        raise ProviderResponseError("Gemini did not return a completed candidate")
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(p["text"] for p in parts if not p.get("thought") and isinstance(p.get("text"), str))
    if finish == "STOP" and not text:
        raise ProviderResponseError("Missing solver response text")
    return {"message": {"content": text}, "finish_reason": "length" if finish == "MAX_TOKENS" else "stop"}


def _gemini_usage(meta):
    if not isinstance(meta, dict):
        return {}
    counts = {k: v for k, v in meta.items() if type(v) is int and v >= 0}
    usage = {}
    if "promptTokenCount" in counts:
        usage["prompt_tokens"] = counts["promptTokenCount"]
    if "cachedContentTokenCount" in counts:
        usage["prompt_tokens_details"] = {"cached_tokens": counts["cachedContentTokenCount"]}
    if "thoughtsTokenCount" in counts:
        usage["completion_tokens_details"] = {"reasoning_tokens": counts["thoughtsTokenCount"]}
    if "candidatesTokenCount" in counts:
        usage["completion_tokens"] = counts["candidatesTokenCount"] + counts.get("thoughtsTokenCount", 0)
    elif "prompt_tokens" in usage and counts.get("totalTokenCount", -1) >= usage["prompt_tokens"]:
        usage["completion_tokens"] = counts["totalTokenCount"] - usage["prompt_tokens"]
    return usage


class OpenAICompatibleLLMClient:
    """Zero-dependency OpenAI-compatible client with live server load & client speed telemetry."""

    def __init__(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        *,
        protocol: Optional[str] = None,
    ) -> None:
        load_dotenv_if_present()
        self.protocol = (protocol or os.environ.get("REDRSI_LLM_PROTOCOL") or "openai").strip().lower()
        if self.protocol not in ("openai", "gemini"):
            raise ValueError("REDRSI_LLM_PROTOCOL must be openai or gemini")
        if self.protocol == "gemini":
            # Keep the native profile together; never fall back to an unrelated OpenAI key.
            prefix = "GEMINI_" if os.environ.get("GEMINI_API_BASE") else "REDRSI_LLM_"
            endpoint = os.environ.get(prefix + "API_BASE")
            if not api_base or api_base == endpoint:
                api_base = api_base or endpoint
                api_key = api_key or os.environ.get(prefix + "API_KEY")
                model = model or os.environ.get(prefix + "MODEL")
            if not (api_base and api_key and model):
                raise RuntimeError("Gemini requires an explicit API base, key and model")
        self.api_base = (
            api_base
            or (os.environ.get("REDRSI_LLM_API_BASE") or os.environ.get("OPENAI_BASE_URL") or os.environ.get("ORSI_LLM_API_BASE"))
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
            or ""
        ).rstrip("/")
        self.api_key = (
            api_key
            or (os.environ.get("REDRSI_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("ORSI_LLM_API_KEY"))
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"
        )
        self._use_direct = _is_private_or_local_url(self.api_base)
        explicit_model = (
            model
            or (os.environ.get("REDRSI_LLM_MODEL") or os.environ.get("OPENAI_MODEL") or os.environ.get("ORSI_LLM_MODEL"))
            or os.environ.get("OPEN_RSI_LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or ""
        ).strip()
        if not explicit_model and self.api_base:
            try:
                req = urllib.request.Request(
                    f"{self.api_base}/models",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if self._use_direct else urllib.request.build_opener()
                with opener.open(req, timeout=1.5) as resp:
                    m_data = json.loads(resp.read().decode("utf-8", errors="ignore")).get("data") or []
                    if m_data and isinstance(m_data[0], dict) and m_data[0].get("id"):
                        explicit_model = str(m_data[0]["id"])
            except Exception:
                pass
        self.model = explicit_model or "deepseek-chat"
        if not self.api_base:
            raise RuntimeError(
                "Missing LLM API endpoint! Set `OPENAI_BASE_URL` and `OPENAI_MODEL` (or `REDRSI_LLM_API_BASE` / `REDRSI_LLM_MODEL`) in `.redrsi.env` or environment."
            )
        self._stats_lock = threading.Lock()
        self.metrics_board: Optional[SharedOptimizationBoard] = None
        self._local = threading.local()
        self._stopping = threading.Event()
        self._inflight = 0
        self._llm_sem = threading.BoundedSemaphore(max(2, int(os.environ.get("ORSI_LLM_CONCURRENCY", "6"))))
        self.total_calls = 0
        self.reported_usage_calls = 0
        self.reported_prompt_tokens = 0
        self.reported_completion_tokens = 0
        self.per_agent_usage: Dict[str, Dict[str, int]] = {}
        self._tok_s_sum = 0.0

    def request_stop(self) -> None:
        """Drain sent requests but do not issue any more calls or retries."""
        self._stopping.set()

    @property
    def last_call_metrics(self) -> Dict[str, Any]:
        """The last logical call on this thread, including all wire attempts."""
        return dict(getattr(self._local, "metrics", {}))

    def chat_json_with_stats(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.35,
        timeout: float = 180.0,
        *,
        max_tokens: int = 8192,
        reasoning_effort: str = "medium",
        agent_id: str = "",
        board: Optional[SharedOptimizationBoard] = None,
        frontload_reasoning: bool = False,
    ) -> Tuple[Dict[str, Any], float, float]:
        started = time.monotonic()
        stats = Counter(logical_calls=1)
        try:
            # Reasoning and JSON share the output limit. Borrow from the last retry
            # without raising the three-response total or the 32768-token ceiling.
            advance = min(max_tokens, 4096) if frontload_reasoning and max_tokens <= 8192 else 0
            limits = (max_tokens + advance, min(32768, max_tokens * 2), min(32768, max_tokens * 4) - advance)
            result = self._chat_json(system_prompt, user_prompt, temperature, timeout,
                                     limits, reasoning_effort, agent_id, board, stats)
            stats["succeeded"] = 1
            return result
        except CancelledError:
            stats["interrupted"] = 1
            if not stats["attempts"]:
                stats["unsent"] = 1
            raise
        except Exception as exc:
            stats["failed"] = 1
            if isinstance(getattr(exc, "reason", exc), TimeoutError):
                stats["timeouts"] = 1
            raise
        finally:
            stats["wall_sec"] = time.monotonic() - started
            self._local.metrics = stats
            sink = board if board is not None else self.metrics_board
            if sink is not None:
                sink.observe_counts("llm", **stats)
                if agent_id:
                    sink.observe_counts(f"llm_agent:{agent_id}", **stats)

    def _chat_json(self, system_prompt: str, user_prompt: str, temperature: float,
                   timeout: float, limits: Tuple[int, int, int], reasoning_effort: str, agent_id: str,
                   board: Optional[SharedOptimizationBoard], stats: Counter) -> Tuple[Dict[str, Any], float, float]:
        import hashlib
        # Some endpoints still bill reasoning against the output limit even
        # when asked to disable thinking. Keep the compatible transport hint.
        disable_thinking = (
            not getattr(self, "_provider_rejects_chat_template_kwargs", False)
            and os.environ.get("REDRSI_LLM_DISABLE_THINKING", "1").strip().lower() not in ("0", "false", "no")
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "temperature": temperature, "max_tokens": limits[0],
            "response_format": {"type": "json_object"},
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"thinking": False}
        elif reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        opener = _DIRECT_OPENER if self._use_direct else _ENV_OPENER
        t0 = time.monotonic()
        total_completion = 0
        last_error = ""
        call_id = uuid.uuid4().hex
        for retry in range(3):
            if self._stopping.is_set():
                raise CancelledError("Solver stopping")
            if self.protocol == "gemini":
                req = _gemini_request(self.api_base, self.api_key, payload)
            else:
                req = urllib.request.Request(f"{self.api_base}/chat/completions", data=json.dumps(payload).encode(),
                    headers={"Content-Type":"application/json", "Authorization":f"Bearer {self.api_key}"})
            wait_start = time.monotonic()
            try:
                with self._llm_sem:
                    send = time.monotonic()
                    stats["semaphore_wait_sec"] += send - wait_start
                    if self._stopping.is_set():
                        raise CancelledError("Solver stopping")
                    stats["attempts"] += 1
                    stats["retries"] += int(retry > 0)
                    with self._stats_lock:
                        self._inflight += 1
                        concurrency = self._inflight
                    stats[f"concurrency_{concurrency}"] += 1
                    try:
                        with opener.open(req, timeout=timeout) as response:
                            body = json.loads(response.read().decode())
                    finally:
                        wire_sec = time.monotonic() - send
                        stats["wire_sec"] += wire_sec
                        with self._stats_lock:
                            self._inflight -= 1
            except TimeoutError as exc:
                raise TransportTimeout("Solver request timed out") from exc
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ProviderResponseError("Invalid solver response envelope") from exc
            except urllib.error.HTTPError as exc:
                stats["http_errors"] += 1
                if exc.code != 400 or self.protocol != "openai" or retry == 2:
                    raise
                details = exc.read().decode(errors="replace")
                if "chat_template_kwargs" in payload:
                    payload.pop("chat_template_kwargs")
                    self._provider_rejects_chat_template_kwargs = True
                elif "reasoning_effort" in details and "reasoning_effort" in payload:
                    payload.pop("reasoning_effort")
                elif "response_format" in payload:
                    payload.pop("response_format")
                else:
                    raise
                stats["parameter_fallbacks"] += 1
                continue
            stats["responses"] += 1
            # Filtered or incomplete replies can still carry billed usage.
            if not isinstance(body, dict):
                body = {}
            raw_usage = _gemini_usage(body.get("usageMetadata")) if self.protocol == "gemini" else body.get("usage")
            usage = _count_usage(stats, raw_usage)
            completion = usage.get("completion_tokens", 0)
            total_completion += completion
            elapsed = max(.05, time.monotonic()-t0)
            with self._stats_lock:
                self.total_calls += 1
                self._tok_s_sum += completion/elapsed if completion else 0
                if usage:
                    p_toks = int(usage.get("prompt_tokens") or 0)
                    self.reported_usage_calls += 1
                    self.reported_prompt_tokens += p_toks
                    self.reported_completion_tokens += completion
                    if agent_id:
                        ag_u = self.per_agent_usage.setdefault(agent_id, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
                        ag_u["calls"] += 1
                        ag_u["prompt_tokens"] += p_toks
                        ag_u["completion_tokens"] += completion
            if usage and agent_id and board is not None:
                board.record_agent_token_usage(agent_id, int(usage.get("prompt_tokens") or 0), completion)
            audit = {"ts":time.time(), "agent_id":agent_id, "retry":retry, "finish_reason":None,
                     "call_id":call_id, "request_sha256":hashlib.sha256(req.data).hexdigest(),
                     "wire_sec":wire_sec, "semaphore_wait_sec":send-wait_start, "concurrency":concurrency,
                     "max_tokens":payload["max_tokens"], "reasoning_effort":payload.get("reasoning_effort"), "usage":usage,
                     "prompt_sha256":hashlib.sha256((system_prompt+user_prompt).encode()).hexdigest()}
            invalid_kind = "truncated"
            try:
                try:
                    choice = _gemini_choice(body) if self.protocol == "gemini" else body["choices"][0]
                    finish = choice.get("finish_reason")
                    if finish in ("stop", "length", "max_tokens", "content_filter", "tool_calls", "function_call"):
                        audit["finish_reason"] = finish
                    content = choice["message"].get("content")
                except (AttributeError, IndexError, KeyError, TypeError) as exc:
                    raise ProviderResponseError("Missing solver response envelope") from exc
                if finish == "content_filter":
                    raise ProviderResponseError("Provider filtered the response")
                if finish in ("length", "max_tokens"):
                    raise ValueError("Completion was truncated; no candidate may be extracted")
                if not isinstance(content, str):
                    raise ProviderResponseError("Missing solver response text")
                invalid_kind = "invalid_json"
                obj = _extract_json_dict(content)
                invalid_kind = "placeholder"
                if any(str(obj.get(k, "")).strip() in ("...", "…") for k in ("action", "summary", "target_scope")):
                    raise ValueError("Response copied placeholder schema instead of a decision")
                audit["accepted_response"] = True
                return obj, round(elapsed,2), round(total_completion/elapsed,1)
            except ProviderResponseError:
                stats["provider_errors"] += 1
                audit.update(accepted_response=False, error="provider")
                raise
            except ValueError as exc:
                stats[invalid_kind] += 1
                last_error = str(exc)
                audit.update(accepted_response=False, error=last_error)
                if retry == 2:
                    break
                payload["max_tokens"] = limits[stats["responses"]]
                if not getattr(self, "_provider_rejects_chat_template_kwargs", False):
                    payload["chat_template_kwargs"] = {"thinking": False}
                payload.pop("reasoning_effort", None)
                payload["messages"][-1]["content"] = (
                    user_prompt
                    + "\nPrevious response was truncated or a placeholder. Do NOT emit reasoning or <think> blocks. "
                    + "Return a complete, concrete JSON decision directly using the supplied schema (start with '{' and end with '}'); "
                    + "if evidence is insufficient, use the schema's supported investigation or abstention action."
                )
            finally:
                audit_dir = getattr(self, "audit_dir", None)
                if audit_dir:
                    audit_dir.mkdir(parents=True, exist_ok=True)
                    (audit_dir/f"{time.time_ns()}-{uuid.uuid4().hex[:6]}.json").write_text(json.dumps(audit))
        raise WorkflowResponseError(f"No complete grounded LLM response after bounded retries: {last_error}")

    def chat_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.35, timeout: float = 150.0) -> Dict[str, Any]:
        obj, _, _ = self.chat_json_with_stats(system_prompt, user_prompt, temperature=temperature, timeout=timeout)
        return obj

    def local_usage(self) -> Dict[str, Any]:
        with self._stats_lock:
            avg_c = round(self._tok_s_sum / max(1, self.total_calls), 1) if self.total_calls else 0.0
            calls = self.total_calls
            token_usage = {"reported_usage_calls": self.reported_usage_calls,
                           "reported_prompt_tokens": self.reported_prompt_tokens,
                           "reported_completion_tokens": self.reported_completion_tokens,
                           "per_agent_usage": {k: dict(v) for k, v in self.per_agent_usage.items()}}
        return {
            **token_usage,
            "model": self.model,
            "api_base": self.api_base,
            "total_calls": calls,
            "avg_client_tok_s": avg_c,
        }

    def query_server_load(self) -> Dict[str, Any]:
        parsed = urllib.parse.urlparse(self.api_base)
        root_url = f"{parsed.scheme}://{parsed.netloc}"
        opener = _DIRECT_OPENER if self._use_direct else _ENV_OPENER
        info = self.local_usage()
        if self.protocol == "gemini":
            return info
        try:
            raw = json.loads(opener.open(f"{root_url}/v1/loads", timeout=3.0).read().decode("utf-8", errors="ignore"))
            loads = raw.get("loads") or [{}]
            l0 = loads[0] if loads else {}
            info.update({
                "accelerator": f"{raw.get('num_accelerators', 1)}x {raw.get('accelerator', 'Accelerator')}",
                "running_reqs": int(l0.get("num_running_reqs") or 0),
                "waiting_reqs": int(l0.get("num_waiting_reqs") or 0),
                "max_running_reqs": int(l0.get("max_running_requests") or 32),
                "server_gen_tok_s": round(float(l0.get("gen_throughput") or 0.0), 1),
                "kv_usage_pct": round(float(l0.get("token_usage") or 0.0) * 100.0, 2),
                "spec_accept_len": round(float((l0.get("speculative") or {}).get("accept_length") or 0.0), 2),
            })
        except Exception:
            pass
        return info


_PROPOSAL_SCHEMA_KEYS = frozenset({
    # Nested 6-Step Workflow keys (Investigate / Analyze / Implement / Doctor)
    "action",
    "tool",
    "summary",
    "inspect_targets",
    "launch_overrides",
    "env_overrides",
    "search_replace_blocks",
    "diagnosis",
    "next_round_directive",
    "repair_action",
    # Direct / Legacy v12 keys
    "target_scope",
    "edits",
    "launch_updates",
    "env_updates",
    "prefill_launch_updates",
    "decode_launch_updates",
    "cuda_extension",
    "file_path",
    "fleet_actions",
})


class WorkflowResponseError(ValueError):
    """A solver response cannot be interpreted as a complete workflow decision."""


def _validate_workflow_fields(obj: Dict[str, Any]) -> None:
    """Check protocol shape only. Engine-specific keys and values belong to preflight."""
    if not isinstance(obj, dict):
        raise WorkflowResponseError("Expected a workflow object")
    for key in ("launch_overrides", "launch_updates", "env_overrides", "env_updates",
                "prefill_launch_updates", "decode_launch_updates", "args", "implementation"):
        if key in obj and not isinstance(obj[key], dict):
            raise WorkflowResponseError(f"{key} must be an object")
    for key in ("env_overrides", "env_updates"):
        if any(isinstance(v, (dict, list)) for v in obj.get(key, {}).values()):
            raise WorkflowResponseError(f"{key} values must be scalars or null")
    if "implementation" in obj:
        _validate_workflow_fields(obj["implementation"])
    for key in ("action", "tool", "summary", "target_scope", "hypothesis", "eval_mode", "declared_eval_tier",
                "file_path", "symbol_name", "search_code", "replace_code", "test_content", "unit_test_code"):
        if key in obj and not isinstance(obj[key], str):
            raise WorkflowResponseError(f"{key} must be a string")
    for key in ("edits", "search_replace_blocks", "fleet_actions", "inspect_targets"):
        items = obj.get(key, [])
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise WorkflowResponseError(f"{key} must be an array of objects")
        if key in ("edits", "search_replace_blocks"):
            for index, item in enumerate(items):
                paths = ("file", "file_path", "path")
                code = ("search", "search_code", "replace", "replace_code")
                if (any(not isinstance(item.get(k, ""), str) for k in paths + code + ("symbol", "symbol_name"))
                        or not any(item.get(k, "").strip() for k in paths)
                        or not any(item.get(k) for k in code)):
                    raise WorkflowResponseError(f"{key}[{index}] requires a file and string edit fields")
    ext = obj.get("cuda_extension")
    if ext is not None:
        if (not isinstance(ext, dict)
                or any(not isinstance(ext.get(k, ""), str) for k in ("ext_name", "cuda_source", "cpp_source"))
                or not any(ext.get(k, "").strip() for k in ("cuda_source", "cpp_source"))):
            raise WorkflowResponseError("cuda_extension must be null or an object with source code")
        flags = ext.get("extra_cuda_cflags", [])
        if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
            raise WorkflowResponseError("cuda_extension.extra_cuda_cflags must be an array of strings")


def _extract_json_dict(raw: str) -> Dict[str, Any]:
    decoder = json.JSONDecoder()
    best_obj: Optional[Dict[str, Any]] = None
    end = 0
    # Some providers omit the opening reasoning tag. Never split inside a JSON string.
    last_think_end = raw.rfind("</think>")
    # Consume each outer value in full, including arrays and unrelated examples.
    # Restarting at an inner brace after a decode failure can turn a fragment into a candidate.
    for token in re.finditer(r"<think>|<[｜|]DSML[｜|]|[\[{]", raw):
        if token.start() < end:
            continue
        if token.group() == "<think>":
            close = raw.find("</think>", token.end())
            if close < 0:
                raise WorkflowResponseError("Unfinished reasoning segment; do not parse embedded example JSON")
            end = close + len("</think>")
            continue
        if token.group().startswith("<"):
            best_obj = _extract_dsml(raw[token.start():])
            break
        try:
            obj, end = decoder.raw_decode(raw, token.start())
        except json.JSONDecodeError as exc:
            # Allow prose labels like [final] only if they cannot contain a nested value.
            label = re.match(r'\[[^\[\]{}"]*\]|\{[^\[\]{}"]*\}', raw[token.start():])
            if label:
                end = token.start() + label.end()
                continue
            raise WorkflowResponseError("Malformed or incomplete workflow JSON") from exc
        if end <= last_think_end or not isinstance(obj, dict) or not _PROPOSAL_SCHEMA_KEYS.intersection(obj):
            continue
        best_obj = obj
        if ({"action", "diagnosis", "fleet_actions", "search_replace_blocks", "launch_overrides",
             "env_overrides", "inspect_targets"}.intersection(obj)
                or ("target_scope" in obj and {"edits", "launch_updates", "prefill_launch_updates",
                    "decode_launch_updates", "cuda_extension", "file_path", "summary"}.intersection(obj))):
            break
    if best_obj is None:
        raise WorkflowResponseError("LLM output did not contain a valid workflow JSON object")
    _validate_workflow_fields(best_obj)
    return best_obj


def _extract_dsml(cleaned: str) -> Dict[str, Any]:
    # Native DeepSeek markup can contain workflow-shaped JSON inside tool arguments.
    inv_m = re.search(r"<[｜|]DSML[｜|]\s*invoke\s+name=\"([^\"]+)\"[^>]*>(.*?)</[｜|]DSML[｜|]\s*invoke>", cleaned, flags=re.DOTALL)
    if inv_m:
        inv_name = inv_m.group(1).strip()
        inv_body = inv_m.group(2)
        params: Dict[str, Any] = {}
        for pm in re.finditer(
            r"<[｜|]DSML[｜|]\s*parameter\s+name=\"([^\"]+)\"[^>]*>(.*?)</[｜|]DSML[｜|]\s*parameter>",
            inv_body,
            flags=re.DOTALL,
        ):
            pk, pv = pm.group(1).strip(), pm.group(2).strip()
            try:
                params[pk] = json.loads(pv)
            except Exception:
                params[pk] = pv
        if inv_name == "tool":
            t_name = str(params.pop("tool", "") or params.pop("name", ""))
            t_args = params.get("args", params)
            return {"action": "tool", "tool": t_name, "args": t_args}
        if inv_name in ("propose_candidate", "insufficient_evidence", "extend_budget"):
            return {"action": inv_name, **params}
        return {"action": "tool", "tool": inv_name, "args": params}

    raise WorkflowResponseError("Malformed or incomplete DSML invocation")

