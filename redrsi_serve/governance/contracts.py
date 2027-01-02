"""Structured Data Contracts for Agent Patch Requests, Claims, and Attempt Records."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional


# ---------------------------------------------------------------------------

@dataclass
class FileEdit:
    file_path: str
    symbol_name: str = ""
    search_code: str = ""
    replace_code: str = ""


@dataclass
class CudaExtensionSpec:
    """Accelerator C++ / CUDA / HIP / Ascend PyBind extension spec (`cuda_extension` kept for JSON compat)."""
    ext_name: str
    cuda_source: str
    cpp_source: str = ""
    extra_cuda_cflags: List[str] = field(default_factory=list)


@dataclass
class PatchRequest:
    req_id: str
    agent_id: str
    role: str
    target_scope: str
    hypothesis: str
    file_path: str = ""  # optional single-edit alias
    symbol_name: str = ""
    search_code: str = ""
    replace_code: str = ""
    edits: List[FileEdit] = field(default_factory=list)  # arbitrary-count atomic multi-location/multi-file edits
    cuda_extension: Optional[CudaExtensionSpec] = None  # optional CPU-precompiled C++/CUDA/HIP/NPU extension
    launch_updates: Dict[str, Any] = field(default_factory=dict)
    env_updates: Dict[str, Any] = field(default_factory=dict)
    prefill_launch_updates: Dict[str, Any] = field(default_factory=dict)
    decode_launch_updates: Dict[str, Any] = field(default_factory=dict)
    unit_test_code: str = ""
    recapture_decode_graph: Optional[bool] = None
    declared_eval_tier: str = ""  # Agent-declared at submission: "hot_fast" | "hot_graph" | "cold_restart"
    resolved_eval_tier: str = ""  # Engine-verified deterministic tier locked on CPU before ReadyQ
    created_ts: float = field(default_factory=time.time)

    def all_edits(self) -> List[FileEdit]:
        if self.edits:
            return list(self.edits)
        if self.file_path:
            return [
                FileEdit(
                    file_path=self.file_path,
                    symbol_name=self.symbol_name,
                    search_code=self.search_code,
                    replace_code=self.replace_code,
                )
            ]
        return []

    def normalized_fingerprint(self) -> str:
        """Legacy similarity hint. Whitespace folding is unsafe for execution deduplication."""
        ed_list = [
            {
                "f": e.file_path.strip().lstrip("/"),
                "s": e.symbol_name,
                "r": re.sub(r"\s+", " ", (e.replace_code or "").strip()),
            }
            for e in self.all_edits()
        ]
        ext_fp = (
            re.sub(r"\s+", " ", (self.cuda_extension.cuda_source + " " + self.cuda_extension.cpp_source).strip())
            if self.cuda_extension
            else ""
        )
        payload = {
            "edits": ed_list,
            "ext": ext_fp,
            "launch": self.launch_updates,
            "env": self.env_updates,
            "p_launch": self.prefill_launch_updates,
            "d_launch": self.decode_launch_updates,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def execution_fingerprint(self) -> str:
        """Exact patch and validation inputs, independent of author, request ID and prose."""
        payload = {
            "edits": [asdict(edit) for edit in self.all_edits()],
            "extension": asdict(self.cuda_extension) if self.cuda_extension is not None else None,
            "launch": self.launch_updates,
            "prefill": self.prefill_launch_updates,
            "decode": self.decode_launch_updates,
            "env": self.env_updates,
            "role": self.role,
            "unit_test": self.unit_test_code,
            "declared_tier": self.declared_eval_tier,
            "recapture": self.recapture_decode_graph,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class ActiveClaim:
    agent_id: str
    role: str
    target_scope: str
    hypothesis: str
    claimed_at: float
    expires_at: float


@dataclass
class AttemptRecord:
    seq_id: int
    req_id: str
    agent_id: str
    role: str
    target_scope: str
    fingerprint: str
    hypothesis: str
    accepted: bool
    apply_mode: str
    before_ms: float
    after_ms: Optional[float]
    before_tok_s: float
    after_tok_s: Optional[float]
    speedup_pct: float
    byte_exact_passed: Optional[bool]
    unit_test_passed: bool
    gpu_eval_sec: float
    reject_reason: str = ""
    git_commit: str = ""
    eval_telemetry: Dict[str, Any] = field(default_factory=dict)
    finished_ts: float = field(default_factory=time.time)


class _FrozenList(tuple):
    """Retain list vs tuple on the way back to the mutable Red contracts."""
    __slots__ = ()


def freeze(value: Any) -> Any:
    """Detach nested data, including dictionaries inside lists, from its owner."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (list, _FrozenList)):
        return _FrozenList(freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(freeze(v) for v in value)
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return value
    raise TypeError(f"Expected contract data, got {type(value).__name__}")


def thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, _FrozenList):
        return [thaw(v) for v in value]
    if isinstance(value, tuple):
        return tuple(thaw(v) for v in value)
    return value


@dataclass(frozen=True)
class Snapshot:
    """Published parent and the measurements visible to its consumers."""
    revision: str
    deployment_id: str
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "metrics", freeze(self.metrics))


@dataclass(frozen=True)
class Candidate:
    """An immutable proposal. Its optional parent is not part of legacy dedup."""
    request: Mapping[str, Any] = field(repr=False)
    parent: Optional[Snapshot] = None

    def __post_init__(self):
        object.__setattr__(self, "request", freeze(self.request))

    @classmethod
    def from_request(cls, request: PatchRequest, parent: Optional[Snapshot] = None) -> Candidate:
        return cls(asdict(request), parent)

    def to_request(self) -> PatchRequest:
        data = thaw(self.request)
        if data.get("edits") is not None:
            data["edits"] = [FileEdit(**edit) for edit in data["edits"]]
        if data.get("cuda_extension") is not None:
            data["cuda_extension"] = CudaExtensionSpec(**data["cuda_extension"])
        return PatchRequest(**data)


@dataclass(frozen=True)
class ExecutionIdentity:
    """Exact materialized inputs. Neither scheduling state nor the promotion policy."""
    deployment_id: str
    workload_id: str
    reference_id: str
    binding_id: str


@dataclass(frozen=True)
class MeasurementReceipt:
    """Evidence independent of the policy deciding whether to publish it."""
    metrics: Mapping[str, Any]
    identity: Optional[ExecutionIdentity] = None
    _legacy: Optional[Mapping[str, Any]] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "metrics", freeze(self.metrics))
        object.__setattr__(self, "_legacy", freeze(self._legacy))

    @classmethod
    def from_attempt(cls, record: AttemptRecord, identity: Optional[ExecutionIdentity] = None) -> MeasurementReceipt:
        # Keep historical publication and attribution outside the measured payload.
        fields = asdict(record)
        metrics = {"latency_ms": fields.pop("after_ms"), "output_tok_s": fields.pop("after_tok_s"),
                   "eval_telemetry": fields.pop("eval_telemetry")}
        return cls(metrics, identity, fields)

    def to_attempt(self) -> AttemptRecord:
        if self._legacy is None:
            raise ValueError("A measurement alone has no publication record")
        return AttemptRecord(**thaw(self._legacy), after_ms=self.metrics["latency_ms"],
                             after_tok_s=self.metrics["output_tok_s"],
                             eval_telemetry=thaw(self.metrics["eval_telemetry"]))


@dataclass(frozen=True)
class GateVerdict:
    """Passing verification authorizes publication but never performs it."""
    passed: bool
    reason: str = ""
    terminal: str = ""

