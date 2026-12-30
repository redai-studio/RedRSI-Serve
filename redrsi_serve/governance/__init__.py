"""Governance layer: typed contracts, zero-trust write sandbox, and hardware roofline model."""

from redrsi_serve.governance.benchmark import Benchmark, FullBatchBenchmark, Trial
from redrsi_serve.governance.contracts import (
    ActiveClaim,
    AttemptRecord,
    Candidate,
    CudaExtensionSpec,
    ExecutionIdentity,
    FileEdit,
    GateVerdict,
    MeasurementReceipt,
    PatchRequest,
    Snapshot,
)
from redrsi_serve.governance.gate import Gate
from redrsi_serve.governance.roofline import (
    HARDWARE_SPECS,
    _clean_hypothesis_text,
    _infer_bytes_per_weight,
    compute_roofline_bounds,
)
from redrsi_serve.governance.sandbox import (
    FROZEN_CORE_PATTERNS,
    HOT_RESIDENT_KEY_NAMES,
    IMMUTABLE_LAUNCH_KEYS,
    ROLE_WRITE_ACLS,
    _glob_matches,
    allowed_launch_keys_for_role,
    classify_file_to_role,
    introspect_model_and_engine,
    is_foreign_or_unused_file,
    verify_role_write_acl_and_hygiene,
)

__all__ = [
    "ActiveClaim",
    "AttemptRecord",
    "Benchmark",
    "Candidate",
    "CudaExtensionSpec",
    "ExecutionIdentity",
    "FileEdit",
    "FullBatchBenchmark",
    "Gate",
    "GateVerdict",
    "MeasurementReceipt",
    "PatchRequest",
    "Snapshot",
    "Trial",
    "FROZEN_CORE_PATTERNS",
    "HOT_RESIDENT_KEY_NAMES",
    "IMMUTABLE_LAUNCH_KEYS",
    "ROLE_WRITE_ACLS",
    "HARDWARE_SPECS",
    "allowed_launch_keys_for_role",
    "classify_file_to_role",
    "compute_roofline_bounds",
    "introspect_model_and_engine",
    "is_foreign_or_unused_file",
    "verify_role_write_acl_and_hygiene",
]
