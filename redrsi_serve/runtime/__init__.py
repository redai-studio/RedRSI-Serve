"""RSI-adapted serving runtime subpackage.

Splits `ResidentSGLangEngine` into six cohesive units:
- `hardware`   : Accelerator & Python environment discovery + HTTP helpers
- `workspace`  : Isolated git worktree, peer SSH sync, and CPU precompilation
- `lifecycle`  : Process launch, IPC weight-cache daemon, and teardown
- `evaluation` : Golden lossless verification (Δp) and throughput sweeps
- `hotswap`    : Tier-1/2/3 hot-swap routing and transactional commit/rollback
- `profiling`  : Stage waterfall and hardware hotspot trace attribution
"""

from redrsi_serve.runtime.evaluation import EngineEvaluationMixin
from redrsi_serve.runtime.hardware import (
    HOT_GRAPH_SCHED_KEYS,
    HOT_SCHED_KEYS,
    _resolve_serving_python,
    detect_accelerator_profile,
    detect_engine_kind,
    prefer_runtime_cuda_evidence,
)
from redrsi_serve.runtime.hotswap import EngineHotSwapMixin
from redrsi_serve.runtime.lifecycle import EngineLifecycleMixin
from redrsi_serve.runtime.profiling import EngineProfilingMixin
from redrsi_serve.runtime.workspace import EngineWorkspaceMixin

__all__ = [
    "EngineEvaluationMixin",
    "EngineHotSwapMixin",
    "EngineLifecycleMixin",
    "EngineProfilingMixin",
    "EngineWorkspaceMixin",
    "HOT_GRAPH_SCHED_KEYS",
    "HOT_SCHED_KEYS",
    "detect_accelerator_profile",
    "detect_engine_kind",
    "prefer_runtime_cuda_evidence",
]
