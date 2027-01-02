"""Workload planning and aggregation. No devices, worker calls or admission rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from redrsi_serve.governance.contracts import MeasurementReceipt, freeze


@dataclass(frozen=True)
class Trial:
    """Independent unit of measurement within one benchmark invocation."""
    trial_id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "parameters", freeze(self.parameters))


class Benchmark(Protocol):
    def prepare(self) -> None: ...
    def plan_trials(self) -> Sequence[Trial]: ...
    def consume(self, trial: Trial, receipt: MeasurementReceipt) -> None: ...
    def finalize(self) -> MeasurementReceipt: ...


class FullBatchBenchmark:
    """Red's complete configured workload is indivisible, including session replay."""

    def prepare(self):
        self._trial = Trial("full")
        self._receipt = None

    def plan_trials(self):
        return (self._trial,) if self._receipt is None else ()

    def consume(self, trial, receipt):
        if trial != self._trial or self._receipt is not None:
            raise ValueError("Unexpected or duplicate full-batch trial")
        self._receipt = receipt

    def finalize(self):
        if self._receipt is None:
            raise ValueError("Missing full-batch measurement")
        return self._receipt
