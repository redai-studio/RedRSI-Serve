"""Pure Red verification rules. The caller owns evidence collection and publication."""

from dataclasses import dataclass
from typing import Optional

from redrsi_serve.governance.contracts import GateVerdict, MeasurementReceipt


def compare_outputs(tokens, packed, expected_tokens, expected_bytes, allow_bf16_ulp) -> Optional[GateVerdict]:
    """A tolerated mismatch needs further probability evidence before a decision."""
    if packed == expected_bytes and tokens == expected_tokens:
        return GateVerdict(True, "byte_exact")
    if allow_bf16_ulp:
        return None
    for idx, (got, exp) in enumerate(zip(tokens, expected_tokens)):
        if got != exp:
            pos = next((i for i, (a, b) in enumerate(zip(got, exp)) if a != b), 0)
            return GateVerdict(False, f"Strict byte-exact mismatch on Golden #{idx} pos {pos}: "
                                      f"{got[pos]} != {exp[pos]}", "accuracy_rejected")
    return GateVerdict(False, "UTF-8 output stream differs on host-only edit", "accuracy_rejected")


def teacher_forced_verdict(divergence, mean_limit, p95_limit, kl_limit):
    mean, p95, kl = divergence
    if mean <= mean_limit and kl <= kl_limit and p95 <= p95_limit:
        return GateVerdict(True, f"lossless_verified(prob_diff={mean:.4f},w_kl={kl:.4f})")
    return GateVerdict(False, f"Precision degradation blocked: prob_diff={mean:.4f} "
                              f"(tol={mean_limit}, p95={p95:.4f}), weighted_KL={kl:.4f}", "accuracy_rejected")


def fallback_verdict(mean_lp0, mean_jac):
    if mean_lp0 <= 0.08 and mean_jac >= 0.35:
        return GateVerdict(True, f"spec_lossless(lp0_err={mean_lp0:.4f},jac={mean_jac:.2f})")
    return GateVerdict(False, f"Speculative precision gate failed (lp0_err={mean_lp0:.4f}, jaccard={mean_jac:.2f})",
                       "accuracy_rejected")


@dataclass(frozen=True)
class Gate:
    current_best_ms: float
    max_error_rate: float
    min_gain_pct: float = 0.35

    def probe(self, metrics) -> GateVerdict:
        if metrics["error_rate"] > self.max_error_rate:
            return GateVerdict(False, f"SLO error in FastProbe: error_rate={metrics['error_rate']} > 0",
                               "fast_probe_rejected")
        return GateVerdict(True)

    def wave_slo(self, metrics) -> GateVerdict:
        if metrics["error_rate"] > self.max_error_rate:
            return GateVerdict(False, f"SLO error in MatchedWave screen: error_rate={metrics['error_rate']} > 0",
                               "wave_rejected")
        return GateVerdict(True)

    @staticmethod
    def wave_speed(metrics, best_wave_ms) -> GateVerdict:
        if metrics["latency_ms"] > best_wave_ms * 1.012:
            delta = ((best_wave_ms - metrics["latency_ms"]) / best_wave_ms) * 100.0
            return GateVerdict(False, f"({delta:+.2f}%, wave {metrics['latency_ms']}ms vs best {best_wave_ms}ms)",
                               "wave_rejected")
        return GateVerdict(True)

    def decide(self, receipt: MeasurementReceipt) -> GateVerdict:
        metrics = receipt.metrics
        if metrics["error_rate"] > self.max_error_rate:
            return GateVerdict(False, f"SLO violation: error_rate={metrics['error_rate']} > 0", "full_slo_rejected")
        elapsed = metrics["latency_ms"]
        if elapsed <= self.current_best_ms / (1.0 + self.min_gain_pct / 100.0):
            return GateVerdict(True)
        delta = ((self.current_best_ms - elapsed) / self.current_best_ms) * 100.0
        return GateVerdict(False, f"Insufficient full-bench speedup ({delta:+.2f}% < +{self.min_gain_pct:.2f}%, "
                                  f"{elapsed}ms vs best {self.current_best_ms}ms)", "performance_rejected")
