"""Data contracts for parity replay verification and memory/latency benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParityScenarioResult:
    """Numerical comparison outcome for one batching/sharding/ordering regime."""

    scenario_name: str
    max_mean_delta: float
    max_var_delta: float
    max_flow_delta: float
    digest_match: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_name": self.scenario_name, "max_mean_delta": self.max_mean_delta,
            "max_var_delta": self.max_var_delta, "max_flow_delta": self.max_flow_delta,
            "digest_match": self.digest_match, "passed": self.passed,
        }


@dataclass(frozen=True)
class ParityAuditReport:
    """Aggregated equivalence audit across single, micro, full, shuffled, sharded, and masked runs."""

    total_shots: int
    zone_count: int
    rule_version: str
    tolerance: float
    all_passed: bool
    max_overall_delta: float
    scenarios: tuple[ParityScenarioResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_shots": self.total_shots, "zone_count": self.zone_count, "rule_version": self.rule_version,
            "tolerance": self.tolerance, "all_passed": self.all_passed, "max_overall_delta": self.max_overall_delta,
            "scenarios": [s.to_dict() for s in self.scenarios],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Combined report of numerical parity plus version rollback and retraction replay."""

    parity: ParityAuditReport
    rollback_isolated: bool
    stale_write_rejected: bool
    retraction_exact: bool
    shot_withdrawal_exact: bool
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "parity": self.parity.to_dict(),
            "rollback_isolated": self.rollback_isolated,
            "stale_write_rejected": self.stale_write_rejected,
            "retraction_exact": self.retraction_exact,
            "shot_withdrawal_exact": self.shot_withdrawal_exact,
            "all_passed": self.all_passed,
        }


@dataclass(frozen=True)
class MemoryBenchResult:
    """Single-run throughput, P95 latency, and tracemalloc peak memory measurement."""

    item_count: int
    batch_size: int
    batch_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    bytes_per_item: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_count": self.item_count, "batch_size": self.batch_size, "batch_count": self.batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3), "throughput_items_per_sec": round(self.throughput_items_per_sec, 1),
            "p95_batch_ms": round(self.p95_batch_ms, 4), "peak_memory_kb": round(self.peak_memory_kb, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
        }


@dataclass(frozen=True)
class MemoryScalingReport:
    """Comparison of N vs 2N streaming runs confirming bounded O(N) memory growth."""

    small_run: MemoryBenchResult
    large_run: MemoryBenchResult
    peak_ratio: float
    is_bounded_linear: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "small_run": self.small_run.to_dict(),
            "large_run": self.large_run.to_dict(),
            "peak_ratio": round(self.peak_ratio, 3),
            "is_bounded_linear": self.is_bounded_linear,
        }
