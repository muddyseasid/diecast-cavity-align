"""Data contracts for exact quantized multi-shard die cavity zone reduction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class RuleVersionMismatchError(ValueError):
    """Raised when attempting to merge shard packets from different calibration versions."""


@dataclass(frozen=True)
class QuantizedZoneAccumulator:
    """Exact fixed-point Decimal moment accumulator for one mold cooling zone."""

    zone_id: str
    rule_version: str
    count: int
    anchor_flux: Decimal
    sum_delta_flux: Decimal
    sum_sq_delta_flux: Decimal
    sum_temp_c: Decimal
    sum_flow_lpm: Decimal
    retracted_count: int = 0

    @classmethod
    def empty(cls, zone_id: str, rule_version: str) -> QuantizedZoneAccumulator:
        z = Decimal(0)
        return cls(zone_id, rule_version, 0, z, z, z, z, z, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id, "rule_version": self.rule_version, "count": self.count,
            "anchor_flux": str(self.anchor_flux), "sum_delta_flux": str(self.sum_delta_flux),
            "sum_sq_delta_flux": str(self.sum_sq_delta_flux), "sum_temp_c": str(self.sum_temp_c),
            "sum_flow_lpm": str(self.sum_flow_lpm), "retracted_count": self.retracted_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantizedZoneAccumulator:
        return cls(
            str(data["zone_id"]), str(data["rule_version"]), int(data["count"]),
            Decimal(str(data["anchor_flux"])), Decimal(str(data["sum_delta_flux"])),
            Decimal(str(data["sum_sq_delta_flux"])), Decimal(str(data["sum_temp_c"])),
            Decimal(str(data["sum_flow_lpm"])), int(data.get("retracted_count", 0)),
        )


@dataclass(frozen=True)
class ShardReductionPacket:
    """Partial per-zone accumulators produced independently on a telemetry shard."""

    shard_id: str
    rule_version: str
    accumulators: dict[str, QuantizedZoneAccumulator]


@dataclass(frozen=True)
class ZoneThermalSummary:
    """Finalized deterministic thermal balance statistics for one mold zone."""

    zone_id: str
    rule_version: str
    count: int
    mean_flux: float
    variance_flux: float
    std_flux: float
    mean_temp_c: float
    mean_flow_lpm: float
    energy_balance_index: float
    digest: str
    retracted_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id, "rule_version": self.rule_version, "count": self.count,
            "mean_flux": self.mean_flux, "variance_flux": self.variance_flux, "std_flux": self.std_flux,
            "mean_temp_c": self.mean_temp_c, "mean_flow_lpm": self.mean_flow_lpm,
            "energy_balance_index": self.energy_balance_index, "digest": self.digest,
            "retracted_count": self.retracted_count,
        }


@dataclass(frozen=True)
class RetractionReceipt:
    """Confirmation of an exact quantized shot retraction from a zone accumulator."""

    shot_id: str
    zone_id: str
    applied: bool
    remaining_count: int
    updated_mean_flux: float
    updated_digest: str
