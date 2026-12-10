"""Data contracts for die-casting shot cycle thermocouple ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class CavityRole(str, Enum):
    """Physical die-half / runner region where a cavity thermocouple is embedded."""

    FIXED_HALF = "fixed_half"
    MOVING_HALF = "moving_half"
    SLIDE_CORE = "slide_core"
    GATE_RUNNER = "gate_runner"


class ShotFlags(str, Enum):
    """Operational state flag attached to a die-casting shot sample."""

    NORMAL = "normal"
    DRY_CYCLE = "dry_cycle"
    DIE_WASH = "die_wash"
    WARMUP_PAD = "warmup_pad"
    MISSING_SENTINEL = "missing_sentinel"


@dataclass(frozen=True)
class ShotLoaderConfig:
    """Bounds and sentinel rules for cavity reading validation."""

    min_valid_flux: float = -500.0
    max_valid_flux: float = 1e10
    min_valid_temp_c: float = 20.0
    max_valid_temp_c: float = 950.0
    min_valid_flow_lpm: float = 0.0
    max_valid_flow_lpm: float = 120.0
    sentinel_low: float = -999.0
    sentinel_high: float = 1e11


@dataclass(frozen=True)
class WatermarkWindow:
    """Causal watermark boundary and active rule version for a shot batch."""

    watermark_ts_ms: int
    horizon_ms: int = 60_000
    active_rule_version: str = "v1"

    def allows_timestamp(self, event_ts_ms: int) -> bool:
        """Return True only when event_ts_ms does not exceed the causal watermark."""
        return event_ts_ms <= self.watermark_ts_ms

    def is_too_old(self, event_ts_ms: int) -> bool:
        """Return True when event_ts_ms falls before the active retention horizon."""
        if self.horizon_ms <= 0:
            return False
        return event_ts_ms < (self.watermark_ts_ms - self.horizon_ms)


@dataclass(frozen=True)
class CavityReading:
    """Single thermocouple and cooling channel sample from an aluminum die-casting shot."""

    shot_id: str
    event_ts_ms: int
    ingest_ts_ms: int
    shard_id: str
    zone_id: str
    channel_id: str
    cavity_role: CavityRole
    flux_kw_m2: float
    mold_temp_c: float
    coolant_flow_lpm: float
    flag: ShotFlags = ShotFlags.NORMAL
    rule_version: str = "v1"

    def canonical_key(self) -> tuple[int, str, str, str, str]:
        """Return deterministic ordering key independent of shard arrival order."""
        return (
            self.event_ts_ms,
            self.shot_id,
            self.zone_id,
            self.channel_id,
            self.shard_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize reading into a JSON-compatible dictionary."""
        return {
            "shot_id": self.shot_id,
            "event_ts_ms": self.event_ts_ms,
            "ingest_ts_ms": self.ingest_ts_ms,
            "shard_id": self.shard_id,
            "zone_id": self.zone_id,
            "channel_id": self.channel_id,
            "cavity_role": self.cavity_role.value,
            "flux_kw_m2": self.flux_kw_m2,
            "mold_temp_c": self.mold_temp_c,
            "coolant_flow_lpm": self.coolant_flow_lpm,
            "flag": self.flag.value,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True)
class LoadedShotBatch:
    """Partitioned result of loading, watermarking, masking, and ordering a shot batch."""

    batch_key: str
    rule_version: str
    watermark_ts_ms: int
    accepted: tuple[CavityReading, ...]
    masked_out: tuple[CavityReading, ...]
    future_fenced: tuple[CavityReading, ...]
    stale_expired: tuple[CavityReading, ...]
    duplicate_dropped: int
    batch_digest: str

    @property
    def effective_count(self) -> int:
        return len(self.accepted)

    @property
    def total_received(self) -> int:
        return (
            len(self.accepted)
            + len(self.masked_out)
            + len(self.future_fenced)
            + len(self.stale_expired)
            + self.duplicate_dropped
        )
