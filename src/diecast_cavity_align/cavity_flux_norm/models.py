"""Data contracts for high-baseline die cavity flux centering and scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FluxNormConfig:
    """Numerical safety thresholds propagated from the active calibration rule."""

    rule_version: str = "v1"
    variance_eps: float = 1e-12
    max_z_clip: float = 6.0


@dataclass(frozen=True)
class ZoneFluxProfile:
    """Anchor-shifted first and second thermal flux moments for a mold zone."""

    zone_id: str
    active_count: int
    anchor_flux: float
    mean_flux: float
    variance_flux: float
    std_flux: float
    is_zero_variance: bool
    is_empty_zone: bool
    rule_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "active_count": self.active_count,
            "anchor_flux": self.anchor_flux,
            "mean_flux": self.mean_flux,
            "variance_flux": self.variance_flux,
            "std_flux": self.std_flux,
            "is_zero_variance": self.is_zero_variance,
            "is_empty_zone": self.is_empty_zone,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True)
class NormalizedFluxSample:
    """Centered and z-scaled thermal flux sample preserving active mask metadata."""

    shot_id: str
    zone_id: str
    channel_id: str
    shard_id: str
    event_ts_ms: int
    raw_flux: float
    centered_flux: float
    z_score: float
    mold_temp_c: float
    coolant_flow_lpm: float
    active_mask: bool
    rule_version: str

    def canonical_key(self) -> tuple[int, str, str, str, str]:
        return (
            self.event_ts_ms,
            self.shot_id,
            self.zone_id,
            self.channel_id,
            self.shard_id,
        )


@dataclass(frozen=True)
class FluxNormResult:
    """Full output of zone-level flux normalization across a cavity shot batch."""

    rule_version: str
    profiles: dict[str, ZoneFluxProfile]
    samples: tuple[NormalizedFluxSample, ...]
    clipped_count: int
    empty_zones: tuple[str, ...]
    zero_var_zones: tuple[str, ...]
