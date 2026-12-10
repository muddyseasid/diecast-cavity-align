"""Data contracts for cold-shut / shrinkage thermal drift gating and outlier isolation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ZoneRiskStatus(str, Enum):
    """Per-zone thermal risk classification."""

    NOMINAL = "nominal"
    WATCH = "watch"
    COLDSHUT_ALERT = "coldshut_alert"
    ISOLATED_OUTLIER = "isolated_outlier"
    EMPTY = "empty"


class GateAction(str, Enum):
    """Shop-floor die-casting machine decision recommended by the drift gate."""

    CONTINUE_CYCLE = "continue_cycle"
    ADJUST_COOLING = "adjust_cooling"
    HOLD_INSPECT_COLDSHUT = "hold_inspect_coldshut"
    ISOLATE_SENSOR_CHANNEL = "isolate_sensor_channel"


@dataclass(frozen=True)
class DriftGateConfig:
    """Calibration thresholds propagated from active die rule version."""

    rule_version: str = "v1"
    target_flux_kw_m2: float = 185.0
    target_temp_c: float = 235.0
    drift_sigma_limit: float = 3.5
    watch_prob_threshold: float = 0.55
    alert_prob_threshold: float = 0.80
    extreme_flux_dev_kw_m2: float = 120.0
    flux_logit_scale: float = 0.08
    temp_logit_scale: float = 0.12
    instability_logit_scale: float = 0.15


@dataclass(frozen=True)
class ZoneRiskVerdict:
    """Risk probability, overflow-safe attention weight, and drift status for a zone."""

    zone_id: str
    rule_version: str
    sample_count: int
    raw_risk_logit: float
    attention_weight: float
    coldshut_prob: float
    drift_sigma: float
    status: ZoneRiskStatus
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "rule_version": self.rule_version,
            "sample_count": self.sample_count,
            "raw_risk_logit": self.raw_risk_logit,
            "attention_weight": self.attention_weight,
            "coldshut_prob": self.coldshut_prob,
            "drift_sigma": self.drift_sigma,
            "status": self.status.value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateDecisionReport:
    """Aggregated cold-shut drift gate report across all mold zones."""

    rule_version: str
    active_zone_count: int
    isolated_zones: tuple[str, ...]
    alert_zones: tuple[str, ...]
    watch_zones: tuple[str, ...]
    total_weight_sum: float
    max_risk_prob: float
    weighted_mean_risk: float
    overall_action: GateAction
    verdicts: dict[str, ZoneRiskVerdict]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "active_zone_count": self.active_zone_count,
            "isolated_zones": list(self.isolated_zones),
            "alert_zones": list(self.alert_zones),
            "watch_zones": list(self.watch_zones),
            "total_weight_sum": self.total_weight_sum,
            "max_risk_prob": self.max_risk_prob,
            "weighted_mean_risk": self.weighted_mean_risk,
            "overall_action": self.overall_action.value,
            "verdicts": {z: v.to_dict() for z, v in sorted(self.verdicts.items())},
        }
