"""Data contracts for die-casting mold cooling loop gradient accumulation and scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class SchedulerRuleMismatchError(ValueError):
    """Raised when a zone summary rule version conflicts with the scheduler rule version."""


@dataclass(frozen=True)
class CoolingLoopRule:
    """Active control parameters propagated from the die calibration rule version."""

    rule_version: str = "v1"
    target_flux_kw_m2: float = 185.0
    target_temp_c: float = 235.0
    base_lr: float = 0.25
    decay_rate: float = 0.96
    max_grad_norm: float = 1.5
    min_flow_lpm: float = 4.0
    max_flow_lpm: float = 48.0
    flux_gain: float = 0.04
    temp_gain: float = 0.03


@dataclass(frozen=True)
class LoopGradientStep:
    """Applied valve-flow gradient update for a single cooling zone."""

    zone_id: str
    step_index: int
    rule_version: str
    effective_samples: int
    raw_grad: float
    clipped_grad: float
    global_raw_norm: float
    global_clipped_norm: float
    applied_lr: float
    delta_flow_lpm: float
    recommended_flow_lpm: float
    was_clipped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "step_index": self.step_index,
            "rule_version": self.rule_version,
            "effective_samples": self.effective_samples,
            "raw_grad": self.raw_grad,
            "clipped_grad": self.clipped_grad,
            "global_raw_norm": self.global_raw_norm,
            "global_clipped_norm": self.global_clipped_norm,
            "applied_lr": self.applied_lr,
            "delta_flow_lpm": self.delta_flow_lpm,
            "recommended_flow_lpm": self.recommended_flow_lpm,
            "was_clipped": self.was_clipped,
        }


@dataclass(frozen=True)
class CoolingScheduleState:
    """Serializable snapshot of scheduler flows, step counter, and pending buffers."""

    rule_version: str
    global_step: int
    zone_flows: dict[str, float]
    pending_samples: dict[str, int]
    total_clipped_steps: int
    purged_buffer_events: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "global_step": self.global_step,
            "zone_flows": dict(sorted(self.zone_flows.items())),
            "pending_samples": dict(sorted(self.pending_samples.items())),
            "total_clipped_steps": self.total_clipped_steps,
            "purged_buffer_events": self.purged_buffer_events,
        }
