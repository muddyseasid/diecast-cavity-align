"""Overflow/underflow-safe cold-shut risk weighting and outlier channel isolation."""

from __future__ import annotations

import math
from typing import Mapping

from diecast_cavity_align.die_zone_reducer.models import ZoneThermalSummary

from .models import (
    DriftGateConfig,
    GateAction,
    GateDecisionReport,
    ZoneRiskStatus,
    ZoneRiskVerdict,
)


def stable_sigmoid(logit: float) -> float:
    """Piecewise numerically stable logistic probability preventing exp overflow/underflow."""
    if not math.isfinite(logit):
        return 1.0 if logit > 0 else 0.0
    if logit >= 0.0:
        if logit > 700.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-logit))
    if logit < -700.0:
        return 0.0
    e = math.exp(logit)
    return e / (1.0 + e)


def stable_softmax_weights(logits: Mapping[str, float]) -> dict[str, float]:
    """Compute shifted-max normalized weights immune to extreme positive or negative logits."""
    if not logits:
        return {}
    keys = sorted(logits)
    finite_vals = [logits[k] for k in keys if math.isfinite(logits[k])]
    if not finite_vals:
        uniform = 1.0 / len(keys)
        return {k: uniform for k in keys}

    max_logit = max(finite_vals)
    shifted_exps: dict[str, float] = {}
    denom = 0.0
    for key in keys:
        val = logits[key]
        if not math.isfinite(val):
            shifted_exps[key] = 0.0
            continue
        diff = val - max_logit
        # Underflow below -745 safely maps to 0.0 while at least one entry has diff == 0 -> exp(0) == 1.0
        w = 0.0 if diff < -745.0 else math.exp(diff)
        shifted_exps[key] = w
        denom += w

    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(keys)
        return {k: uniform for k in keys}
    return {key: shifted_exps[key] / denom for key in keys}


class ColdShutDriftGate:
    """Evaluates zone thermal summaries for cold-shut risk, extreme drift, and outlier isolation."""

    def __init__(self, config: DriftGateConfig | None = None) -> None:
        self._config = config or DriftGateConfig()

    @property
    def config(self) -> DriftGateConfig:
        return self._config

    def with_rule(
        self,
        rule_version: str,
        target_flux_kw_m2: float,
        target_temp_c: float,
        drift_sigma_limit: float,
    ) -> ColdShutDriftGate:
        """Create a gate instance aligned with a newly activated calibration rule."""
        return ColdShutDriftGate(
            DriftGateConfig(
                rule_version=rule_version,
                target_flux_kw_m2=float(target_flux_kw_m2),
                target_temp_c=float(target_temp_c),
                drift_sigma_limit=float(drift_sigma_limit),
                watch_prob_threshold=self._config.watch_prob_threshold,
                alert_prob_threshold=self._config.alert_prob_threshold,
                extreme_flux_dev_kw_m2=self._config.extreme_flux_dev_kw_m2,
                flux_logit_scale=self._config.flux_logit_scale,
                temp_logit_scale=self._config.temp_logit_scale,
                instability_logit_scale=self._config.instability_logit_scale,
            )
        )

    def compute_risk_logit(self, summary: ZoneThermalSummary) -> float:
        """Calculate cold-shut risk logit from thermal flux deficit, cold mold temp, and instability."""
        flux_deficit = self._config.target_flux_kw_m2 - summary.mean_flux
        temp_deficit = self._config.target_temp_c - summary.mean_temp_c
        return (
            self._config.flux_logit_scale * flux_deficit
            + self._config.temp_logit_scale * temp_deficit
            + self._config.instability_logit_scale * summary.std_flux
        )

    def _compute_cross_zone_drift(
        self,
        active_summaries: Mapping[str, ZoneThermalSummary],
    ) -> dict[str, float]:
        """Compute robust median/MAD-based cross-zone thermal drift sigma for each active zone."""
        if not active_summaries:
            return {}
        if len(active_summaries) == 1:
            only_z = next(iter(active_summaries))
            s = active_summaries[only_z]
            scale = max(s.std_flux, 15.0)
            return {only_z: abs(s.mean_flux - self._config.target_flux_kw_m2) / scale}

        fluxes = sorted(s.mean_flux for s in active_summaries.values())
        mid = len(fluxes) // 2
        median_flux = (
            fluxes[mid] if len(fluxes) % 2 == 1 else 0.5 * (fluxes[mid - 1] + fluxes[mid])
        )
        abs_devs = sorted(abs(f - median_flux) for f in fluxes)
        mad = abs_devs[mid] if len(abs_devs) % 2 == 1 else 0.5 * (abs_devs[mid - 1] + abs_devs[mid])
        robust_scale = max(1.4826 * mad, 8.0)

        return {
            z: abs(s.mean_flux - median_flux) / robust_scale
            for z, s in active_summaries.items()
        }

    def evaluate_zones(
        self,
        zone_summaries: Mapping[str, ZoneThermalSummary],
        override_logits: Mapping[str, float] | None = None,
    ) -> GateDecisionReport:
        """Score all zones, compute overflow-safe risk weights, and isolate drifting outlier zones."""
        active_summaries = {
            z: s for z, s in sorted(zone_summaries.items()) if s.count > 0
        }
        drift_sigmas = self._compute_cross_zone_drift(active_summaries)

        raw_logits: dict[str, float] = {}
        isolated_set: set[str] = set()
        for zone_id, summary in active_summaries.items():
            logit = (
                float(override_logits[zone_id])
                if override_logits and zone_id in override_logits
                else self.compute_risk_logit(summary)
            )
            raw_logits[zone_id] = logit
            flux_dev = abs(summary.mean_flux - self._config.target_flux_kw_m2)
            if (
                drift_sigmas.get(zone_id, 0.0) > self._config.drift_sigma_limit
                or flux_dev > self._config.extreme_flux_dev_kw_m2
            ):
                isolated_set.add(zone_id)

        # Outlier channels are isolated before normalizing weights across healthy active zones
        participating_logits = {
            z: raw_logits[z] for z in sorted(active_summaries) if z not in isolated_set
        }
        if not participating_logits and active_summaries:
            # All zones drifted simultaneously; still produce finite normalized weights for triage
            weights = stable_softmax_weights(raw_logits)
        else:
            weights = stable_softmax_weights(participating_logits)

        verdicts: dict[str, ZoneRiskVerdict] = {}
        alert_zones: list[str] = []
        watch_zones: list[str] = []
        weighted_risk_acc = 0.0
        max_prob = 0.0

        for zone_id in sorted(zone_summaries):
            summary = zone_summaries[zone_id]
            if summary.count <= 0:
                verdicts[zone_id] = ZoneRiskVerdict(
                    zone_id=zone_id,
                    rule_version=self._config.rule_version,
                    sample_count=0,
                    raw_risk_logit=0.0,
                    attention_weight=0.0,
                    coldshut_prob=0.0,
                    drift_sigma=0.0,
                    status=ZoneRiskStatus.EMPTY,
                    reason="No active shots in zone",
                )
                continue

            logit = raw_logits[zone_id]
            prob = stable_sigmoid(logit)
            drift_s = drift_sigmas.get(zone_id, 0.0)
            weight = weights.get(zone_id, 0.0)

            if zone_id in isolated_set:
                status = ZoneRiskStatus.ISOLATED_OUTLIER
                reason = f"Thermal drift {drift_s:.2f} sigma exceeded limit {self._config.drift_sigma_limit:.2f}"
            elif prob >= self._config.alert_prob_threshold:
                status = ZoneRiskStatus.COLDSHUT_ALERT
                reason = f"Cold-shut risk probability {prob:.3f} >= {self._config.alert_prob_threshold:.2f}"
                alert_zones.append(zone_id)
            elif prob >= self._config.watch_prob_threshold:
                status = ZoneRiskStatus.WATCH
                reason = f"Elevated cooling imbalance probability {prob:.3f}"
                watch_zones.append(zone_id)
            else:
                status = ZoneRiskStatus.NOMINAL
                reason = "Within nominal cavity thermal envelope"

            if zone_id not in isolated_set:
                weighted_risk_acc += weight * prob
                if prob > max_prob:
                    max_prob = prob
            elif not participating_logits:
                weighted_risk_acc += weight * prob
                if prob > max_prob:
                    max_prob = prob

            verdicts[zone_id] = ZoneRiskVerdict(
                zone_id=zone_id,
                rule_version=self._config.rule_version,
                sample_count=summary.count,
                raw_risk_logit=logit,
                attention_weight=weight,
                coldshut_prob=prob,
                drift_sigma=drift_s,
                status=status,
                reason=reason,
            )

        if alert_zones:
            overall_action = GateAction.HOLD_INSPECT_COLDSHUT
        elif isolated_set:
            overall_action = GateAction.ISOLATE_SENSOR_CHANNEL
        elif watch_zones:
            overall_action = GateAction.ADJUST_COOLING
        else:
            overall_action = GateAction.CONTINUE_CYCLE

        return GateDecisionReport(
            rule_version=self._config.rule_version,
            active_zone_count=len(active_summaries),
            isolated_zones=tuple(sorted(isolated_set)),
            alert_zones=tuple(sorted(alert_zones)),
            watch_zones=tuple(sorted(watch_zones)),
            total_weight_sum=sum(weights.values()),
            max_risk_prob=max_prob,
            weighted_mean_risk=weighted_risk_acc,
            overall_action=overall_action,
            verdicts=verdicts,
        )
