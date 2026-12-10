"""High-baseline thermal flux centering, variance guard, and mask-safe scaling."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable

from diecast_cavity_align.shot_cycle_loader.models import CavityReading, ShotFlags

from .models import (
    FluxNormConfig,
    FluxNormResult,
    NormalizedFluxSample,
    ZoneFluxProfile,
)

_HIGH_PREC = 34


def _to_dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


class CavityFluxNormalizer:
    """Computes cancellation-safe zone flux statistics and bounded standardized scores."""

    def __init__(self, config: FluxNormConfig | None = None) -> None:
        self._config = config or FluxNormConfig()

    @property
    def config(self) -> FluxNormConfig:
        return self._config

    def with_rule(self, rule_version: str, max_z_clip: float) -> CavityFluxNormalizer:
        """Return a new normalizer bound to an updated calibration rule version."""
        return CavityFluxNormalizer(
            FluxNormConfig(
                rule_version=rule_version,
                variance_eps=self._config.variance_eps,
                max_z_clip=float(max_z_clip),
            )
        )

    def build_zone_profile(
        self,
        zone_id: str,
        active_readings: Iterable[CavityReading],
    ) -> ZoneFluxProfile:
        """Compute shifted-anchor mean and population variance without catastrophic cancellation."""
        ordered = sorted(
            (r for r in active_readings if r.flag == ShotFlags.NORMAL and math.isfinite(r.flux_kw_m2)),
            key=lambda item: item.canonical_key(),
        )
        n = len(ordered)
        if n == 0:
            return ZoneFluxProfile(
                zone_id=zone_id,
                active_count=0,
                anchor_flux=0.0,
                mean_flux=0.0,
                variance_flux=0.0,
                std_flux=0.0,
                is_zero_variance=True,
                is_empty_zone=True,
                rule_version=self._config.rule_version,
            )

        with localcontext() as ctx:
            ctx.prec = _HIGH_PREC
            dec_values = [_to_dec(r.flux_kw_m2) for r in ordered]
            anchor = min(dec_values)
            deltas = [v - anchor for v in dec_values]
            n_dec = Decimal(n)
            mean_delta = sum(deltas, Decimal(0)) / n_dec
            mean_val = anchor + mean_delta
            sq_residuals = [(d - mean_delta) * (d - mean_delta) for d in deltas]
            variance_dec = sum(sq_residuals, Decimal(0)) / n_dec
            if variance_dec < Decimal(0):
                variance_dec = Decimal(0)

            variance_f = float(variance_dec)
            is_zero_var = variance_f <= self._config.variance_eps
            std_f = 0.0 if is_zero_var else math.sqrt(variance_f)
            return ZoneFluxProfile(
                zone_id=zone_id,
                active_count=n,
                anchor_flux=float(anchor),
                mean_flux=float(mean_val),
                variance_flux=0.0 if is_zero_var else variance_f,
                std_flux=std_f,
                is_zero_variance=is_zero_var,
                is_empty_zone=False,
                rule_version=self._config.rule_version,
            )

    def normalize_batch(
        self,
        readings: Iterable[CavityReading],
        expected_zones: Iterable[str] = (),
        masked_readings: Iterable[CavityReading] = (),
    ) -> FluxNormResult:
        """Normalize active readings per mold zone while keeping masked/empty zones isolated."""
        active_by_zone: dict[str, list[CavityReading]] = {z: [] for z in expected_zones}
        all_active: list[CavityReading] = []

        for reading in readings:
            if reading.flag != ShotFlags.NORMAL or not math.isfinite(reading.flux_kw_m2):
                continue
            active_by_zone.setdefault(reading.zone_id, []).append(reading)
            all_active.append(reading)

        masked_list = sorted(masked_readings, key=lambda item: item.canonical_key())
        for masked in masked_list:
            active_by_zone.setdefault(masked.zone_id, [])

        profiles: dict[str, ZoneFluxProfile] = {}
        empty_zones: list[str] = []
        zero_var_zones: list[str] = []

        for zone_id in sorted(active_by_zone):
            profile = self.build_zone_profile(zone_id, active_by_zone[zone_id])
            profiles[zone_id] = profile
            if profile.is_empty_zone:
                empty_zones.append(zone_id)
            elif profile.is_zero_variance:
                zero_var_zones.append(zone_id)

        samples: list[NormalizedFluxSample] = []
        clipped_count = 0
        clip_bound = abs(self._config.max_z_clip)

        with localcontext() as ctx:
            ctx.prec = _HIGH_PREC
            for reading in sorted(all_active, key=lambda item: item.canonical_key()):
                profile = profiles[reading.zone_id]
                centered_dec = _to_dec(reading.flux_kw_m2) - _to_dec(profile.mean_flux)
                centered_f = float(centered_dec)
                if profile.is_empty_zone or profile.is_zero_variance or profile.std_flux <= 0.0:
                    z_score = 0.0
                else:
                    raw_z = centered_f / profile.std_flux
                    if raw_z > clip_bound:
                        z_score = clip_bound
                        clipped_count += 1
                    elif raw_z < -clip_bound:
                        z_score = -clip_bound
                        clipped_count += 1
                    else:
                        z_score = raw_z

                samples.append(
                    NormalizedFluxSample(
                        shot_id=reading.shot_id,
                        zone_id=reading.zone_id,
                        channel_id=reading.channel_id,
                        shard_id=reading.shard_id,
                        event_ts_ms=reading.event_ts_ms,
                        raw_flux=reading.flux_kw_m2,
                        centered_flux=centered_f,
                        z_score=z_score,
                        mold_temp_c=reading.mold_temp_c,
                        coolant_flow_lpm=reading.coolant_flow_lpm,
                        active_mask=True,
                        rule_version=self._config.rule_version,
                    )
                )

        # Emit explicit zero-contribution entries for masked readings when supplied
        for masked in masked_list:
            samples.append(
                NormalizedFluxSample(
                    shot_id=masked.shot_id,
                    zone_id=masked.zone_id,
                    channel_id=masked.channel_id,
                    shard_id=masked.shard_id,
                    event_ts_ms=masked.event_ts_ms,
                    raw_flux=0.0 if not math.isfinite(masked.flux_kw_m2) else masked.flux_kw_m2,
                    centered_flux=0.0,
                    z_score=0.0,
                    mold_temp_c=0.0 if not math.isfinite(masked.mold_temp_c) else masked.mold_temp_c,
                    coolant_flow_lpm=0.0
                    if not math.isfinite(masked.coolant_flow_lpm)
                    else masked.coolant_flow_lpm,
                    active_mask=False,
                    rule_version=self._config.rule_version,
                )
            )

        samples.sort(key=lambda item: item.canonical_key())
        return FluxNormResult(
            rule_version=self._config.rule_version,
            profiles=profiles,
            samples=tuple(samples),
            clipped_count=clipped_count,
            empty_zones=tuple(sorted(empty_zones)),
            zero_var_zones=tuple(sorted(zero_var_zones)),
        )
