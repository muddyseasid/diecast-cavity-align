"""Exact quantized 24-digit Decimal reduction across shards, micro-batches, and retractions."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import math
from typing import Iterable, Mapping

from diecast_cavity_align.cavity_flux_norm.models import NormalizedFluxSample
from diecast_cavity_align.shot_cycle_loader.models import CavityReading, ShotFlags

from .models import (
    QuantizedZoneAccumulator,
    RetractionReceipt,
    RuleVersionMismatchError,
    ShardReductionPacket,
    ZoneThermalSummary,
)

_DEC_PREC = 56
QUANT_24 = Decimal("1e-24")
DIGEST_QUANT = Decimal("1e-18")


def quantize_fixed24(value: float) -> Decimal:
    """Quantize a float contribution to the same 24-digit fixed-point form used at ingestion."""
    return _quant24(value)


def _quant24(value: float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        return Decimal(repr(float(value))).quantize(QUANT_24, rounding=ROUND_HALF_EVEN)


def subtract_quantized_point(
    acc: QuantizedZoneAccumulator,
    q_flux: Decimal,
    q_temp_c: Decimal,
    q_flow_lpm: Decimal,
) -> QuantizedZoneAccumulator:
    """Remove one exact quantized contribution from an accumulator in its current anchor frame.

    Algebraically the exact inverse of ``_add_point``: moments are re-expressed in the
    accumulator's existing anchor, so removing a point that was the historical minimum keeps
    the anchor stable while the final mean/variance/digest still match a never-ingested run.
    """
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        new_count = acc.count - 1
        if new_count <= 0:
            return QuantizedZoneAccumulator(
                acc.zone_id, acc.rule_version, 0, Decimal(0), Decimal(0), Decimal(0),
                Decimal(0), Decimal(0), acc.retracted_count + 1,
            )
        delta = q_flux - acc.anchor_flux
        return QuantizedZoneAccumulator(
            acc.zone_id, acc.rule_version, new_count, acc.anchor_flux,
            acc.sum_delta_flux - delta, acc.sum_sq_delta_flux - delta * delta,
            acc.sum_temp_c - q_temp_c, acc.sum_flow_lpm - q_flow_lpm,
            acc.retracted_count + 1,
        )


def _shift_accumulator(acc: QuantizedZoneAccumulator, target_anchor: Decimal) -> tuple[Decimal, Decimal]:
    """Shift (sum_delta, sum_sq_delta) from acc.anchor_flux to target_anchor exactly."""
    if acc.count == 0 or acc.anchor_flux == target_anchor:
        return acc.sum_delta_flux, acc.sum_sq_delta_flux
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        d = acc.anchor_flux - target_anchor
        n_dec = Decimal(acc.count)
        new_s1 = acc.sum_delta_flux + n_dec * d
        new_s2 = acc.sum_sq_delta_flux + Decimal(2) * d * acc.sum_delta_flux + n_dec * d * d
        return new_s1, new_s2


class DieZoneReducer:
    """Order-invariant, split-invariant quantized reducer for mold cavity cooling zones."""

    def __init__(self, rule_version: str = "v1", target_flux_kw_m2: float = 185.0) -> None:
        self._rule_version = rule_version
        self._target_flux = float(target_flux_kw_m2)
        self._zones: dict[str, QuantizedZoneAccumulator] = {}

    @property
    def rule_version(self) -> str:
        return self._rule_version

    @property
    def target_flux_kw_m2(self) -> float:
        return self._target_flux

    def reset_for_rule(self, rule_version: str, target_flux_kw_m2: float) -> None:
        self._rule_version = rule_version
        self._target_flux = float(target_flux_kw_m2)
        self._zones.clear()

    def snapshot_accumulators(self) -> dict[str, QuantizedZoneAccumulator]:
        return dict(self._zones)

    def restore_accumulators(
        self,
        rule_version: str,
        target_flux_kw_m2: float,
        accumulators: dict[str, QuantizedZoneAccumulator],
    ) -> None:
        self._rule_version = rule_version
        self._target_flux = float(target_flux_kw_m2)
        self._zones = dict(accumulators)

    def _add_quantized_point(
        self, zone_id: str, qf: Decimal, qt: Decimal, qw: Decimal
    ) -> None:
        acc = self._zones.get(zone_id) or QuantizedZoneAccumulator.empty(zone_id, self._rule_version)
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            if acc.count == 0:
                updated = QuantizedZoneAccumulator(
                    zone_id, acc.rule_version, 1, qf, Decimal(0), Decimal(0), qt, qw, acc.retracted_count
                )
            else:
                anchor = acc.anchor_flux if acc.anchor_flux <= qf else qf
                s1, s2 = _shift_accumulator(acc, anchor)
                delta = qf - anchor
                updated = QuantizedZoneAccumulator(
                    zone_id,
                    acc.rule_version,
                    acc.count + 1,
                    anchor,
                    s1 + delta,
                    s2 + delta * delta,
                    acc.sum_temp_c + qt,
                    acc.sum_flow_lpm + qw,
                    acc.retracted_count,
                )
        self._zones[zone_id] = updated

    def _add_point(self, zone_id: str, flux: float, temp_c: float, flow_lpm: float) -> None:
        self._add_quantized_point(zone_id, _quant24(flux), _quant24(temp_c), _quant24(flow_lpm))

    def ingest_quantized_points(
        self, points: Iterable[tuple[str, Decimal, Decimal, Decimal]]
    ) -> dict[str, ZoneThermalSummary]:
        """Ingest already-24-digit-quantized contributions (e.g. restored from the shot ledger)."""
        for zone_id, q_flux, q_temp, q_flow in points:
            self._add_quantized_point(zone_id, q_flux, q_temp, q_flow)
        return self.summarize_all()

    def merge_accumulators(
        self, left: QuantizedZoneAccumulator, right: QuantizedZoneAccumulator
    ) -> QuantizedZoneAccumulator:
        """Associatively and commutatively combine two zone accumulators."""
        if left.zone_id != right.zone_id:
            raise ValueError(f"Zone mismatch: {left.zone_id} != {right.zone_id}")
        if left.rule_version != right.rule_version:
            raise RuleVersionMismatchError(
                f"Version mismatch for {left.zone_id}: {left.rule_version} vs {right.rule_version}"
            )
        retracted = left.retracted_count + right.retracted_count
        if left.count == 0:
            return QuantizedZoneAccumulator(
                right.zone_id, right.rule_version, right.count, right.anchor_flux,
                right.sum_delta_flux, right.sum_sq_delta_flux, right.sum_temp_c, right.sum_flow_lpm, retracted
            )
        if right.count == 0:
            return QuantizedZoneAccumulator(
                left.zone_id, left.rule_version, left.count, left.anchor_flux,
                left.sum_delta_flux, left.sum_sq_delta_flux, left.sum_temp_c, left.sum_flow_lpm, retracted
            )
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            anchor = left.anchor_flux if left.anchor_flux <= right.anchor_flux else right.anchor_flux
            l1, l2 = _shift_accumulator(left, anchor)
            r1, r2 = _shift_accumulator(right, anchor)
            return QuantizedZoneAccumulator(
                left.zone_id, left.rule_version, left.count + right.count, anchor,
                l1 + r1, l2 + r2, left.sum_temp_c + right.sum_temp_c, left.sum_flow_lpm + right.sum_flow_lpm,
                retracted,
            )

    def ingest_readings(self, readings: Iterable[CavityReading]) -> dict[str, ZoneThermalSummary]:
        for reading in readings:
            if reading.flag != ShotFlags.NORMAL:
                continue
            if not (math.isfinite(reading.flux_kw_m2) and math.isfinite(reading.mold_temp_c) and math.isfinite(reading.coolant_flow_lpm)):
                continue
            if reading.rule_version != self._rule_version:
                raise RuleVersionMismatchError(
                    f"Reading {reading.shot_id} rule_version={reading.rule_version} != {self._rule_version}"
                )
            self._add_point(reading.zone_id, reading.flux_kw_m2, reading.mold_temp_c, reading.coolant_flow_lpm)
        return self.summarize_all()

    def ingest_normalized_samples(self, samples: Iterable[NormalizedFluxSample]) -> dict[str, ZoneThermalSummary]:
        for sample in samples:
            if not sample.active_mask:
                continue
            if sample.rule_version != self._rule_version:
                raise RuleVersionMismatchError(
                    f"Sample {sample.shot_id} rule_version={sample.rule_version} != {self._rule_version}"
                )
            self._add_point(sample.zone_id, sample.raw_flux, sample.mold_temp_c, sample.coolant_flow_lpm)
        return self.summarize_all()

    def build_shard_packet(self, shard_id: str, readings: Iterable[CavityReading]) -> ShardReductionPacket:
        local = DieZoneReducer(rule_version=self._rule_version, target_flux_kw_m2=self._target_flux)
        local.ingest_readings(readings)
        return ShardReductionPacket(shard_id, self._rule_version, local.snapshot_accumulators())

    def merge_packets(self, packets: Iterable[ShardReductionPacket]) -> dict[str, ZoneThermalSummary]:
        for packet in packets:
            if packet.rule_version != self._rule_version:
                raise RuleVersionMismatchError(
                    f"Shard packet {packet.shard_id} rule_version={packet.rule_version} != {self._rule_version}"
                )
            for zone_id, incoming in packet.accumulators.items():
                existing = self._zones.get(zone_id)
                self._zones[zone_id] = incoming if existing is None else self.merge_accumulators(existing, incoming)
        return self.summarize_all()

    def merge_accumulator_map(
        self, accumulators: Mapping[str, QuantizedZoneAccumulator]
    ) -> dict[str, QuantizedZoneAccumulator]:
        """Merge a per-batch zone accumulator map into this reducer, returning the live map."""
        for zone_id, incoming in accumulators.items():
            existing = self._zones.get(zone_id)
            self._zones[zone_id] = incoming if existing is None else self.merge_accumulators(existing, incoming)
        return self._zones

    def retract_reading(self, reading: CavityReading) -> RetractionReceipt:
        acc = self._zones.get(reading.zone_id)
        if acc is None or acc.count <= 0:
            return RetractionReceipt(reading.shot_id, reading.zone_id, False, 0, 0.0, "")
        if reading.rule_version != self._rule_version:
            raise RuleVersionMismatchError(
                f"Retraction {reading.shot_id} rule_version={reading.rule_version} != {self._rule_version}"
            )
        qf, qt, qw = _quant24(reading.flux_kw_m2), _quant24(reading.mold_temp_c), _quant24(reading.coolant_flow_lpm)
        updated = subtract_quantized_point(acc, qf, qt, qw)
        self._zones[reading.zone_id] = updated
        summary = self.summarize_zone(updated)
        return RetractionReceipt(reading.shot_id, reading.zone_id, True, summary.count, summary.mean_flux, summary.digest)

    def summarize_zone(self, acc: QuantizedZoneAccumulator) -> ZoneThermalSummary:
        if acc.count <= 0:
            zero = Decimal(0)
            digest = self._zone_digest(acc.zone_id, acc.rule_version, 0, zero, zero, zero, zero)
            return ZoneThermalSummary(acc.zone_id, acc.rule_version, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, digest, acc.retracted_count)
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            n_dec = Decimal(acc.count)
            mean_delta = acc.sum_delta_flux / n_dec
            mean_flux_dec = acc.anchor_flux + mean_delta
            var_dec = max(Decimal(0), (acc.sum_sq_delta_flux / n_dec) - (mean_delta * mean_delta))
            mean_temp_dec = acc.sum_temp_c / n_dec
            mean_flow_dec = acc.sum_flow_lpm / n_dec
            mean_f, var_f = float(mean_flux_dec), float(var_dec)
            std_f = math.sqrt(var_f) if var_f > 0.0 else 0.0
            balance = (mean_f - self._target_flux) / max(abs(self._target_flux), 1.0)
            digest = self._zone_digest(acc.zone_id, acc.rule_version, acc.count, mean_flux_dec, var_dec, mean_temp_dec, mean_flow_dec)
            return ZoneThermalSummary(
                acc.zone_id, acc.rule_version, acc.count, mean_f, var_f, std_f,
                float(mean_temp_dec), float(mean_flow_dec), balance, digest, acc.retracted_count,
            )

    def summarize_all(self) -> dict[str, ZoneThermalSummary]:
        return {z: self.summarize_zone(acc) for z, acc in sorted(self._zones.items())}

    def global_state_digest(self) -> str:
        payload = {"rule_version": self._rule_version, "zones": {z: s.digest for z, s in self.summarize_all().items()}}
        return hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _zone_digest(
        zone_id: str, rule_version: str, count: int,
        mean_flux: Decimal, variance_flux: Decimal, mean_temp: Decimal, mean_flow: Decimal,
    ) -> str:
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            payload = {
                "zone_id": zone_id, "rule_version": rule_version, "count": count,
                "mean_flux": str(mean_flux.quantize(DIGEST_QUANT, rounding=ROUND_HALF_EVEN)),
                "variance_flux": str(variance_flux.quantize(DIGEST_QUANT, rounding=ROUND_HALF_EVEN)),
                "mean_temp": str(mean_temp.quantize(DIGEST_QUANT, rounding=ROUND_HALF_EVEN)),
                "mean_flow": str(mean_flow.quantize(DIGEST_QUANT, rounding=ROUND_HALF_EVEN)),
            }
        return hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()
