"""Deterministic shot cycle ingestion, causal watermark fencing, and mask isolation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from typing import Iterable, Mapping, Any

from .models import (
    CavityReading,
    CavityRole,
    LoadedShotBatch,
    ShotFlags,
    ShotLoaderConfig,
    WatermarkWindow,
)


INACTIVE_FLAGS = frozenset(
    {
        ShotFlags.DRY_CYCLE,
        ShotFlags.DIE_WASH,
        ShotFlags.WARMUP_PAD,
        ShotFlags.MISSING_SENTINEL,
    }
)


class ShotCycleLoader:
    """Loads raw die-casting cavity telemetry into canonically ordered, masked batches."""

    def __init__(self, config: ShotLoaderConfig | None = None) -> None:
        self._config = config or ShotLoaderConfig()

    @property
    def config(self) -> ShotLoaderConfig:
        return self._config

    def parse_reading(
        self,
        payload: Mapping[str, Any],
        default_rule_version: str = "v1",
    ) -> CavityReading:
        """Convert a raw dictionary payload into a typed CavityReading."""
        role_raw = str(payload.get("cavity_role", CavityRole.FIXED_HALF.value))
        try:
            role = CavityRole(role_raw)
        except ValueError:
            role = CavityRole.FIXED_HALF

        flag_raw = str(payload.get("flag", ShotFlags.NORMAL.value))
        try:
            flag = ShotFlags(flag_raw)
        except ValueError:
            flag = ShotFlags.MISSING_SENTINEL

        return CavityReading(
            shot_id=str(payload["shot_id"]),
            event_ts_ms=int(payload["event_ts_ms"]),
            ingest_ts_ms=int(payload.get("ingest_ts_ms", payload["event_ts_ms"])),
            shard_id=str(payload.get("shard_id", "shard-0")),
            zone_id=str(payload["zone_id"]),
            channel_id=str(payload.get("channel_id", "tc-01")),
            cavity_role=role,
            flux_kw_m2=float(payload["flux_kw_m2"]),
            mold_temp_c=float(payload["mold_temp_c"]),
            coolant_flow_lpm=float(payload["coolant_flow_lpm"]),
            flag=flag,
            rule_version=str(payload.get("rule_version", default_rule_version)),
        )

    def is_masked_reading(self, reading: CavityReading) -> bool:
        """Identify dry cycles, die washes, padding slots, non-finite values, and sentinels."""
        if reading.flag in INACTIVE_FLAGS:
            return True
        numeric_fields = (
            reading.flux_kw_m2,
            reading.mold_temp_c,
            reading.coolant_flow_lpm,
        )
        for val in numeric_fields:
            if not math.isfinite(val):
                return True
            if val <= self._config.sentinel_low or val >= self._config.sentinel_high:
                return True
        if not (self._config.min_valid_flux <= reading.flux_kw_m2 <= self._config.max_valid_flux):
            return True
        if not (self._config.min_valid_temp_c <= reading.mold_temp_c <= self._config.max_valid_temp_c):
            return True
        if not (
            self._config.min_valid_flow_lpm
            <= reading.coolant_flow_lpm
            <= self._config.max_valid_flow_lpm
        ):
            return True
        return False

    def load_batch(
        self,
        readings: Iterable[CavityReading | Mapping[str, Any]],
        window: WatermarkWindow,
        batch_key: str,
        enforce_horizon: bool = False,
    ) -> LoadedShotBatch:
        """Partition, deduplicate, watermark-fence, mask, and canonically sort a shot batch."""
        parsed: list[CavityReading] = []
        for item in readings:
            if isinstance(item, CavityReading):
                tagged = replace(item, rule_version=window.active_rule_version)
                parsed.append(tagged)
            else:
                parsed.append(
                    self.parse_reading(item, default_rule_version=window.active_rule_version)
                )

        # Canonical pre-sort guarantees deterministic duplicate resolution regardless of arrival order
        parsed.sort(key=lambda r: (r.canonical_key(), r.ingest_ts_ms))

        accepted: list[CavityReading] = []
        masked_out: list[CavityReading] = []
        future_fenced: list[CavityReading] = []
        stale_expired: list[CavityReading] = []
        seen_keys: set[tuple[str, str, str]] = set()
        duplicate_dropped = 0

        for reading in parsed:
            dedup_key = (reading.shot_id, reading.zone_id, reading.channel_id)
            if dedup_key in seen_keys:
                duplicate_dropped += 1
                continue
            seen_keys.add(dedup_key)

            if not window.allows_timestamp(reading.event_ts_ms):
                future_fenced.append(reading)
                continue

            if enforce_horizon and window.is_too_old(reading.event_ts_ms):
                stale_expired.append(reading)
                continue

            if self.is_masked_reading(reading):
                masked_out.append(reading)
                continue

            accepted.append(reading)

        accepted.sort(key=lambda r: r.canonical_key())
        masked_out.sort(key=lambda r: r.canonical_key())
        future_fenced.sort(key=lambda r: r.canonical_key())
        stale_expired.sort(key=lambda r: r.canonical_key())

        digest = self.compute_batch_digest(accepted, window.active_rule_version)
        return LoadedShotBatch(
            batch_key=batch_key,
            rule_version=window.active_rule_version,
            watermark_ts_ms=window.watermark_ts_ms,
            accepted=tuple(accepted),
            masked_out=tuple(masked_out),
            future_fenced=tuple(future_fenced),
            stale_expired=tuple(stale_expired),
            duplicate_dropped=duplicate_dropped,
            batch_digest=digest,
        )

    def split_by_shard(
        self,
        readings: Iterable[CavityReading],
    ) -> dict[str, tuple[CavityReading, ...]]:
        """Group readings by shard_id in canonical order for multi-shard replay."""
        buckets: dict[str, list[CavityReading]] = {}
        for reading in readings:
            buckets.setdefault(reading.shard_id, []).append(reading)
        return {
            shard_id: tuple(sorted(items, key=lambda r: r.canonical_key()))
            for shard_id, items in sorted(buckets.items())
        }

    def slice_micro_batches(
        self,
        readings: Iterable[CavityReading],
        chunk_sizes: Iterable[int],
    ) -> list[tuple[CavityReading, ...]]:
        """Partition a reading sequence into uneven micro-batches using cyclic chunk sizes."""
        items = list(readings)
        sizes = [s for s in chunk_sizes if s > 0] or [1]
        batches: list[tuple[CavityReading, ...]] = []
        idx = 0
        step = 0
        while idx < len(items):
            size = sizes[step % len(sizes)]
            batches.append(tuple(items[idx : idx + size]))
            idx += size
            step += 1
        return batches

    @staticmethod
    def compute_batch_digest(
        accepted: Iterable[CavityReading],
        rule_version: str,
    ) -> str:
        """Compute deterministic SHA-256 digest over accepted active readings."""
        canonical_rows = [
            [
                r.event_ts_ms,
                r.shot_id,
                r.zone_id,
                r.channel_id,
                f"{r.flux_kw_m2:.12g}",
                f"{r.mold_temp_c:.12g}",
                f"{r.coolant_flow_lpm:.12g}",
            ]
            for r in sorted(accepted, key=lambda item: item.canonical_key())
        ]
        encoded = json.dumps(
            {"rule_version": rule_version, "rows": canonical_rows},
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
