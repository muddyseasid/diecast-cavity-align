"""Unit tests for shot_cycle_loader ingestion, watermarking, masking, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from diecast_cavity_align.shot_cycle_loader import (
    CavityReading,
    CavityRole,
    ShotCycleLoader,
    ShotFlags,
    WatermarkWindow,
)


def _mk_reading(
    shot_id: str,
    event_ts_ms: int,
    *,
    zone_id: str = "zone-fixed-gate",
    channel_id: str = "tc-01",
    shard_id: str = "shard-a",
    flux: float = 186.0,
    temp: float = 236.0,
    flow: float = 19.0,
    flag: ShotFlags = ShotFlags.NORMAL,
) -> CavityReading:
    return CavityReading(
        shot_id=shot_id,
        event_ts_ms=event_ts_ms,
        ingest_ts_ms=event_ts_ms + 10,
        shard_id=shard_id,
        zone_id=zone_id,
        channel_id=channel_id,
        cavity_role=CavityRole.GATE_RUNNER,
        flux_kw_m2=flux,
        mold_temp_c=temp,
        coolant_flow_lpm=flow,
        flag=flag,
    )


class TestShotCycleLoader(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = ShotCycleLoader()

    def test_canonical_ordering_invariant_under_shuffled_arrival(self) -> None:
        r1 = _mk_reading("s-001", 1000, shard_id="shard-b")
        r2 = _mk_reading("s-002", 1200, shard_id="shard-a")
        r3 = _mk_reading("s-003", 1100, shard_id="shard-c")
        window = WatermarkWindow(watermark_ts_ms=2000, active_rule_version="v1")

        b_forward = self.loader.load_batch([r1, r2, r3], window, "b-fwd")
        b_reverse = self.loader.load_batch([r2, r3, r1], window, "b-rev")

        self.assertEqual([r.shot_id for r in b_forward.accepted], ["s-001", "s-003", "s-002"])
        self.assertEqual(b_forward.accepted, b_reverse.accepted)
        self.assertEqual(b_forward.batch_digest, b_reverse.batch_digest)

    def test_causal_watermark_fences_future_shots(self) -> None:
        past = _mk_reading("s-past", 1000, flux=185.0)
        boundary = _mk_reading("s-eq", 1500, flux=186.0)
        future = _mk_reading("s-future", 1501, flux=450.0)
        window = WatermarkWindow(watermark_ts_ms=1500, active_rule_version="v1")

        loaded = self.loader.load_batch([future, past, boundary], window, "b-wm")
        self.assertEqual([r.shot_id for r in loaded.accepted], ["s-past", "s-eq"])
        self.assertEqual([r.shot_id for r in loaded.future_fenced], ["s-future"])

    def test_padding_and_sentinel_mask_zero_contribution(self) -> None:
        clean = [
            _mk_reading("s-1", 1000, flux=184.0),
            _mk_reading("s-2", 1100, flux=188.0),
        ]
        padded = clean + [
            _mk_reading("s-dry", 1020, flux=0.0, flag=ShotFlags.DRY_CYCLE),
            _mk_reading("s-wash", 1040, flux=310.0, flag=ShotFlags.DIE_WASH),
            _mk_reading("s-pad", 1060, flux=99.0, flag=ShotFlags.WARMUP_PAD),
            _mk_reading("s-sent", 1080, flux=-999.0, flag=ShotFlags.NORMAL),
            _mk_reading("s-nan", 1090, flux=math.nan, flag=ShotFlags.NORMAL),
        ]
        window = WatermarkWindow(watermark_ts_ms=2000, active_rule_version="v1")

        b_clean = self.loader.load_batch(clean, window, "b-clean")
        b_padded = self.loader.load_batch(padded, window, "b-padded")

        self.assertEqual(b_padded.effective_count, 2)
        self.assertEqual(len(b_padded.masked_out), 5)
        self.assertEqual(b_clean.accepted, b_padded.accepted)
        self.assertEqual(b_clean.batch_digest, b_padded.batch_digest)

    def test_duplicate_shot_channel_key_dropped_deterministically(self) -> None:
        first = _mk_reading("s-dup", 1000, shard_id="shard-a", flux=185.0)
        dup = _mk_reading("s-dup", 1000, shard_id="shard-b", flux=199.0)
        window = WatermarkWindow(watermark_ts_ms=2000, active_rule_version="v1")

        res_ab = self.loader.load_batch([first, dup], window, "dup-1")
        res_ba = self.loader.load_batch([dup, first], window, "dup-2")

        self.assertEqual(res_ab.effective_count, 1)
        self.assertEqual(res_ab.duplicate_dropped, 1)
        self.assertEqual(res_ab.accepted[0].shard_id, "shard-a")
        self.assertEqual(res_ab.batch_digest, res_ba.batch_digest)

    def test_horizon_enforcement_quarantines_stale_shots(self) -> None:
        stale = _mk_reading("s-old", 1000)
        fresh = _mk_reading("s-new", 70_000)
        window = WatermarkWindow(watermark_ts_ms=70_000, horizon_ms=10_000, active_rule_version="v1")

        loaded = self.loader.load_batch([stale, fresh], window, "b-hor", enforce_horizon=True)
        self.assertEqual([r.shot_id for r in loaded.accepted], ["s-new"])
        self.assertEqual([r.shot_id for r in loaded.stale_expired], ["s-old"])

    def test_parse_dict_payload_and_rule_version_tagging(self) -> None:
        raw_dict = {
            "shot_id": "s-raw",
            "event_ts_ms": 5000,
            "zone_id": "zone-moving-core",
            "channel_id": "tc-02",
            "cavity_role": "moving_half",
            "flux_kw_m2": 182.5,
            "mold_temp_c": 231.0,
            "coolant_flow_lpm": 17.5,
        }
        window = WatermarkWindow(watermark_ts_ms=6000, active_rule_version="v3")
        loaded = self.loader.load_batch([raw_dict], window, "b-dict")
        self.assertEqual(loaded.effective_count, 1)
        self.assertEqual(loaded.accepted[0].rule_version, "v3")
        self.assertEqual(loaded.accepted[0].cavity_role, CavityRole.MOVING_HALF)

    def test_split_by_shard_and_uneven_micro_batch_slicing(self) -> None:
        items = [_mk_reading(f"s-{i}", 1000 + i * 10, shard_id=f"shard-{i % 3}") for i in range(10)]
        shards = self.loader.split_by_shard(items)
        self.assertEqual(sorted(shards.keys()), ["shard-0", "shard-1", "shard-2"])
        self.assertEqual(sum(len(v) for v in shards.values()), 10)

        chunks = self.loader.slice_micro_batches(items, (3, 4, 2))
        self.assertEqual([len(c) for c in chunks], [3, 4, 2, 1])


if __name__ == "__main__":
    unittest.main()
