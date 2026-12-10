"""Unit tests for die_zone_reducer exact quantized Decimal reduction and retraction."""

from __future__ import annotations

import random
import unittest

from diecast_cavity_align.die_zone_reducer import (
    DieZoneReducer,
    QuantizedZoneAccumulator,
    RuleVersionMismatchError,
)
from diecast_cavity_align.shot_cycle_loader import CavityReading, CavityRole, ShotFlags


def _make_shots(n: int, offset: float = 0.0, rule_version: str = "v1") -> list[CavityReading]:
    rng = random.Random(2026)
    zones = ("zone-fixed", "zone-moving", "zone-slide")
    shards = ("shard-0", "shard-1", "shard-2")
    out: list[CavityReading] = []
    for i in range(n):
        out.append(
            CavityReading(
                shot_id=f"shot-{i:04d}",
                event_ts_ms=1_700_000_000_000 + i * 100,
                ingest_ts_ms=1_700_000_000_050 + i * 100,
                shard_id=shards[i % len(shards)],
                zone_id=zones[i % len(zones)],
                channel_id="tc-01",
                cavity_role=CavityRole.FIXED_HALF,
                flux_kw_m2=offset + 185.0 + rng.uniform(-7.5, 7.5),
                mold_temp_c=235.0 + rng.uniform(-5.0, 5.0),
                coolant_flow_lpm=18.5 + rng.uniform(-2.0, 2.0),
                flag=ShotFlags.NORMAL,
                rule_version=rule_version,
            )
        )
    return out


class TestDieZoneReducer(unittest.TestCase):
    def test_single_micro_full_shuffled_shard_exact_parity(self) -> None:
        shots = _make_shots(48, offset=1e7)

        full_red = DieZoneReducer(rule_version="v1", target_flux_kw_m2=185.0)
        full_sum = full_red.ingest_readings(shots)
        full_digest = full_red.global_state_digest()

        single_red = DieZoneReducer(rule_version="v1", target_flux_kw_m2=185.0)
        for s in shots:
            single_red.ingest_readings([s])

        micro_red = DieZoneReducer(rule_version="v1", target_flux_kw_m2=185.0)
        idx = 0
        for size in (3, 7, 11, 5, 9, 13):
            micro_red.ingest_readings(shots[idx : idx + size])
            idx += size

        shuffled = list(shots)
        random.Random(77).shuffle(shuffled)
        shuf_red = DieZoneReducer(rule_version="v1", target_flux_kw_m2=185.0)
        shuf_red.ingest_readings(shuffled)

        shard_red = DieZoneReducer(rule_version="v1", target_flux_kw_m2=185.0)
        by_shard: dict[str, list[CavityReading]] = {}
        for s in shuffled:
            by_shard.setdefault(s.shard_id, []).append(s)
        packets = [shard_red.build_shard_packet(sid, items) for sid, items in by_shard.items()]
        shard_red.merge_packets(packets)

        for candidate in (single_red, micro_red, shuf_red, shard_red):
            self.assertEqual(candidate.global_state_digest(), full_digest)
            cand_sum = candidate.summarize_all()
            for zone_id, ref in full_sum.items():
                got = cand_sum[zone_id]
                self.assertEqual(got.count, ref.count)
                self.assertLessEqual(abs(got.mean_flux - ref.mean_flux), 1e-12)
                self.assertLessEqual(abs(got.variance_flux - ref.variance_flux), 1e-12)
                self.assertLessEqual(abs(got.mean_temp_c - ref.mean_temp_c), 1e-12)

    def test_late_retraction_restores_exact_clean_state_including_min_anchor(self) -> None:
        clean = _make_shots(18, offset=5000.0)
        # Choose a shot strictly smaller than all others to exercise anchor stability on retraction
        extra = CavityReading(
            shot_id="shot-min-outlier",
            event_ts_ms=1_700_000_999_000,
            ingest_ts_ms=1_700_000_999_020,
            shard_id="shard-late",
            zone_id="zone-fixed",
            channel_id="tc-99",
            cavity_role=CavityRole.FIXED_HALF,
            flux_kw_m2=120.0,
            mold_temp_c=195.0,
            coolant_flow_lpm=12.0,
            flag=ShotFlags.NORMAL,
            rule_version="v1",
        )
        ref = DieZoneReducer(rule_version="v1")
        ref.ingest_readings(clean)

        mut = DieZoneReducer(rule_version="v1")
        mut.ingest_readings(clean + [extra])
        receipt = mut.retract_reading(extra)

        self.assertTrue(receipt.applied)
        self.assertEqual(mut.global_state_digest(), ref.global_state_digest())
        self.assertLessEqual(
            abs(mut.summarize_all()["zone-fixed"].variance_flux - ref.summarize_all()["zone-fixed"].variance_flux),
            1e-12,
        )

    def test_retract_last_item_resets_zone_to_empty(self) -> None:
        only = _make_shots(1)[0]
        red = DieZoneReducer(rule_version="v1")
        red.ingest_readings([only])
        receipt = red.retract_reading(only)
        self.assertTrue(receipt.applied)
        self.assertEqual(receipt.remaining_count, 0)
        self.assertEqual(red.summarize_all()[only.zone_id].mean_flux, 0.0)

    def test_merge_rejects_mismatched_rule_version_packets(self) -> None:
        shots_v2 = _make_shots(6, rule_version="v2")
        red_v1 = DieZoneReducer(rule_version="v1")
        red_v2 = DieZoneReducer(rule_version="v2")
        packet_v2 = red_v2.build_shard_packet("shard-0", shots_v2)

        with self.assertRaises(RuleVersionMismatchError):
            red_v1.merge_packets([packet_v2])

    def test_ingest_ignores_non_normal_flags(self) -> None:
        normal = _make_shots(3)
        pad = CavityReading(
            shot_id="shot-pad",
            event_ts_ms=1_700_000_005_000,
            ingest_ts_ms=1_700_000_005_010,
            shard_id="shard-0",
            zone_id="zone-fixed",
            channel_id="tc-01",
            cavity_role=CavityRole.FIXED_HALF,
            flux_kw_m2=9999.0,
            mold_temp_c=800.0,
            coolant_flow_lpm=50.0,
            flag=ShotFlags.DRY_CYCLE,
            rule_version="v1",
        )
        r_clean = DieZoneReducer("v1")
        r_clean.ingest_readings(normal)
        r_mixed = DieZoneReducer("v1")
        r_mixed.ingest_readings(normal + [pad])
        self.assertEqual(r_clean.global_state_digest(), r_mixed.global_state_digest())

    def test_accumulator_roundtrip_serialization_preserves_exact_digest(self) -> None:
        shots = _make_shots(12)
        red = DieZoneReducer("v1")
        red.ingest_readings(shots)
        snap = red.snapshot_accumulators()
        restored_map = {z: QuantizedZoneAccumulator.from_dict(acc.to_dict()) for z, acc in snap.items()}

        red2 = DieZoneReducer("v1")
        red2.restore_accumulators("v1", 185.0, restored_map)
        self.assertEqual(red.global_state_digest(), red2.global_state_digest())

    def test_reset_for_rule_clears_stale_accumulators(self) -> None:
        red = DieZoneReducer("v1")
        red.ingest_readings(_make_shots(6))
        self.assertGreater(len(red.summarize_all()), 0)
        red.reset_for_rule("v2", 192.0)
        self.assertEqual(red.rule_version, "v2")
        self.assertEqual(len(red.summarize_all()), 0)


if __name__ == "__main__":
    unittest.main()
