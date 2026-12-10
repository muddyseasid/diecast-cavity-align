"""Unit tests for cavity_flux_norm high-baseline centering, zero-variance, and mask guards."""

from __future__ import annotations

import math
import unittest

from diecast_cavity_align.cavity_flux_norm import CavityFluxNormalizer, FluxNormConfig
from diecast_cavity_align.shot_cycle_loader import CavityReading, CavityRole, ShotFlags


def _reading(
    shot_id: str,
    zone_id: str,
    flux: float,
    *,
    ts: int = 1000,
    flag: ShotFlags = ShotFlags.NORMAL,
) -> CavityReading:
    return CavityReading(
        shot_id=shot_id,
        event_ts_ms=ts,
        ingest_ts_ms=ts + 5,
        shard_id="shard-a",
        zone_id=zone_id,
        channel_id="tc-01",
        cavity_role=CavityRole.FIXED_HALF,
        flux_kw_m2=flux,
        mold_temp_c=235.0,
        coolant_flow_lpm=18.0,
        flag=flag,
    )


class TestCavityFluxNormalizer(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = CavityFluxNormalizer(FluxNormConfig(rule_version="v1", max_z_clip=4.0))

    def test_high_baseline_offset_catastrophic_cancellation_guard(self) -> None:
        offset = 1e9
        deltas = (-2.0, -1.0, 0.0, 1.0, 2.0)
        readings = [
            _reading(f"s-{i}", "zone-high", offset + d, ts=1000 + i)
            for i, d in enumerate(deltas)
        ]
        result = self.norm.normalize_batch(readings)
        profile = result.profiles["zone-high"]

        self.assertAlmostEqual(profile.mean_flux, offset, places=9)
        self.assertAlmostEqual(profile.variance_flux, 2.0, places=10)
        self.assertAlmostEqual(profile.std_flux, math.sqrt(2.0), places=10)
        self.assertFalse(profile.is_zero_variance)

    def test_zero_variance_constant_zone_emits_zero_z_without_nan(self) -> None:
        readings = [_reading(f"s-{i}", "zone-const", 185.0, ts=1000 + i) for i in range(5)]
        result = self.norm.normalize_batch(readings)
        profile = result.profiles["zone-const"]

        self.assertTrue(profile.is_zero_variance)
        self.assertEqual(profile.variance_flux, 0.0)
        self.assertIn("zone-const", result.zero_var_zones)
        for sample in result.samples:
            self.assertEqual(sample.z_score, 0.0)
            self.assertTrue(math.isfinite(sample.z_score))

    def test_empty_zone_guarded_without_division_error(self) -> None:
        readings = [_reading("s-1", "zone-a", 180.0, ts=1000)]
        result = self.norm.normalize_batch(readings, expected_zones=("zone-a", "zone-empty"))

        self.assertIn("zone-empty", result.empty_zones)
        empty_profile = result.profiles["zone-empty"]
        self.assertTrue(empty_profile.is_empty_zone)
        self.assertEqual(empty_profile.active_count, 0)
        self.assertEqual(empty_profile.mean_flux, 0.0)

    def test_masked_readings_contribute_zero_to_profile_and_z_scores(self) -> None:
        active = [
            _reading("s-1", "zone-a", 180.0, ts=1000),
            _reading("s-2", "zone-a", 190.0, ts=1010),
        ]
        masked = [
            _reading("s-pad", "zone-a", 9999.0, ts=1020, flag=ShotFlags.DRY_CYCLE),
            _reading("s-nan", "zone-a", math.nan, ts=1030, flag=ShotFlags.MISSING_SENTINEL),
        ]
        res_clean = self.norm.normalize_batch(active)
        res_with_mask = self.norm.normalize_batch(active, masked_readings=masked)

        self.assertEqual(res_clean.profiles["zone-a"], res_with_mask.profiles["zone-a"])
        inactive_samples = [s for s in res_with_mask.samples if not s.active_mask]
        self.assertEqual(len(inactive_samples), 2)
        for s in inactive_samples:
            self.assertEqual(s.z_score, 0.0)
            self.assertEqual(s.centered_flux, 0.0)

    def test_z_score_clipping_obeys_rule_version_bound(self) -> None:
        readings = [_reading(f"s-{i}", "zone-clip", 180.0, ts=1000 + i) for i in range(30)]
        readings.append(_reading("s-spike", "zone-clip", 400.0, ts=2000))

        strict_norm = self.norm.with_rule("v2", max_z_clip=2.5)
        result = strict_norm.normalize_batch(readings)
        self.assertEqual(result.rule_version, "v2")
        self.assertGreaterEqual(result.clipped_count, 1)
        spike_sample = next(s for s in result.samples if s.shot_id == "s-spike")
        self.assertEqual(spike_sample.z_score, 2.5)

    def test_order_invariance_of_profiles_and_samples(self) -> None:
        readings = [
            _reading("s-1", "zone-a", 181.25, ts=1000),
            _reading("s-2", "zone-a", 185.75, ts=1010),
            _reading("s-3", "zone-a", 189.50, ts=1020),
        ]
        r1 = self.norm.normalize_batch(readings)
        r2 = self.norm.normalize_batch(list(reversed(readings)))
        self.assertEqual(r1.profiles["zone-a"], r2.profiles["zone-a"])
        self.assertEqual(r1.samples, r2.samples)

    def test_profile_serialization_contains_expected_fields(self) -> None:
        profile = self.norm.build_zone_profile(
            "zone-fixed",
            [_reading("s-1", "zone-fixed", 182.0), _reading("s-2", "zone-fixed", 186.0, ts=1010)],
        )
        as_dict = profile.to_dict()
        self.assertEqual(as_dict["zone_id"], "zone-fixed")
        self.assertEqual(as_dict["active_count"], 2)
        self.assertAlmostEqual(as_dict["mean_flux"], 184.0)


if __name__ == "__main__":
    unittest.main()
