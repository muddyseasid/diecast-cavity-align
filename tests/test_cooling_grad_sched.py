"""Unit tests for cooling_grad_sched micro-batch accumulation, clipping, LR decay, and isolation."""

from __future__ import annotations

import unittest

from diecast_cavity_align.cooling_grad_sched import (
    CoolingGradientScheduler,
    CoolingLoopRule,
    SchedulerRuleMismatchError,
)
from diecast_cavity_align.die_zone_reducer import DieZoneReducer, ZoneThermalSummary
from diecast_cavity_align.shot_cycle_loader import CavityReading, CavityRole, ShotFlags


def _summary(
    zone_id: str,
    count: int,
    mean_flux: float,
    mean_temp: float,
    *,
    mean_flow: float = 18.0,
    rule_version: str = "v1",
) -> ZoneThermalSummary:
    return ZoneThermalSummary(
        zone_id=zone_id,
        rule_version=rule_version,
        count=count,
        mean_flux=mean_flux,
        variance_flux=1.0,
        std_flux=1.0,
        mean_temp_c=mean_temp,
        mean_flow_lpm=mean_flow,
        energy_balance_index=0.0,
        digest="d",
    )


class TestCoolingGradientScheduler(unittest.TestCase):
    def test_micro_batch_accumulation_matches_full_batch_update(self) -> None:
        shots = [
            CavityReading(
                shot_id=f"s-{i}",
                event_ts_ms=1000 + i * 50,
                ingest_ts_ms=1010 + i * 50,
                shard_id="shard-0",
                zone_id="zone-a" if i % 2 == 0 else "zone-b",
                channel_id="tc-01",
                cavity_role=CavityRole.FIXED_HALF,
                flux_kw_m2=195.0 + (i % 7) * 3.2,
                mold_temp_c=242.0 + (i % 5) * 1.4,
                coolant_flow_lpm=18.0,
                flag=ShotFlags.NORMAL,
                rule_version="v1",
            )
            for i in range(24)
        ]
        rule = CoolingLoopRule(rule_version="v1", max_grad_norm=0.8)

        full_red = DieZoneReducer("v1")
        full_sched = CoolingGradientScheduler(rule=rule, initial_flows={"zone-a": 18.0, "zone-b": 18.0})
        full_steps = full_sched.step_once(full_red.ingest_readings(shots))

        micro_sched = CoolingGradientScheduler(rule=rule, initial_flows={"zone-a": 18.0, "zone-b": 18.0})
        for chunk in (shots[:5], shots[5:12], shots[12:19], shots[19:]):
            r = DieZoneReducer("v1")
            micro_sched.accumulate_micro_batch(r.ingest_readings(chunk))
        micro_steps = micro_sched.apply_accumulated_step()

        for z in ("zone-a", "zone-b"):
            self.assertLessEqual(
                abs(full_steps[z].clipped_grad - micro_steps[z].clipped_grad), 1e-12
            )
            self.assertLessEqual(
                abs(full_steps[z].recommended_flow_lpm - micro_steps[z].recommended_flow_lpm), 1e-12
            )
            self.assertEqual(full_steps[z].was_clipped, micro_steps[z].was_clipped)

    def test_global_l2_norm_clipping_enforces_bound(self) -> None:
        rule = CoolingLoopRule(rule_version="v1", max_grad_norm=0.5, base_lr=1.0)
        sched = CoolingGradientScheduler(rule=rule, initial_flows={"zone-a": 20.0, "zone-b": 20.0})
        steps = sched.step_once(
            {
                "zone-a": _summary("zone-a", 10, mean_flux=260.0, mean_temp=280.0),
                "zone-b": _summary("zone-b", 10, mean_flux=240.0, mean_temp=270.0),
            }
        )
        self.assertTrue(steps["zone-a"].was_clipped)
        self.assertAlmostEqual(steps["zone-a"].global_clipped_norm, 0.5, places=10)
        self.assertGreater(steps["zone-a"].global_raw_norm, 0.5)

    def test_exponential_learning_rate_decay_is_monotonic(self) -> None:
        rule = CoolingLoopRule(rule_version="v1", base_lr=0.4, decay_rate=0.9)
        sched = CoolingGradientScheduler(rule=rule)
        lr0 = sched.current_learning_rate()
        sched.step_once({"zone-a": _summary("zone-a", 4, 200.0, 245.0)})
        lr1 = sched.current_learning_rate()
        sched.step_once({"zone-a": _summary("zone-a", 4, 200.0, 245.0)})
        lr2 = sched.current_learning_rate()

        self.assertAlmostEqual(lr0, 0.4)
        self.assertAlmostEqual(lr1, 0.36)
        self.assertAlmostEqual(lr2, 0.324)

    def test_rule_version_switch_purges_unflushed_gradient_buffers(self) -> None:
        sched = CoolingGradientScheduler(CoolingLoopRule(rule_version="v1"))
        sched.accumulate_micro_batch({"zone-a": _summary("zone-a", 8, 220.0, 260.0, rule_version="v1")})
        self.assertEqual(sched.snapshot_state().pending_samples["zone-a"], 8)

        purged = sched.switch_rule_version(
            CoolingLoopRule(rule_version="v2", target_flux_kw_m2=195.0),
            restore_flows={"zone-a": 19.0},
            restore_step=0,
        )
        self.assertEqual(purged, 8)
        snap = sched.snapshot_state()
        self.assertEqual(snap.pending_samples, {})
        self.assertEqual(snap.purged_buffer_events, 1)
        self.assertEqual(snap.zone_flows["zone-a"], 19.0)

    def test_mismatched_rule_version_summary_rejected(self) -> None:
        sched = CoolingGradientScheduler(CoolingLoopRule(rule_version="v1"))
        with self.assertRaises(SchedulerRuleMismatchError):
            sched.accumulate_micro_batch(
                {"zone-a": _summary("zone-a", 4, 190.0, 240.0, rule_version="v2")}
            )

    def test_valve_flow_clamped_within_physical_bounds(self) -> None:
        rule = CoolingLoopRule(
            rule_version="v1",
            base_lr=50.0,
            max_grad_norm=10.0,
            min_flow_lpm=5.0,
            max_flow_lpm=40.0,
        )
        sched = CoolingGradientScheduler(rule=rule, initial_flows={"zone-hot": 38.0, "zone-cold": 6.0})
        steps = sched.step_once(
            {
                "zone-hot": _summary("zone-hot", 4, 300.0, 320.0),
                "zone-cold": _summary("zone-cold", 4, 90.0, 140.0),
            }
        )
        self.assertEqual(steps["zone-hot"].recommended_flow_lpm, 40.0)
        self.assertEqual(steps["zone-cold"].recommended_flow_lpm, 5.0)

    def test_apply_empty_pending_buffer_is_noop(self) -> None:
        sched = CoolingGradientScheduler(CoolingLoopRule(rule_version="v1"))
        self.assertEqual(sched.apply_accumulated_step(), {})
        self.assertEqual(sched.global_step, 0)


if __name__ == "__main__":
    unittest.main()
