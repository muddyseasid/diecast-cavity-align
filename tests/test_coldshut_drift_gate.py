"""Unit tests for coldshut_drift_gate overflow-safe weighting and outlier isolation."""

from __future__ import annotations

import math
import unittest

from diecast_cavity_align.coldshut_drift_gate import (
    ColdShutDriftGate,
    DriftGateConfig,
    GateAction,
    ZoneRiskStatus,
)
from diecast_cavity_align.die_zone_reducer import ZoneThermalSummary


def _zone(
    zone_id: str,
    mean_flux: float,
    mean_temp: float,
    *,
    std_flux: float = 1.5,
    count: int = 12,
    rule_version: str = "v1",
) -> ZoneThermalSummary:
    return ZoneThermalSummary(
        zone_id=zone_id,
        rule_version=rule_version,
        count=count,
        mean_flux=mean_flux,
        variance_flux=std_flux * std_flux,
        std_flux=std_flux,
        mean_temp_c=mean_temp,
        mean_flow_lpm=18.0,
        energy_balance_index=0.0,
        digest="d",
    )


class TestColdShutDriftGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = ColdShutDriftGate(DriftGateConfig(rule_version="v1"))

    def test_extreme_logits_overflow_underflow_safe_weights(self) -> None:
        summaries = {
            "zone-a": _zone("zone-a", 184.0, 234.0),
            "zone-b": _zone("zone-b", 185.0, 235.0),
            "zone-c": _zone("zone-c", 186.0, 236.0),
        }
        report = self.gate.evaluate_zones(
            summaries,
            override_logits={"zone-a": 1200.0, "zone-b": 1199.0, "zone-c": -1500.0},
        )
        self.assertAlmostEqual(report.total_weight_sum, 1.0, places=12)
        for v in report.verdicts.values():
            self.assertTrue(math.isfinite(v.attention_weight))
            self.assertTrue(math.isfinite(v.coldshut_prob))
            self.assertGreaterEqual(v.coldshut_prob, 0.0)
            self.assertLessEqual(v.coldshut_prob, 1.0)
        self.assertGreater(report.verdicts["zone-a"].attention_weight, 0.7)
        self.assertEqual(report.verdicts["zone-c"].attention_weight, 0.0)

    def test_all_large_negative_logits_do_not_underflow_to_nan(self) -> None:
        summaries = {
            "zone-a": _zone("zone-a", 185.0, 235.0),
            "zone-b": _zone("zone-b", 185.0, 235.0),
        }
        report = self.gate.evaluate_zones(
            summaries,
            override_logits={"zone-a": -1200.0, "zone-b": -1200.0},
        )
        self.assertAlmostEqual(report.total_weight_sum, 1.0, places=12)
        self.assertAlmostEqual(report.verdicts["zone-a"].attention_weight, 0.5, places=12)
        self.assertEqual(report.verdicts["zone-a"].coldshut_prob, 0.0)

    def test_drifting_outlier_channel_is_isolated_from_weight_pool(self) -> None:
        summaries = {
            "zone-1": _zone("zone-1", 184.0, 235.0),
            "zone-2": _zone("zone-2", 185.0, 234.5),
            "zone-3": _zone("zone-3", 186.0, 235.5),
            "zone-fault": _zone("zone-fault", 360.0, 235.0),
        }
        report = self.gate.evaluate_zones(summaries)
        self.assertEqual(report.isolated_zones, ("zone-fault",))
        self.assertEqual(report.verdicts["zone-fault"].status, ZoneRiskStatus.ISOLATED_OUTLIER)
        self.assertEqual(report.verdicts["zone-fault"].attention_weight, 0.0)
        self.assertAlmostEqual(report.total_weight_sum, 1.0, places=12)
        self.assertEqual(report.overall_action, GateAction.ISOLATE_SENSOR_CHANNEL)

    def test_coldshut_alert_triggers_hold_inspect_action(self) -> None:
        summaries = {
            "zone-1": _zone("zone-1", 160.0, 210.0, std_flux=4.0),
            "zone-2": _zone("zone-2", 162.0, 212.0, std_flux=3.5),
            "zone-3": _zone("zone-3", 161.0, 211.0, std_flux=3.8),
        }
        report = self.gate.evaluate_zones(summaries)
        self.assertEqual(report.overall_action, GateAction.HOLD_INSPECT_COLDSHUT)
        self.assertGreaterEqual(len(report.alert_zones), 1)
        self.assertGreater(report.max_risk_prob, 0.80)

    def test_nominal_cavity_envelope_returns_continue_cycle(self) -> None:
        summaries = {
            "zone-1": _zone("zone-1", 190.0, 240.0, std_flux=0.5),
            "zone-2": _zone("zone-2", 192.0, 241.0, std_flux=0.6),
        }
        report = self.gate.evaluate_zones(summaries)
        self.assertEqual(report.overall_action, GateAction.CONTINUE_CYCLE)
        self.assertEqual(report.alert_zones, ())
        self.assertEqual(report.isolated_zones, ())

    def test_empty_zone_handled_gracefully(self) -> None:
        summaries = {
            "zone-empty": _zone("zone-empty", 0.0, 0.0, count=0),
            "zone-ok": _zone("zone-ok", 188.0, 238.0, count=8),
        }
        report = self.gate.evaluate_zones(summaries)
        self.assertEqual(report.active_zone_count, 1)
        self.assertEqual(report.verdicts["zone-empty"].status, ZoneRiskStatus.EMPTY)
        self.assertEqual(report.verdicts["zone-empty"].attention_weight, 0.0)

    def test_with_rule_propagates_updated_drift_limit_and_version(self) -> None:
        strict_gate = self.gate.with_rule(
            rule_version="v2",
            target_flux_kw_m2=185.0,
            target_temp_c=235.0,
            drift_sigma_limit=1.5,
        )
        summaries = {
            "zone-1": _zone("zone-1", 185.0, 235.0, rule_version="v2"),
            "zone-2": _zone("zone-2", 185.0, 235.0, rule_version="v2"),
            "zone-3": _zone("zone-3", 205.0, 235.0, rule_version="v2"),
        }
        report = strict_gate.evaluate_zones(summaries)
        self.assertEqual(report.rule_version, "v2")
        self.assertIn("zone-3", report.isolated_zones)


if __name__ == "__main__":
    unittest.main()
