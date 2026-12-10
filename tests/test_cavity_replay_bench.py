"""Unit tests for cavity_replay_bench parity verification, fault replay, and O(N) memory."""

from __future__ import annotations

import unittest

from diecast_cavity_align.cavity_replay_bench import CavityReplayBench
from diecast_cavity_align.shot_cycle_loader import ShotFlags


class TestCavityReplayBench(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = CavityReplayBench(tolerance=1e-12)

    def test_parity_audit_passes_all_six_regimes_with_zero_drift(self) -> None:
        report = self.bench.run_parity_audit(num_shots=28, seed=9907)
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.scenarios), 6)
        self.assertLessEqual(report.max_overall_delta, 1e-12)
        for scenario in report.scenarios:
            self.assertTrue(scenario.digest_match, msg=f"Digest mismatch in {scenario.scenario_name}")

    def test_parity_audit_holds_under_high_baseline_flux_offset(self) -> None:
        report = self.bench.run_parity_audit(num_shots=24, seed=42, high_offset_flux=1e8)
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.max_overall_delta, 1e-12)

    def test_fault_replay_verifies_rollback_optimistic_lock_and_retraction(self) -> None:
        report = self.bench.run_fault_replay(num_shots=24, seed=9907)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.rollback_isolated)
        self.assertTrue(report.stale_write_rejected)
        self.assertTrue(report.retraction_exact)

    def test_synthetic_generator_emits_padding_and_future_shots_deterministically(self) -> None:
        s1 = self.bench.generate_synthetic_shots(
            num_shots=20, seed=7, include_padding=True, include_future_shots=True
        )
        s2 = self.bench.generate_synthetic_shots(
            num_shots=20, seed=7, include_padding=True, include_future_shots=True
        )
        self.assertEqual(s1, s2)
        self.assertTrue(any(r.flag != ShotFlags.NORMAL for r in s1))
        self.assertTrue(any(r.shot_id.startswith("future-") for r in s1))

    def test_streaming_benchmark_reports_throughput_latency_and_memory(self) -> None:
        res = self.bench.benchmark_streaming(item_count=100, batch_size=20, seed=9907)
        self.assertEqual(res.item_count, 100)
        self.assertEqual(res.batch_count, 5)
        self.assertGreater(res.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(res.p95_batch_ms, 0.0)
        self.assertGreater(res.peak_memory_kb, 0.0)

    def test_memory_scaling_is_bounded_linear_between_n_and_2n(self) -> None:
        scaling = self.bench.benchmark_memory_scaling(base_items=80, batch_size=20)
        self.assertTrue(scaling.is_bounded_linear)
        self.assertLessEqual(scaling.peak_ratio, 2.35)

    def test_report_serialization_dicts_are_well_formed(self) -> None:
        fault = self.bench.run_fault_replay(num_shots=24, seed=11)
        payload = fault.to_dict()
        self.assertIn("parity", payload)
        self.assertIn("scenarios", payload["parity"])
        self.assertTrue(payload["all_passed"])


if __name__ == "__main__":
    unittest.main()
