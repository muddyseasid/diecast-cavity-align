"""Synthetic die-casting telemetry generator, parity auditor, and tracemalloc benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Iterable

from diecast_cavity_align.coldshut_drift_gate import ColdShutDriftGate, DriftGateConfig
from diecast_cavity_align.cooling_grad_sched import CoolingGradientScheduler, CoolingLoopRule
from diecast_cavity_align.die_zone_reducer import DieZoneReducer, ZoneThermalSummary
from diecast_cavity_align.diecast_ckpt_db import DiecastCheckpointStore, OptimisticLockError
from diecast_cavity_align.shot_cycle_loader import (
    CavityReading,
    CavityRole,
    ShotCycleLoader,
    ShotFlags,
    WatermarkWindow,
)

from .models import (
    FaultReplayReport,
    MemoryBenchResult,
    MemoryScalingReport,
    ParityAuditReport,
    ParityScenarioResult,
)

DEFAULT_ZONES = (
    ("zone-fixed-gate", CavityRole.GATE_RUNNER, 192.0, 242.0, 20.5),
    ("zone-fixed-rib", CavityRole.FIXED_HALF, 184.5, 234.0, 18.0),
    ("zone-moving-core", CavityRole.MOVING_HALF, 179.0, 228.5, 16.5),
    ("zone-slide-boss", CavityRole.SLIDE_CORE, 188.0, 238.0, 19.2),
)


class CavityReplayBench:
    """Audits exact numerical equivalence and streaming memory bounds across execution modes."""

    def __init__(self, tolerance: float = 1e-12) -> None:
        self._tolerance = float(tolerance)
        self._loader = ShotCycleLoader()

    def generate_synthetic_shots(
        self,
        num_shots: int = 80,
        seed: int = 9907,
        base_ts_ms: int = 1_700_000_000_000,
        high_offset_flux: float = 0.0,
        include_padding: bool = False,
        include_future_shots: bool = False,
        rule_version: str = "v1",
    ) -> list[CavityReading]:
        rng = random.Random(seed)
        readings: list[CavityReading] = []
        shards = ("shard-a", "shard-b", "shard-c", "shard-d")
        for idx in range(num_shots):
            zone_id, role, base_flux, base_temp, base_flow = DEFAULT_ZONES[idx % len(DEFAULT_ZONES)]
            shard_id = shards[(idx * 3 + (idx // 4)) % len(shards)]
            ts = base_ts_ms + idx * 450
            flux = base_flux + high_offset_flux + rng.uniform(-6.5, 6.5) + math.sin(idx * 0.25) * 1.75
            readings.append(
                CavityReading(
                    f"shot-{idx:05d}", ts, ts + rng.randint(5, 80), shard_id, zone_id,
                    f"tc-{(idx % 2) + 1:02d}", role, flux, base_temp + rng.uniform(-4.0, 4.0),
                    max(5.0, base_flow + rng.uniform(-1.5, 1.5)), ShotFlags.NORMAL, rule_version,
                )
            )
            if include_padding and idx % 5 == 0:
                flag = ShotFlags.DRY_CYCLE if idx % 10 == 0 else ShotFlags.DIE_WASH
                readings.append(
                    CavityReading(
                        f"pad-{idx:05d}", ts + 50, ts + 90, shard_id, zone_id, "tc-pad", role,
                        -999.0 if flag == ShotFlags.DRY_CYCLE else 420.0, 110.0, 0.0, flag, rule_version,
                    )
                )
        if include_future_shots:
            future_base = base_ts_ms + num_shots * 450 + 15_000
            for j in range(4):
                zone_id, role, base_flux, base_temp, base_flow = DEFAULT_ZONES[j % len(DEFAULT_ZONES)]
                readings.append(
                    CavityReading(
                        f"future-{j:03d}", future_base + j * 500, future_base + j * 500 + 20,
                        "shard-future", zone_id, "tc-01", role, base_flux + 55.0, base_temp + 30.0,
                        base_flow, ShotFlags.NORMAL, rule_version,
                    )
                )
        return readings

    def _compare(
        self,
        name: str,
        ref: dict[str, ZoneThermalSummary],
        ref_digest: str,
        ref_flows: dict[str, float],
        cand: dict[str, ZoneThermalSummary],
        cand_digest: str,
        cand_flows: dict[str, float],
    ) -> ParityScenarioResult:
        max_mean, max_var, max_flow = 0.0, 0.0, 0.0
        for zone_id in sorted(set(ref) | set(cand)):
            r, c = ref.get(zone_id), cand.get(zone_id)
            if r is None or c is None:
                return ParityScenarioResult(name, float("inf"), float("inf"), float("inf"), False, False)
            max_mean = max(max_mean, abs(r.mean_flux - c.mean_flux))
            max_var = max(max_var, abs(r.variance_flux - c.variance_flux))
            max_flow = max(max_flow, abs(ref_flows.get(zone_id, 0.0) - cand_flows.get(zone_id, 0.0)))
        ok_digest = ref_digest == cand_digest
        passed = ok_digest and max(max_mean, max_var, max_flow) <= self._tolerance
        return ParityScenarioResult(name, max_mean, max_var, max_flow, ok_digest, passed)

    @staticmethod
    def _sched_full(summaries: dict[str, ZoneThermalSummary], rule: CoolingLoopRule) -> dict[str, float]:
        sched = CoolingGradientScheduler(rule=rule)
        sched.step_once(summaries)
        return sched.snapshot_state().zone_flows

    @staticmethod
    def _sched_micro(chunks: Iterable[tuple[CavityReading, ...]], rule: CoolingLoopRule) -> dict[str, float]:
        sched = CoolingGradientScheduler(rule=rule)
        for chunk in chunks:
            red = DieZoneReducer(rule.rule_version, rule.target_flux_kw_m2)
            sched.accumulate_micro_batch(red.ingest_readings(chunk))
        sched.apply_accumulated_step()
        return sched.snapshot_state().zone_flows

    def run_parity_audit(
        self, num_shots: int = 64, seed: int = 9907, high_offset_flux: float = 0.0, rule_version: str = "v1"
    ) -> ParityAuditReport:
        rule = CoolingLoopRule(rule_version=rule_version)
        clean = self.generate_synthetic_shots(num_shots, seed, high_offset_flux=high_offset_flux, rule_version=rule_version)
        watermark = max(r.event_ts_ms for r in clean)
        window = WatermarkWindow(watermark_ts_ms=watermark, active_rule_version=rule_version)

        ref_loaded = self._loader.load_batch(clean, window=window, batch_key="ref-full")
        ref_red = DieZoneReducer(rule_version, rule.target_flux_kw_m2)
        ref_sum = ref_red.ingest_readings(ref_loaded.accepted)
        ref_digest = ref_red.global_state_digest()
        ref_flows = self._sched_full(ref_sum, rule)

        scenarios: list[ParityScenarioResult] = []
        single_chunks = [(item,) for item in ref_loaded.accepted]
        s_red = DieZoneReducer(rule_version, rule.target_flux_kw_m2)
        for ch in single_chunks:
            s_red.ingest_readings(ch)
        scenarios.append(self._compare("single_vs_full", ref_sum, ref_digest, ref_flows, s_red.summarize_all(), s_red.global_state_digest(), self._sched_micro(single_chunks, rule)))

        micro_chunks = self._loader.slice_micro_batches(ref_loaded.accepted, (3, 7, 11, 5))
        m_red = DieZoneReducer(rule_version, rule.target_flux_kw_m2)
        for ch in micro_chunks:
            m_red.ingest_readings(ch)
        scenarios.append(self._compare("micro_batch_vs_full", ref_sum, ref_digest, ref_flows, m_red.summarize_all(), m_red.global_state_digest(), self._sched_micro(micro_chunks, rule)))

        shuffled = list(clean)
        random.Random(seed + 101).shuffle(shuffled)
        sh_red = DieZoneReducer(rule_version, rule.target_flux_kw_m2)
        sh_sum = sh_red.ingest_readings(shuffled)
        scenarios.append(self._compare("shuffled_vs_canonical", ref_sum, ref_digest, ref_flows, sh_sum, sh_red.global_state_digest(), self._sched_full(sh_sum, rule)))

        shard_red = DieZoneReducer(rule_version, rule.target_flux_kw_m2)
        packets = [shard_red.build_shard_packet(sid, items) for sid, items in self._loader.split_by_shard(shuffled).items()]
        p_sum = shard_red.merge_packets(packets)
        scenarios.append(self._compare("multi_shard_merge", ref_sum, ref_digest, ref_flows, p_sum, shard_red.global_state_digest(), self._sched_full(p_sum, rule)))

        noisy = self.generate_synthetic_shots(num_shots, seed, high_offset_flux=high_offset_flux, include_padding=True, include_future_shots=True, rule_version=rule_version)
        noisy_loaded = self._loader.load_batch(noisy, window=window, batch_key="noisy-padded")
        pad_red = DieZoneReducer(rule_version, rule.target_flux_kw_m2)
        pad_sum = pad_red.ingest_readings(noisy_loaded.accepted)
        scenarios.append(self._compare("padded_and_fenced_isolation", ref_sum, ref_digest, ref_flows, pad_sum, pad_red.global_state_digest(), self._sched_full(pad_sum, rule)))

        extra = CavityReading("shot-retract-target", watermark - 10, watermark, "shard-late", DEFAULT_ZONES[0][0], "tc-99", CavityRole.GATE_RUNNER, 150.25 + high_offset_flux, 212.5, 17.4, ShotFlags.NORMAL, rule_version)
        ret_red = DieZoneReducer(rule_version, rule.target_flux_kw_m2)
        ret_red.ingest_readings(list(ref_loaded.accepted) + [extra])
        ret_red.retract_reading(extra)
        ret_sum = ret_red.summarize_all()
        scenarios.append(self._compare("late_retraction_exactness", ref_sum, ref_digest, ref_flows, ret_sum, ret_red.global_state_digest(), self._sched_full(ret_sum, rule)))

        max_delta = max(max(s.max_mean_delta, s.max_var_delta, s.max_flow_delta) for s in scenarios)
        return ParityAuditReport(len(ref_loaded.accepted), len(ref_sum), rule_version, self._tolerance, all(s.passed for s in scenarios), max_delta, tuple(scenarios))

    def run_withdrawal_parity_drill(self, num_shots: int = 24, seed: int = 9907) -> dict[str, object]:
        """End-to-end engine drill: withdraw a bad shot and compare against a never-submitted run."""
        # Lazy import keeps the package DAG acyclic (engine depends on this bench facade).
        from diecast_cavity_align.engine import DiecastAlignmentEngine

        shots = self.generate_synthetic_shots(num_shots=num_shots, seed=seed, rule_version="v1")
        anchor_shot = shots[0]
        bad = CavityReading(
            "shot-bad-withdraw", anchor_shot.event_ts_ms + 10_000, anchor_shot.event_ts_ms + 10_020,
            "shard-late-bad", anchor_shot.zone_id, "tc-bad", anchor_shot.cavity_role,
            120.0, 195.0, 12.0, ShotFlags.NORMAL, "v1",
        )
        watermark = bad.event_ts_ms + 100
        bad_engine = DiecastAlignmentEngine(":memory:")
        clean_engine = DiecastAlignmentEngine(":memory:")
        try:
            bad_out = bad_engine.process_shot_batch(
                "drill-withdraw-batch", list(shots) + [bad], watermark_ts_ms=watermark
            )
            clean_out = clean_engine.process_shot_batch(
                "drill-clean-batch", list(shots), watermark_ts_ms=watermark
            )
            withdrawal = bad_engine.withdraw_shot(bad.shot_id, reason="Fault replay bad shot withdrawal")
            bad_view = bad_engine.get_checkpoint_view()
            clean_view = clean_engine.get_checkpoint_view()
            digest_match = (
                bad_view["state_digest"] == clean_view["state_digest"]
                and withdrawal["state_digest"] == clean_view["state_digest"]
            )
            max_var_delta = 0.0
            max_flow_delta = 0.0
            for zone_id, clean_summary in clean_view["zone_summaries"].items():
                bad_summary = bad_view["zone_summaries"].get(zone_id)
                if bad_summary is None:
                    digest_match = False
                    continue
                max_var_delta = max(max_var_delta, abs(bad_summary["variance_flux"] - clean_summary["variance_flux"]))
                max_flow_delta = max(
                    max_flow_delta,
                    abs(
                        bad_view["flow_state"]["zone_flows"].get(zone_id, 0.0)
                        - clean_view["flow_state"]["zone_flows"].get(zone_id, 0.0)
                    ),
                )
            retry = bad_engine.withdraw_shot(bad.shot_id)
            idempotent_replay = (
                bool(retry["idempotent_replay"])
                and retry["revision"] == withdrawal["revision"]
                and retry["state_digest"] == withdrawal["state_digest"]
            )
            passed = (
                digest_match
                and max_var_delta <= self._tolerance
                and max_flow_delta <= self._tolerance
                and idempotent_replay
                and withdrawal["revision"] == bad_out["revision"] + 1
            )
            return {
                "passed": passed,
                "digest_match": digest_match,
                "max_var_delta": max_var_delta,
                "max_flow_delta": max_flow_delta,
                "idempotent_replay": idempotent_replay,
                "withdrawal_revision": withdrawal["revision"],
                "clean_revision": clean_out["revision"],
            }
        finally:
            bad_engine.close()
            clean_engine.close()

    def run_fault_replay(self, num_shots: int = 64, seed: int = 9907) -> FaultReplayReport:
        parity = self.run_parity_audit(num_shots=num_shots, seed=seed, high_offset_flux=1e6)
        store = DiecastCheckpointStore(":memory:")
        try:
            shots_v1 = self.generate_synthetic_shots(num_shots=16, seed=seed, rule_version="v1")
            red = DieZoneReducer("v1", 185.0)
            sum_v1 = red.ingest_readings(shots_v1)
            digest_v1 = red.global_state_digest()
            out_v1 = store.commit_shot_batch("replay-v1-b1", "v1", 0, shots_v1[-1].event_ts_ms, len(shots_v1), digest_v1, digest_v1, {z: s.to_dict() for z, s in sum_v1.items()}, {"zone-fixed-gate": 20.5})
            stale_rejected = False
            try:
                store.commit_shot_batch("replay-v1-stale", "v1", 0, shots_v1[-1].event_ts_ms + 100, 1, "stale", "stale", {}, {})
            except OptimisticLockError:
                stale_rejected = True
            store.register_rule_version("v2", 195.0, 240.0, 1.2, 3.0, activate=True, note="Replay canary")
            store.commit_shot_batch("replay-v2-b1", "v2", 0, shots_v1[-1].event_ts_ms + 500, 8, "v2p", "v2d", {}, {"zone-fixed-gate": 25.0})
            rb = store.rollback_to_version("v1", reason="Fault replay check")
            rb_ok = rb.to_version == "v1" and rb.restored_revision == out_v1.revision and rb.restored_digest == digest_v1 and rb.invalidated_batches == 1
        finally:
            store.close()
        retract_ok = all(s.passed for s in parity.scenarios if s.scenario_name == "late_retraction_exactness")
        withdrawal_drill = self.run_withdrawal_parity_drill(num_shots=max(16, num_shots // 2), seed=seed)
        withdrawal_ok = bool(withdrawal_drill["passed"])
        all_passed = parity.all_passed and rb_ok and stale_rejected and retract_ok and withdrawal_ok
        return FaultReplayReport(
            parity, rb_ok, stale_rejected, retract_ok, withdrawal_ok, all_passed,
        )

    def benchmark_streaming(self, item_count: int = 800, batch_size: int = 40, seed: int = 9907) -> MemoryBenchResult:
        batch_size = max(1, int(batch_size))
        item_count = max(batch_size, int(item_count))
        red, gate, sched = DieZoneReducer("v1", 185.0), ColdShutDriftGate(DriftGateConfig("v1")), CoolingGradientScheduler(CoolingLoopRule("v1"))
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        latencies: list[float] = []
        t0, processed, batch_idx, base_ts = time.perf_counter(), 0, 0, 1_700_000_000_000
        while processed < item_count:
            size = min(batch_size, item_count - processed)
            c0 = time.perf_counter()
            chunk = self.generate_synthetic_shots(size, seed + batch_idx, base_ts + processed * 250, rule_version="v1")
            loaded = self._loader.load_batch(chunk, WatermarkWindow(chunk[-1].event_ts_ms, active_rule_version="v1"), f"bench-{batch_idx}")
            summaries = red.ingest_readings(loaded.accepted)
            sched.step_once(summaries)
            gate.evaluate_zones(summaries)
            latencies.append((time.perf_counter() - c0) * 1000.0)
            processed += size
            batch_idx += 1
        elapsed_ms = max((time.perf_counter() - t0) * 1000.0, 1e-3)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        sorted_lat = sorted(latencies)
        p95 = sorted_lat[max(0, min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1))]
        return MemoryBenchResult(item_count, batch_size, len(latencies), elapsed_ms, item_count / (elapsed_ms / 1000.0), p95, peak_bytes / 1024.0, peak_bytes / float(item_count))

    def benchmark_memory_scaling(self, base_items: int = 300, batch_size: int = 30) -> MemoryScalingReport:
        small = self.benchmark_streaming(base_items, batch_size, seed=9907)
        large = self.benchmark_streaming(base_items * 2, batch_size, seed=9907)
        ratio = large.peak_memory_kb / max(small.peak_memory_kb, 1.0)
        return MemoryScalingReport(small, large, ratio, ratio <= 2.35)
