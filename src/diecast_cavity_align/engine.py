"""End-to-end orchestration engine propagating active die rule versions across all modules."""

from __future__ import annotations

import json
import threading
from typing import Any, Iterable, Mapping

from diecast_cavity_align.cavity_flux_norm import CavityFluxNormalizer, FluxNormConfig
from diecast_cavity_align.cavity_replay_bench import CavityReplayBench
from diecast_cavity_align.coldshut_drift_gate import ColdShutDriftGate, DriftGateConfig
from diecast_cavity_align.cooling_grad_sched import CoolingGradientScheduler, CoolingLoopRule
from diecast_cavity_align.die_zone_reducer import DieZoneReducer, QuantizedZoneAccumulator
from diecast_cavity_align.diecast_ckpt_db import DieRuleRecord, DiecastCheckpointStore
from diecast_cavity_align.shot_cycle_loader import CavityReading, ShotCycleLoader, WatermarkWindow


class DiecastAlignmentEngine:
    """Thread-safe coordinator binding ingestion, normalization, reduction, control, gate, and SQLite."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._store = DiecastCheckpointStore(db_path=db_path)
        self._loader = ShotCycleLoader()
        self._bench = CavityReplayBench()
        self._rule: DieRuleRecord = self._store.get_active_rule()
        self._normalizer = self._build_normalizer(self._rule)
        self._reducer = DieZoneReducer(self._rule.version, self._rule.target_flux_kw_m2)
        self._scheduler = CoolingGradientScheduler(self._build_cooling_rule(self._rule))
        self._gate = self._build_gate(self._rule)
        self._last_watermark_ms = 0
        self._restore_from_latest_checkpoint()

    def close(self) -> None:
        with self._lock:
            self._store.close()

    @property
    def active_rule(self) -> DieRuleRecord:
        with self._lock:
            return self._rule

    @staticmethod
    def _build_normalizer(rule: DieRuleRecord) -> CavityFluxNormalizer:
        return CavityFluxNormalizer(FluxNormConfig(rule_version=rule.version, max_z_clip=rule.max_z_clip))

    @staticmethod
    def _build_cooling_rule(rule: DieRuleRecord) -> CoolingLoopRule:
        return CoolingLoopRule(
            rule_version=rule.version,
            target_flux_kw_m2=rule.target_flux_kw_m2,
            target_temp_c=rule.target_temp_c,
            max_grad_norm=rule.max_grad_norm,
        )

    @staticmethod
    def _build_gate(rule: DieRuleRecord) -> ColdShutDriftGate:
        return ColdShutDriftGate(
            DriftGateConfig(
                rule_version=rule.version,
                target_flux_kw_m2=rule.target_flux_kw_m2,
                target_temp_c=rule.target_temp_c,
                drift_sigma_limit=rule.drift_sigma_limit,
            )
        )

    def _sync_components_to_rule(self, rule: DieRuleRecord) -> None:
        self._rule = rule
        self._normalizer = self._build_normalizer(rule)
        self._reducer.reset_for_rule(rule.version, rule.target_flux_kw_m2)
        self._scheduler.switch_rule_version(self._build_cooling_rule(rule), restore_flows={}, restore_step=0)
        self._gate = self._build_gate(rule)

    def _restore_from_latest_checkpoint(self) -> None:
        ckpt = self._store.get_latest_checkpoint(self._rule.version)
        if ckpt is None:
            return
        self._last_watermark_ms = ckpt.watermark_ts_ms
        try:
            zone_payload = json.loads(ckpt.zone_summary_json)
            acc_map = {z: QuantizedZoneAccumulator.from_dict(raw) for z, raw in (zone_payload.get("accumulators") or {}).items()}
            if acc_map:
                self._reducer.restore_accumulators(self._rule.version, self._rule.target_flux_kw_m2, acc_map)
            flow_payload = json.loads(ckpt.flow_state_json)
            self._scheduler.switch_rule_version(
                self._build_cooling_rule(self._rule),
                restore_flows=flow_payload.get("zone_flows") or {},
                restore_step=int(flow_payload.get("global_step", 0)),
            )
        except (ValueError, KeyError, TypeError):
            return

    def register_and_activate_rule(
        self, version: str, target_flux_kw_m2: float, target_temp_c: float,
        max_grad_norm: float, drift_sigma_limit: float, max_z_clip: float = 6.0, note: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            rule = self._store.register_rule_version(
                version, target_flux_kw_m2, target_temp_c, max_grad_norm, drift_sigma_limit, max_z_clip, True, note
            )
            self._sync_components_to_rule(rule)
            return rule.to_dict()

    def process_shot_batch(
        self,
        batch_key: str,
        readings: Iterable[CavityReading | Mapping[str, Any]],
        watermark_ts_ms: int | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            raw_list = list(readings)
            if watermark_ts_ms is None:
                ts_vals = [r.event_ts_ms if isinstance(r, CavityReading) else int(r["event_ts_ms"]) for r in raw_list]
                watermark_ts_ms = max(ts_vals) if ts_vals else max(self._last_watermark_ms, 1)

            window = WatermarkWindow(int(watermark_ts_ms), active_rule_version=self._rule.version)
            loaded = self._loader.load_batch(raw_list, window=window, batch_key=batch_key)
            latest_ckpt = self._store.get_latest_checkpoint(self._rule.version)
            exp_rev = (latest_ckpt.revision if latest_ckpt else 0) if expected_revision is None else int(expected_revision)

            existing = {c.batch_key: c for c in self._store.list_commits(self._rule.version)}
            if batch_key in existing and existing[batch_key].payload_digest == loaded.batch_digest:
                outcome = self._store.commit_shot_batch(
                    batch_key, self._rule.version, exp_rev, loaded.watermark_ts_ms,
                    loaded.effective_count, loaded.batch_digest, self._reducer.global_state_digest(), {}, {},
                )
                summaries = self._reducer.summarize_all()
                report = self._gate.evaluate_zones(summaries)
                return {
                    "batch_key": batch_key, "rule_version": self._rule.version, "idempotent_replay": outcome.idempotent_replay,
                    "revision": outcome.revision, "watermark_ts_ms": loaded.watermark_ts_ms,
                    "accepted_count": loaded.effective_count, "masked_out_count": len(loaded.masked_out),
                    "future_fenced_count": len(loaded.future_fenced), "state_digest": outcome.state_digest,
                    "overall_action": report.overall_action.value,
                    "zone_summaries": {z: s.to_dict() for z, s in summaries.items()},
                    "gate_report": report.to_dict(), "flow_state": self._scheduler.snapshot_state().to_dict(),
                }

            norm_result = self._normalizer.normalize_batch(loaded.accepted, masked_readings=loaded.masked_out)
            prior_acc, prior_sched = self._reducer.snapshot_accumulators(), self._scheduler.snapshot_state()
            try:
                batch_red = DieZoneReducer(self._rule.version, self._rule.target_flux_kw_m2)
                batch_sum = batch_red.ingest_normalized_samples(norm_result.samples)
                summaries = self._reducer.ingest_normalized_samples(norm_result.samples)
                grad_steps = self._scheduler.step_once(batch_sum)
                gate_report = self._gate.evaluate_zones(summaries)
                state_digest = self._reducer.global_state_digest()
                persisted_zones = {
                    "summaries": {z: s.to_dict() for z, s in summaries.items()},
                    "accumulators": {z: acc.to_dict() for z, acc in self._reducer.snapshot_accumulators().items()},
                }
                flow_snapshot = self._scheduler.snapshot_state().to_dict()
                outcome = self._store.commit_shot_batch(
                    batch_key, self._rule.version, exp_rev, loaded.watermark_ts_ms, loaded.effective_count,
                    loaded.batch_digest, state_digest, persisted_zones, flow_snapshot,
                )
                self._last_watermark_ms = max(self._last_watermark_ms, loaded.watermark_ts_ms)
            except Exception:
                self._reducer.restore_accumulators(self._rule.version, self._rule.target_flux_kw_m2, prior_acc)
                self._scheduler.switch_rule_version(
                    self._build_cooling_rule(self._rule), prior_sched.zone_flows, prior_sched.global_step
                )
                raise

            return {
                "batch_key": batch_key, "rule_version": self._rule.version, "idempotent_replay": outcome.idempotent_replay,
                "revision": outcome.revision, "watermark_ts_ms": loaded.watermark_ts_ms,
                "accepted_count": loaded.effective_count, "masked_out_count": len(loaded.masked_out),
                "future_fenced_count": len(loaded.future_fenced), "clipped_z_count": norm_result.clipped_count,
                "state_digest": outcome.state_digest, "overall_action": gate_report.overall_action.value,
                "zone_summaries": {z: s.to_dict() for z, s in summaries.items()},
                "gradient_steps": {z: st.to_dict() for z, st in grad_steps.items()},
                "gate_report": gate_report.to_dict(), "flow_state": flow_snapshot,
            }

    def rollback_rule_version(self, target_version: str, reason: str = "") -> dict[str, Any]:
        with self._lock:
            rb = self._store.rollback_to_version(target_version, reason=reason)
            rule = self._store.get_active_rule()
            self._sync_components_to_rule(rule)
            self._restore_from_latest_checkpoint()
            return {
                "from_version": rb.from_version, "to_version": rb.to_version,
                "restored_revision": rb.restored_revision, "invalidated_batches": rb.invalidated_batches,
                "restored_digest": rb.restored_digest, "active_rule": rule.to_dict(),
                "current_state_digest": self._reducer.global_state_digest(),
            }

    def get_checkpoint_view(self) -> dict[str, Any]:
        with self._lock:
            ckpt = self._store.get_latest_checkpoint(self._rule.version)
            summaries = self._reducer.summarize_all()
            return {
                "active_rule": self._rule.to_dict(), "revision": ckpt.revision if ckpt else 0,
                "watermark_ts_ms": ckpt.watermark_ts_ms if ckpt else self._last_watermark_ms,
                "state_digest": ckpt.state_digest if ckpt else self._reducer.global_state_digest(),
                "zone_summaries": {z: s.to_dict() for z, s in summaries.items()},
                "flow_state": self._scheduler.snapshot_state().to_dict(),
            }

    def get_audit_view(self, limit: int = 30) -> dict[str, Any]:
        with self._lock:
            events = self._store.list_audit_events(limit=limit)
            commits = self._store.list_commits()
            return {
                "active_rule_version": self._rule.version,
                "rule_versions": [r.to_dict() for r in self._store.list_rule_versions()],
                "commit_count": len(commits),
                "commits": [
                    {"batch_key": c.batch_key, "rule_version": c.rule_version, "watermark_ts_ms": c.watermark_ts_ms,
                     "shot_count": c.shot_count, "status": c.status.value, "state_digest": c.state_digest}
                    for c in commits[-limit:]
                ],
                "audit_events": [
                    {"event_id": e.event_id, "event_type": e.event_type, "rule_version": e.rule_version,
                     "batch_key": e.batch_key, "detail": json.loads(e.detail_json), "created_at_ms": e.created_at_ms}
                    for e in events
                ],
            }

    def run_demo_scenario(self) -> dict[str, Any]:
        shots = self._bench.generate_synthetic_shots(
            num_shots=48, seed=9907, include_padding=True, include_future_shots=True, rule_version=self._rule.version
        )
        watermark = max(s.event_ts_ms for s in shots if not s.shot_id.startswith("future-"))
        batch_out = self.process_shot_batch("demo-hpdc-batch-001", shots, watermark_ts_ms=watermark)
        parity = self._bench.run_parity_audit(num_shots=48, seed=9907)
        return {
            "project": "diecast-cavity-align", "active_rule_version": self._rule.version,
            "watermark_ts_ms": batch_out["watermark_ts_ms"], "accepted_shots": batch_out["accepted_count"],
            "masked_out_shots": batch_out["masked_out_count"], "future_fenced_shots": batch_out["future_fenced_count"],
            "isolated_zones": batch_out["gate_report"]["isolated_zones"], "alert_zones": batch_out["gate_report"]["alert_zones"],
            "overall_action": batch_out["overall_action"], "checkpoint_revision": batch_out["revision"],
            "checkpoint_digest": batch_out["state_digest"], "parity_all_passed": parity.all_passed,
            "parity_max_delta": parity.max_overall_delta, "zone_count": len(batch_out["zone_summaries"]),
        }
