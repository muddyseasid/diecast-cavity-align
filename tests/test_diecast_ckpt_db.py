"""Unit tests for diecast_ckpt_db SQLite WAL locking, idempotency, retraction, and rollback."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from diecast_cavity_align.diecast_ckpt_db import (
    CommitStatus,
    DiecastCheckpointStore,
    IdempotencyConflictError,
    OptimisticLockError,
    RuleVersionNotFoundError,
)


class TestDiecastCheckpointStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = DiecastCheckpointStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        first = self.store.commit_shot_batch(
            batch_key="batch-001",
            rule_version="v1",
            expected_revision=0,
            watermark_ts_ms=1000,
            shot_count=12,
            payload_digest="pay-1",
            state_digest="st-1",
            zone_summary={"zone-a": {"mean_flux": 185.0}},
            flow_state={"zone-a": 18.0},
        )
        self.assertTrue(first.applied)
        self.assertEqual(first.revision, 1)

        with self.assertRaises(OptimisticLockError):
            self.store.commit_shot_batch(
                batch_key="batch-002-stale",
                rule_version="v1",
                expected_revision=0,
                watermark_ts_ms=1100,
                shot_count=10,
                payload_digest="pay-2",
                state_digest="st-2",
                zone_summary={},
                flow_state={},
            )

    def test_idempotent_replay_returns_existing_without_double_commit(self) -> None:
        first = self.store.commit_shot_batch(
            batch_key="batch-idem",
            rule_version="v1",
            expected_revision=0,
            watermark_ts_ms=1000,
            shot_count=8,
            payload_digest="pay-idem",
            state_digest="st-idem",
            zone_summary={"z": 1},
            flow_state={"z": 18.0},
        )
        replay = self.store.commit_shot_batch(
            batch_key="batch-idem",
            rule_version="v1",
            expected_revision=0,
            watermark_ts_ms=1000,
            shot_count=8,
            payload_digest="pay-idem",
            state_digest="st-idem",
            zone_summary={"z": 1},
            flow_state={"z": 18.0},
        )
        self.assertFalse(replay.applied)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.revision, first.revision)
        self.assertEqual(len(self.store.list_commits("v1")), 1)

    def test_idempotency_conflict_raises_on_mismatched_payload_digest(self) -> None:
        self.store.commit_shot_batch(
            batch_key="batch-dup",
            rule_version="v1",
            expected_revision=0,
            watermark_ts_ms=1000,
            shot_count=4,
            payload_digest="digest-A",
            state_digest="state-A",
            zone_summary={},
            flow_state={},
        )
        with self.assertRaises(IdempotencyConflictError):
            self.store.commit_shot_batch(
                batch_key="batch-dup",
                rule_version="v1",
                expected_revision=1,
                watermark_ts_ms=1000,
                shot_count=4,
                payload_digest="digest-B",
                state_digest="state-B",
                zone_summary={},
                flow_state={},
            )

    def test_version_rollback_isolates_stale_commits_and_restores_digest(self) -> None:
        self.store.commit_shot_batch(
            batch_key="v1-b1",
            rule_version="v1",
            expected_revision=0,
            watermark_ts_ms=1000,
            shot_count=10,
            payload_digest="p1",
            state_digest="digest-v1-clean",
            zone_summary={"zone-a": 185.0},
            flow_state={"zone-a": 18.5},
        )
        self.store.register_rule_version(
            version="v2",
            target_flux_kw_m2=195.0,
            target_temp_c=242.0,
            max_grad_norm=1.2,
            drift_sigma_limit=3.0,
            activate=True,
            note="Canary calibration",
        )
        self.store.commit_shot_batch(
            batch_key="v2-b1",
            rule_version="v2",
            expected_revision=0,
            watermark_ts_ms=2000,
            shot_count=12,
            payload_digest="p2",
            state_digest="digest-v2-canary",
            zone_summary={"zone-a": 199.0},
            flow_state={"zone-a": 24.0},
        )

        rb = self.store.rollback_to_version("v1", reason="Canary thermal overshoot")
        self.assertEqual(rb.from_version, "v2")
        self.assertEqual(rb.to_version, "v1")
        self.assertEqual(rb.invalidated_batches, 1)
        self.assertEqual(rb.restored_digest, "digest-v1-clean")
        self.assertEqual(self.store.get_active_rule().version, "v1")
        self.assertEqual(self.store.list_commits("v2")[0].status, CommitStatus.SUPERSEDED)
        self.assertIsNone(self.store.get_latest_checkpoint("v2"))

    def test_retract_commit_marks_status_and_appends_checkpoint(self) -> None:
        self.store.commit_shot_batch(
            batch_key="late-shard-01",
            rule_version="v1",
            expected_revision=0,
            watermark_ts_ms=3000,
            shot_count=6,
            payload_digest="p-late",
            state_digest="st-before",
            zone_summary={"zone-a": 190.0},
            flow_state={"zone-a": 19.0},
        )
        rec = self.store.retract_commit(
            batch_key="late-shard-01",
            reason="Late thermocouple fault",
            updated_zone_summary={"zone-a": 185.0},
            updated_flow_state={"zone-a": 18.0},
            updated_digest="st-after-retract",
        )
        self.assertEqual(rec.status, CommitStatus.RETRACTED)
        ckpt = self.store.get_latest_checkpoint("v1")
        self.assertIsNotNone(ckpt)
        assert ckpt is not None
        self.assertEqual(ckpt.revision, 2)
        self.assertEqual(ckpt.state_digest, "st-after-retract")

    def test_rollback_unknown_version_raises_not_found(self) -> None:
        with self.assertRaises(RuleVersionNotFoundError):
            self.store.rollback_to_version("v999")

    def test_file_backed_sqlite_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(pathlib.Path(tmpdir) / "diecast.sqlite3")
            s1 = DiecastCheckpointStore(db_file)
            s1.commit_shot_batch(
                batch_key="disk-b1",
                rule_version="v1",
                expected_revision=0,
                watermark_ts_ms=5000,
                shot_count=5,
                payload_digest="pdisk",
                state_digest="sdisk",
                zone_summary={"zone-a": 186.0},
                flow_state={"zone-a": 18.2},
            )
            s1.close()

            s2 = DiecastCheckpointStore(db_file)
            try:
                ckpt = s2.get_latest_checkpoint("v1")
                self.assertIsNotNone(ckpt)
                assert ckpt is not None
                self.assertEqual(ckpt.state_digest, "sdisk")
                self.assertGreaterEqual(len(s2.list_audit_events()), 2)
            finally:
                s2.close()


if __name__ == "__main__":
    unittest.main()
