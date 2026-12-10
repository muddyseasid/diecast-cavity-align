"""SQLite WAL store with optimistic locking, idempotent batch commits, and rollback."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .models import (
    AuditEventRecord,
    CavityCheckpointRecord,
    CommitOutcome,
    CommitStatus,
    DieRuleRecord,
    IdempotencyConflictError,
    OptimisticLockError,
    RollbackOutcome,
    RuleVersionNotFoundError,
    ShotCommitRecord,
    ShotLedgerEntry,
    ShotNotPostedError,
    ShotWithdrawalRecord,
    WithdrawalConflictError,
    WithdrawalOutcome,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS die_rule_versions (
    version TEXT PRIMARY KEY, target_flux_kw_m2 REAL NOT NULL, target_temp_c REAL NOT NULL,
    max_grad_norm REAL NOT NULL, drift_sigma_limit REAL NOT NULL, max_z_clip REAL NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL, note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS shot_commits (
    batch_key TEXT PRIMARY KEY, rule_version TEXT NOT NULL, watermark_ts_ms INTEGER NOT NULL,
    shot_count INTEGER NOT NULL, status TEXT NOT NULL, state_digest TEXT NOT NULL,
    payload_digest TEXT NOT NULL, committed_at_ms INTEGER NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES die_rule_versions(version)
);
CREATE TABLE IF NOT EXISTS cavity_checkpoints (
    ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL, revision INTEGER NOT NULL,
    watermark_ts_ms INTEGER NOT NULL, zone_summary_json TEXT NOT NULL, flow_state_json TEXT NOT NULL,
    state_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL, is_superseded INTEGER NOT NULL DEFAULT 0,
    UNIQUE(rule_version, revision), FOREIGN KEY (rule_version) REFERENCES die_rule_versions(version)
);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, rule_version TEXT NOT NULL,
    batch_key TEXT NOT NULL, detail_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS shot_ledger (
    ledger_id INTEGER PRIMARY KEY AUTOINCREMENT,
    shot_id TEXT NOT NULL, batch_key TEXT NOT NULL, rule_version TEXT NOT NULL,
    zone_id TEXT NOT NULL, channel_id TEXT NOT NULL DEFAULT 'tc-01',
    event_ts_ms INTEGER NOT NULL, seq INTEGER NOT NULL,
    q_flux TEXT NOT NULL, q_temp_c TEXT NOT NULL, q_flow_lpm TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'posted',
    withdraw_key TEXT, withdrawn_at_ms INTEGER,
    UNIQUE(batch_key, shot_id, zone_id, channel_id),
    FOREIGN KEY (batch_key) REFERENCES shot_commits(batch_key)
);
CREATE TABLE IF NOT EXISTS batch_accumulator_snapshots (
    batch_key TEXT PRIMARY KEY, rule_version TEXT NOT NULL,
    accumulators_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL,
    FOREIGN KEY (batch_key) REFERENCES shot_commits(batch_key)
);
CREATE TABLE IF NOT EXISTS shot_withdrawals (
    withdraw_key TEXT PRIMARY KEY,
    shot_id TEXT NOT NULL, batch_key TEXT NOT NULL, rule_version TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL, state_digest TEXT NOT NULL,
    withdrawn_rows INTEGER NOT NULL, created_at_ms INTEGER NOT NULL,
    UNIQUE(rule_version, shot_id)
);
CREATE INDEX IF NOT EXISTS idx_commits_version ON shot_commits(rule_version, status);
CREATE INDEX IF NOT EXISTS idx_ckpts_version_rev ON cavity_checkpoints(rule_version, is_superseded, revision);
CREATE INDEX IF NOT EXISTS idx_ledger_shot ON shot_ledger(shot_id, status);
CREATE INDEX IF NOT EXISTS idx_ledger_version_status ON shot_ledger(rule_version, status);
CREATE INDEX IF NOT EXISTS idx_withdrawals_shot ON shot_withdrawals(rule_version, shot_id);
"""


def _now_ms() -> int:
    return int(time.time() * 1000)


class DiecastCheckpointStore:
    """Transactional SQLite WAL repository for die rule versions and cavity checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.executescript(SCHEMA_SQL)
        cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM die_rule_versions").fetchone()
        if cnt and int(cnt["cnt"]) == 0:
            self.register_rule_version("v1", 185.0, 235.0, 1.5, 3.5, 6.0, True, "Initial HPDC rule")

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Cursor]:
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            yield cur
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        finally:
            cur.close()

    def _log_audit(self, cur: sqlite3.Cursor, event_type: str, rule_version: str, batch_key: str, detail: dict[str, Any], ts: int) -> None:
        cur.execute(
            "INSERT INTO audit_events (event_type, rule_version, batch_key, detail_json, created_at_ms) VALUES (?, ?, ?, ?, ?)",
            (event_type, rule_version, batch_key, json.dumps(detail, sort_keys=True), ts),
        )

    def register_rule_version(
        self, version: str, target_flux_kw_m2: float, target_temp_c: float, max_grad_norm: float,
        drift_sigma_limit: float, max_z_clip: float = 6.0, activate: bool = True, note: str = "",
    ) -> DieRuleRecord:
        now = _now_ms()
        with self._write_tx() as cur:
            if activate:
                cur.execute("UPDATE die_rule_versions SET is_active = 0")
            cur.execute(
                "INSERT INTO die_rule_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (version, float(target_flux_kw_m2), float(target_temp_c), float(max_grad_norm),
                 float(drift_sigma_limit), float(max_z_clip), 1 if activate else 0, now, note),
            )
            self._log_audit(cur, "RULE_REGISTERED", version, "", {"activate": activate, "note": note}, now)
        return self.get_rule_version(version)

    def get_rule_version(self, version: str) -> DieRuleRecord:
        row = self._conn.execute("SELECT * FROM die_rule_versions WHERE version = ?", (version,)).fetchone()
        if row is None:
            raise RuleVersionNotFoundError(f"Unknown die rule version: {version}")
        return self._row_to_rule(row)

    def get_active_rule(self) -> DieRuleRecord:
        row = self._conn.execute("SELECT * FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise RuleVersionNotFoundError("No active die rule version found")
        return self._row_to_rule(row)

    def list_rule_versions(self) -> list[DieRuleRecord]:
        rows = self._conn.execute("SELECT * FROM die_rule_versions ORDER BY created_at_ms ASC, version ASC").fetchall()
        return [self._row_to_rule(r) for r in rows]

    def get_latest_checkpoint(self, rule_version: str | None = None) -> CavityCheckpointRecord | None:
        target_ver = rule_version or self.get_active_rule().version
        row = self._conn.execute(
            "SELECT * FROM cavity_checkpoints WHERE rule_version = ? AND is_superseded = 0 ORDER BY revision DESC LIMIT 1",
            (target_ver,),
        ).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def _insert_checkpoint(
        self, cur: sqlite3.Cursor, rule_version: str, revision: int, watermark_ts_ms: int,
        zone_summary: dict[str, Any], flow_state: dict[str, Any], state_digest: str, ts: int,
    ) -> None:
        cur.execute(
            "INSERT INTO cavity_checkpoints (rule_version, revision, watermark_ts_ms, zone_summary_json, flow_state_json, state_digest, created_at_ms, is_superseded) VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
            (rule_version, revision, int(watermark_ts_ms), json.dumps(zone_summary, sort_keys=True),
             json.dumps(flow_state, sort_keys=True), state_digest, ts),
        )

    def _current_revision(self, cur: sqlite3.Cursor, rule_version: str) -> int:
        row = cur.execute(
            "SELECT COALESCE(MAX(revision), 0) AS max_rev FROM cavity_checkpoints WHERE rule_version = ? AND is_superseded = 0",
            (rule_version,),
        ).fetchone()
        return int(row["max_rev"]) if row else 0

    def commit_shot_batch(
        self, batch_key: str, rule_version: str, expected_revision: int, watermark_ts_ms: int,
        shot_count: int, payload_digest: str, state_digest: str,
        zone_summary: dict[str, Any], flow_state: dict[str, Any],
        ledger_rows: list[ShotLedgerEntry] | tuple[ShotLedgerEntry, ...] | None = None,
        batch_accumulators: dict[str, dict[str, Any]] | None = None,
    ) -> CommitOutcome:
        now = _now_ms()
        with self._write_tx() as cur:
            active_row = cur.execute("SELECT version FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if active_row is None or str(active_row["version"]) != rule_version:
                raise OptimisticLockError(f"Rule version mismatch: submitted={rule_version}")
            existing = cur.execute("SELECT * FROM shot_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) == payload_digest and str(existing["rule_version"]) == rule_version:
                    return CommitOutcome(batch_key, False, True, self._current_revision(cur, rule_version) or expected_revision, rule_version, str(existing["state_digest"]))
                raise IdempotencyConflictError(f"Batch key '{batch_key}' already committed with different payload")
            current_rev = self._current_revision(cur, rule_version)
            if current_rev != expected_revision:
                raise OptimisticLockError(f"Stale revision for {rule_version}: expected={expected_revision}, actual={current_rev}")
            next_rev = current_rev + 1
            cur.execute(
                "INSERT INTO shot_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_key, rule_version, int(watermark_ts_ms), int(shot_count),
                 CommitStatus.COMMITTED.value, state_digest, payload_digest, now),
            )
            if ledger_rows:
                cur.executemany(
                    "INSERT INTO shot_ledger "
                    "(shot_id, batch_key, rule_version, zone_id, channel_id, event_ts_ms, seq, "
                    " q_flux, q_temp_c, q_flow_lpm, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'posted')",
                    [
                        (
                            row.shot_id, row.batch_key, row.rule_version, row.zone_id, row.channel_id,
                            int(row.event_ts_ms), int(row.seq), row.q_flux, row.q_temp_c, row.q_flow_lpm,
                        )
                        for row in ledger_rows
                    ],
                )
            if batch_accumulators is not None:
                cur.execute(
                    "INSERT INTO batch_accumulator_snapshots (batch_key, rule_version, accumulators_json, created_at_ms) "
                    "VALUES (?, ?, ?, ?)",
                    (batch_key, rule_version, json.dumps(batch_accumulators, sort_keys=True), now),
                )
            self._insert_checkpoint(cur, rule_version, next_rev, watermark_ts_ms, zone_summary, flow_state, state_digest, now)
            self._log_audit(cur, "BATCH_COMMITTED", rule_version, batch_key, {"revision": next_rev, "shot_count": shot_count}, now)
            return CommitOutcome(batch_key, True, False, next_rev, rule_version, state_digest)

    def retract_commit(
        self, batch_key: str, reason: str,
        updated_zone_summary: dict[str, Any], updated_flow_state: dict[str, Any], updated_digest: str,
    ) -> ShotCommitRecord:
        now = _now_ms()
        with self._write_tx() as cur:
            row = cur.execute("SELECT * FROM shot_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown batch_key for retraction: {batch_key}")
            rule_version = str(row["rule_version"])
            cur.execute("UPDATE shot_commits SET status = ?, state_digest = ? WHERE batch_key = ?", (CommitStatus.RETRACTED.value, updated_digest, batch_key))
            next_rev = self._current_revision(cur, rule_version) + 1
            self._insert_checkpoint(cur, rule_version, next_rev, int(row["watermark_ts_ms"]), updated_zone_summary, updated_flow_state, updated_digest, now)
            self._log_audit(cur, "BATCH_RETRACTED", rule_version, batch_key, {"reason": reason, "revision": next_rev}, now)
            return self._row_to_commit(cur.execute("SELECT * FROM shot_commits WHERE batch_key = ?", (batch_key,)).fetchone())

    def get_commit(self, batch_key: str) -> ShotCommitRecord | None:
        row = self._conn.execute("SELECT * FROM shot_commits WHERE batch_key = ?", (batch_key,)).fetchone()
        return self._row_to_commit(row) if row is not None else None

    def list_shot_ledger(
        self,
        shot_id: str | None = None,
        rule_version: str | None = None,
        batch_key: str | None = None,
    ) -> list[ShotLedgerEntry]:
        sql = "SELECT * FROM shot_ledger WHERE 1 = 1"
        params: list[Any] = []
        if shot_id is not None:
            sql += " AND shot_id = ?"
            params.append(shot_id)
        if rule_version is not None:
            sql += " AND rule_version = ?"
            params.append(rule_version)
        if batch_key is not None:
            sql += " AND batch_key = ?"
            params.append(batch_key)
        sql += " ORDER BY batch_key ASC, seq ASC, ledger_id ASC"
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_ledger(r) for r in rows]

    def get_batch_accumulators(self, batch_key: str) -> dict[str, dict[str, Any]] | None:
        row = self._conn.execute(
            "SELECT accumulators_json FROM batch_accumulator_snapshots WHERE batch_key = ?", (batch_key,)
        ).fetchone()
        if row is None:
            return None
        payload = json.loads(str(row["accumulators_json"]))
        return payload if isinstance(payload, dict) else {}

    def update_batch_accumulators(self, cur: sqlite3.Cursor, batch_key: str, accumulators_json: dict[str, Any], ts: int) -> None:
        cur.execute(
            "UPDATE batch_accumulator_snapshots SET accumulators_json = ? WHERE batch_key = ?",
            (json.dumps(accumulators_json, sort_keys=True), batch_key),
        )

    def list_committed_batch_order(self, rule_version: str) -> list[str]:
        """Return committed (not batch-retracted/superseded) batch keys in original commit order."""
        rows = self._conn.execute(
            "SELECT batch_key FROM shot_commits WHERE rule_version = ? AND status = ? ORDER BY rowid ASC",
            (rule_version, CommitStatus.COMMITTED.value),
        ).fetchall()
        return [str(r["batch_key"]) for r in rows]

    def get_shot_withdrawal(
        self,
        withdraw_key: str | None = None,
        shot_id: str | None = None,
        rule_version: str | None = None,
    ) -> ShotWithdrawalRecord | None:
        if withdraw_key is not None:
            row = self._conn.execute("SELECT * FROM shot_withdrawals WHERE withdraw_key = ?", (withdraw_key,)).fetchone()
            return self._row_to_withdrawal(row) if row is not None else None
        if shot_id is not None and rule_version is not None:
            row = self._conn.execute(
                "SELECT * FROM shot_withdrawals WHERE rule_version = ? AND shot_id = ? ORDER BY created_at_ms ASC LIMIT 1",
                (rule_version, shot_id),
            ).fetchone()
            return self._row_to_withdrawal(row) if row is not None else None
        return None

    def list_withdrawals(self, rule_version: str | None = None) -> list[ShotWithdrawalRecord]:
        if rule_version:
            rows = self._conn.execute(
                "SELECT * FROM shot_withdrawals WHERE rule_version = ? ORDER BY created_at_ms ASC, rowid ASC",
                (rule_version,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM shot_withdrawals ORDER BY created_at_ms ASC, rowid ASC"
            ).fetchall()
        return [self._row_to_withdrawal(r) for r in rows]

    def record_shot_withdrawal(
        self,
        *,
        withdraw_key: str,
        shot_id: str,
        batch_key: str,
        rule_version: str,
        reason: str,
        expected_revision: int,
        watermark_ts_ms: int,
        withdrawn_row_ids: list[int],
        corrected_batch_accumulators: dict[str, dict[str, Any]],
        zone_summary: dict[str, Any],
        flow_state: dict[str, Any],
        state_digest: str,
    ) -> WithdrawalOutcome:
        """Atomically mark a shot withdrawn, correct batch accumulators, and append a checkpoint."""
        now = _now_ms()
        with self._write_tx() as cur:
            active_row = cur.execute("SELECT version FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if active_row is None or str(active_row["version"]) != rule_version:
                raise WithdrawalConflictError(
                    f"Withdrawal of shot '{shot_id}' targets {rule_version} but active version is "
                    f"{str(active_row['version']) if active_row else '<none>'}; rollback won the conflict"
                )
            current_rev = self._current_revision(cur, rule_version)
            if current_rev != int(expected_revision):
                raise OptimisticLockError(
                    f"Stale revision for withdrawal {shot_id}: expected={expected_revision}, actual={current_rev}"
                )
            existing_key = cur.execute(
                "SELECT * FROM shot_withdrawals WHERE withdraw_key = ?", (withdraw_key,)
            ).fetchone()
            if existing_key is not None:
                if str(existing_key["shot_id"]) == shot_id:
                    return WithdrawalOutcome(self._row_to_withdrawal(existing_key), False, True)
                raise IdempotencyConflictError(
                    f"withdraw_key '{withdraw_key}' already bound to shot "
                    f"'{existing_key['shot_id']}' and cannot be reused for '{shot_id}'"
                )
            existing_shot = cur.execute(
                "SELECT * FROM shot_withdrawals WHERE rule_version = ? AND shot_id = ?", (rule_version, shot_id)
            ).fetchone()
            if existing_shot is not None:
                record = self._row_to_withdrawal(existing_shot)
                return WithdrawalOutcome(record, False, True)

            batch_row = cur.execute("SELECT * FROM shot_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if batch_row is None or str(batch_row["rule_version"]) != rule_version:
                raise ShotNotPostedError(f"Shot '{shot_id}' batch '{batch_key}' is not a committed ledger batch")

            placeholders = ",".join("?" for _ in withdrawn_row_ids)
            cur.execute(
                f"UPDATE shot_ledger SET status = 'withdrawn', withdraw_key = ?, withdrawn_at_ms = ? "
                f"WHERE ledger_id IN ({placeholders}) AND status = 'posted'",
                [withdraw_key, now, *withdrawn_row_ids],
            )
            for affected_batch, acc_payload in corrected_batch_accumulators.items():
                self.update_batch_accumulators(cur, affected_batch, acc_payload, now)

            next_rev = current_rev + 1
            self._insert_checkpoint(
                cur, rule_version, next_rev, int(watermark_ts_ms),
                zone_summary, flow_state, state_digest, now,
            )
            cur.execute(
                "INSERT INTO shot_withdrawals "
                "(withdraw_key, shot_id, batch_key, rule_version, reason, revision, state_digest, "
                " withdrawn_rows, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (withdraw_key, shot_id, batch_key, rule_version, reason, next_rev, state_digest,
                 len(withdrawn_row_ids), now),
            )
            self._log_audit(
                cur, "SHOT_WITHDRAWN", rule_version, batch_key,
                {"shot_id": shot_id, "withdraw_key": withdraw_key, "reason": reason,
                 "revision": next_rev, "withdrawn_rows": len(withdrawn_row_ids)},
                now,
            )
            record = ShotWithdrawalRecord(
                withdraw_key, shot_id, batch_key, rule_version, reason, next_rev,
                state_digest, len(withdrawn_row_ids), now,
            )
            return WithdrawalOutcome(record, True, False)

    def rollback_to_version(self, target_version: str, reason: str = "") -> RollbackOutcome:
        now = _now_ms()
        with self._write_tx() as cur:
            if cur.execute("SELECT version FROM die_rule_versions WHERE version = ?", (target_version,)).fetchone() is None:
                raise RuleVersionNotFoundError(f"Cannot rollback to unknown version: {target_version}")
            current = cur.execute("SELECT version FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            from_version = str(current["version"]) if current else target_version
            invalidated = 0
            if from_version != target_version:
                res = cur.execute(
                    "UPDATE shot_commits SET status = ? WHERE rule_version = ? AND status = ?",
                    (CommitStatus.SUPERSEDED.value, from_version, CommitStatus.COMMITTED.value),
                )
                invalidated = int(res.rowcount)
                cur.execute("UPDATE cavity_checkpoints SET is_superseded = 1 WHERE rule_version = ?", (from_version,))
            cur.execute("UPDATE die_rule_versions SET is_active = 0")
            cur.execute("UPDATE die_rule_versions SET is_active = 1 WHERE version = ?", (target_version,))
            restored_row = cur.execute(
                "SELECT * FROM cavity_checkpoints WHERE rule_version = ? AND is_superseded = 0 ORDER BY revision DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            restored_ckpt = self._row_to_checkpoint(restored_row) if restored_row else None
            self._log_audit(
                cur, "RULE_ROLLBACK", target_version, "",
                {"from_version": from_version, "to_version": target_version, "invalidated_batches": invalidated, "reason": reason},
                now,
            )
            return RollbackOutcome(
                from_version, target_version, restored_ckpt.revision if restored_ckpt else 0,
                invalidated, restored_ckpt.state_digest if restored_ckpt else "", restored_ckpt,
            )

    def list_audit_events(self, limit: int = 50) -> list[AuditEventRecord]:
        rows = self._conn.execute("SELECT * FROM audit_events ORDER BY event_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            AuditEventRecord(int(r["event_id"]), str(r["event_type"]), str(r["rule_version"]),
                             str(r["batch_key"]), str(r["detail_json"]), int(r["created_at_ms"]))
            for r in rows
        ]

    def list_commits(self, rule_version: str | None = None) -> list[ShotCommitRecord]:
        if rule_version:
            rows = self._conn.execute("SELECT * FROM shot_commits WHERE rule_version = ? ORDER BY committed_at_ms ASC", (rule_version,)).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM shot_commits ORDER BY committed_at_ms ASC").fetchall()
        return [self._row_to_commit(r) for r in rows]

    @staticmethod
    def _row_to_rule(r: sqlite3.Row) -> DieRuleRecord:
        return DieRuleRecord(
            str(r["version"]), float(r["target_flux_kw_m2"]), float(r["target_temp_c"]),
            float(r["max_grad_norm"]), float(r["drift_sigma_limit"]), float(r["max_z_clip"]),
            bool(r["is_active"]), int(r["created_at_ms"]), str(r["note"]),
        )

    @staticmethod
    def _row_to_commit(r: sqlite3.Row) -> ShotCommitRecord:
        return ShotCommitRecord(
            str(r["batch_key"]), str(r["rule_version"]), int(r["watermark_ts_ms"]), int(r["shot_count"]),
            CommitStatus(str(r["status"])), str(r["state_digest"]), str(r["payload_digest"]), int(r["committed_at_ms"]),
        )

    @staticmethod
    def _row_to_checkpoint(r: sqlite3.Row) -> CavityCheckpointRecord:
        return CavityCheckpointRecord(
            int(r["ckpt_id"]), str(r["rule_version"]), int(r["revision"]), int(r["watermark_ts_ms"]),
            str(r["zone_summary_json"]), str(r["flow_state_json"]), str(r["state_digest"]), int(r["created_at_ms"]),
        )

    @staticmethod
    def _row_to_ledger(r: sqlite3.Row) -> ShotLedgerEntry:
        return ShotLedgerEntry(
            shot_id=str(r["shot_id"]), batch_key=str(r["batch_key"]), rule_version=str(r["rule_version"]),
            zone_id=str(r["zone_id"]), channel_id=str(r["channel_id"]), event_ts_ms=int(r["event_ts_ms"]),
            seq=int(r["seq"]), q_flux=str(r["q_flux"]), q_temp_c=str(r["q_temp_c"]),
            q_flow_lpm=str(r["q_flow_lpm"]), status=str(r["status"]),
            withdraw_key=str(r["withdraw_key"]) if r["withdraw_key"] is not None else None,
            withdrawn_at_ms=int(r["withdrawn_at_ms"]) if r["withdrawn_at_ms"] is not None else None,
            ledger_id=int(r["ledger_id"]),
        )

    @staticmethod
    def _row_to_withdrawal(r: sqlite3.Row) -> ShotWithdrawalRecord:
        return ShotWithdrawalRecord(
            withdraw_key=str(r["withdraw_key"]), shot_id=str(r["shot_id"]), batch_key=str(r["batch_key"]),
            rule_version=str(r["rule_version"]), reason=str(r["reason"]), revision=int(r["revision"]),
            state_digest=str(r["state_digest"]), withdrawn_rows=int(r["withdrawn_rows"]),
            created_at_ms=int(r["created_at_ms"]),
        )
