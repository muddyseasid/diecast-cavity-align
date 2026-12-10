"""Data contracts and domain exceptions for die-casting checkpoint persistence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class CommitStatus(str, Enum):
    """Lifecycle status for a persisted shot-batch commit."""

    COMMITTED = "committed"
    RETRACTED = "retracted"
    SUPERSEDED = "superseded"


class OptimisticLockError(RuntimeError):
    """Raised when a concurrent checkpoint write references a stale revision."""


class IdempotencyConflictError(ValueError):
    """Raised when an existing batch_key is replayed with a mismatched digest."""


class RuleVersionNotFoundError(KeyError):
    """Raised when a requested die calibration rule version does not exist."""


class ShotNotPostedError(KeyError):
    """Raised when a withdrawal targets a shot that has no committed ledger row."""


class WithdrawalConflictError(RuntimeError):
    """Raised when a withdrawal loses a race against rule rollback or a stale revision."""


@dataclass(frozen=True)
class DieRuleRecord:
    """Versioned die thermal calibration rule propagated across pipeline modules."""

    version: str
    target_flux_kw_m2: float
    target_temp_c: float
    max_grad_norm: float
    drift_sigma_limit: float
    max_z_clip: float
    is_active: bool
    created_at_ms: int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version, "target_flux_kw_m2": self.target_flux_kw_m2,
            "target_temp_c": self.target_temp_c, "max_grad_norm": self.max_grad_norm,
            "drift_sigma_limit": self.drift_sigma_limit, "max_z_clip": self.max_z_clip,
            "is_active": self.is_active, "created_at_ms": self.created_at_ms, "note": self.note,
        }


@dataclass(frozen=True)
class ShotCommitRecord:
    """Committed micro-batch or shard ledger record."""

    batch_key: str
    rule_version: str
    watermark_ts_ms: int
    shot_count: int
    status: CommitStatus
    state_digest: str
    payload_digest: str
    committed_at_ms: int


@dataclass(frozen=True)
class CavityCheckpointRecord:
    """Point-in-time checkpoint snapshot of cavity accumulators and cooling flows."""

    ckpt_id: int
    rule_version: str
    revision: int
    watermark_ts_ms: int
    zone_summary_json: str
    flow_state_json: str
    state_digest: str
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ckpt_id": self.ckpt_id, "rule_version": self.rule_version, "revision": self.revision,
            "watermark_ts_ms": self.watermark_ts_ms, "zone_summary_json": self.zone_summary_json,
            "flow_state_json": self.flow_state_json, "state_digest": self.state_digest,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class CommitOutcome:
    """Result returned after committing or idempotently replaying a shot batch."""

    batch_key: str
    applied: bool
    idempotent_replay: bool
    revision: int
    rule_version: str
    state_digest: str


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of rolling back active rule version and isolating stale state."""

    from_version: str
    to_version: str
    restored_revision: int
    invalidated_batches: int
    restored_digest: str
    restored_checkpoint: CavityCheckpointRecord | None


@dataclass(frozen=True)
class AuditEventRecord:
    """Structured audit log entry stored in SQLite for compliance and replay."""

    event_id: int
    event_type: str
    rule_version: str
    batch_key: str
    detail_json: str
    created_at_ms: int


@dataclass(frozen=True)
class ShotLedgerEntry:
    """One exact 24-bit-fixed-point contribution row of a posted shot reading."""

    shot_id: str
    batch_key: str
    rule_version: str
    zone_id: str
    channel_id: str
    event_ts_ms: int
    seq: int
    q_flux: str
    q_temp_c: str
    q_flow_lpm: str
    status: str = "posted"
    withdraw_key: str | None = None
    withdrawn_at_ms: int | None = None
    ledger_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ledger_id": self.ledger_id, "shot_id": self.shot_id, "batch_key": self.batch_key,
            "rule_version": self.rule_version, "zone_id": self.zone_id, "channel_id": self.channel_id,
            "event_ts_ms": self.event_ts_ms, "seq": self.seq, "q_flux": self.q_flux,
            "q_temp_c": self.q_temp_c, "q_flow_lpm": self.q_flow_lpm, "status": self.status,
            "withdraw_key": self.withdraw_key, "withdrawn_at_ms": self.withdrawn_at_ms,
        }


@dataclass(frozen=True)
class ShotWithdrawalRecord:
    """Durable, idempotent receipt for a single shot-cycle withdrawal."""

    withdraw_key: str
    shot_id: str
    batch_key: str
    rule_version: str
    reason: str
    revision: int
    state_digest: str
    withdrawn_rows: int
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "withdraw_key": self.withdraw_key,
            "shot_id": self.shot_id,
            "batch_key": self.batch_key,
            "rule_version": self.rule_version,
            "reason": self.reason,
            "revision": self.revision,
            "state_digest": self.state_digest,
            "withdrawn_rows": self.withdrawn_rows,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class WithdrawalOutcome:
    """Result of persisting a shot withdrawal; ``replayed`` marks an idempotent retry."""

    record: ShotWithdrawalRecord
    applied: bool
    idempotent_replay: bool
