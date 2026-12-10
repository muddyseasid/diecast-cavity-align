"""Pure-stdlib HTTP diagnostic and control API server for die-casting thermal alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from diecast_cavity_align.diecast_ckpt_db import (
    IdempotencyConflictError,
    OptimisticLockError,
    RuleVersionNotFoundError,
    ShotNotPostedError,
    WithdrawalConflictError,
)
from diecast_cavity_align.die_zone_reducer import RuleVersionMismatchError
from diecast_cavity_align.engine import DiecastAlignmentEngine


WITHDRAW_PATHS = (
    "/api/v1/diecast/withdraw",
    "/api/v1/diecast/retract",
    "/api/v1/diecast/shots/withdraw",
    "/api/v1/diecast/shots/retract",
)


ROUTE_CATALOG = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version probe"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {
        "method": "POST",
        "path": "/api/v1/diecast/shots",
        "summary": "Submit a cavity thermocouple shot batch for alignment and checkpoint commit",
    },
    {
        "method": "POST",
        "path": "/api/v1/diecast/withdraw",
        "summary": "Withdraw a posted bad shot; exact-correct heat-flow variance and cooling valve openings",
    },
    {
        "method": "POST",
        "path": "/api/v1/diecast/retract",
        "summary": "Alias of /api/v1/diecast/withdraw using the retraction vocabulary",
    },
    {
        "method": "POST",
        "path": "/api/v1/diecast/shots/withdraw",
        "summary": "Nested alias of /api/v1/diecast/withdraw",
    },
    {
        "method": "POST",
        "path": "/api/v1/diecast/shots/retract",
        "summary": "Nested alias of /api/v1/diecast/withdraw",
    },
    {
        "method": "GET",
        "path": "/api/v1/diecast/checkpoint",
        "summary": "Inspect latest cavity thermal checkpoint, zone summaries, and cooling flows",
    },
    {
        "method": "GET",
        "path": "/api/v1/diecast/audit",
        "summary": "Inspect SQLite rule versions, shot commit ledger, withdrawals, and audit events",
    },
    {
        "method": "POST",
        "path": "/api/v1/diecast/rollback",
        "summary": "Roll back active die calibration rule version and isolate stale state",
    },
)


class DiecastHttpRouter:
    """Framework-free request dispatcher callable directly in tests or via ThreadingHTTPServer."""

    def __init__(self, engine: DiecastAlignmentEngine) -> None:
        self._engine = engine

    @property
    def engine(self) -> DiecastAlignmentEngine:
        return self._engine

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes | None = None,
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "diecast-cavity-align",
                "active_rule_version": self._engine.active_rule.version,
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

        if verb == "GET" and path == "/api/v1/diecast/checkpoint":
            return HTTPStatus.OK, self._engine.get_checkpoint_view()

        if verb == "GET" and path == "/api/v1/diecast/audit":
            limit_raw = (query.get("limit") or ["30"])[0]
            try:
                limit = max(1, min(200, int(limit_raw)))
            except ValueError:
                return HTTPStatus.BAD_REQUEST, {"error": "Invalid limit parameter"}
            return HTTPStatus.OK, self._engine.get_audit_view(limit=limit)

        if verb == "POST" and path == "/api/v1/diecast/shots":
            payload, err = self._parse_json_body(body)
            if err is not None:
                return HTTPStatus.BAD_REQUEST, {"error": err}
            batch_key = str(payload.get("batch_key", "")).strip()
            readings = payload.get("readings")
            if not batch_key or not isinstance(readings, list):
                return HTTPStatus.BAD_REQUEST, {
                    "error": "Payload must include non-empty 'batch_key' and list 'readings'"
                }
            watermark = payload.get("watermark_ts_ms")
            expected_rev = payload.get("expected_revision")
            try:
                result = self._engine.process_shot_batch(
                    batch_key=batch_key,
                    readings=readings,
                    watermark_ts_ms=int(watermark) if watermark is not None else None,
                    expected_revision=int(expected_rev) if expected_rev is not None else None,
                )
                return HTTPStatus.OK, result
            except (OptimisticLockError, IdempotencyConflictError) as exc:
                return HTTPStatus.CONFLICT, {"error": str(exc)}
            except (KeyError, ValueError, TypeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"Invalid shot payload: {exc}"}

        if verb == "POST" and path in WITHDRAW_PATHS:
            payload, err = self._parse_json_body(body)
            if err is not None:
                return HTTPStatus.BAD_REQUEST, {"error": err}
            shot_id = str(
                payload.get("shot_id")
                or payload.get("target_shot_id")
                or payload.get("shot")
                or ""
            ).strip()
            if not shot_id:
                return HTTPStatus.BAD_REQUEST, {
                    "error": "Payload must include non-empty 'shot_id' of an already posted shot"
                }
            withdraw_key = payload.get("withdraw_key") or payload.get("idempotency_key") or payload.get("request_id")
            batch_key = payload.get("batch_key")
            reason = str(payload.get("reason") or payload.get("note") or "")
            expected_revision = payload.get("expected_revision")
            try:
                result = self._engine.withdraw_shot(
                    shot_id=shot_id,
                    reason=reason,
                    withdraw_key=str(withdraw_key) if withdraw_key else None,
                    expected_revision=int(expected_revision) if expected_revision is not None else None,
                    batch_key=str(batch_key) if batch_key else None,
                )
                return HTTPStatus.OK, result
            except ShotNotPostedError as exc:
                message = str(exc.args[0]) if exc.args else str(exc)
                return HTTPStatus.NOT_FOUND, {"error": message, "code": "shot_not_posted", "shot_id": shot_id}
            except (WithdrawalConflictError, OptimisticLockError, IdempotencyConflictError, RuleVersionMismatchError) as exc:
                message = str(exc.args[0]) if exc.args else str(exc)
                return HTTPStatus.CONFLICT, {"error": message, "code": "withdrawal_conflict", "shot_id": shot_id}
            except (KeyError, ValueError, TypeError) as exc:
                return HTTPStatus.BAD_REQUEST, {"error": f"Invalid withdrawal payload: {exc}"}

        if verb == "POST" and path == "/api/v1/diecast/rollback":
            payload, err = self._parse_json_body(body)
            if err is not None:
                return HTTPStatus.BAD_REQUEST, {"error": err}
            target_version = str(payload.get("target_version", "")).strip()
            if not target_version:
                return HTTPStatus.BAD_REQUEST, {"error": "Payload must include 'target_version'"}
            reason = str(payload.get("reason", ""))
            try:
                result = self._engine.rollback_rule_version(
                    target_version=target_version,
                    reason=reason,
                )
                return HTTPStatus.OK, result
            except RuleVersionNotFoundError as exc:
                return HTTPStatus.NOT_FOUND, {"error": str(exc)}

        return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {verb} {path}"}

    @staticmethod
    def _parse_json_body(body: bytes | None) -> tuple[dict[str, Any], str | None]:
        if not body:
            return {}, "Request body is empty"
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {}, f"Malformed JSON body: {exc}"
        if not isinstance(parsed, dict):
            return {}, "JSON body must be an object"
        return parsed, None


def create_http_server(
    engine: DiecastAlignmentEngine,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer backed by DiecastHttpRouter."""
    router = DiecastHttpRouter(engine)

    class DiecastRequestHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status_code, payload = router.dispatch(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, int(port)), DiecastRequestHandler)
    return server
