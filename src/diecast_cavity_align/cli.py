"""Command-line interface for die-casting cavity thermal alignment and verification."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from diecast_cavity_align.cavity_replay_bench import CavityReplayBench
from diecast_cavity_align.engine import DiecastAlignmentEngine
from diecast_cavity_align.http_api import create_http_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diecast-cavity-align",
        description="High-pressure die-casting aluminum mold cavity thermal alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run synthetic HPDC cavity alignment demo pipeline")
    p_demo.add_argument("--db", default=":memory:", help="SQLite path (default: :memory:)")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and O(N) memory")
    p_bench.add_argument("--items", type=int, default=600, help="Total streaming shots")
    p_bench.add_argument("--batches", type=int, default=20, help="Number of micro-batches")
    p_bench.add_argument(
        "--scaling-check",
        action="store_true",
        help="Also compare N vs 2N tracemalloc peak ratio",
    )

    p_fault = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify single/micro/full/shuffled/sharded/masked parity, retraction, and rollback",
    )
    p_fault.add_argument("--shots", type=int, default=64, help="Synthetic shots per parity run")
    p_fault.add_argument("--seed", type=int, default=9907, help="Deterministic RNG seed")

    p_serve = sub.add_parser("serve", help="Start HTTP diagnostic and alignment control server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("DIECAST_DB_PATH", ":memory:"),
        help="SQLite WAL file path",
    )

    p_withdraw = sub.add_parser(
        "withdraw",
        help="Withdraw a posted bad shot and recompute corrected statistics and valve openings",
    )
    p_withdraw.add_argument("--db", default=os.environ.get("DIECAST_DB_PATH", ":memory:"), help="SQLite path")
    p_withdraw.add_argument("--shot-id", required=True, help="Posted shot cycle identifier to withdraw")
    p_withdraw.add_argument("--batch-key", default=None, help="Optional batch key disambiguator")
    p_withdraw.add_argument("--reason", default="", help="Withdrawal reason recorded in audit")
    p_withdraw.add_argument("--withdraw-key", default=None, help="Client idempotency key for retry safety")
    p_withdraw.add_argument("--expected-revision", type=int, default=None, help="Optimistic checkpoint revision")
    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object]]:
    """Execute CLI command and return (exit_code, structured_payload)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        engine = DiecastAlignmentEngine(db_path=args.db)
        try:
            payload = engine.run_demo_scenario()
            return (0 if payload["parity_all_passed"] else 1), payload
        finally:
            engine.close()

    if args.command == "bench":
        bench = CavityReplayBench()
        items = max(10, int(args.items))
        batches = max(1, int(args.batches))
        batch_size = max(1, items // batches)
        run = bench.benchmark_streaming(item_count=items, batch_size=batch_size)
        payload: dict[str, object] = {"benchmark": run.to_dict()}
        if args.scaling_check:
            scaling = bench.benchmark_memory_scaling(
                base_items=max(120, items // 2),
                batch_size=batch_size,
            )
            payload["memory_scaling"] = scaling.to_dict()
        return 0, payload

    if args.command in ("fault-replay", "fuzz"):
        bench = CavityReplayBench()
        report = bench.run_fault_replay(num_shots=int(args.shots), seed=int(args.seed))
        return (0 if report.all_passed else 1), report.to_dict()

    if args.command == "withdraw":
        engine = DiecastAlignmentEngine(db_path=args.db)
        try:
            payload = engine.withdraw_shot(
                shot_id=args.shot_id,
                reason=args.reason,
                withdraw_key=args.withdraw_key,
                expected_revision=args.expected_revision,
                batch_key=args.batch_key,
            )
            return 0, payload
        except Exception as exc:  # CLI diagnostic boundary: surface structured error JSON
            return 1, {"error": f"{type(exc).__name__}: {exc}", "shot_id": args.shot_id}
        finally:
            engine.close()

    if args.command == "serve":
        engine = DiecastAlignmentEngine(db_path=args.db)
        server = create_http_server(engine, host=args.host, port=int(args.port))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            engine.close()
        return 0, {"status": "stopped"}

    return 2, {"error": f"Unsupported command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    if payload:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
