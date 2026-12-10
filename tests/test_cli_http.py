"""End-to-end tests for CLI subcommands and pure-stdlib HTTP API routes."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from diecast_cavity_align.cli import run_cli
from diecast_cavity_align.engine import DiecastAlignmentEngine
from diecast_cavity_align.http_api import DiecastHttpRouter, create_http_server


def _sample_shot_payload(batch_key: str, base_ts: int = 1_700_000_000_000) -> bytes:
    body = {
        "batch_key": batch_key,
        "watermark_ts_ms": base_ts + 500,
        "readings": [
            {
                "shot_id": f"{batch_key}-s1",
                "event_ts_ms": base_ts + 100,
                "shard_id": "shard-a",
                "zone_id": "zone-fixed-gate",
                "channel_id": "tc-01",
                "cavity_role": "gate_runner",
                "flux_kw_m2": 188.5,
                "mold_temp_c": 238.0,
                "coolant_flow_lpm": 19.5,
            },
            {
                "shot_id": f"{batch_key}-s2",
                "event_ts_ms": base_ts + 200,
                "shard_id": "shard-b",
                "zone_id": "zone-moving-core",
                "channel_id": "tc-02",
                "cavity_role": "moving_half",
                "flux_kw_m2": 182.0,
                "mold_temp_c": 231.5,
                "coolant_flow_lpm": 17.5,
            },
            {
                "shot_id": f"{batch_key}-pad",
                "event_ts_ms": base_ts + 250,
                "shard_id": "shard-b",
                "zone_id": "zone-moving-core",
                "channel_id": "tc-pad",
                "cavity_role": "moving_half",
                "flux_kw_m2": -999.0,
                "mold_temp_c": 100.0,
                "coolant_flow_lpm": 0.0,
                "flag": "dry_cycle",
            },
        ],
    }
    return json.dumps(body).encode("utf-8")


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = DiecastAlignmentEngine(":memory:")
        self.router = DiecastHttpRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()

    def test_cli_demo_returns_parity_passed_summary(self) -> None:
        code, payload = run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertTrue(payload["parity_all_passed"])
        self.assertEqual(payload["active_rule_version"], "v1")
        self.assertGreater(payload["accepted_shots"], 0)
        self.assertGreater(payload["future_fenced_shots"], 0)

    def test_cli_bench_and_fault_replay_succeed(self) -> None:
        code_b, bench_out = run_cli(["bench", "--items", "120", "--batches", "6"])
        self.assertEqual(code_b, 0)
        self.assertIn("benchmark", bench_out)

        code_f, fault_out = run_cli(["fault-replay", "--shots", "32"])
        self.assertEqual(code_f, 0)
        self.assertTrue(fault_out["all_passed"])

    def test_http_healthz_and_routes_catalog(self) -> None:
        status_h, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(health["status"], "ok")

        status_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/v1/diecast/shots", paths)
        self.assertIn("/api/v1/diecast/checkpoint", paths)
        self.assertIn("/api/v1/diecast/audit", paths)
        self.assertIn("/api/v1/diecast/rollback", paths)

    def test_http_submit_shots_checkpoint_and_audit_flow(self) -> None:
        status_p, post_res = self.router.dispatch(
            "POST", "/api/v1/diecast/shots", _sample_shot_payload("http-batch-1")
        )
        self.assertEqual(status_p, 200)
        self.assertEqual(post_res["accepted_count"], 2)
        self.assertEqual(post_res["masked_out_count"], 1)
        self.assertEqual(post_res["revision"], 1)

        status_c, ckpt = self.router.dispatch("GET", "/api/v1/diecast/checkpoint")
        self.assertEqual(status_c, 200)
        self.assertEqual(ckpt["revision"], 1)
        self.assertEqual(ckpt["state_digest"], post_res["state_digest"])

        status_a, audit = self.router.dispatch("GET", "/api/v1/diecast/audit?limit=10")
        self.assertEqual(status_a, 200)
        self.assertEqual(audit["commit_count"], 1)

    def test_http_rollback_endpoint_restores_previous_rule_state(self) -> None:
        self.router.dispatch("POST", "/api/v1/diecast/shots", _sample_shot_payload("rb-v1"))
        v1_digest = self.engine.get_checkpoint_view()["state_digest"]

        self.engine.register_and_activate_rule(
            version="v2",
            target_flux_kw_m2=196.0,
            target_temp_c=244.0,
            max_grad_norm=1.1,
            drift_sigma_limit=2.8,
            note="Trial calibration",
        )
        self.router.dispatch(
            "POST", "/api/v1/diecast/shots", _sample_shot_payload("rb-v2", base_ts=1_700_000_010_000)
        )

        rb_body = json.dumps({"target_version": "v1", "reason": "Revert trial"}).encode("utf-8")
        status_rb, rb_res = self.router.dispatch("POST", "/api/v1/diecast/rollback", rb_body)
        self.assertEqual(status_rb, 200)
        self.assertEqual(rb_res["to_version"], "v1")
        self.assertEqual(rb_res["current_state_digest"], v1_digest)

    def test_http_unknown_route_and_bad_payload_return_error_codes(self) -> None:
        status_404, _ = self.router.dispatch("GET", "/api/v1/diecast/nonexistent")
        self.assertEqual(status_404, 404)

        status_400, _ = self.router.dispatch("POST", "/api/v1/diecast/shots", b"{bad json")
        self.assertEqual(status_400, 400)

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        server = create_http_server(self.engine, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
