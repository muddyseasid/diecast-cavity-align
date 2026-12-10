"""End-to-end tests for posted-shot withdrawal: ledger gating, idempotent retry,
exact variance/valve parity against the excluded-shot whole batch, rollback
concurrency conflict handling, late-sample preservation, persistence, and CLI."""

from __future__ import annotations

import json
import pathlib
import tempfile
import threading
import time
import unittest

from diecast_cavity_align.cli import run_cli
from diecast_cavity_align.engine import DiecastAlignmentEngine
from diecast_cavity_align.http_api import DiecastHttpRouter

BASE_TS = 1_700_000_000_000
WITHDRAW_PATH = "/api/v1/diecast/withdraw"


def _reading(
    shot_id: str,
    ts: int,
    zone_id: str,
    flux: float,
    temp_c: float,
    flow: float,
    *,
    role: str = "gate_runner",
    shard: str = "shard-a",
    flag: str | None = None,
) -> dict:
    row = {
        "shot_id": shot_id,
        "event_ts_ms": ts,
        "shard_id": shard,
        "zone_id": zone_id,
        "channel_id": "tc-01",
        "cavity_role": role,
        "flux_kw_m2": flux,
        "mold_temp_c": temp_c,
        "coolant_flow_lpm": flow,
    }
    if flag is not None:
        row["flag"] = flag
    return row


def _mixed_batch() -> list[dict]:
    """Three healthy readings across two zones plus one gross bad-shot outlier."""
    return [
        _reading("wd-s1", BASE_TS + 100, "zone-fixed-gate", 188.5, 238.0, 19.5),
        _reading("wd-s2", BASE_TS + 200, "zone-moving-core", 182.0, 231.5, 17.5, role="moving_half"),
        _reading("wd-s3", BASE_TS + 300, "zone-fixed-gate", 191.0, 240.0, 20.1, shard="shard-b"),
        _reading(
            "wd-bad", BASE_TS + 350, "zone-fixed-gate", 120.0, 195.0, 12.0, shard="shard-late"
        ),
        _reading(
            "wd-pad", BASE_TS + 250, "zone-moving-core", -999.0, 100.0, 0.0,
            role="moving_half", flag="dry_cycle",
        ),
    ]


def _clean_batch() -> list[dict]:
    return [row for row in _mixed_batch() if row["shot_id"] not in ("wd-bad", "wd-pad")]


def _post_json(router: DiecastHttpRouter, path: str, payload: dict) -> tuple[int, dict]:
    return router.dispatch("POST", path, json.dumps(payload).encode("utf-8"))


def _assert_counterfactual_parity(testcase: unittest.TestCase, actual_view: dict, reference_view: dict) -> None:
    """Withdrawal result must equal the run where the bad shot was never submitted."""
    testcase.assertEqual(actual_view["state_digest"], reference_view["state_digest"])
    testcase.assertEqual(
        set(actual_view["zone_summaries"]), set(reference_view["zone_summaries"])
    )
    for zone_id, ref_summary in reference_view["zone_summaries"].items():
        got_summary = actual_view["zone_summaries"][zone_id]
        testcase.assertEqual(got_summary["count"], ref_summary["count"])
        testcase.assertEqual(got_summary["digest"], ref_summary["digest"])
        testcase.assertLessEqual(abs(got_summary["mean_flux"] - ref_summary["mean_flux"]), 1e-12)
        testcase.assertLessEqual(abs(got_summary["variance_flux"] - ref_summary["variance_flux"]), 1e-12)
        testcase.assertLessEqual(abs(got_summary["mean_temp_c"] - ref_summary["mean_temp_c"]), 1e-12)
        got_flow = actual_view["flow_state"]["zone_flows"][zone_id]
        ref_flow = reference_view["flow_state"]["zone_flows"][zone_id]
        testcase.assertAlmostEqual(got_flow, ref_flow, places=12)
    testcase.assertEqual(
        actual_view["flow_state"]["global_step"], reference_view["flow_state"]["global_step"]
    )


class TestShotWithdrawalHttpContract(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = DiecastAlignmentEngine(":memory:")
        self.router = DiecastHttpRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()

    def test_routes_catalog_advertises_withdraw_contract_and_aliases(self) -> None:
        status, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        paths = {route["path"] for route in routes["routes"]}
        for path in (
            "/api/v1/diecast/withdraw",
            "/api/v1/diecast/retract",
            "/api/v1/diecast/shots/withdraw",
            "/api/v1/diecast/shots/retract",
        ):
            self.assertIn(path, paths)

    def test_withdraw_bad_shot_matches_clean_whole_batch_digest_variance_and_valve(self) -> None:
        ref_engine = DiecastAlignmentEngine(":memory:")
        try:
            status_post, posted = _post_json(
                self.router,
                "/api/v1/diecast/shots",
                {"batch_key": "wd-batch-1", "watermark_ts_ms": BASE_TS + 400, "readings": _mixed_batch()},
            )
            self.assertEqual(status_post, 200)
            # wd-s1/s2/s3 healthy + wd-bad gross outlier are all accepted; only the dry pad is masked.
            self.assertEqual(posted["accepted_count"], 4)
            self.assertEqual(posted["masked_out_count"], 1)
            self.assertEqual(posted["revision"], 1)

            ref_engine.process_shot_batch(
                "wd-clean-batch-1", _clean_batch(), watermark_ts_ms=BASE_TS + 400
            )
            reference_view = ref_engine.get_checkpoint_view()

            status_wd, withdrawn = _post_json(
                self.router, WITHDRAW_PATH,
                {"shot_id": "wd-bad", "reason": "gross cold-shut outlier"},
            )
            self.assertEqual(status_wd, 200)
            self.assertTrue(withdrawn["applied"])
            self.assertFalse(withdrawn["idempotent_replay"])
            self.assertEqual(withdrawn["revision"], 2)
            self.assertEqual(withdrawn["withdrawn_rows"], 1)
            self.assertEqual(withdrawn["state_digest"], reference_view["state_digest"])

            actual_view = self.engine.get_checkpoint_view()
            _assert_counterfactual_parity(self, actual_view, reference_view)
            # The valve opening delivered in the withdrawal response is the corrected opening.
            self.assertEqual(
                withdrawn["flow_state"]["zone_flows"], reference_view["flow_state"]["zone_flows"]
            )
            self.assertEqual(
                withdrawn["zone_summaries"]["zone-fixed-gate"]["variance_flux"],
                reference_view["zone_summaries"]["zone-fixed-gate"]["variance_flux"],
            )
        finally:
            ref_engine.close()

    def test_all_withdraw_alias_paths_dispatch_identically(self) -> None:
        _post_json(
            self.router, "/api/v1/diecast/shots",
            {"batch_key": "alias-batch", "watermark_ts_ms": BASE_TS + 400, "readings": _mixed_batch()},
        )
        for path in (
            "/api/v1/diecast/withdraw",
            "/api/v1/diecast/retract",
            "/api/v1/diecast/shots/withdraw",
            "/api/v1/diecast/shots/retract",
        ):
            engine = DiecastAlignmentEngine(":memory:")
            router = DiecastHttpRouter(engine)
            try:
                _post_json(
                    router, "/api/v1/diecast/shots",
                    {"batch_key": "alias-batch", "watermark_ts_ms": BASE_TS + 400, "readings": _mixed_batch()},
                )
                status, body = _post_json(router, path, {"shot_id": "wd-bad"})
                self.assertEqual(status, 200, msg=f"{path}: {body}")
                self.assertEqual(body["state_digest"], engine.get_checkpoint_view()["state_digest"])
            finally:
                engine.close()

    def test_withdraw_unknown_shot_returns_404_and_is_not_deducted(self) -> None:
        _post_json(
            self.router, "/api/v1/diecast/shots",
            {"batch_key": "unknown-batch", "watermark_ts_ms": BASE_TS + 400, "readings": _mixed_batch()},
        )
        status, body = _post_json(self.router, WITHDRAW_PATH, {"shot_id": "ghost-shot"})
        self.assertEqual(status, 404)
        self.assertEqual(body["code"], "shot_not_posted")

        view = self.engine.get_checkpoint_view()
        self.assertEqual(view["revision"], 1)
        self.assertEqual(view["zone_summaries"]["zone-fixed-gate"]["count"], 3)

    def test_masked_or_future_shot_is_not_a_posted_withdrawable_shot(self) -> None:
        _post_json(
            self.router, "/api/v1/diecast/shots",
            {"batch_key": "masked-batch", "watermark_ts_ms": BASE_TS + 400, "readings": _mixed_batch()},
        )
        # The dry-cycle pad was isolated before reduction and never entered the ledger.
        status, body = _post_json(self.router, WITHDRAW_PATH, {"shot_id": "wd-pad"})
        self.assertEqual(status, 404)
        self.assertEqual(body["code"], "shot_not_posted")

    def test_retry_without_key_is_idempotent_and_does_not_double_deduct(self) -> None:
        _post_json(
            self.router, "/api/v1/diecast/shots",
            {"batch_key": "idem-batch", "watermark_ts_ms": BASE_TS + 400, "readings": _mixed_batch()},
        )
        first_status, first = _post_json(self.router, WITHDRAW_PATH, {"shot_id": "wd-bad", "reason": "bad"})
        self.assertEqual(first_status, 200)
        digest_after_first = first["state_digest"]
        rev_after_first = first["revision"]
        gate_count_after = first["zone_summaries"]["zone-fixed-gate"]["count"]

        second_status, second = _post_json(self.router, WITHDRAW_PATH, {"shot_id": "wd-bad"})
        self.assertEqual(second_status, 200)
        self.assertTrue(second["idempotent_replay"])
        self.assertFalse(second["applied"])
        self.assertEqual(second["revision"], rev_after_first)
        self.assertEqual(second["state_digest"], digest_after_first)
        self.assertEqual(
            second["zone_summaries"]["zone-fixed-gate"]["count"], gate_count_after
        )

        audit_status, audit = self.router.dispatch("GET", "/api/v1/diecast/audit?limit=50")
        self.assertEqual(audit_status, 200)
        withdrawal_events = [e for e in audit["audit_events"] if e["event_type"] == "SHOT_WITHDRAWN"]
        self.assertEqual(len(withdrawal_events), 1)
        self.assertEqual(audit["withdrawal_count"], 1)
        self.assertEqual(audit["ledger"]["withdrawn_shot_count"], 1)
        # Three healthy shots remain posted; the bad shot is the single withdrawn shot.
        self.assertEqual(audit["ledger"]["posted_shot_count"], 3)

    def test_withdraw_key_retry_replays_and_key_reuse_with_other_shot_conflicts(self) -> None:
        _post_json(
            self.router, "/api/v1/diecast/shots",
            {"batch_key": "key-batch", "watermark_ts_ms": BASE_TS + 400, "readings": _mixed_batch()},
        )
        body = {"shot_id": "wd-bad", "withdraw_key": "wd-key-001"}
        status1, first = _post_json(self.router, WITHDRAW_PATH, body)
        self.assertEqual(status1, 200)
        self.assertFalse(first["idempotent_replay"])

        status2, replay = _post_json(self.router, WITHDRAW_PATH, body)
        self.assertEqual(status2, 200)
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["state_digest"], first["state_digest"])

        # Same idempotency key bound to a different shot is a conflict, not a second deduction.
        status3, conflict = _post_json(
            self.router, WITHDRAW_PATH,
            {"shot_id": "wd-s1", "withdraw_key": "wd-key-001"},
        )
        self.assertEqual(status3, 409)
        self.assertEqual(conflict["code"], "withdrawal_conflict")
        view = self.engine.get_checkpoint_view()
        self.assertEqual(view["revision"], 2)
        self.assertEqual(view["zone_summaries"]["zone-fixed-gate"]["count"], 2)

    def test_stale_expected_revision_is_rejected_with_409(self) -> None:
        _post_json(
            self.router, "/api/v1/diecast/shots",
            {"batch_key": "rev-batch", "watermark_ts_ms": BASE_TS + 400, "readings": _mixed_batch()},
        )
        status, body = _post_json(
            self.router, WITHDRAW_PATH, {"shot_id": "wd-bad", "expected_revision": 99}
        )
        self.assertEqual(status, 409)
        self.assertEqual(body["code"], "withdrawal_conflict")
        # Nothing was deducted and no withdrawal checkpoint was appended.
        view = self.engine.get_checkpoint_view()
        self.assertEqual(view["revision"], 1)
        self.assertEqual(view["zone_summaries"]["zone-fixed-gate"]["count"], 3)

    def test_missing_shot_id_and_malformed_body_return_400(self) -> None:
        status, body = self.router.dispatch(
            "POST", WITHDRAW_PATH, json.dumps({"reason": "no shot"}).encode("utf-8")
        )
        self.assertEqual(status, 400)
        self.assertIn("shot_id", body["error"])

        status_bad_json, _ = self.router.dispatch("POST", WITHDRAW_PATH, b"{not-json")
        self.assertEqual(status_bad_json, 400)


class TestWithdrawalCounterfactualAcrossBatches(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = DiecastAlignmentEngine(":memory:")
        self.router = DiecastHttpRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()

    def _two_batch_payloads(self) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
        batch1 = [
            _reading("mb1-s1", BASE_TS + 100, "zone-fixed-gate", 188.5, 238.0, 19.5),
            _reading("mb1-s2", BASE_TS + 200, "zone-moving-core", 182.0, 231.5, 17.5, role="moving_half"),
        ]
        batch2_clean = [
            _reading("mb2-s1", BASE_TS + 1000, "zone-fixed-gate", 190.0, 239.0, 20.0),
            _reading("mb2-s2", BASE_TS + 1100, "zone-moving-core", 180.5, 230.0, 17.0, role="moving_half"),
        ]
        batch2_with_bad = batch2_clean + [
            _reading("mb2-bad", BASE_TS + 1150, "zone-fixed-gate", 118.0, 194.0, 11.5, shard="shard-late")
        ]
        return batch1, batch2_clean, batch2_with_bad, [
            _reading("mb3-late", BASE_TS + 2000, "zone-fixed-gate", 193.0, 241.0, 20.5)
        ]

    def test_multi_batch_withdrawal_rebuilds_full_valve_trajectory(self) -> None:
        batch1, batch2_clean, batch2_bad, _late = self._two_batch_payloads()
        reference = DiecastAlignmentEngine(":memory:")
        try:
            self.engine.process_shot_batch("mb-b1", batch1, watermark_ts_ms=BASE_TS + 300)
            self.engine.process_shot_batch("mb-b2", batch2_bad, watermark_ts_ms=BASE_TS + 1200)
            reference.process_shot_batch("mb-b1", batch1, watermark_ts_ms=BASE_TS + 300)
            reference.process_shot_batch("mb-b2", batch2_clean, watermark_ts_ms=BASE_TS + 1200)

            status, withdrawn = _post_json(self.router, WITHDRAW_PATH, {"shot_id": "mb2-bad"})
            self.assertEqual(status, 200, withdrawn)
            _assert_counterfactual_parity(self, self.engine.get_checkpoint_view(), reference.get_checkpoint_view())
            self.assertEqual(
                withdrawn["flow_state"]["zone_flows"],
                reference.get_checkpoint_view()["flow_state"]["zone_flows"],
            )
        finally:
            reference.close()

    def test_late_valid_sample_after_withdrawal_is_accepted_and_included(self) -> None:
        batch1, batch2_clean, batch2_bad, late = self._two_batch_payloads()
        reference = DiecastAlignmentEngine(":memory:")
        try:
            self.engine.process_shot_batch("mb-b1", batch1, watermark_ts_ms=BASE_TS + 300)
            self.engine.process_shot_batch("mb-b2", batch2_bad, watermark_ts_ms=BASE_TS + 1200)
            wd_status, withdrawn = _post_json(self.router, WITHDRAW_PATH, {"shot_id": "mb2-bad"})
            self.assertEqual(wd_status, 200)
            rev_after_withdraw = withdrawn["revision"]

            # The reference never contained the bad shot and receives the same late sample.
            reference.process_shot_batch("mb-b1", batch1, watermark_ts_ms=BASE_TS + 300)
            reference.process_shot_batch("mb-b2", batch2_clean, watermark_ts_ms=BASE_TS + 1200)

            status_late, late_out = _post_json(
                self.router, "/api/v1/diecast/shots",
                {"batch_key": "mb-late", "watermark_ts_ms": BASE_TS + 2050, "readings": late},
            )
            self.assertEqual(status_late, 200, late_out)
            self.assertEqual(late_out["accepted_count"], 1)
            self.assertEqual(late_out["revision"], rev_after_withdraw + 1)
            reference.process_shot_batch("mb-late", late, watermark_ts_ms=BASE_TS + 2050)

            view = self.engine.get_checkpoint_view()
            gate_summary = view["zone_summaries"]["zone-fixed-gate"]
            # batch1 gate: 1; corrected batch2 gate: 1; late: 1 -> 3 healthy shots.
            self.assertEqual(gate_summary["count"], 3)
            self.assertIn("mb-late", [c["batch_key"] for c in self.engine.get_audit_view(limit=10)["commits"]])
            # The post-withdrawal sampling trajectory (including the late sample's valve step)
            # stays exactly aligned with the whole clean sequence.
            _assert_counterfactual_parity(self, view, reference.get_checkpoint_view())
        finally:
            reference.close()

    def test_withdrawal_materially_corrects_variance_toward_clean_batch(self) -> None:
        # A single zone with tightly clustered healthy values plus an extreme bad shot.
        healthy = [
            _reading(f"var-s{i}", BASE_TS + i * 50, "zone-fixed-gate", 190.0 + i * 0.1, 238.0, 19.0)
            for i in range(6)
        ]
        bad = _reading("var-bad", BASE_TS + 400, "zone-fixed-gate", 90.0, 180.0, 8.0)
        self.engine.process_shot_batch("var-batch", healthy + [bad], watermark_ts_ms=BASE_TS + 500)
        before = self.engine.get_checkpoint_view()["zone_summaries"]["zone-fixed-gate"]
        self.assertGreater(before["variance_flux"], 100.0)  # the bad shot inflates variance hugely

        status, withdrawn = _post_json(self.router, WITHDRAW_PATH, {"shot_id": "var-bad"})
        self.assertEqual(status, 200)
        after = withdrawn["zone_summaries"]["zone-fixed-gate"]
        self.assertLess(after["variance_flux"], 1.0)
        self.assertAlmostEqual(after["mean_flux"], 190.25, places=6)


class TestWithdrawalRollbackConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = DiecastAlignmentEngine(":memory:")
        self.router = DiecastHttpRouter(self.engine)

    def tearDown(self) -> None:
        self.engine.close()

    def _seed_v1_and_v2_with_race_shot(self) -> str:
        v1_shot = [_reading("race-v1", BASE_TS + 100, "zone-fixed-gate", 188.5, 238.0, 19.5)]
        self.engine.process_shot_batch("race-v1-batch", v1_shot, watermark_ts_ms=BASE_TS + 200)
        self.v1_digest = self.engine.get_checkpoint_view()["state_digest"]
        self.engine.register_and_activate_rule(
            "v2", 196.0, 244.0, 1.1, 2.8, max_z_clip=6.0, note="race canary"
        )
        v2_shots = [
            _reading("race-shot", BASE_TS + 5000, "zone-fixed-gate", 110.0, 190.0, 11.0, shard="late"),
            _reading("race-v2-good", BASE_TS + 5100, "zone-fixed-gate", 195.0, 242.0, 21.0),
        ]
        self.engine.process_shot_batch("race-v2-batch", v2_shots, watermark_ts_ms=BASE_TS + 5200)
        return "race-shot"

    def test_withdraw_after_rollback_is_conflict_and_late_v1_sample_survives(self) -> None:
        shot_id = self._seed_v1_and_v2_with_race_shot()
        rb = self.engine.rollback_rule_version("v1", reason="rollback wins the race")
        self.assertEqual(rb["to_version"], "v1")
        self.assertEqual(rb["current_state_digest"], self.v1_digest)

        status, body = _post_json(self.router, WITHDRAW_PATH, {"shot_id": shot_id})
        self.assertEqual(status, 409)
        self.assertEqual(body["code"], "withdrawal_conflict")

        late = [_reading("race-late-v1", BASE_TS + 6000, "zone-fixed-gate", 189.2, 237.4, 19.8)]
        status_late, late_out = _post_json(
            self.router, "/api/v1/diecast/shots",
            {"batch_key": "race-v1-late", "watermark_ts_ms": BASE_TS + 6100, "readings": late},
        )
        self.assertEqual(status_late, 200, late_out)
        self.assertEqual(late_out["accepted_count"], 1)
        view = self.engine.get_checkpoint_view()
        self.assertEqual(view["active_rule"]["version"], "v1")
        self.assertEqual(view["zone_summaries"]["zone-fixed-gate"]["count"], 2)  # v1 shot + late

    def test_withdraw_before_rollback_then_rollback_restores_v1_state(self) -> None:
        shot_id = self._seed_v1_and_v2_with_race_shot()
        status_wd, withdrawn = _post_json(self.router, WITHDRAW_PATH, {"shot_id": shot_id})
        self.assertEqual(status_wd, 200, withdrawn)
        self.assertEqual(withdrawn["revision"], 2)  # v2 commit rev1 + withdrawal checkpoint rev2

        rb = self.engine.rollback_rule_version("v1", reason="revert after withdrawal")
        self.assertEqual(rb["to_version"], "v1")
        self.assertEqual(rb["current_state_digest"], self.v1_digest)
        self.assertEqual(self.engine.active_rule.version, "v1")

        # The abandoned v2 withdrawal is audit history but does not leak into restored v1 control.
        audit = self.engine.get_audit_view(limit=50)
        self.assertTrue(any(e["event_type"] == "SHOT_WITHDRAWN" for e in audit["audit_events"]))
        view = self.engine.get_checkpoint_view()
        self.assertEqual(view["state_digest"], self.v1_digest)

    def test_threaded_withdraw_and_rollback_serialize_without_corruption(self) -> None:
        for iteration in range(3):
            engine = DiecastAlignmentEngine(":memory:")
            router = DiecastHttpRouter(engine)
            try:
                engine.process_shot_batch(
                    f"th-v1-{iteration}",
                    [_reading(f"th-v1-{iteration}", BASE_TS + 100, "zone-fixed-gate", 188.5, 238, 19.5)],
                    watermark_ts_ms=BASE_TS + 200,
                )
                v1_digest = engine.get_checkpoint_view()["state_digest"]
                engine.register_and_activate_rule("v2", 196.0, 244.0, 1.1, 2.8)
                engine.process_shot_batch(
                    f"th-v2-{iteration}",
                    [_reading("th-race", BASE_TS + 5000, "zone-fixed-gate", 110.0, 190, 11.0)],
                    watermark_ts_ms=BASE_TS + 5100,
                )

                barrier = threading.Barrier(2)
                outcomes: dict[str, tuple[int, dict]] = {}

                def do_withdraw() -> None:
                    barrier.wait(timeout=5)
                    outcomes["withdraw"] = router.dispatch(
                        "POST", WITHDRAW_PATH,
                        json.dumps({"shot_id": "th-race"}).encode("utf-8"),
                    )

                def do_rollback() -> None:
                    barrier.wait(timeout=5)
                    outcomes["rollback"] = router.dispatch(
                        "POST", "/api/v1/diecast/rollback",
                        json.dumps({"target_version": "v1", "reason": "thread race"}).encode("utf-8"),
                    )

                threads = [threading.Thread(target=do_withdraw), threading.Thread(target=do_rollback)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=10)
                    self.assertFalse(thread.is_alive())

                self.assertEqual(outcomes["rollback"][0], 200)
                self.assertIn(outcomes["withdraw"][0], (200, 409))
                self.assertEqual(engine.active_rule.version, "v1")
                self.assertEqual(engine.get_checkpoint_view()["state_digest"], v1_digest)

                # Late valid sampling always survives the conflict window.
                status, late = router.dispatch(
                    "POST", "/api/v1/diecast/shots",
                    json.dumps({
                        "batch_key": f"th-late-{iteration}",
                        "watermark_ts_ms": BASE_TS + 7000,
                        "readings": [_reading(f"th-late-{iteration}", BASE_TS + 6900, "zone-fixed-gate", 189.0, 237, 19.7)],
                    }).encode("utf-8"),
                )
                self.assertEqual(status, 200, late)
                self.assertEqual(late["accepted_count"], 1)

                audit = engine.get_audit_view(limit=50)
                wd_events = [e for e in audit["audit_events"] if e["event_type"] == "SHOT_WITHDRAWN"]
                if outcomes["withdraw"][0] == 200:
                    self.assertEqual(len(wd_events), 1)
                else:
                    self.assertEqual(len(wd_events), 0)
            finally:
                engine.close()


class TestWithdrawalPersistenceAndCli(unittest.TestCase):
    def test_file_backed_db_withdrawal_survives_reopen_and_retries_are_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(pathlib.Path(tmpdir) / "withdraw.sqlite3")
            engine = DiecastAlignmentEngine(db_path)
            engine.process_shot_batch(
                "disk-batch",
                [
                    _reading("disk-bad", BASE_TS + 100, "zone-fixed-gate", 120.0, 195.0, 12.0),
                    _reading("disk-good", BASE_TS + 200, "zone-fixed-gate", 188.5, 238.0, 19.5),
                ],
                watermark_ts_ms=BASE_TS + 300,
            )
            engine.close()

            reopened = DiecastAlignmentEngine(db_path)
            try:
                first = reopened.withdraw_shot("disk-bad", withdraw_key="disk-wd-key")
                self.assertFalse(first["idempotent_replay"])
                self.assertEqual(first["revision"], 2)
                digest = first["state_digest"]
                self.assertEqual(
                    reopened.get_checkpoint_view()["zone_summaries"]["zone-fixed-gate"]["count"], 1
                )
                retry_key = reopened.withdraw_shot("disk-bad", withdraw_key="disk-wd-key")
                self.assertTrue(retry_key["idempotent_replay"])
                self.assertEqual(retry_key["state_digest"], digest)
            finally:
                reopened.close()

            # A brand-new process/engine instance must also collapse the bare retry.
            third = DiecastAlignmentEngine(db_path)
            try:
                retry_bare = third.withdraw_shot("disk-bad")
                self.assertTrue(retry_bare["idempotent_replay"])
                self.assertEqual(retry_bare["state_digest"], digest)
                view = third.get_checkpoint_view()
                self.assertEqual(view["revision"], 2)
                self.assertEqual(view["zone_summaries"]["zone-fixed-gate"]["count"], 1)
            finally:
                third.close()

    def test_cli_withdraw_subcommand_works_and_retry_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(pathlib.Path(tmpdir) / "cli.sqlite3")
            code_demo, demo_payload = run_cli(["demo", "--db", db_path])
            self.assertEqual(code_demo, 0, demo_payload)
            self.assertTrue(demo_payload["parity_all_passed"])

            code_wd, payload = run_cli(
                ["withdraw", "--db", db_path, "--shot-id", "shot-00000", "--reason", "cli bad shot"]
            )
            self.assertEqual(code_wd, 0, payload)
            self.assertFalse(payload["idempotent_replay"])
            self.assertEqual(payload["shot_id"], "shot-00000")

            code_retry, retry_payload = run_cli(
                ["withdraw", "--db", db_path, "--shot-id", "shot-00000"]
            )
            self.assertEqual(code_retry, 0, retry_payload)
            self.assertTrue(retry_payload["idempotent_replay"])

            code_missing, error_payload = run_cli(
                ["withdraw", "--db", db_path, "--shot-id", "does-not-exist"]
            )
            self.assertEqual(code_missing, 1)
            self.assertIn("ShotNotPostedError", error_payload["error"])


class TestWithdrawalPerformanceShape(unittest.TestCase):
    def test_single_shot_withdrawal_is_bounded_by_zone_count_not_shot_count(self) -> None:
        engine = DiecastAlignmentEngine(":memory:")
        try:
            zones = ("zone-fixed-gate", "zone-fixed-rib", "zone-moving-core", "zone-slide-boss")
            readings = []
            for i in range(240):
                zone = zones[i % len(zones)]
                readings.append(
                    _reading(
                        f"perf-{i:04d}", BASE_TS + i * 10, zone,
                        185.0 + (i % 9) * 0.7, 235.0 + (i % 5) * 0.8, 18.0 + (i % 4) * 0.6,
                        role="fixed_half" if zone != "zone-fixed-gate" else "gate_runner",
                    )
                )
            readings.append(_reading("perf-bad", BASE_TS + 3000, zones[0], 95.0, 185.0, 9.0))
            engine.process_shot_batch("perf-batch", readings, watermark_ts_ms=BASE_TS + 3100)

            self.assertEqual(len(engine._reducer.snapshot_accumulators()), len(zones))
            started = time.perf_counter()
            result = engine.withdraw_shot("perf-bad", reason="busy-shift withdrawal")
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.assertLess(elapsed_ms, 3000.0, msg=f"withdrawal took {elapsed_ms:.1f}ms")
            self.assertEqual(result["zone_summaries"][zones[0]]["count"], 60)  # 61 rows incl. bad -> 60
            # In-memory reduction state stays one accumulator per zone, independent of N.
            self.assertEqual(len(engine._reducer.snapshot_accumulators()), len(zones))

            # Sampling path remains available immediately after the withdrawal.
            followup = [_reading("perf-follow", BASE_TS + 4000, zones[1], 186.0, 236.0, 18.6)]
            out = engine.process_shot_batch("perf-follow", followup, watermark_ts_ms=BASE_TS + 4000)
            self.assertEqual(out["accepted_count"], 1)
            self.assertEqual(out["zone_summaries"][zones[1]]["count"], 61)
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
