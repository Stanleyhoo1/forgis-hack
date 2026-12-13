"""Unit tests for scripts/collect_metrics.py (stdlib-only metrics collector for PIPELINE.md)."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import collect_metrics as cm  # noqa: E402


class TestCollectMetricsParsers(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_defaults_never_fabricate_numbers(self) -> None:
        report = cm.collect_all()
        self.assertEqual(report["pipeline_status"]["status"], "not_provided")
        self.assertEqual(report["flora_rewards"]["status"], "not_provided")
        self.assertEqual(report["groot_eval"]["status"], "not_provided")
        self.assertEqual(report["transfer_bench"]["status"], "not_provided")
        self.assertEqual(report["eval_inspector"]["status"], "not_provided")
        self.assertEqual(report["eval_cosmos_gate"]["status"], "not_provided")
        self.assertEqual(report["orchestrator"]["status"], "not_provided")
        self.assertIsNone(report["resolved"]["eval_mae"])
        self.assertIsNone(report["resolved"]["checkpoint"])

        md = cm.render_markdown(report)
        self.assertIn("[TBD — pass `--pipeline-status`]", md)
        self.assertIn("[TBD — pass `--rewards`]", md)
        self.assertIn("[TBD — pass `--eval-log`]", md)
        self.assertIn("[TBD — pass `--transfer-bench`]", md)
        self.assertIn("[TBD — pass `--eval-inspector`]", md)
        self.assertIn("[TBD — pass `--eval-cosmos-gate`]", md)
        self.assertIn("[TBD — pass `--orchestrator-log`]", md)

    def test_parse_pipeline_status_ok_missing_and_corrupt(self) -> None:
        p = self.tmp / "pipeline_status.json"
        p.write_text(
            json.dumps(
                {
                    "started": "2026-12-12T23:30:00+01:00",
                    "finished": "2026-12-13T01:45:00+01:00",
                    "state": "done",
                    "step": 8,
                    "step_name": "serve",
                    "episodes": 162,
                    "datasets": "/data/work/dataset:/data/work/transfer",
                    "checkpoint": "/data/work/run/run2/checkpoint-5000",
                    "served": "/data/work/run/run2/checkpoint-5000",
                    "server_port": 5555,
                    "eval_mae": 0.0112,
                    "eval_mse": 0.00028,
                    "flora": {
                        "flora_scored": 162,
                        "flora_dropped": 14,
                        "flora_compared": 150,
                        "flora_agreement": 0.927,
                    },
                    "transfer": {
                        "state": "done",
                        "episodes": 48,
                        "frames": 4464,
                        "ok": 48,
                        "failed": 2,
                        "timeout": 0,
                        "wall_s": 4312.5,
                        "out": "/data/work/transfer",
                    },
                }
            ),
            encoding="utf-8",
        )
        res = cm.parse_pipeline_status(p)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["episodes"], 162)
        self.assertEqual(res["checkpoint_name"], "checkpoint-5000")
        self.assertEqual(res["served_name"], "checkpoint-5000")
        self.assertEqual(len(res["datasets"]), 2)
        self.assertAlmostEqual(res["eval_mae"], 0.0112)
        self.assertAlmostEqual(res["eval_mse"], 0.00028)
        self.assertEqual(res["flora"]["dropped"], 14)
        self.assertEqual(res["transfer"]["episodes"], 48)

        missing = cm.parse_pipeline_status(self.tmp / "nope.json")
        self.assertEqual(missing["status"], "missing")

        bad = self.tmp / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        err = cm.parse_pipeline_status(bad)
        self.assertEqual(err["status"], "error")

    def test_parse_rewards_jsonl_dedup_and_thresholds(self) -> None:
        rewards = self.tmp / "rewards.jsonl"
        lines = [
            {"id": "UR12e_2-20261212-172846", "expected_score": 1.0, "rationale": "missed block"},
            {"id": "UR12e_2-20261212-173100", "expected_score": 2.3},
            # Rescored entry for same id -> last entry wins
            {"id": "UR12e_2-20261212-173100", "expected_score": 3.2},
            {"id": "UR12e_2-20261212-173300", "score": 3.5},
            {"id": "UR12e_2-20261212-173400", "expected_score": None},
        ]
        rewards.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")

        res = cm.parse_rewards_jsonl(rewards, flora_min=2.0)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["raw_rows"], 5)
        self.assertEqual(res["scored_episodes"], 4)
        self.assertEqual(res["valid_scores"], 3)
        self.assertEqual(res["missing_scores"], 1)
        self.assertEqual(res["passed_count"], 2)  # 3.2 and 3.5
        self.assertEqual(res["dropped_count"], 2)  # 1.0 and None
        self.assertAlmostEqual(res["min_score"], 1.0)
        self.assertAlmostEqual(res["median_score"], 3.2)
        self.assertAlmostEqual(res["max_score"], 3.5)

    def test_parse_eval_log_average_and_per_traj(self) -> None:
        log = self.tmp / "eval.log"
        log.write_text(
            "Loading /data/work/run/run1/checkpoint-2000\n"
            "Traj 0: MSE=0.00042, MAE=0.015\n"
            "Traj 1: MAE=0.013, MSE=0.00038\n"
            "Average MSE across all trajs: 0.00040\n"
            "Average MAE across all trajs: 0.014\n",
            encoding="utf-8",
        )
        res = cm.parse_eval_log(log)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["checkpoint_hint"], "checkpoint-2000")
        self.assertEqual(res["trajectories_count"], 2)
        self.assertAlmostEqual(res["avg_mae"], 0.014)
        self.assertAlmostEqual(res["avg_mse"], 0.00040)

        # Fallback to mean of per-traj lines when no Average line is present
        log2 = self.tmp / "eval_no_avg.log"
        log2.write_text("traj 0 mse=0.001 mae=0.02\ntraj 1 mse=0.003 mae=0.04\n", encoding="utf-8")
        res2 = cm.parse_eval_log(log2)
        self.assertAlmostEqual(res2["avg_mae"], 0.03)
        self.assertAlmostEqual(res2["avg_mse"], 0.002)

    def test_parse_transfer_bench(self) -> None:
        bench = self.tmp / "bench.json"
        bench.write_text(
            json.dumps(
                {
                    "when": "2026-12-12T21:55:00+0100",
                    "model": "edge/distilled",
                    "control": "edge",
                    "num_steps": 4,
                    "resolution": "720",
                    "guardrails": True,
                    "gpus": 1,
                    "cameras": ["cam2"],
                    "chunk_frames": 93,
                    "clips_requested": 5,
                    "clips_ok": 5,
                    "wall_s": 560.2,
                    "startup_s": 112.0,
                    "s_per_chunk": 88.4,
                    "s_per_chunk_method": "median wall time between outputs",
                    "gpu_mem_peak_mib": 67200,
                    "dataset": {"episodes": 40, "frames": 3600, "windows": 40, "generations_all": 40},
                    "decision": "Verdict on timing alone: GO with TRANSFER_MAX_CHUNKS=120.",
                }
            ),
            encoding="utf-8",
        )
        res = cm.parse_transfer_bench(bench)
        self.assertEqual(res["status"], "ok")
        self.assertAlmostEqual(res["s_per_chunk"], 88.4)
        self.assertTrue(res["guardrails"])
        self.assertEqual(res["clips_ok"], 5)
        self.assertEqual(res["gpu_mem_peak_mib"], 67200)

    def test_parse_eval_inspector(self) -> None:
        insp = self.tmp / "inspector.json"
        insp.write_text(
            json.dumps(
                {
                    "n_samples": 120,
                    "hsv_color_accuracy": 0.9917,
                    "hsv_per_color": {"blue": 1.0, "black": 1.0, "beige": 0.95},
                    "z_threshold": 2.35,
                    "defect_recall": 1.0,
                    "defects_leaked_to_kit": 0,
                    "good_keep_rate": 0.975,
                    "false_rejects": 2,
                    "per_face": {
                        "open": {"defects": 28, "caught": 28, "goods": 52, "kept": 51},
                        "closed": {"defects": 12, "caught": 12, "goods": 28, "kept": 27},
                    },
                }
            ),
            encoding="utf-8",
        )
        res = cm.parse_eval_inspector(insp)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["n_samples"], 120)
        self.assertAlmostEqual(res["defect_recall"], 1.0)
        self.assertEqual(res["defects_leaked_to_kit"], 0)
        self.assertEqual(res["defects_caught"], 40)
        self.assertEqual(res["defects_total"], 40)
        self.assertEqual(res["false_rejects"], 2)

    def test_parse_eval_cosmos_gate(self) -> None:
        gate = self.tmp / "cosmos_gate.json"
        gate.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "timestamp_utc": "2026-12-12T20:45:00Z",
                    "gate_status": "PASS",
                    "cosmos_has_vote": True,
                    "config": {
                        "mode": "ref-compare",
                        "model": "nvidia/Cosmos-Reason2-8B",
                        "repair_torn_rows": True,
                    },
                    "summary": {
                        "total_samples": 40,
                        "good_samples": 26,
                        "bad_samples": 14,
                        "unseen_bad_samples": 2,
                        "good_accepted": 26,
                        "good_false_rejects": 0,
                        "bad_caught": 14,
                        "bad_leaked": 0,
                        "unseen_bad_caught": 2,
                        "good_keep_rate": 1.0,
                        "defect_recall": 1.0,
                        "unseen_defect_recall": 1.0,
                        "api_errors": 0,
                        "parse_errors": 0,
                    },
                    "latency_s": {"p50": 1.42, "p95": 2.18, "max": 2.41, "cap_s": 3.0, "over_cap_count": 0},
                    "by_color": {
                        "beige": {"good_total": 2, "good_false_rejects": 0, "false_reject_budget": 0, "budget_passed": True},
                        "black": {"good_total": 10, "good_false_rejects": 0, "false_reject_budget": 1, "budget_passed": True},
                        "blue": {"good_total": 14, "good_false_rejects": 0, "false_reject_budget": 2, "budget_passed": True},
                    },
                    "pipeline_md_row": "| Cosmos Reason (creativity) | `eval_cosmos_gate.py --mode ref-compare` | FR 0/26 | yes (vote enabled) | `scripts/eval_cosmos_gate.py` |",
                }
            ),
            encoding="utf-8",
        )
        res = cm.parse_eval_cosmos_gate(gate)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["gate_status"], "PASS")
        self.assertTrue(res["cosmos_has_vote"])
        self.assertEqual(res["good_false_rejects"], 0)
        self.assertAlmostEqual(res["latency_p50_s"], 1.42)
        self.assertIn("Cosmos Reason", res["pipeline_md_row"])

    def test_parse_orchestrator_logs_snapshot_jsonl_events_and_skills(self) -> None:
        log_dir = self.tmp / "runs"
        log_dir.mkdir()

        # 1. Single snapshot JSON (from KittingOrchestrator.snapshot())
        (log_dir / "run1_snap.json").write_text(
            json.dumps(
                {
                    "stage": "complete",
                    "stage1_mode": "learned",
                    "stage2_mode": "scripted",
                    "recoveries": 1,
                    "estopped": False,
                    "kit": {
                        "placed_total": 5,
                        "target_total": 5,
                        "complete": True,
                        "rejected": 2,
                        "skipped": 1,
                        "flipped": 1,
                        "missed_grasps": 1,
                        "tries": 1,
                        "successful_tries": 1,
                        "history": [
                            {"seq": 1, "timestamp": 100.0, "decision": "kit", "grasp_ok": True, "placed_ok": True},
                            {"seq": 2, "timestamp": 114.0, "decision": "reject", "grasp_ok": True, "placed_ok": True},
                            {"seq": 3, "timestamp": 126.0, "decision": "kit", "grasp_ok": False, "placed_ok": False},
                        ],
                    },
                }
            ),
            encoding="utf-8",
        )

        # 2. Streaming snapshot JSONL (should use ONLY the final snapshot to avoid double counting)
        stream_snaps = [
            {"stage": "stage1_approach", "stage1_mode": "scripted", "stage2_mode": "scripted", "recoveries": 0,
             "kit": {"placed_total": 2, "rejected": 0, "skipped": 0, "flipped": 0, "missed_grasps": 0, "tries": 1, "successful_tries": 0, "complete": False, "history": []}},
            {"stage": "complete", "stage1_mode": "scripted", "stage2_mode": "scripted", "recoveries": 0,
             "kit": {"placed_total": 5, "rejected": 1, "skipped": 0, "flipped": 0, "missed_grasps": 0, "tries": 1, "successful_tries": 1, "complete": True, "history": []}},
        ]
        (log_dir / "run2_stream.jsonl").write_text(
            "".join(json.dumps(s) + "\n" for s in stream_snaps), encoding="utf-8"
        )

        # 3. DataEngineRecorder *.skills.jsonl
        skills = [
            {"skill": "approach_inspect", "stage": 1, "start": 1000.0, "end": 1006.5, "prompt": "approach and inspect the blue terminal block"},
            {"skill": "pick_place", "stage": 2, "start": 1007.5, "end": 1016.0, "prompt": "pick the blue terminal block and place it in the kit tray"},
        ]
        (log_dir / "ep_001.skills.jsonl").write_text(
            "".join(json.dumps(s) + "\n" for s in skills), encoding="utf-8"
        )

        res = cm.parse_orchestrator_logs([log_dir])
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["files_ok"], 3)
        self.assertEqual(res["runs_parsed"], 2)
        self.assertEqual(res["tries"], 2)
        self.assertEqual(res["successful_tries"], 2)
        self.assertAlmostEqual(res["kit_success_rate"], 1.0)
        self.assertEqual(res["blocks_placed"], 10)  # 5 + 5 (stream didn't double-count!)
        self.assertEqual(res["blocks_rejected"], 3)
        self.assertEqual(res["grasp_attempts"], 3)
        self.assertEqual(res["grasp_successes"], 2)
        self.assertAlmostEqual(res["grasp_success_rate"], round(2 / 3, 4))
        self.assertEqual(res["skill_episodes"], 1)
        self.assertEqual(res["stage1_skills"], 1)
        self.assertEqual(res["stage2_skills"], 1)
        self.assertEqual(res["stage1_modes"], ["learned", "scripted"])
        # Cycle times: 14.0, 12.0, and skill episode 16.0 -> median 14.0
        self.assertAlmostEqual(res["cycle_time_median_s"], 14.0)

    def test_work_dir_autodiscovery_and_cli_outputs(self) -> None:
        work = self.tmp / "work"
        (work / "flora").mkdir(parents=True)
        (work / "pipeline_status.json").write_text(
            json.dumps({"state": "done", "step": 9, "step_name": "final", "episodes": 42, "checkpoint": "/w/run/checkpoint-3000"}),
            encoding="utf-8",
        )
        (work / "flora" / "rewards.jsonl").write_text(
            json.dumps({"id": "ep1", "expected_score": 4.2}) + "\n" + json.dumps({"id": "ep2", "expected_score": 1.2}) + "\n",
            encoding="utf-8",
        )
        (work / "eval.log").write_text("Average MSE across all trajs: 0.0005\nAverage MAE across all trajs: 0.0123\n", encoding="utf-8")

        out_md = self.tmp / "out" / "metrics.md"
        out_json = self.tmp / "out" / "metrics.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cm.main(
                [
                    "--work-dir",
                    str(work),
                    "--label",
                    "Overnight Run 2",
                    "--format",
                    "json",
                    "--output-md",
                    str(out_md),
                    "--output-json",
                    str(out_json),
                    "--strict",
                ]
            )
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["label"], "Overnight Run 2")
        self.assertEqual(parsed["pipeline_status"]["episodes"], 42)
        self.assertEqual(parsed["flora_rewards"]["passed_count"], 1)
        self.assertAlmostEqual(parsed["resolved"]["eval_mae"], 0.0123)
        self.assertEqual(parsed["resolved"]["checkpoint"], "checkpoint-3000")

        self.assertTrue(out_md.is_file())
        self.assertTrue(out_json.is_file())
        md_text = out_md.read_text(encoding="utf-8")
        self.assertIn("Overnight Run 2", md_text)
        self.assertIn("checkpoint-3000", md_text)
        self.assertIn("0.0123", md_text)

    def test_strict_mode_fails_on_missing_input(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cm.main(["--pipeline-status", str(self.tmp / "does_not_exist.json"), "--strict"])
        self.assertEqual(rc, 1)
        self.assertIn("missing", buf.getvalue())

    def test_block_events_jsonl_and_cosmos_row_fallback(self) -> None:
        ev_log = self.tmp / "events.jsonl"
        events = [
            {"seq": 1, "timestamp": 10.0, "decision": "kit", "grasp_ok": True, "placed_ok": True},
            {"seq": 2, "timestamp": 21.5, "decision": "reject", "grasp_ok": True, "placed_ok": True},
            {"seq": 3, "timestamp": 31.0, "decision": "skip", "grasp_ok": None, "placed_ok": True},
            {"seq": 4, "timestamp": 44.0, "decision": "flip", "grasp_ok": True, "placed_ok": True},
        ]
        ev_log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

        gate = self.tmp / "gate_no_row.json"
        gate.write_text(
            json.dumps(
                {
                    "gate_status": "FAIL",
                    "cosmos_has_vote": False,
                    "config": {"mode": "ref-compare", "model": "nvidia/Cosmos-Reason2-8B"},
                    "summary": {
                        "total_samples": 10,
                        "good_samples": 6,
                        "bad_samples": 4,
                        "good_false_rejects": 1,
                        "defect_recall": 1.0,
                    },
                    "latency_s": {"p50": 1.1, "p95": 1.8, "max": 2.0, "cap_s": 3.0, "over_cap_count": 0},
                }
            ),
            encoding="utf-8",
        )
        eval_sci = self.tmp / "eval_sci.log"
        eval_sci.write_text(
            "Average MSE across all trajs: 1.96e-04\nAverage MAE across all trajs: 1.40e-02\n",
            encoding="utf-8",
        )

        report = cm.collect_all(
            eval_log_path=eval_sci,
            eval_cosmos_gate_path=gate,
            orchestrator_log_paths=[ev_log],
        )
        self.assertAlmostEqual(report["resolved"]["eval_mae"], 0.014)
        self.assertAlmostEqual(report["resolved"]["eval_mse"], 0.000196)
        self.assertEqual(report["orchestrator"]["blocks_placed"], 1)
        self.assertEqual(report["orchestrator"]["blocks_rejected"], 1)
        self.assertEqual(report["orchestrator"]["blocks_skipped"], 1)
        self.assertEqual(report["orchestrator"]["blocks_flipped"], 1)
        self.assertAlmostEqual(report["orchestrator"]["grasp_success_rate"], 1.0)

        md = cm.render_markdown(report)
        self.assertIn("FR 1/6", md)
        self.assertIn("indirect (explainer only)", md)

    def test_secret_redaction_in_markdown_and_json(self) -> None:
        fake_env_token = "super_secret_groot_token_987654321"
        gate = self.tmp / "gate_leaky.json"
        gate.write_text(
            json.dumps(
                {
                    "gate_status": "FAIL",
                    "cosmos_has_vote": False,
                    "config": {"mode": "ref-compare", "model": "nvidia/Cosmos-Reason2-8B"},
                    "summary": {"total_samples": 1, "good_samples": 1, "bad_samples": 0, "good_false_rejects": 1},
                    "latency_s": {"p50": 1.0, "p95": 1.0, "max": 1.0, "cap_s": 3.0, "over_cap_count": 0},
                    "by_color": {},
                    "pipeline_md_row": (
                        f"| Cosmos Reason | Bearer nvapi-SecretKey123456789 {fake_env_token} "
                        "https://user:pass123@example.com/v1?api_key=abc999 | fail | no | log |"
                    ),
                }
            ),
            encoding="utf-8",
        )
        old = os.environ.get("GROOT_API_TOKEN")
        os.environ["GROOT_API_TOKEN"] = fake_env_token
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cm.main(["--eval-cosmos-gate", str(gate), "--format", "both"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertNotIn("nvapi-SecretKey123456789", out)
            self.assertNotIn(fake_env_token, out)
            self.assertNotIn("user:pass123", out)
            self.assertNotIn("abc999", out)
            self.assertIn("[REDACTED]", out)
        finally:
            if old is None:
                os.environ.pop("GROOT_API_TOKEN", None)
            else:
                os.environ["GROOT_API_TOKEN"] = old


if __name__ == "__main__":
    unittest.main()
