"""Unit tests for scripts/summarize_kit_run.py."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import summarize_kit_run as skr  # noqa: E402

REALISTIC_MULTI_CYCLE_LOG = """\
--fast: free-space move_l 0.15 m/s (tips >= 3 cm over the rims), move_j 0.25 rad/s - review build
block detector: /repo/data/detector/best_smoke.pt (overhead survey photos)

===== kit cycle 1 (any) =====
   blue (0.240, 0.590) 60 x 46 mm: PICKABLE (long grip, claw +0 deg off), looks OPEN side up [det 0.94]
   black (0.195, 0.540) 60 x 46 mm: not pickable - no grip clears the walls
   target: blue block at (0.240, 0.590) [det 0.94] -> hover and inspect
   INSPECTION: blue (0.98), open side up (0.95); metal 0.045, edges 0.112; outline 0.61, appearance 0.72, features 0.54 (x tau) | intact True (conf 0.95)  -> KIT
   closed: ~45.8 mm between the tips (fully closed reads 15.1) -> stopped ON something
   GRIPPER CHECK after_lift: ~45.6 mm between the tips -> HELD
   KIT done (blue); kit drops 1, reject drops 0
   cycle 1 took 52 s: photo 3, survey 4, nudge 0, inspect 10, grip 14, place 21
   so far: kit 1, reject 0, flips 0, set apart 0, nudges 0 | det calls 1, dets 6, phantoms 1, vetoes 0

===== kit cycle 2 (any) =====
   black (0.210, 0.610) 60 x 46 mm: PICKABLE (long grip, claw +5 deg off), looks OPEN side up [det 0.88]
   target: black block at (0.210, 0.610) [det 0.88] -> hover and inspect
   INSPECTION: black (0.96), open side up (0.91); metal 0.032, edges 0.140; outline 0.82, appearance 1.48, features 0.95 (x tau) | intact False (conf 0.9) looks unlike the good blocks: appearance 1.48x tau -> REJECT
   closed: ~15.1 mm between the tips (fully closed reads 15.1) -> closed all the way: MISSED
   closed: ~46.1 mm between the tips (fully closed reads 15.1) -> stopped ON something
   REJECT done (black); kit drops 1, reject drops 1
   cycle 2 took 68 s: photo 3, survey 5, nudge 0, inspect 16, grip 20, place 24
   so far: kit 1, reject 1, flips 0, set apart 0, nudges 0 | det calls 2, dets 11, phantoms 1, vetoes 0

===== kit cycle 3 (any) =====
   beige (0.250, 0.560) 41 x 41 mm: not pickable - no grip clears the neighbours
   nothing pickable: nudge 1/3
   nudge: press the block at (0.250, 0.560), drag 4.2 cm to (0.240, 0.590) (block centre -> (0.240, 0.590))
   beige (0.240, 0.590) 41 x 41 mm: PICKABLE (short grip, claw +0 deg off), looks closed side up [det 0.85]
   target: beige block at (0.240, 0.590) [det 0.85] -> hover and inspect
   INSPECTION: beige (0.94), closed side up (0.92); metal 0.002, edges 0.070; closed side up: flip to see the open side | intact True (conf 0.94)  -> FLIP
   closed: ~40.5 mm between the tips (fully closed reads 15.1) -> stopped ON something
   cam1 check refused (no model): rim flip instead
   closed side up and nothing else can go into a box: rim flip (a later cycle inspects it open side up)
   R4) OPEN over the rim
   cycle 3 took 80 s: photo 4, survey 5, nudge 14, inspect 12, grip 15, place 30
   so far: kit 1, reject 1, flips 1, set apart 0, nudges 1 | det calls 4, dets 18, phantoms 2, vetoes 1

===== kit cycle 4 (any) =====
   beige (0.260, 0.590) 41 x 41 mm: PICKABLE (short grip, claw +0 deg off), looks closed side up [det 0.90]
   target: beige block at (0.260, 0.590) [det 0.90] -> hover and inspect
   INSPECTION: beige (0.95), closed side up (0.93); metal 0.001, edges 0.068; closed side up: flip to see the open side | intact True (conf 0.95)  -> FLIP
   CAM1: pass (score 0.42, tau 1.0) open face intact
   KIT done (beige); kit drops 2, reject drops 1
   cycle 4 took 60 s: photo 3, survey 4, nudge 0, inspect 11, grip 14, place 28
   so far: kit 2, reject 1, flips 1, set apart 0, nudges 1 | det calls 5, dets 21, phantoms 2, vetoes 1

===== kit cycle 5 (any) =====
   blue (0.235, 0.600) 60 x 46 mm: PICKABLE (long grip, claw +0 deg off), looks OPEN side up
   target: blue block at (0.235, 0.600) -> hover and inspect
   INSPECTION: blue (0.97), open side up (0.94); metal 0.041, edges 0.118; outline 1.12, appearance 0.80, features 0.65 (x tau) | intact False (conf 0.9) looks unlike the good blocks: outline 1.12x tau -> REJECT
   ISOLATE: setting it down on its own at (0.220, 0.570), same side up, to look at it there
   INSPECTION: blue (0.99), open side up (0.96); metal 0.044, edges 0.115; outline 0.58, appearance 0.66, features 0.51 (x tau) | intact True (conf 0.96)  -> KIT
   KIT done (blue); kit drops 3, reject drops 1
   cycle 5 took 70 s: photo 3, survey 4, nudge 0, inspect 18, grip 18, place 27
   so far: kit 3, reject 1, flips 1, set apart 1, nudges 1 | det calls 6, dets 23, phantoms 2, vetoes 1

DONE: the bin is empty - every block classified

--fast check: 142 moves logged -> data/pickrim_bench/fast_moves_120000.json
  fast move_l legs 38: lowest tips (held block incl.) 0.035 m over the reference rim 0.125 (rule >= 0.030); below the rule: 0 -> PASS (none)
  fast grasp descents: 0 (off); move_j at 0.25 rad/s
"""

FAST_VIOLATION_AND_ABORT_LOG = """\
===== kit cycle 1 (blue) =====
   !! connection problem (move_l: no answer); polling the cell for up to 180 s ...
   !! cell answering again after 4 s
   JAWS CHECK after_release: -> BLOCK STUCK ON THE LEFT (-tool_x) FINGER
   !! HALT: jaws not clear after the release (STILL STUCK after the knocks, or the tips can't be seen): no further motion this run (restart it once the cell is safe)
RUN ABORTED: jaws not clear after the release (STILL STUCK after the knocks, or the tips can't be seen)  | stop(): stopped

--fast check: 24 moves logged -> data/pickrim_bench/fast_moves_121500.json
  fast move_l legs 10: lowest tips (held block incl.) -0.005 m over the reference rim 0.125 (rule >= 0.030); below the rule: 2 -> FAIL -> ['pick:approach:fast-part', 'rim:R1']
  fast grasp descents: 2 (--fast-descent on); move_j at 0.25 rad/s
"""


class TestSummarizeKitRun(unittest.TestCase):
    def test_realistic_multi_cycle_log_counts_timing_budget_and_fast_pass(self):
        s = skr.parse_kit_log(REALISTIC_MULTI_CYCLE_LOG, source="kit_run.log", budget_min=10.0)
        t = s["totals"]
        self.assertEqual(t["cycles"], 5)
        self.assertEqual(t["kit"], 3)
        self.assertEqual(t["reject"], 1)
        self.assertEqual(t["flip"], 1)  # deduplicated across rim flip + R4 in cycle 3
        self.assertEqual(t["nudge"], 1)
        self.assertEqual(t["isolate"], 1)
        self.assertEqual(t["cam1"], 1)
        self.assertEqual(t["cam1_fallback"], 1)
        self.assertEqual(t["abort"], 0)
        self.assertEqual(s["outcomes"], ["DONE_EMPTY"])

        # Per-colour pass/defect breakdown
        self.assertEqual(s["per_colour"]["blue"]["kit"], 2)
        self.assertEqual(s["per_colour"]["blue"]["reject"], 0)
        self.assertEqual(s["per_colour"]["blue"]["inspected_pass"], 2)
        self.assertEqual(s["per_colour"]["blue"]["inspected_defect"], 1)
        self.assertEqual(s["per_colour"]["black"]["reject"], 1)
        self.assertEqual(s["per_colour"]["beige"]["kit"], 1)
        self.assertEqual(s["per_colour"]["beige"]["cam1_pass"], 1)
        self.assertEqual(s["per_colour"]["beige"]["inspected_closed"], 2)

        # Cycle durations: [52, 60, 68, 70, 80] -> mean=66.0, median=68.0, p95=78.0
        tm = s["timing"]
        self.assertEqual(tm["timed_cycles"], 5)
        self.assertAlmostEqual(tm["mean_s"], 66.0)
        self.assertAlmostEqual(tm["median_s"], 68.0)
        self.assertAlmostEqual(tm["p95_s"], 78.0)
        self.assertAlmostEqual(tm["min_s"], 52.0)
        self.assertAlmostEqual(tm["max_s"], 80.0)
        self.assertAlmostEqual(tm["total_s"], 330.0)
        self.assertAlmostEqual(tm["phase_mean_s"]["photo"], 3.2)

        # 7-9 cycle projection vs 10.0 min (600 s): 7*66=462s, 9*66=594s -> both within 600s!
        bp = s["budget_projection"]
        self.assertEqual(bp["blocks_boxed"], 4)
        self.assertAlmostEqual(bp["elapsed_total_s"], 330.0)
        self.assertAlmostEqual(bp["elapsed_total_min"], 5.5)
        self.assertIn("5-block stop", bp["assumption"])
        self.assertAlmostEqual(bp["projected_7_cycles_s"], 462.0)
        self.assertAlmostEqual(bp["projected_9_cycles_s"], 594.0)
        self.assertTrue(bp["within_budget_7"])
        self.assertTrue(bp["within_budget_9"])
        self.assertAlmostEqual(bp["margin_9_cycles_s"], 6.0)

        # Tighter budget (8.0 min = 480s): 7 ok (462 <= 480), 9 over (594 > 480)
        s_tight = skr.parse_kit_log(REALISTIC_MULTI_CYCLE_LOG, source="kit_run.log", budget_min=8.0)
        self.assertTrue(s_tight["budget_projection"]["within_budget_7"])
        self.assertFalse(s_tight["budget_projection"]["within_budget_9"])

        # --fast check PASS (exact c66828e lines: "-> PASS (none)" and "(off)"): 0.125 + 0.035 = 0.160 m >= 0.155 m rule
        fc = s["fast_check"]
        self.assertTrue(fc["present"])
        self.assertTrue(fc["passed"])
        self.assertEqual(fc["fast_check_status"], "PASS")
        self.assertEqual(s["fast_check_status"], "PASS")
        self.assertEqual(fc["fast_move_l_legs"], 38)
        self.assertAlmostEqual(fc["min_tip_clearance_abs_z_m"], 0.160)
        self.assertAlmostEqual(fc["rule_abs_z_m"], 0.155)
        self.assertEqual(fc["below_rule_count"], 0)
        self.assertEqual(fc["violations"], [])
        self.assertFalse(fc["fast_descent_enabled"])
        self.assertAlmostEqual(fc["move_j_rad_s"], 0.25)

        # Terminal & Markdown wording checks: 5-block stop assumption + REJECT (defect or borderline)
        term = skr.format_terminal(s)
        self.assertIn("REJECT (defect or borderline): 1", term)
        self.assertIn("assuming a 5-block stop", term)
        self.assertIn("4 block(s) boxed", term)
        self.assertIn("--fast check: PASS", term)
        md = skr.format_markdown(s)
        self.assertIn("REJECT (defect or borderline)", md)
        self.assertIn("assuming a 5-block stop", md)
        self.assertIn("Blocks boxed (KIT + REJECT)", md)

        # Gripper & detector stats
        self.assertEqual(s["gripper"]["readings"], 5)
        self.assertEqual(s["gripper"]["misses"], 1)
        self.assertEqual(s["detector_stats"], {"calls": 6, "detections": 23, "phantoms": 2, "vetoes": 1})
        self.assertEqual(s["safety"]["event_count"], 0)

    def test_fast_violation_stuck_block_and_run_aborted(self):
        s = skr.parse_kit_log(FAST_VIOLATION_AND_ABORT_LOG, source="abort.log")
        self.assertEqual(s["totals"]["cycles"], 1)
        self.assertEqual(s["totals"]["abort"], 1)
        self.assertEqual(s["safety"]["reconnects"], 1)
        self.assertEqual(s["safety"]["stuck_events"], 1)  # deduplicated per cycle
        self.assertEqual(s["gripper"]["stuck_events"], 1)
        kinds = [e["kind"] for e in s["safety"]["events"]]
        self.assertIn("connection_problem", kinds)
        self.assertIn("stuck_block", kinds)

        fc = s["fast_check"]
        self.assertTrue(fc["present"])
        self.assertFalse(fc["passed"])
        self.assertEqual(fc["fast_check_status"], "FAIL")
        self.assertEqual(s["fast_check_status"], "FAIL")
        self.assertAlmostEqual(fc["min_tip_clearance_abs_z_m"], 0.120)
        self.assertAlmostEqual(fc["rule_abs_z_m"], 0.155)
        self.assertEqual(fc["below_rule_count"], 2)
        self.assertEqual(fc["violations"], ["pick:approach:fast-part", "rim:R1"])
        self.assertTrue(fc["fast_descent_enabled"])
        self.assertEqual(fc["fast_grasp_descents"], 2)
        self.assertAlmostEqual(fc["move_j_rad_s"], 0.25)

        md = skr.format_markdown(s)
        self.assertIn("**FAIL**", md)
        self.assertIn("pick:approach:fast-part", md)
        self.assertIn("`stuck_block`", md)

    def test_empty_partial_and_nan_fast_check_logs(self):
        # 1. Completely empty log
        s_empty = skr.parse_kit_log("", source="empty.log")
        self.assertEqual(s_empty["totals"]["cycles"], 0)
        self.assertEqual(s_empty["totals"]["kit"], 0)
        self.assertIsNone(s_empty["timing"]["mean_s"])
        self.assertIsNone(s_empty["budget_projection"]["projected_9_cycles_s"])
        self.assertFalse(s_empty["fast_check"]["present"])
        self.assertIsNone(s_empty["fast_check_status"])
        self.assertIsNone(s_empty["fast_check"]["fast_check_status"])
        # Ensure strict JSON serialization succeeds (allow_nan=False)
        json.dumps(s_empty, allow_nan=False)

        # 2. Partial summary-only tail log + nan lowest tips (0 fast legs, legacy format without -> PASS|FAIL)
        partial = """\
   cycle 9 took 45.5 s: photo 2, survey 3, nudge 0, inspect 10, grip 12, place 18.5
   so far: kit 6, reject 2, flips 4, set apart 1, nudges 5
DONE: 2 block(s) left within 7 cm of the near wall (cam1 keep-out): move them toward the middle by hand to go on
Ctrl-C: STOP: stopped
--fast check: 5 moves logged -> data/pickrim_bench/fast_moves_123000.json
  fast move_l legs 0: lowest tips (held block incl.) nan m over the reference rim 0.125 (rule >= 0.030); below the rule: 0 (none)
  fast grasp descents: 0 (--fast-descent off); move_j at 0.25 rad/s
"""
        s_part = skr.parse_kit_log(partial, source="partial.log")
        self.assertEqual(s_part["totals"]["kit"], 6)
        self.assertEqual(s_part["totals"]["reject"], 2)
        self.assertEqual(s_part["totals"]["flip"], 4)
        self.assertEqual(s_part["totals"]["isolate"], 1)
        self.assertEqual(s_part["totals"]["nudge"], 5)
        self.assertEqual(s_part["totals"]["abort"], 1)
        self.assertIn("DONE_CAM1_KEEPOUT(2 left)", s_part["outcomes"])
        self.assertTrue(s_part["fast_check"]["present"])
        self.assertTrue(s_part["fast_check"]["passed"])
        self.assertEqual(s_part["fast_check_status"], "PASS")
        self.assertAlmostEqual(s_part["fast_check"]["move_j_rad_s"], 0.25)
        self.assertIsNone(s_part["fast_check"]["min_tip_clearance_abs_z_m"])
        json.dumps(s_part, allow_nan=False)

    def test_cli_json_markdown_export_multi_file_and_stdin(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "run1.log"
            p2 = Path(tmp) / "run2.log"
            j_out = Path(tmp) / "out" / "summary.json"
            m_out = Path(tmp) / "out" / "summary.md"
            p1.write_text(REALISTIC_MULTI_CYCLE_LOG, encoding="utf-8")
            p2.write_text(FAST_VIOLATION_AND_ABORT_LOG, encoding="utf-8")

            # Multi-file CLI run exporting JSON + Markdown
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS / "summarize_kit_run.py"), str(p1), str(p2),
                 "--json", str(j_out), "--md", str(m_out), "--budget-min", "10.0"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Cycles: 6 | KIT: 3 | REJECT (defect or borderline): 1", proc.stdout)
            self.assertIn("--fast check: FAIL", proc.stdout)

            data = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertEqual(data["totals"]["cycles"], 6)
            self.assertEqual(data["totals"]["abort"], 1)
            self.assertFalse(data["fast_check"]["passed"])
            self.assertEqual(data["fast_check_status"], "FAIL")
            self.assertEqual(data["fast_check"]["fast_move_l_legs"], 48)

            md = m_out.read_text(encoding="utf-8")
            self.assertIn("# Kit Run Summary", md)
            self.assertIn("REJECT (defect or borderline)", md)
            self.assertIn("assuming a 5-block stop", md)
            self.assertIn("## Per-Colour Breakdown", md)
            self.assertIn("## Cycle Timing & Demo Budget", md)
            self.assertIn("## `--fast` Clearance Verification", md)
            self.assertIn("## Safety & Abort Events", md)

            # Stdin '-' mode
            buf = io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO(REALISTIC_MULTI_CYCLE_LOG)), \
                 mock.patch.object(sys, "stdout", buf):
                rc = skr.main(["-", "--budget-min", "10.0"])
            self.assertEqual(rc, 0)
            self.assertIn("<stdin>", buf.getvalue())
            self.assertIn("--fast check: PASS", buf.getvalue())

            # Invalid budget & missing file exit non-zero cleanly
            with mock.patch.object(sys, "stderr", io.StringIO()):
                self.assertEqual(skr.main([str(p1), "--budget-min", "0"]), 2)
                self.assertEqual(skr.main([str(p1), "--budget-min", "nan"]), 2)
                self.assertEqual(skr.main([str(Path(tmp) / "missing.log")]), 1)

    def test_lost_block_stopped_fail_closed_and_normal_completion_stops(self):
        # 1. Genuine safety/abort events count; "stopping: 3 cycles in a row failed" does NOT count as abort/safety!
        log = """\
===== kit cycle 1 (blue) =====
   target: blue block at (0.240, 0.590) -> hover and inspect
   INSPECTION:  | intact False (conf None) no blue block found -> UNKNOWN
   !! HALT: the block is no longer in the gripper before its release: not releasing: no further motion this run
RUN ABORTED: the block is no longer in the gripper before its release: not releasing  | stop(): stopped
STOPPED: RuntimeError: guarded descent stopped  | stop(): stopped
stopping: 3 cycles in a row failed (2 block(s) still in the bin)
"""
        s = skr.parse_kit_log(log, source="safety.log")
        self.assertEqual(s["totals"]["abort"], 2)  # RUN ABORTED + STOPPED only (not "3 cycles in a row failed")
        self.assertEqual(s["inspections_count"], 1)
        kinds = [e["kind"] for e in s["safety"]["events"]]
        self.assertIn("lost_block", kinds)
        self.assertIn("stopped", kinds)
        self.assertNotIn("stopping", kinds)
        self.assertIn("STOPPING(3 cycles in a row failed (2 block(s) still in the bin))", s["outcomes"])
        term = skr.format_terminal(s)
        self.assertIn("lost_block", term)
        self.assertIn("stopped", term)
        json.dumps(s, allow_nan=False)

        # 2. Normal cycle-limit / 3-failure completion logs have 0 aborts and 0 safety events!
        for normal_line in (
            "stopping: 3 cycles in a row failed (2 block(s) still in the bin)",
            "stopping: 60 cycles",
        ):
            with self.subTest(normal_stop=normal_line):
                sn = skr.parse_kit_log(f"===== kit cycle 1 (any) =====\n{normal_line}\n", source="normal.log")
                self.assertEqual(sn["totals"]["abort"], 0)
                self.assertEqual(sn["safety"]["event_count"], 0)
                self.assertEqual(len(sn["outcomes"]), 1)
                self.assertTrue(sn["outcomes"][0].startswith("STOPPING("))

        # 3. Genuine operator/latch stop ("stopping: stop requested" / "stopping: STOP latch") STILL counts!
        for real_stop in (
            "stopping: stop requested",
            "stopping: STOP latch tripped",
        ):
            with self.subTest(real_stop=real_stop):
                sr = skr.parse_kit_log(f"===== kit cycle 1 (any) =====\n{real_stop}\n", source="stop.log")
                self.assertEqual(sr["totals"]["abort"], 1)
                self.assertEqual(sr["safety"]["event_count"], 1)
                self.assertEqual(sr["safety"]["events"][0]["kind"], "stopping")

    def test_c66828e_exact_fast_check_variants_and_backward_compat(self):
        # 1. Exact c66828e PASS line with "-> PASS (none)" and "(off)"
        c66828e_pass = """\
--fast check: 96 moves logged -> /tmp/pickrim_bench/fast_moves_134500.json
  fast move_l legs 27: lowest tips (held block incl.) 0.041 m over the reference rim 0.125 (rule >= 0.030); below the rule: 0 -> PASS (none)
  fast grasp descents: 0 (off); move_j at 0.25 rad/s
"""
        sp = skr.parse_kit_log(c66828e_pass, source="c66828e_pass.log")
        self.assertEqual(sp["fast_check_status"], "PASS")
        self.assertTrue(sp["fast_check"]["passed"])
        self.assertEqual(sp["fast_check"]["fast_move_l_legs"], 27)
        self.assertEqual(sp["fast_check"]["below_rule_count"], 0)
        self.assertEqual(sp["fast_check"]["violations"], [])
        self.assertFalse(sp["fast_check"]["fast_descent_enabled"])
        self.assertEqual(sp["fast_check"]["fast_grasp_descents"], 0)
        self.assertAlmostEqual(sp["fast_check"]["move_j_rad_s"], 0.25)

        # 2. Exact c66828e FAIL line with "-> FAIL -> [...]" and "(off)"
        c66828e_fail = """\
--fast check: 40 moves logged -> /tmp/pickrim_bench/fast_moves_135000.json
  fast move_l legs 12: lowest tips (held block incl.) 0.012 m over the reference rim 0.125 (rule >= 0.030); below the rule: 1 -> FAIL -> ['pick:approach:fast-part']
  fast grasp descents: 0 (off); move_j at 0.25 rad/s
"""
        sf = skr.parse_kit_log(c66828e_fail, source="c66828e_fail.log")
        self.assertEqual(sf["fast_check_status"], "FAIL")
        self.assertFalse(sf["fast_check"]["passed"])
        self.assertEqual(sf["fast_check"]["below_rule_count"], 1)
        self.assertEqual(sf["fast_check"]["violations"], ["pick:approach:fast-part"])
        self.assertFalse(sf["fast_check"]["fast_descent_enabled"])
        self.assertAlmostEqual(sf["fast_check"]["move_j_rad_s"], 0.25)

        # 3. Legacy FAIL without -> FAIL AND numeric --fast-descent value (0.045)
        legacy_num = """\
--fast check: 30 moves logged -> data/fast.json
  fast move_l legs 8: lowest tips (held block incl.) 0.010 m over the reference rim 0.125 (rule >= 0.030); below the rule: 1 -> ['rim:R2']
  fast grasp descents: 3 (--fast-descent 0.045); move_j at 0.25 rad/s
"""
        sl = skr.parse_kit_log(legacy_num, source="legacy_num.log")
        self.assertEqual(sl["fast_check_status"], "FAIL")
        self.assertFalse(sl["fast_check"]["passed"])
        self.assertEqual(sl["fast_check"]["violations"], ["rim:R2"])
        self.assertTrue(sl["fast_check"]["fast_descent_enabled"])
        self.assertEqual(sl["fast_check"]["fast_grasp_descents"], 3)
        self.assertAlmostEqual(sl["fast_check"]["fast_descent_pre_tips_m"], 0.045)
        self.assertAlmostEqual(sl["fast_check"]["move_j_rad_s"], 0.25)


if __name__ == "__main__":
    unittest.main()
