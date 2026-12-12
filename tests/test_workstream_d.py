"""Unit and integration tests for Workstream D (PLAN.md §2.2: KitStateManager, Inspector, Orchestrator, Fallback, UI).

Run with standard library unittest (or pytest if installed):
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import warnings
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgis.tool import FINGERTIP_BELOW_TCP_M, FINGERTIP_FROM_TOOL0_M
from forgis.fallback_pick import (
    DEFAULT_TABLE_Z_M,
    BinFootprint,
    BlockDetection,
    FallbackPolicyRunner,
    FisheyeCalibration,
    FloorConfig,
    GripperCalibration,
    WorkspaceBox,
    detect_blocks,
    rank_candidates,
)
from forgis.inspector import (
    CompositeInspector,
    CosmosReason2Inspector,
    MockInspector,
    classify_color_hsv,
    detect_torn_rows,
    parse_vlm_json,
    repair_torn_rows,
)
from forgis.kit_state import (
    STAGE1_PROMPT,
    InspectionVerdict,
    KitStateManager,
    RouteDecision,
    check_grasp_width,
    parse_instruction,
    stage1_prompt,
    stage2_prompt,
)
from forgis.orchestrator import (
    CORRUPT_FLOOR_FALLBACK_Z_M,
    DEFAULT_HOME_JOINTS_DEG,
    DataEngineRecorder,
    DryRunPolicyRunner,
    KittingOrchestrator,
    LiveCellPolicyRunner,
    RobotTelemetry,
    Stage,
    check_servo_speed_fence,
    transit_tcp_z_from_floor_json,
    ur12e_nominal_tcp_xyz,
)
from forgis.ui import start_server


class TestInstructionParserAndPrompts(unittest.TestCase):
    def test_standard_instruction_and_light_aliases(self) -> None:
        inst = parse_instruction("2 blue, 2 black, 1 beige")
        self.assertEqual(inst.counts, {"blue": 2, "black": 2, "beige": 1})
        self.assertEqual(inst.warnings, ())

        # PLAN.md §2.2 item 3: grey, gray, cream, white, ivory -> beige
        for alias in ("grey", "gray", "cream", "white", "ivory"):
            parsed = parse_instruction(f"2 blue, 2 black, 1 {alias}")
            self.assertEqual(parsed.counts["beige"], 1, f"alias {alias} did not map to beige")

    def test_beige_inventory_warning(self) -> None:
        inst = parse_instruction("2 blue, 1 black, 2 beige")
        self.assertTrue(any("beige" in w.lower() for w in inst.warnings))

    def test_wrong_total_rejected(self) -> None:
        for bad in ("2 blue, 2 black", "", "5 purple"):
            with self.assertRaises(ValueError):
                parse_instruction(bad)

    def test_canonical_stage1_and_stage2_prompts(self) -> None:
        self.assertEqual(stage1_prompt("blue", True), "approach and inspect the blue terminal block")
        self.assertEqual(stage1_prompt("blue", False), STAGE1_PROMPT)
        self.assertEqual(stage2_prompt("beige", RouteDecision.KIT),
                         "pick the beige terminal block and place it in the kit tray")
        self.assertEqual(stage2_prompt("black", RouteDecision.REJECT),
                         "pick the black terminal block and place it in the reject bin")
        self.assertIsNone(stage2_prompt("blue", RouteDecision.SKIP))


class TestKitStateGateAndGrasp(unittest.TestCase):
    def test_section_5_3_gate_rules(self) -> None:
        km = KitStateManager("2 blue, 2 black, 1 beige", min_confidence=0.85, require_open_face=True)

        # Open face intact needed -> KIT
        v_good = InspectionVerdict("blue", True, 0.95, face="open", anomaly_score=0.9, anomaly_threshold=2.4, outline_ok=True)
        self.assertEqual(km.decide(v_good).decision, RouteDecision.KIT)

        # Closed face on non-scarce blue -> SKIP (no grasp)
        v_closed_blue = InspectionVerdict("blue", True, 0.95, face="closed", outline_ok=True)
        self.assertEqual(km.decide(v_closed_blue).decision, RouteDecision.SKIP)

        # Closed face on scarce beige -> FLIP (up to 3 tries, then REJECT)
        v_closed_beige = InspectionVerdict("beige", True, 0.95, face="closed", outline_ok=True)
        self.assertEqual(km.decide(v_closed_beige, flip_count=0).decision, RouteDecision.FLIP)
        self.assertEqual(km.decide(v_closed_beige, flip_count=3).decision, RouteDecision.REJECT)

        # Uncertain scarce beige -> SECOND_LOOK on attempt 1, then REJECT on attempt 2
        v_uncertain_beige = InspectionVerdict("beige", True, 0.72, face="open", outline_ok=True)
        self.assertEqual(km.decide(v_uncertain_beige, attempt=1).decision, RouteDecision.SECOND_LOOK)
        self.assertEqual(km.decide(v_uncertain_beige, attempt=2).decision, RouteDecision.REJECT)

        # Anomaly >= tau -> REJECT; outline_ok=False -> REJECT
        v_anom = InspectionVerdict("blue", True, 0.95, face="open", anomaly_score=2.8, anomaly_threshold=2.4, outline_ok=True)
        self.assertEqual(km.decide(v_anom).decision, RouteDecision.REJECT)
        v_out = InspectionVerdict("blue", True, 0.95, face="open", anomaly_score=0.5, anomaly_threshold=2.4, outline_ok=False)
        self.assertEqual(km.decide(v_out).decision, RouteDecision.REJECT)

        # Short clock visibly defective -> SKIP without grasp (unless judge dropped)
        v_def = InspectionVerdict("black", False, 0.95, "missing screw", face="open")
        self.assertEqual(km.decide(v_def, short_clock=True, judge_dropped=False).decision, RouteDecision.SKIP)
        self.assertEqual(km.decide(v_def, short_clock=True, judge_dropped=True).decision, RouteDecision.REJECT)

    def test_per_grasp_type_width_bands(self) -> None:
        self.assertFalse(check_grasp_width(0.0148, grasp_type="pinch")[0])   # empty
        self.assertTrue(check_grasp_width(0.0205, grasp_type="pinch")[0])    # on-edge 18-23 mm
        self.assertFalse(check_grasp_width(0.0560, grasp_type="pinch")[0])   # wrong grasp band
        self.assertTrue(check_grasp_width(0.0560, grasp_type="flat_rs")[0])  # RS PRO ~56 mm
        self.assertTrue(check_grasp_width(0.0510, grasp_type="flat_wtn")[0]) # WTN 4 ~51 mm


class TestInspector(unittest.TestCase):
    def test_composite_inspector_explainer_does_not_reject_without_vote(self) -> None:
        img = np.full((64, 64, 3), (200, 90, 20), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        raw_jpg = buf.tobytes()

        good_defect_fn = lambda _bgr: {"color": "blue", "intact": True, "confidence": 0.96, "face": "open", "outline_ok": True}

        class _RejectingExplainer:
            def inspect(self, _: bytes) -> InspectionVerdict:
                return InspectionVerdict("blue", False, 0.80, "looks glossy", source="cosmos-reason2")

        # Without vote: Cosmos writes explanation only, does NOT override defect_fn's intact=True
        comp_no_vote = CompositeInspector(defect_fn=good_defect_fn, explainer=_RejectingExplainer(), cosmos_has_vote=False)
        v1 = comp_no_vote.inspect(raw_jpg)
        self.assertTrue(v1.intact)
        self.assertIn("glossy", v1.explanation)

        # With vote enabled (after §5.3 gate): Cosmos reject vote takes effect
        comp_vote = CompositeInspector(defect_fn=good_defect_fn, explainer=_RejectingExplainer(), cosmos_has_vote=True)
        v2 = comp_vote.inspect(raw_jpg)
        self.assertFalse(v2.intact)

        # Fail-closed when defect_fn is missing
        comp_missing = CompositeInspector(defect_fn=None)
        self.assertFalse(comp_missing.inspect(raw_jpg).intact)

    def test_hsv_and_vlm_json_and_torn_rows(self) -> None:
        for expected, bgr_color in (("blue", (210, 95, 25)), ("black", (28, 30, 32)), ("beige", (155, 198, 222))):
            img = np.full((120, 120, 3), bgr_color, dtype=np.uint8)
            img[:25, :] = (255, 255, 255)
            self.assertEqual(classify_color_hsv(img)[0], expected)

        parsed = parse_vlm_json('<think>ok</think>```json\n{"color":"black","intact":false,"confidence":0.9}\n```')
        self.assertFalse(parsed["intact"])

        y = np.linspace(40, 200, 160, dtype=np.uint8)[:, None]
        clean = np.repeat(np.repeat(y, 200, axis=1)[..., None], 3, axis=2)
        self.assertEqual(int(np.count_nonzero(detect_torn_rows(clean))), 0)
        torn = clean.copy()
        torn[80:90:2] = 250
        torn[81:90:2] = 15
        rep, n_fixed = repair_torn_rows(torn)
        self.assertGreaterEqual(n_fixed, 10)
        self.assertLess(float(np.mean(np.abs(rep[80:90].astype(np.float32) - clean[80:90].astype(np.float32)))), 8.0)


class TestFallbackCalibrationAndRanking(unittest.TestCase):
    def test_cam2_fisheye_and_tilted_floor_plane(self) -> None:
        calib = FisheyeCalibration.load()
        tcp_pose = [-0.19, 0.68, 0.45, 1.0, 0.0, 0.0, 0.0]
        floor = FloorConfig(plane_abc=(0.01, -0.005, 0.010))
        hit = calib.pixel_to_plane_base(1024, 768, 2048, 1536, tcp_pose, floor=floor)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit[2], floor.z_at(hit[0], hit[1]), places=5)

    def test_width_map_delta_w_and_grasp_z(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "floor.json"
            gp = Path(td) / "gripper.json"
            fp.write_text(json.dumps({"plane_abc": [0.0, 0.0, 0.020]}), encoding="utf-8")
            gp.write_text(json.dumps({
                "width_map": [[0, 0.0148], [50, 0.0588], [75, 0.0810]],
                "delta_w_m": [[0, 0.0], [41, 0.008], [75, 0.018]],
            }), encoding="utf-8")
            floor = FloorConfig.load(fp)
            grip = GripperCalibration.load(gp)
            self.assertAlmostEqual(grip.actual_mm_to_command_m(75.0), 0.0810, places=4)
            self.assertAlmostEqual(grip.delta_m(41.0), 0.008, places=4)
            runner = FallbackPolicyRunner(cell=None, floor=floor, gripper_calib=grip, dry_run_motions=True)
            # Calibrated gripper.json targets mid-block (+2.5 mm) at w_block while clamping actual tips at
            # close_stop >= +1.0 mm and actual tips at preopen >= +5.0 mm over the 0.020 m floor.
            gz_cal = runner.safe_grasp_z_m(0.0, 0.0)
            w_stop = runner.close_stop_actual_mm()
            w_pre = runner.preopen_actual_mm()
            self.assertGreaterEqual(gz_cal - FINGERTIP_BELOW_TCP_M + grip.delta_m(w_stop), 0.020 + 0.001 - 1e-9)
            self.assertGreaterEqual(gz_cal - FINGERTIP_BELOW_TCP_M + grip.delta_m(w_pre), 0.020 + 0.005 - 1e-9)
            # Legacy uncalibrated gripper still keeps closed pink tips >= min_floor_clearance_m over the floor
            legacy_runner = FallbackPolicyRunner(cell=None, floor=floor, gripper_calib=GripperCalibration(), dry_run_motions=True)
            self.assertAlmostEqual(
                legacy_runner.safe_grasp_z_m(0.0, 0.0),
                0.020 + legacy_runner.min_floor_clearance_m + FINGERTIP_BELOW_TCP_M,
                places=9,
            )

    def test_rank_candidates_prefers_newly_appeared_and_needed(self) -> None:
        prev = [BlockDetection("blue", 300, 240, 1200, 0.0, (280, 220, 40, 40))]
        curr = [
            BlockDetection("blue", 302, 241, 1200, 0.0, (280, 220, 40, 40)),   # already present
            BlockDetection("black", 500, 240, 1200, 0.0, (480, 220, 40, 40)),  # newly dropped by judge!
        ]
        ranked = rank_candidates(curr, needed_colors=("blue",), prev_detections=prev)
        self.assertTrue(ranked[0].newly_appeared)
        self.assertEqual(ranked[0].color, "black")


class TestOrchestratorRecoveryRecordingAndUI(unittest.TestCase):
    def test_per_stage_learned_fallback_and_skill_log_recording(self) -> None:
        learned_runner = DryRunPolicyRunner(step_delay_s=0.01, fail_stage1_indices={0})
        scripted_runner = DryRunPolicyRunner(step_delay_s=0.01, miss_grasp_indices={0})
        script = [
            InspectionVerdict("blue", True, 0.96, face="open"),   # miss grasp -> retry
            InspectionVerdict("blue", True, 0.96, face="open"),   # blue 1/2
            InspectionVerdict("blue", True, 0.96, face="closed"), # non-scarce closed -> SKIP
            InspectionVerdict("beige", True, 0.95, face="closed"),# scarce closed -> FLIP
            InspectionVerdict("beige", True, 0.95, face="open"),  # beige 1/1
            InspectionVerdict("blue", True, 0.96, face="open"),   # blue 2/2
            InspectionVerdict("black", False, 0.92, "crack", face="open"), # REJECT
            InspectionVerdict("black", True, 0.95, face="open"),  # black 1/2
            InspectionVerdict("black", True, 0.95, face="open"),  # black 2/2 -> COMPLETE
        ]
        with tempfile.TemporaryDirectory() as td:
            recorder = DataEngineRecorder(cell=None, skill_log_dir=td)
            orch = KittingOrchestrator(
                runner=learned_runner,
                fallback_runner=scripted_runner,
                inspector=MockInspector(script=script, delay_s=0.0),
                stage1_mode="learned",
                stage2_mode="scripted",
                instruction="2 blue, 2 black, 1 beige",
                recorder=recorder,
            )
            self.assertTrue(orch.start())
            orch.wait(timeout=5.0)
            snap = orch.snapshot()
            self.assertEqual(snap["stage"], Stage.COMPLETE.value)
            self.assertEqual(snap["kit"]["placed"], {"blue": 2, "black": 2, "beige": 1})
            self.assertEqual(snap["kit"]["skipped"], 1)
            self.assertEqual(snap["kit"]["flipped"], 1)
            self.assertEqual(snap["kit"]["rejected"], 1)
            self.assertGreaterEqual(snap["recoveries"], 2)  # stage1_fallback + missed_grasp

            # Verify PR #1 compatible skills.jsonl files were written
            logs = sorted(Path(td).glob("*.skills.jsonl"))
            self.assertGreaterEqual(len(logs), 5)
            first_line = json.loads(logs[0].read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(set(first_line.keys()), {"skill", "stage", "start", "end", "prompt"})
            self.assertEqual(first_line["stage"], 1)

    def test_fk_violation_drops_batch_and_estops(self) -> None:
        class _FakeCell:
            def __init__(self) -> None:
                self.servo_called = False
                self.stopped = False
            def capabilities(self):
                return {"joint_min": [-3.14] * 6, "joint_max": [3.14] * 6}
            def state(self):
                return {"position": [0.0] * 6, "tcp_pose": [0, 0, 0.4, 0, 0, 0, 1], "mode": "ready", "stamp": 1.0}
            def gripper_state(self):
                return {"width": 0.138}
            def gripper_move(self, _w, _f):
                return {}
            def image(self, _cam: str):
                ok, buf = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))
                return buf.tobytes()
            def servo(self, _t, _p):
                self.servo_called = True
            def servo_stop(self):
                self.stopped = True
                return "ok"
            def stop(self):
                self.stopped = True
                return "ok"

        fake = _FakeCell()
        runner = LiveCellPolicyRunner(
            cell=fake,
            policy_fn=lambda obs, task: (np.zeros((16, 6)), 0.0),
            fk_checker=lambda _pos: (False, "fingertip z below floor"),
        )
        res = runner.run_stage1("approach and inspect the blue terminal block", threading.Event())
        self.assertFalse(res.ok)
        self.assertEqual(res.error_kind, "fk_violation")
        self.assertFalse(fake.servo_called)
        self.assertTrue(fake.stopped)

    def test_ui_stage_modes_pipeline_status_and_block_crops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pstatus = Path(td) / "pipeline_status.json"
            pstatus.write_text(json.dumps({
                "state": "done", "step": 8, "step_name": "serve", "episodes": 120,
                "flora": {"flora_scored": 120, "flora_dropped": 8, "flora_agreement": 0.94},
                "checkpoint": "runs/run1/checkpoint-5000", "eval_mse": 0.0012, "eval_mae": 0.021,
                "served": "yes", "updated": "2026-12-12T23:45:00Z",
            }), encoding="utf-8")
            orch = KittingOrchestrator(
                runner=DryRunPolicyRunner(step_delay_s=0.01),
                inspector=MockInspector(delay_s=0.0),
                pipeline_status_path=pstatus,
            )
            server, _ = start_server(orch, host="127.0.0.1", port=0)
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                # Toggle stage1_mode via API
                req = urllib.request.Request(
                    f"{base}/api/stage_modes",
                    data=json.dumps({"stage1_mode": "learned"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(json.loads(r.read())["stage1_mode"], "learned")

                # Run and check block crop + pipeline_status
                urllib.request.urlopen(urllib.request.Request(f"{base}/api/start", data=b"{}", method="POST"), timeout=5)
                orch.wait(timeout=5.0)
                with urllib.request.urlopen(f"{base}/api/state", timeout=5) as r:
                    st = json.loads(r.read())
                self.assertEqual(st["stage"], "complete")
                self.assertEqual(st["pipeline_status"]["episodes"], 120)
                self.assertTrue(st["kit"]["history"][0]["has_crop"])
                with urllib.request.urlopen(f"{base}/api/block_crop/1.jpg", timeout=5) as r:
                    self.assertEqual(r.read()[:2], b"\xff\xd8")
            finally:
                server.shutdown()
                server.server_close()

    def test_safety_fixes_fingers_walls_lockfree_estop_and_servo_fence(self) -> None:
        # 1. Dark Robotiq fingers in bottom 36% of cam2 are NEVER detected as black blocks
        img = np.full((480, 640, 3), (150, 150, 150), dtype=np.uint8)
        cv2.rectangle(img, (180, 340), (460, 470), (15, 15, 18), -1)  # dark fingers at bottom
        self.assertEqual(detect_blocks(img), [])

        # 2. Bin wall clearance refuses open-finger descent near bin walls
        sb = BinFootprint(x_min=-0.40, x_max=0.0, y_min=0.45, y_max=0.75, wall_top_z_m=0.130)
        runner = FallbackPolicyRunner(cell=None, floor=FloorConfig(source_bin=sb), dry_run_motions=True)
        ok_center, _ = runner.check_bin_wall_clearance(-0.20, 0.60, 0.05)
        ok_wall, _ = runner.check_bin_wall_clearance(-0.39, 0.60, 0.05)
        ok_above, _ = runner.check_bin_wall_clearance(-0.39, 0.60, 0.25)
        self.assertTrue(ok_center)
        self.assertFalse(ok_wall)
        self.assertTrue(ok_above)

        # 3. Lock-free E-STOP finishes immediately (< 0.1 s) even while move_l blocks holding _cell_lock
        release_move = threading.Event()

        class _BlockingCell:
            def __init__(self) -> None:
                self.stop_called = False
            def move_l(self, *_a, **_kw):
                release_move.wait(timeout=2.0)
            def stop(self):
                self.stop_called = True
                release_move.set()
                return "stopped"

        c_move = _BlockingCell()
        c_estop = _BlockingCell()
        fb = FallbackPolicyRunner(cell=c_move, estop_cell=c_estop, dry_run_motions=False)
        t_move = threading.Thread(
            target=lambda: fb._safe_move_l([-0.2, 0.6, 0.25], [1, 0, 0, 0], threading.Event(), check_walls=False),
            daemon=True,
        )
        t_move.start()
        time.sleep(0.05)
        t0 = time.monotonic()
        msg = fb.emergency_stop()
        dt = time.monotonic() - t0
        release_move.set()
        t_move.join(timeout=1.0)
        self.assertIn("stopped", msg)
        self.assertTrue(c_estop.stop_called)
        self.assertLess(dt, 0.15)

        # 4. Built-in UR12e DH FK matches live UR12e_2 pose & servo speed fence catches jumps/overspeed
        flange = ur12e_nominal_tcp_xyz(np.radians([4.0, -88.7, 90.7, -89.1, -88.8, 3.5]), tcp_z_m=0.0)
        self.assertLess(float(np.linalg.norm(flange - np.array([-0.684, -0.225, 0.651]))), 0.01)
        q0 = np.zeros(6)
        self.assertFalse(check_servo_speed_fence([[0.25, 0, 0, 0, 0, 0]], q0, [0.1])[0])  # > 0.1 rad jump
        self.assertFalse(check_servo_speed_fence([[0.05, 0, 0, 0, 0, 0], [0.15, 0, 0, 0, 0, 0]], q0, [0.2, 0.25])[0])  # 2 rad/s
        self.assertTrue(check_servo_speed_fence([[0.02, 0, 0, 0, 0, 0], [0.04, 0, 0, 0, 0, 0]], q0, [0.1, 0.2])[0])

    def test_yubo_safety_recheck_items_fail_closed_latch_and_no_diagonal_fallback(self) -> None:
        class _ServoFakeCell:
            def __init__(self) -> None:
                self.servo_started = False
                self.servo_called = False
                self.stop_calls: list[str] = []
            def capabilities(self):
                return {"joint_min": [-3.14] * 6, "joint_max": [3.14] * 6}
            def state(self):
                return {"position": [0.0] * 6, "tcp_pose": [0, 0.6, 0.4, 1, 0, 0, 0], "mode": "ready", "stamp": 1.0}
            def gripper_state(self):
                return {"width": 0.138}
            def gripper_move(self, _w, _f):
                return {}
            def image(self, _cam: str):
                ok, buf = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))
                return buf.tobytes()
            def servo_start(self):
                self.servo_started = True
                return "ok"
            def servo(self, _t, _p):
                self.servo_called = True
                return "ok"
            def servo_stop(self):
                self.stop_calls.append("servo_stop")
                return "ok"
            def stop(self):
                self.stop_calls.append("stop")
                return "ok"
            def gripper_stop(self):
                self.stop_calls.append("gripper_stop")
                return "ok"
            def move_l(self, *_a, **_kw):
                return "ok"

        # Item 5: learned servo fails CLOSED when forgis.fk is missing, AND auto-loads real forgis.fk.check_batch
        # (which refuses every batch when config/floor.json is absent!).
        fake = _ServoFakeCell()
        r_no_fk = LiveCellPolicyRunner(cell=fake, policy_fn=lambda o, t: (np.zeros((16, 6)), 0.0), require_forgis_fk=True)
        # Real forgis/fk.py auto-loaded: refuses batch before cell.servo() because config/floor.json doesn't exist yet
        self.assertIsNotNone(r_no_fk.fk_checker)
        res_real_fk = r_no_fk.run_stage1("approach and inspect the blue terminal block", threading.Event())
        self.assertFalse(res_real_fk.ok)
        self.assertEqual(res_real_fk.error_kind, "fk_violation")
        self.assertFalse(fake.servo_called)
        # Explicitly clearing fk_checker simulates missing forgis/fk.py -> refuses BEFORE servo_start()
        fake_missing = _ServoFakeCell()
        r_missing = LiveCellPolicyRunner(cell=fake_missing, policy_fn=lambda o, t: (np.zeros((16, 6)), 0.0), require_forgis_fk=True)
        r_missing.fk_checker = None
        res_fk = r_missing.run_stage1("approach and inspect the blue terminal block", threading.Event())
        self.assertFalse(res_fk.ok)
        self.assertEqual(res_fk.error_kind, "fk_missing")
        self.assertFalse(fake_missing.servo_started)

        # Medium 4: NaN policy output rejected BEFORE cell.servo(), servo_start() called, gripper_stop() called on E-STOP
        fake2 = _ServoFakeCell()
        r_nan = LiveCellPolicyRunner(
            cell=fake2,
            policy_fn=lambda o, t: (np.full((16, 6), np.nan), 0.0),
            fk_checker=lambda _p: (True, "ok"),
        )
        res_nan = r_nan.run_stage1("approach and inspect the blue terminal block", threading.Event())
        self.assertFalse(res_nan.ok)
        self.assertEqual(res_nan.error_kind, "invalid_policy_output")
        self.assertTrue(fake2.servo_started)
        self.assertFalse(fake2.servo_called)
        self.assertIn("gripper_stop", fake2.stop_calls)

        # Item 3: Stage-2 timeout returns ok=False (never ok=True!)
        fake3 = _ServoFakeCell()
        r_to = LiveCellPolicyRunner(
            cell=fake3,
            policy_fn=lambda o, t: (np.zeros((16, 6)), 0.0),
            fk_checker=lambda _p: (True, "ok"),
            stage2_timeout_s=0.05,
            every_s=0.01,
        )
        res_to = r_to.run_stage2("pick the blue terminal block and place it in the kit tray", RouteDecision.KIT, threading.Event())
        self.assertFalse(res_to.ok)
        self.assertEqual(res_to.error_kind, "timeout")

        # Item 4 + Latched E-STOP: fk_violation NEVER hands off to scripted stage2; latched E-STOP blocks start until reset
        scripted_called = []

        class _TrackingFallback(DryRunPolicyRunner):
            def run_stage1(self, prompt, stop_event, **kw):
                scripted_called.append("s1")
                return super().run_stage1(prompt, stop_event)
            def run_stage2(self, prompt, decision, stop_event):
                scripted_called.append("s2")
                return super().run_stage2(prompt, decision, stop_event)

        class _FkFailLearned(DryRunPolicyRunner):
            def run_stage1(self, prompt, stop_event, **kw):
                from forgis.orchestrator import StageResult
                return StageResult(ok=False, reason="fk", error_kind="fk_violation")

        orch = KittingOrchestrator(
            runner=_FkFailLearned(step_delay_s=0.0),
            fallback_runner=_TrackingFallback(step_delay_s=0.0),
            stage1_mode="learned",
            stage2_mode="scripted",
        )
        orch.start()
        orch.wait(timeout=2.0)
        self.assertEqual(scripted_called, [])
        self.assertEqual(orch.snapshot()["stage"], Stage.ERROR.value)

        # Latched E-STOP refuses start() and go_home() until reset()
        orch.emergency_stop()
        with self.assertRaises(RuntimeError):
            orch.start()
        with self.assertRaises(RuntimeError):
            orch.go_home()
        orch.reset()
        self.assertFalse(orch.snapshot()["estop_latched"])

    def test_touch_off_schema_and_moved_table_height(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. table-only floor.json from `touch_off.py table` MUST refuse live fallback
            floor_p = Path(td) / "floor.json"
            floor_p.write_text(
                json.dumps({"table_plane_abc": [0.0, 0.0, 0.12], "table_z_m": 0.12}),
                encoding="utf-8",
            )
            fc_table_only = FloorConfig.load(floor_p)
            self.assertFalse(fc_table_only.has_bin_floor)
            fb_only = FallbackPolicyRunner(cell=None, floor=fc_table_only, dry_run_motions=False)
            self.assertIsNotNone(fb_only._require_live_calibration())

            # 2. Raised table (+0.12 m) with tilted plane_abc + bin_floor_z_m + source_bin (with & without wall_top_z_m)
            floor_p.write_text(
                json.dumps(
                    {
                        "table_plane_abc": [0.002, -0.001, 0.12],
                        "table_z_m": 0.12,
                        "plane_abc": [0.01, 0.0, 0.130],
                        "bin_floor_z_m": 0.128,
                        "source_bin": {"x_min": 0.10, "x_max": 0.50, "y_min": 0.40, "y_max": 0.80},
                    }
                ),
                encoding="utf-8",
            )
            fc_no_wall = FloorConfig.load(floor_p)
            self.assertFalse(fc_no_wall.source_bin.has_wall_top_z)
            gc_real = GripperCalibration(source="config/gripper.json")
            fb_no_wall = FallbackPolicyRunner(cell=None, floor=fc_no_wall, gripper_calib=gc_real, dry_run_motions=False)
            self.assertIsNotNone(fb_no_wall._require_live_calibration())

            floor_p.write_text(
                json.dumps(
                    {
                        "table_plane_abc": [0.002, -0.001, 0.12],
                        "table_z_m": 0.12,
                        "plane_abc": [0.01, 0.0, 0.130],
                        "bin_floor_z_m": 0.128,
                        "source_bin": {"x_min": 0.10, "x_max": 0.50, "y_min": 0.40, "y_max": 0.80, "wall_top_z_m": 0.245,
                                       "fingertip_from_tool0_m": FINGERTIP_FROM_TOOL0_M},
                    }
                ),
                encoding="utf-8",
            )
            fc_high = FloorConfig.load(floor_p)
            self.assertTrue(fc_high.has_bin_floor)
            self.assertTrue(fc_high.source_bin.has_wall_top_z)
            self.assertAlmostEqual(fc_high.bin_floor_z_m, 0.128, places=4)
            self.assertAlmostEqual(fc_high.source_bin.wall_top_z_m, 0.245, places=4)
            # Refuses if gripper.json is default; passes once gripper.json is loaded
            fb_no_grip = FallbackPolicyRunner(cell=None, floor=fc_high, gripper_calib=GripperCalibration(), dry_run_motions=False)
            self.assertIsNotNone(fb_no_grip._require_live_calibration())
            fb_high = FallbackPolicyRunner(cell=None, floor=fc_high, gripper_calib=gc_real, dry_run_motions=False)
            self.assertIsNone(fb_high._require_live_calibration())
            self.assertGreaterEqual(fb_high._effective_transit_z_m(), 0.37)
            # Workspace XY derived from moved floor.json (x shifted right to [0.10, 0.50] -> x_max >= 0.80!)
            self.assertGreaterEqual(fb_high.workspace.x_max, 0.80)

            # 3. Lowered table (-0.08 m): workspace z_min adapts below 0.015 so valid grasps aren't clamped
            floor_p.write_text(
                json.dumps(
                    {
                        "table_plane_abc": [0.0, 0.0, -0.08],
                        "table_z_m": -0.08,
                        "plane_abc": [0.0, 0.0, -0.075],
                        "bin_floor_z_m": -0.075,
                        "source_bin": {"x_min": -0.4, "x_max": 0.0, "y_min": 0.4, "y_max": 0.8, "wall_top_z_m": 0.045},
                    }
                ),
                encoding="utf-8",
            )
            fc_low = FloorConfig.load(floor_p)
            fb_low = FallbackPolicyRunner(cell=None, floor=fc_low, gripper_calib=gc_real, dry_run_motions=False)
            self.assertLess(fb_low.workspace.z_min, -0.09)
            gz_low = fb_low.safe_grasp_z_m(-0.2, 0.6, width_mm=6.0)
            self.assertAlmostEqual(gz_low, -0.075 + fb_low.min_floor_clearance_m + FINGERTIP_BELOW_TCP_M,
                                   places=3)   # pink tips min_floor_clearance_m over the floor

            # 4. Exact touch_off.py gripper schema (distinct command_m vs reading_m + delta_w_m + delta_by_reading)
            grip_p = Path(td) / "gripper.json"
            grip_p.write_text(
                json.dumps(
                    {
                        "empty_close_m": 0.0148,
                        "open_width_m": 0.1384,
                        "width_map": [
                            {"command_m": 0.015, "reading_m": 0.0148, "actual_mm": 0.0},
                            {"command_m": 0.060, "reading_m": 0.0560, "actual_mm": 45.0},
                            {"command_m": 0.138, "reading_m": 0.1384, "actual_mm": 140.0},
                        ],
                        "delta_w_m": [
                            {"actual_mm": 0.0, "rise_m": 0.0},
                            {"actual_mm": 45.0, "rise_m": 0.011},
                            {"actual_mm": 140.0, "rise_m": 0.024},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            gc = GripperCalibration.load(grip_p)
            self.assertAlmostEqual(gc.actual_mm_to_command_m(45.0), 0.060, places=4)
            self.assertAlmostEqual(gc.reading_m_to_actual_mm(0.0560), 45.0, places=2)
            self.assertAlmostEqual(gc.delta_m(45.0), 0.011, places=4)

            # delta_by_reading fallback when ruler gaps were skipped
            grip_p.write_text(
                json.dumps(
                    {
                        "empty_close_m": 0.0148,
                        "open_width_m": 0.1384,
                        "width_map": [],
                        "delta_w_m": [],
                        "delta_by_reading": [
                            {"reading_m": 0.0148, "rise_m": 0.0},
                            {"reading_m": 0.1384, "rise_m": 0.022},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            gc_fb = GripperCalibration.load(grip_p)
            self.assertAlmostEqual(gc_fb.delta_m(140.0), 0.022, places=3)

    def test_yubo_7_findings_verified(self) -> None:
        from forgis.orchestrator import StageResult

        # 1. E-STOP or Soft Stop arriving DURING go_home's capabilities()/state() aborts BEFORE move_l/move_j!
        moved: list[str] = []

        class _MidHomeStopCell:
            def __init__(self, on_state) -> None:
                self._on_state = on_state
            def capabilities(self):
                return {
                    "joint_names": [f"j{i}" for i in range(6)],
                    "joint_min": [-3.14] * 6,
                    "joint_max": [3.14] * 6,
                }
            def state(self):
                self._on_state()
                return {"position": [0.0] * 6, "tcp_pose": [0.0, 0.5, 0.10, 1, 0, 0, 0], "mode": "ready"}
            def move_l(self, *_a, **_kw):
                moved.append("move_l")
                return "ok"
            def move_j(self, *_a, **_kw):
                moved.append("move_j")
                return "ok"
            def stop(self):
                return "nothing was moving"

        fb_ref: list[FallbackPolicyRunner] = []
        cell_mid = _MidHomeStopCell(on_state=lambda: fb_ref[0].soft_stop())
        fb_mid = FallbackPolicyRunner(cell=cell_mid, estop_cell=cell_mid, dry_run_motions=False)
        fb_ref.append(fb_mid)
        with self.assertRaises(RuntimeError):
            fb_mid.go_home()
        self.assertEqual(moved, [])  # NEVER reached move_l or move_j!

        # 4. gripper_fault & unconfigured NEVER hand off to scripted Stage 1; stale _target_xyz NEVER reused
        for err_kind in ("gripper_fault", "unconfigured"):
            scripted_calls: list[str] = []

            class _TrackFb(DryRunPolicyRunner):
                def run_stage1(self, prompt, stop_event, **kw):
                    scripted_calls.append("s1")
                    return super().run_stage1(prompt, stop_event)

            class _ErrLearned(DryRunPolicyRunner):
                def run_stage1(self, prompt, stop_event, **kw):
                    return StageResult(ok=False, reason=err_kind, error_kind=err_kind)

            orch_e = KittingOrchestrator(
                runner=_ErrLearned(step_delay_s=0.0),
                fallback_runner=_TrackFb(step_delay_s=0.0),
                stage1_mode="learned",
                stage2_mode="scripted",
            )
            orch_e.start()
            orch_e.wait(timeout=2.0)
            self.assertEqual(scripted_calls, [], f"{err_kind} must NEVER fall back to scripted Stage 1")
            self.assertEqual(orch_e.snapshot()["stage"], Stage.ERROR.value)

        # Learned Stage 1 + scripted Stage 2 clears previous cycle's _target_xyz and fails cleanly if no fresh block
        fb_stale = FallbackPolicyRunner(
            cell=None,
            floor=FloorConfig(
                plane_abc=(0.0, 0.0, 0.005),
                table_z_m=0.0,
                source_bin=BinFootprint(-0.4, 0.0, 0.4, 0.8, wall_top_z_m=0.125, has_wall_top_z=True),
                source="floor.json",
                has_bin_floor=True,
                has_plane_abc=True,
                has_bin_floor_z=True,
                has_table_z=True,
                mean_bin_floor_z_m=0.005,
            ),
            gripper_calib=GripperCalibration(source="gripper.json"),
            dry_run_motions=True,
        )
        fb_stale._target_xyz = np.array([-0.2, 0.6, 0.005])
        fb_stale.clear_target()
        self.assertIsNone(fb_stale._target_xyz)
        res_no_target = fb_stale.run_stage2("pick", RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertFalse(res_no_target.ok)
        self.assertEqual(res_no_target.error_kind, "no_target")

        # 5. check_servo_speed_fence credits ~150ms inference latency on step 0 (0.15 rad/s passes; jumps/overspeed fail)
        q_obs = np.zeros(6)
        # Moving arm case: arm moved 0.0225 rad during 150ms inference, target 50ms later is 0.030 rad (0.15 rad/s)
        q_send = np.array([0.0225, 0, 0, 0, 0, 0])
        ok_mov, msg_mov = check_servo_speed_fence(
            [[0.030, 0, 0, 0, 0, 0], [0.045, 0, 0, 0, 0, 0]],
            q_obs,
            [0.05, 0.15],
            obs_latency_s=0.15,
            q_send=q_send,
        )
        self.assertTrue(ok_mov, msg_mov)
        # Stationary arm / latency-credited case: 0.030 rad over (0.034 + 0.150) s = 0.163 rad/s <= 0.5 rad/s
        ok_lat, msg_lat = check_servo_speed_fence(
            [[0.030, 0, 0, 0, 0, 0]],
            q_obs,
            [0.034],
            obs_latency_s=0.15,
            q_send=q_obs,
        )
        self.assertTrue(ok_lat, msg_lat)
        # Real overspeed between steps 0->1 STILL caught (zero latency credit on idx >= 1)
        self.assertFalse(
            check_servo_speed_fence(
                [[0.030, 0, 0, 0, 0, 0], [0.150, 0, 0, 0, 0, 0]],
                q_obs,
                [0.05, 0.10],
                obs_latency_s=0.15,
                q_send=q_send,
            )[0]
        )

        # 6. Hover re-detect ignores different colour AND rejects a >30 mm jump onto a neighbouring same-colour block!
        self.assertAlmostEqual(fb_stale.max_hover_redetect_jump_m, 0.030, places=4)
        pinhole_calib = FisheyeCalibration(
            image_size=(640, 480),
            K=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
            D=np.zeros(4),
            tcp_T_camera=np.eye(4),
        )
        # Survey frame: blue block near image center (320, 160); Hover frame: black block at (320, 160) + blue block
        # shifted +220 px in u (~62 mm away at hover height ~0.14 m) -> BOTH must be rejected!
        survey_img = np.full((480, 640, 3), (180, 180, 180), dtype=np.uint8)
        cv2.rectangle(survey_img, (295, 135), (345, 185), (210, 60, 20), -1)  # BGR blue
        hover_img = np.full((480, 640, 3), (180, 180, 180), dtype=np.uint8)
        cv2.rectangle(hover_img, (295, 135), (345, 185), (15, 15, 18), -1)  # wrong colour (black) at center
        cv2.rectangle(hover_img, (480, 135), (530, 185), (210, 60, 20), -1)  # same colour (blue) >54 mm away
        _, survey_jpg = cv2.imencode(".jpg", survey_img)
        _, hover_jpg = cv2.imencode(".jpg", hover_img)

        class _HoverJumpCell:
            def __init__(self) -> None:
                self.n_img = 0
                self.tcp = [-0.20, 0.60, 0.35, 1.0, 0.0, 0.0, 0.0]  # +X right, -Y up, -Z down
            def state(self):
                z = 0.35 if self.n_img == 0 else 0.145
                return {"tcp_pose": [-0.20, 0.60, z, 1.0, 0.0, 0.0, 0.0], "moving": False, "mode": "ready"}
            def image(self, _cam: str):
                self.n_img += 1
                return survey_jpg.tobytes() if self.n_img == 1 else hover_jpg.tobytes()

        fb_jump = FallbackPolicyRunner(
            cell=_HoverJumpCell(),
            calib=pinhole_calib,
            floor=FloorConfig(
                plane_abc=(0.0, 0.0, 0.005),
                table_z_m=0.0,
                source_bin=BinFootprint(-0.45, 0.15, 0.30, 0.90, wall_top_z_m=0.125, has_wall_top_z=True),
                source="floor.json",
                has_bin_floor=True,
                has_plane_abc=True,
                has_bin_floor_z=True,
                has_table_z=True,
                mean_bin_floor_z_m=0.005,
            ),
            gripper_calib=GripperCalibration(source="gripper.json"),
            dry_run_motions=True,
            settle_s=0.0,
        )
        res_j = fb_jump.run_stage1("approach", threading.Event(), needed_colors=["blue"])
        self.assertTrue(res_j.ok, res_j.reason)
        self.assertIsNotNone(fb_jump._target_xyz)
        # Original survey blue block was at u=320 -> x=-0.200 (must NOT jump to +0.05 or onto wrong-colour blob!)
        self.assertAlmostEqual(float(fb_jump._target_xyz[0]), -0.200, places=2)

        # 7. Protective-stop recovery asks ONCE, recovers+homes, and stops in Stage.STOPPED (does NOT auto-resume!)
        confirm_prompts = 0
        s1_calls = 0

        class _PStopRunner(DryRunPolicyRunner):
            def run_stage1(self, prompt, stop_event, **kw):
                nonlocal s1_calls
                s1_calls += 1
                return StageResult(ok=False, reason="arm protective_stop", error_kind="protective_stop")

        orch_p = KittingOrchestrator(
            runner=_PStopRunner(step_delay_s=0.0),
            fallback_runner=DryRunPolicyRunner(step_delay_s=0.0),
            stage1_mode="learned",
            stage2_mode="scripted",
            protective_wait_s=0.02,
            auto_recover_protective_stop=False,
        )
        orch_p.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not orch_p.snapshot()["awaiting_recovery_confirm"]:
            time.sleep(0.01)
        self.assertTrue(orch_p.snapshot()["awaiting_recovery_confirm"])
        confirm_prompts += 1
        self.assertTrue(orch_p.confirm_recovery())
        orch_p.wait(timeout=2.0)
        # Asked ONCE, recovered + homed, then STOPPED cleanly (did NOT call Stage 1 a second time!)
        self.assertEqual(confirm_prompts, 1)
        self.assertEqual(s1_calls, 1)
        self.assertEqual(orch_p.snapshot()["stage"], Stage.STOPPED.value)
        self.assertFalse(orch_p.snapshot()["awaiting_recovery_confirm"])

    def test_real_forgis_fk_and_go_home_should_stop_integration(self) -> None:
        from forgis import fk as real_fk
        from forgis.cell import StopRequested

        # 1. LiveCellPolicyRunner passes current + latency-adjusted times to real forgis.fk.check_batch
        home_q = np.radians([-90.0, -90.0, 90.0, -90.0, -90.0, 0.0])
        floor_dict = {"table_plane_abc": [0.0, 0.0, 0.0], "table_z_m": 0.0}
        fk_calls: list[tuple[int, bool]] = []

        def _real_fk_with_floor(positions, *, current=None, times=None):
            ok, reason = real_fk.check_batch(positions, current=current, times=times, floor=floor_dict)
            fk_calls.append((len(positions), ok))
            return ok, reason

        class _HomeServoCell:
            def __init__(self) -> None:
                self.servo_calls = 0
            def capabilities(self):
                return {"joint_min": [-3.14] * 6, "joint_max": [3.14] * 6}
            def state(self):
                return {"position": home_q.tolist(), "tcp_pose": [-0.15, 0.65, 0.50, 1, 0, 0, 0], "mode": "ready", "stamp": 1.0}
            def gripper_state(self):
                return {"width": 0.138}
            def image(self, _cam: str):
                ok, buf = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))
                return buf.tobytes()
            def servo_start(self):
                return "ok"
            def servo(self, _t, _p):
                self.servo_calls += 1
                return "ok"
            def servo_stop(self):
                return "ok"
            def stop(self):
                return "ok"

        c_ok = _HomeServoCell()
        # Simulate 150ms inference latency with gentle 0.15 rad/s joint-0 drift from home_q
        def _slow_policy(obs, _prompt):
            time.sleep(0.05)
            rows = [home_q + np.array([0.15 * (k + 1) * (1.0 / 15.0), 0, 0, 0, 0, 0]) for k in range(10)]
            return np.asarray(rows), 1.0

        runner = LiveCellPolicyRunner(
            cell=c_ok,
            policy_fn=_slow_policy,
            fk_checker=_real_fk_with_floor,
            step_s=1.0 / 15.0,
            every_s=0.02,
            stage1_timeout_s=0.12,
        )
        runner.run_stage1("approach and inspect the blue terminal block", threading.Event())
        self.assertGreaterEqual(len(fk_calls), 1)
        self.assertTrue(all(ok for _, ok in fk_calls))
        self.assertGreaterEqual(c_ok.servo_calls, 1)

        # 2. forgis.cell.go_home should_stop= raises StopRequested when E-STOP/soft-stop fires between lift and move_j
        move_j_called = False

        class _LiftThenStopCell:
            def __init__(self, on_lift) -> None:
                self._on_lift = on_lift
            def capabilities(self):
                return {
                    "joint_names": [f"j{i}" for i in range(6)],
                    "joint_min": [-3.14] * 6,
                    "joint_max": [3.14] * 6,
                }
            def state(self):
                return {"position": home_q.tolist(), "tcp_pose": [-0.15, 0.65, 0.10, 1, 0, 0, 0], "mode": "ready"}
            def move_l(self, *_a, **_kw):
                self._on_lift()
                return "lifted"
            def move_j(self, *_a, **_kw):
                nonlocal move_j_called
                move_j_called = True
                return "ok"
            def stop(self):
                return "stopped"

        r_home_ref: list[LiveCellPolicyRunner] = []
        c_lift = _LiftThenStopCell(on_lift=lambda: r_home_ref[0].emergency_stop())
        r_home = LiveCellPolicyRunner(cell=c_lift, estop_cell=c_lift, policy_fn=None)
        r_home_ref.append(r_home)
        with self.assertRaises((StopRequested, RuntimeError)):
            r_home.go_home()
        self.assertFalse(move_j_called)


class InspectImageLogTest(unittest.TestCase):
    """The hover close-ups are kept for the inspector (WS C), labelled live from label.txt; dry runs keep nothing."""

    class _LiveLikeRunner:  # neither DryRunPolicyRunner nor dry_run_motions: a real cell run
        dry_run_motions = False

    class _Cand:
        color, u, v = "blue", 512.0, 380.0

    def _orch(self, log_dir: Path | None) -> KittingOrchestrator:
        return KittingOrchestrator(runner=DryRunPolicyRunner(step_delay_s=0.0), inspect_log_dir=log_dir)

    def test_saves_jpeg_and_index_line_with_live_label(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orch = self._orch(Path(td))
            (Path(td) / "label.txt").write_text("defect\n", encoding="utf-8")
            verdict = InspectionVerdict("blue", False, 0.9, "crack", face="open")
            path = orch._save_inspect_image(self._LiveLikeRunner(), b"\xff\xd8jpeg", verdict, self._Cand(), 3, 1)
            self.assertIsNotNone(path)
            self.assertEqual(path.read_bytes(), b"\xff\xd8jpeg")
            self.assertTrue(path.name.endswith("_c3a1_blue.jpg"))
            rec = json.loads((path.parent / "index.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(rec["file"], path.name)
            self.assertEqual(rec["label"], "defect")
            self.assertEqual(rec["target_color"], "blue")
            self.assertEqual(rec["target_uv"], [512.0, 380.0])
            self.assertEqual(rec["verdict"]["face"], "open")
            self.assertFalse(rec["verdict"]["intact"])

    def test_dry_runs_and_disabled_dir_save_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orch = self._orch(Path(td))
            verdict = InspectionVerdict("blue", True, 0.9, face="open")
            self.assertIsNone(orch._save_inspect_image(DryRunPolicyRunner(), b"x", verdict, None, 1, 1))

            class _DryFallback:
                dry_run_motions = True

            self.assertIsNone(orch._save_inspect_image(_DryFallback(), b"x", verdict, None, 1, 1))
            self.assertEqual(list(Path(td).iterdir()), [])
            self.assertIsNone(self._orch(None)._save_inspect_image(self._LiveLikeRunner(), b"x", verdict, None, 1, 1))

    def test_unwritable_dir_never_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            blocker = Path(td) / "file"
            blocker.write_text("not a dir", encoding="utf-8")
            orch = self._orch(blocker / "inspect")  # parent is a file: mkdir fails
            verdict = InspectionVerdict("blue", True, 0.9, face="open")
            self.assertIsNone(orch._save_inspect_image(self._LiveLikeRunner(), b"x", verdict, None, 1, 1))
            self.assertEqual(orch._save_inspect_image(self._LiveLikeRunner(), None, verdict, None, 1, 1), None)


class TestReleaseDescentAndFloorSafety(unittest.TestCase):
    """Tests for controlled release descent + post-release lift, corrupt floor.json guards,
    stale source_bin timestamp refusal, dry-run logging, and default home telemetry."""

    @staticmethod
    def _calibrated_floor(
        *,
        table_z: float = -0.0198,
        bin_z: float = -0.0165,
        wall_top_z: float = 0.110,
        bin_measured: str | None = "2026-12-12 13:51:59 GMT",
        sb_measured: str | None = "2026-12-12 14:05:00 GMT",
        sb_bin_floor_measured: str | None = "2026-12-12 13:51:59 GMT",
    ) -> FloorConfig:
        return FloorConfig(
            plane_abc=(0.0, 0.0, bin_z),
            table_z_m=table_z,
            source_bin=BinFootprint(
                x_min=0.05,
                x_max=0.35,
                y_min=0.45,
                y_max=0.75,
                wall_top_z_m=wall_top_z,
                has_wall_top_z=True,
                fingertip_from_tool0_m=FINGERTIP_FROM_TOOL0_M,
                measured=sb_measured,
                bin_floor_measured=sb_bin_floor_measured,
            ),
            source="config/floor.json",
            has_bin_floor=True,
            has_plane_abc=True,
            has_bin_floor_z=True,
            has_table_z=True,
            mean_bin_floor_z_m=bin_z,
            table_points=((-0.15, 0.55, table_z), (0.60, 0.55, table_z)),
            bin_points=((0.20, 0.60, bin_z),),
            table_measured="2026-12-12 13:45:38 GMT",
            bin_floor_measured=bin_measured,
        )

    def test_safe_release_z_heights_and_floor_clamp(self) -> None:
        fc = self._calibrated_floor(table_z=-0.0198, bin_z=-0.0165)
        runner = FallbackPolicyRunner(
            cell=None,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=True,
        )
        kit_z = runner.safe_release_z_m(-0.0807, 0.5736, RouteDecision.KIT)
        rej_z = runner.safe_release_z_m(0.5433, 0.5781, RouteDecision.REJECT)
        # Closed pink fingertips sit 85 mm above table for KIT (+22 mm over 63 mm Small Box 8 rim) and
        # 145 mm above table for REJECT (+25 mm over 120 mm reject box rim), rising per tracked drop.
        self.assertAlmostEqual(kit_z - FINGERTIP_BELOW_TCP_M, fc.table_z_m + 0.085, places=6)
        self.assertAlmostEqual(rej_z - FINGERTIP_BELOW_TCP_M, fc.table_z_m + 0.145, places=6)
        self.assertGreater(rej_z, kit_z)
        kit_z_d2 = runner.safe_release_z_m(-0.0807, 0.5736, RouteDecision.KIT, drop_index=2)
        rej_z_d2 = runner.safe_release_z_m(0.5433, 0.5781, RouteDecision.REJECT, drop_index=2)
        self.assertAlmostEqual(kit_z_d2 - kit_z, 0.012, places=6)
        self.assertAlmostEqual(rej_z_d2 - rej_z, 0.008, places=6)
        # Negative override cannot drive fingertips under the floor + min_floor_clearance_m.
        clamped = runner.safe_release_z_m(-0.0807, 0.5736, RouteDecision.KIT, release_tips_above_table_m=-0.050)
        self.assertGreaterEqual(clamped - FINGERTIP_BELOW_TCP_M, fc.table_z_m + runner.min_floor_clearance_m - 1e-9)

    def test_controlled_release_descent_and_lift_live_kit_reject_and_flip(self) -> None:
        from forgis import cell as cellmod

        fc = self._calibrated_floor(table_z=-0.0198, bin_z=-0.0165, wall_top_z=0.110)
        dest_poses = {
            "kit_above": [-0.0807, 0.5736, 0.2972, 1.0, 0.0, 0.0, 0.0],
            "reject_above": [0.5433, 0.5781, 0.2972, 1.0, 0.0, 0.0, 0.0],
            "staging_above": [0.0500, 0.4000, 0.2972, 1.0, 0.0, 0.0, 0.0],
        }

        class _Stage2Cell:
            def __init__(self, start_tcp: list[float], on_open=None) -> None:
                self.tcp = list(start_tcp)
                self.width = 0.1384
                self.events: list[tuple[str, Any]] = []
                self._on_open = on_open

            def state(self):
                return {"tcp_pose": list(self.tcp), "mode": "ready", "moving": False}

            def move_l(self, pose, speed=0.0, acceleration=0.0):
                self.tcp = list(pose)
                self.events.append(("move_l", list(pose)))
                return "ok"

            def gripper_move(self, width, force):
                # Simulate holding a 6 mm block (~20 mm reading) when closing to empty_close_m
                self.width = 0.0205 if width <= 0.016 else width
                self.events.append(("gripper_move", width))
                return {"width": self.width}

            def gripper_open(self):
                self.width = 0.1384
                self.events.append(("gripper_open", None))
                if self._on_open is not None:
                    self._on_open()
                return {"width": self.width}

            def gripper_state(self):
                return {"width": self.width}

            def stop(self):
                self.events.append(("stop", None))
                return "stopped"

            def gripper_stop(self):
                self.events.append(("gripper_stop", None))
                return "stopped"

        def _make_fake_go_home(cell_obj: _Stage2Cell):
            def _fake_go_home(_cell, *, pose="home", **_kw):
                cell_obj.tcp = list(dest_poses[pose])
                cell_obj.events.append(("move_pose", pose))
                return {"final_deg": [0.0] * 6}
            return _fake_go_home

        # 1. KIT and REJECT both descend straight down, open, verify reopen, and lift straight back up.
        for decision, pose_name, expected_tips_above in (
            (RouteDecision.KIT, "kit_above", 0.085),
            (RouteDecision.REJECT, "reject_above", 0.145),
        ):
            with self.subTest(decision=decision.value):
                cell = _Stage2Cell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0])
                runner = FallbackPolicyRunner(
                    cell=cell,
                    estop_cell=cell,
                    floor=fc,
                    gripper_calib=GripperCalibration(source="config/gripper.json"),
                    dry_run_motions=False,
                )
                runner._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + runner.h_c_m])
                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                        mock.patch.object(cellmod, "go_home", side_effect=_make_fake_go_home(cell)):
                    res = runner.run_stage2("pick and place", decision, threading.Event())
                self.assertTrue(res.ok, res.reason)
                pose_idx = next(i for i, e in enumerate(cell.events) if e == ("move_pose", pose_name))
                after_pose = cell.events[pose_idx + 1 :]
                # Exact order after _move_pose: descent move_l -> gripper_open -> post-release lift move_l
                self.assertEqual([e[0] for e in after_pose], ["move_l", "gripper_open", "move_l"])
                descent_pose = after_pose[0][1]
                lift_pose = after_pose[2][1]
                dest = dest_poses[pose_name]
                self.assertAlmostEqual(descent_pose[0], dest[0], places=6)
                self.assertAlmostEqual(descent_pose[1], dest[1], places=6)
                self.assertAlmostEqual(
                    descent_pose[2] - FINGERTIP_BELOW_TCP_M,
                    fc.table_z_m + expected_tips_above,
                    places=6,
                )
                self.assertAlmostEqual(lift_pose[0], dest[0], places=6)
                self.assertAlmostEqual(lift_pose[1], dest[1], places=6)
                self.assertAlmostEqual(lift_pose[2], max(dest[2], runner._effective_transit_z_m()), places=6)

        # 2. When transit_z > dest_tcp[2], post-release lift rises all the way to transit_z!
        fc_high_rim = self._calibrated_floor(table_z=-0.0198, bin_z=-0.0165, wall_top_z=0.180)
        cell_hi = _Stage2Cell([0.20, 0.60, 0.35, 1.0, 0.0, 0.0, 0.0])
        runner_hi = FallbackPolicyRunner(
            cell=cell_hi,
            estop_cell=cell_hi,
            floor=fc_high_rim,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=False,
        )
        expected_transit = runner_hi._effective_transit_z_m()
        self.assertGreater(expected_transit, dest_poses["kit_above"][2])
        runner_hi._target_xyz = np.array([0.20, 0.60, fc_high_rim.bin_floor_z_m + runner_hi.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", side_effect=_make_fake_go_home(cell_hi)):
            res_hi = runner_hi.run_stage2("pick and place", RouteDecision.KIT, threading.Event())
        self.assertTrue(res_hi.ok, res_hi.reason)
        self.assertAlmostEqual(cell_hi.events[-1][1][2], expected_transit, places=6)

        # 3. RouteDecision.FLIP does NOT perform the KIT/REJECT release descent.
        cell_flip = _Stage2Cell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0])
        runner_flip = FallbackPolicyRunner(
            cell=cell_flip,
            estop_cell=cell_flip,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=False,
        )
        runner_flip._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + runner_flip.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", side_effect=_make_fake_go_home(cell_flip)):
            res_flip = runner_flip.run_stage2("flip block", RouteDecision.FLIP, threading.Event())
        self.assertTrue(res_flip.ok, res_flip.reason)
        pose_idx = next(i for i, e in enumerate(cell_flip.events) if e == ("move_pose", "staging_above"))
        self.assertEqual([e[0] for e in cell_flip.events[pose_idx + 1 :]], ["gripper_open"])

        # 4. Workspace guard on release descent refuses BEFORE opening gripper if dest_tcp is outside workspace.
        cell_oob = _Stage2Cell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0])
        runner_oob = FallbackPolicyRunner(
            cell=cell_oob,
            estop_cell=cell_oob,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            workspace=WorkspaceBox(x_min=-0.20, x_max=0.40, y_min=0.30, y_max=0.90, z_min=-0.05, z_max=0.70),
            dry_run_motions=False,
        )
        runner_oob._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + runner_oob.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", side_effect=_make_fake_go_home(cell_oob)):
            res_oob = runner_oob.run_stage2("reject", RouteDecision.REJECT, threading.Event())
        self.assertFalse(res_oob.ok)
        self.assertIn("outside safe workspace", res_oob.reason)
        self.assertFalse(any(e[0] == "gripper_open" for e in cell_oob.events))

        # 5. Stop event firing right after gripper_open skips post-release lift cleanly.
        stop_ev = threading.Event()
        cell_stop = _Stage2Cell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0], on_open=stop_ev.set)
        runner_stop = FallbackPolicyRunner(
            cell=cell_stop,
            estop_cell=cell_stop,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=False,
        )
        runner_stop._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + runner_stop.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", side_effect=_make_fake_go_home(cell_stop)):
            res_stop = runner_stop.run_stage2("place", RouteDecision.KIT, stop_ev)
        self.assertFalse(res_stop.ok)
        self.assertEqual(res_stop.error_kind, "stopped")
        self.assertEqual(cell_stop.events[-1][0], "gripper_open")

    def test_dry_run_logs_release_descent_and_post_release_lift(self) -> None:
        fc = self._calibrated_floor(table_z=-0.0198, bin_z=-0.0165, wall_top_z=0.110)

        class _NoMoveCell:
            def __init__(self, tcp: list[float]) -> None:
                self._tcp = tcp
                self.moved = False

            def state(self):
                return {"tcp_pose": list(self._tcp), "mode": "ready", "moving": False}

            def move_l(self, *_a, **_kw):
                self.moved = True

            def move_j(self, *_a, **_kw):
                self.moved = True

            def gripper_move(self, *_a, **_kw):
                self.moved = True

            def gripper_open(self):
                self.moved = True

        for decision, pose_name, tips_above in (
            (RouteDecision.KIT, "kit_above", 0.085),
            (RouteDecision.REJECT, "reject_above", 0.145),
        ):
            with self.subTest(decision=decision.value):
                cell = _NoMoveCell([-0.0807, 0.5736, 0.2972, 1.0, 0.0, 0.0, 0.0])
                runner = FallbackPolicyRunner(
                    cell=cell,
                    floor=fc,
                    gripper_calib=GripperCalibration(source="config/gripper.json"),
                    dry_run_motions=True,
                )
                runner._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + runner.h_c_m])
                res = runner.run_stage2("place", decision, threading.Event())
                self.assertTrue(res.ok, res.reason)
                self.assertFalse(cell.moved)
                log = runner._planned_motions
                pose_line = next(i for i, m in enumerate(log) if f"pose={pose_name}" in m)
                tail = log[pose_line + 1 :]
                self.assertEqual(len(tail), 3, tail)
                self.assertTrue(tail[0].startswith("dry-run: move_l"))
                self.assertIn("release descent", tail[0])
                expected_z = round(fc.table_z_m + tips_above + FINGERTIP_BELOW_TCP_M, 4)
                self.assertIn(f"{expected_z}", tail[0])
                self.assertEqual(tail[1], "dry-run: gripper_open()")
                self.assertTrue(tail[2].startswith("dry-run: move_l"))
                self.assertIn("post-release lift", tail[2])
                expected_lift = round(max(0.2972, runner._effective_transit_z_m()), 4)
                self.assertIn(f"{expected_lift}", tail[2])

    def test_corrupt_floor_json_refusal_and_safe_clearance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for name, payload in (
                ("truncated", "{broken"),
                ("non_dict", "[1, 2, 3]"),
                ("nan_height", '{"table_z_m": NaN, "plane_abc": [0, 0, 0]}'),
                ("bad_type", '{"table_z_m": "not-a-number"}'),
            ):
                with self.subTest(case=name):
                    p = Path(td) / f"floor_{name}.json"
                    p.write_text(payload, encoding="utf-8")

                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        fc = FloorConfig.load(p)
                    self.assertTrue(fc.source.startswith("corrupt:"), fc.source)
                    self.assertFalse(fc.has_table_z)
                    self.assertFalse(fc.has_bin_floor)
                    self.assertTrue(any("corrupt" in str(w.message).lower() for w in caught))

                    # FallbackPolicyRunner refuses live calibration (even with allow_uncalibrated_floor=True!)
                    fb = FallbackPolicyRunner(
                        cell=None,
                        floor=fc,
                        gripper_calib=GripperCalibration(source="config/gripper.json"),
                        dry_run_motions=False,
                        allow_uncalibrated_floor=True,
                    )
                    err = fb._require_live_calibration()
                    self.assertIsNotNone(err)
                    self.assertIn("corrupt", err.lower())
                    self.assertGreaterEqual(fb._effective_transit_z_m(), CORRUPT_FLOOR_FALLBACK_Z_M)
                    s1 = fb.run_stage1("approach", threading.Event())
                    self.assertFalse(s1.ok)
                    self.assertEqual(s1.error_kind, "uncalibrated")

                    # orchestrator.transit_tcp_z_from_floor_json warns and supports strict / high clearance
                    with warnings.catch_warnings(record=True) as w_tz:
                        warnings.simplefilter("always")
                        z_hi = transit_tcp_z_from_floor_json(
                            0.25, p, corrupt_fallback_z_m=CORRUPT_FLOOR_FALLBACK_Z_M
                        )
                    self.assertAlmostEqual(z_hi, CORRUPT_FLOOR_FALLBACK_Z_M, places=6)
                    self.assertTrue(any("corrupt" in str(w.message).lower() for w in w_tz))

                    with warnings.catch_warnings(record=True):
                        warnings.simplefilter("always")
                        with self.assertRaises(ValueError):
                            transit_tcp_z_from_floor_json(0.25, p, raise_on_corrupt=True)

            # LiveCellPolicyRunner.lift_straight_up() and go_home() NEVER silently use 0.25 on corrupt floor.json!
            corrupt_p = Path(td) / "corrupt_live.json"
            corrupt_p.write_text("{broken", encoding="utf-8")

            class _LiftCell:
                def __init__(self) -> None:
                    self.lifted_zs: list[float] = []
                    self.move_j_called = False

                def capabilities(self):
                    return {
                        "joint_names": [f"j{i}" for i in range(6)],
                        "joint_min": [-7.0] * 6,
                        "joint_max": [7.0] * 6,
                    }

                def state(self):
                    return {
                        "position": np.radians(DEFAULT_HOME_JOINTS_DEG).tolist(),
                        "tcp_pose": [0.20, 0.50, 0.12, 1.0, 0.0, 0.0, 0.0],
                        "mode": "ready",
                    }

                def move_l(self, pose, **_kw):
                    self.lifted_zs.append(float(pose[2]))
                    return "ok"

                def move_j(self, *_a, **_kw):
                    self.move_j_called = True
                    return "ok"

            lc = _LiftCell()
            live = LiveCellPolicyRunner(cell=lc, policy_fn=None, floor_path=corrupt_p)
            with warnings.catch_warnings(record=True) as w_live:
                warnings.simplefilter("always")
                live.lift_straight_up(0.25)
                live.go_home()
            self.assertEqual(len(lc.lifted_zs), 2)
            self.assertAlmostEqual(lc.lifted_zs[0], CORRUPT_FLOOR_FALLBACK_Z_M, places=6)
            self.assertAlmostEqual(lc.lifted_zs[1], CORRUPT_FLOOR_FALLBACK_Z_M, places=6)
            self.assertTrue(lc.move_j_called)
            self.assertGreaterEqual(len(w_live), 2)

    def test_stale_source_bin_timestamp_refusal(self) -> None:
        gc_real = GripperCalibration(source="config/gripper.json")

        def _gate_from_dict(payload: dict) -> str | None:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "floor.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                fc = FloorConfig.load(p)
                fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc_real, dry_run_motions=False)
                return fb._require_live_calibration()

        base = {
            "table_z_m": -0.0198,
            "table": {"measured": "2026-12-12 13:45:38 GMT"},
            "plane_abc": [0.0, 0.0, -0.0165],
            "bin_floor_z_m": -0.0165,
            "bin_floor": {"measured": "2026-12-12 13:51:59 GMT"},
            "source_bin": {
                "x_min": 0.05,
                "x_max": 0.35,
                "y_min": 0.45,
                "y_max": 0.75,
                "wall_top_z_m": 0.110,
                "fingertip_from_tool0_m": FINGERTIP_FROM_TOOL0_M,
                "measured": "2026-12-12 14:10:00 GMT",
                "bin_floor_measured": "2026-12-12 13:51:59 GMT",
            },
        }
        # 1. Fresh source_bin measured after bin_floor (same tz and cross-tz CET > GMT) -> passes
        self.assertIsNone(_gate_from_dict(base))

        fresh_cet = json.loads(json.dumps(base))
        fresh_cet["source_bin"]["measured"] = "2026-12-12 15:00:00 CET"  # 14:00:00 UTC > 13:51:59 GMT
        fresh_cet["source_bin"].pop("bin_floor_measured")
        self.assertIsNone(_gate_from_dict(fresh_cet))

        # 2. Stale: source_bin.measured is older than bin_floor.measured (same timezone) -> refused
        stale_same_tz = json.loads(json.dumps(base))
        stale_same_tz["bin_floor"]["measured"] = "2026-12-12 15:00:00 GMT"
        stale_same_tz["source_bin"]["measured"] = "2026-12-12 14:10:00 GMT"
        stale_same_tz["source_bin"].pop("bin_floor_measured")
        err1 = _gate_from_dict(stale_same_tz)
        self.assertIsNotNone(err1)
        self.assertIn("stale", err1.lower())

        # 3. Stale across timezones: 14:30:00 CET == 13:30:00 UTC < 13:51:59 GMT -> refused!
        stale_cross_tz = json.loads(json.dumps(base))
        stale_cross_tz["source_bin"]["measured"] = "2026-12-12 14:30:00 CET"
        stale_cross_tz["source_bin"].pop("bin_floor_measured")
        err2 = _gate_from_dict(stale_cross_tz)
        self.assertIsNotNone(err2)
        self.assertIn("stale", err2.lower())

        # 4. Stale via bin_floor_measured snapshot mismatch (touch_off.py rim schema) -> refused!
        stale_snap = json.loads(json.dumps(base))
        stale_snap["bin_floor"]["measured"] = "2026-12-12 14:05:00 GMT"
        stale_snap["source_bin"]["measured"] = "2026-12-12 14:10:00 GMT"
        stale_snap["source_bin"]["bin_floor_measured"] = "2026-12-12 13:51:59 GMT"
        err3 = _gate_from_dict(stale_snap)
        self.assertIsNotNone(err3)
        self.assertIn("stale", err3.lower())

        # 5. Alternate "bin.measured" key (instead of "bin_floor.measured") -> also caught!
        stale_bin_key = json.loads(json.dumps(base))
        stale_bin_key.pop("bin_floor")
        stale_bin_key["bin"] = {"measured": "2026-12-12 16:00:00 GMT"}
        stale_bin_key["source_bin"].pop("bin_floor_measured")
        err4 = _gate_from_dict(stale_bin_key)
        self.assertIsNotNone(err4)
        self.assertIn("stale", err4.lower())

        # 6. ISO-8601 timestamps -> also caught!
        stale_iso = json.loads(json.dumps(base))
        stale_iso["bin_floor"]["measured"] = "2026-12-12T16:00:00Z"
        stale_iso["source_bin"]["measured"] = "2026-12-12T15:30:00Z"
        stale_iso["source_bin"].pop("bin_floor_measured")
        err5 = _gate_from_dict(stale_iso)
        self.assertIsNotNone(err5)
        self.assertIn("stale", err5.lower())

    def test_dry_run_default_home_pose_matches_poses_json(self) -> None:
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        expected_home = [float(v) for v in poses["home"]["joints_deg"]]
        self.assertEqual(expected_home, [-134.89, -110.01, 105.48, -85.73, -89.86, -44.93])

        telem = RobotTelemetry()
        self.assertEqual(telem.joints_deg, expected_home)

        dry = DryRunPolicyRunner(step_delay_s=0.0)
        self.assertEqual(dry.telemetry().joints_deg, expected_home)
        dry.run_stage1("approach", threading.Event())
        dry.go_home()
        self.assertEqual(dry.telemetry().joints_deg, expected_home)


class TestFallbackPickReadyUnified(unittest.TestCase):
    """Unified tests for fallback-pick-ready: IK fallback wiring, real 762f7e5 gripper/floor calibration,
    flat-lying widths & wider wall clearance, and orchestrator calibrated grasp-width verification."""

    @staticmethod
    def _pose_from_q(q: np.ndarray) -> list[float]:
        from forgis import fk
        from forgis.ik_move import _R_to_quat_xyzw

        T = fk.fk(q)
        return [float(v) for v in np.concatenate([T[:3, 3], _R_to_quat_xyzw(T[:3, :3])])]

    def test_real_762f7e5_configs_pass_live_calibration_and_fk_floor_parity(self) -> None:
        from forgis import fk

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=False)
        self.assertIsNone(fb._require_live_calibration())
        # Yubo's safety margins remain 100% intact
        self.assertEqual(fb.MAX_WALL_TILT_DEG, 10.0)
        self.assertEqual(fb.min_floor_clearance_m, 0.005)
        # Floor dict passed into forgis.ik_move -> fk.check_batch matches real config/floor.json exactly
        self.assertEqual(fk.load_floor(fb._fk_floor_arg()), fk.load_floor())

    def test_real_gripper_json_width_map_flat_preopen_and_check_grasp_width(self) -> None:
        from forgis.fallback_pick import check_grasp_width as cal_check_grasp_width

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        self.assertTrue(gc.has_width_map)
        self.assertAlmostEqual(gc.max_calibrated_actual_mm, 67.0, places=3)

        # Piecewise-linear command_m_for_actual_mm & clamping
        self.assertAlmostEqual(gc.command_m_for_actual_mm(0.0), 0.0148, places=4)
        self.assertAlmostEqual(gc.command_m_for_actual_mm(60.0), 0.0830, places=4)
        self.assertAlmostEqual(gc.command_m_for_actual_mm(55.0), 0.0780, places=4)
        self.assertAlmostEqual(gc.command_m_for_actual_mm(120.0), 0.0900, places=4)  # safely clamped

        # Exact expected readings on real config/gripper.json
        self.assertAlmostEqual(gc.reading_m_for_actual_mm(46.5), 0.0692, places=3)
        self.assertAlmostEqual(gc.reading_m_for_actual_mm(40.9), 0.0630, places=3)
        self.assertAlmostEqual(gc.reading_m_for_actual_mm(6.0), 0.0245, places=3)
        for mm in (46.5, 40.9, 6.0):
            self.assertAlmostEqual(gc.actual_mm_for_reading_m(gc.reading_m_for_actual_mm(mm)), mm, places=2)

        # Per-colour flat grasp widths, pre-open commands, and partial close-stop commands
        # (beige unified with WTN 4 40.9 mm; unknown/None defaults to RS PRO 46.5 mm)
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        for color, exp_w, exp_po, exp_cmd, exp_stop, exp_stop_cmd in (
            ("blue", 46.5, 60.5, 0.0835, 39.5, 0.0616),
            ("black", 46.5, 60.5, 0.0835, 39.5, 0.0616),
            ("beige", 40.9, 54.9, 0.0779, 33.9, 0.0562),
            ("grey", 40.9, 54.9, 0.0779, 33.9, 0.0562),
            ("gray", 40.9, 54.9, 0.0779, 33.9, 0.0562),
            (None, 46.5, 60.5, 0.0835, 39.5, 0.0616),
        ):
            with self.subTest(color=color):
                self.assertAlmostEqual(fb.grasp_width_mm_for_color(color), exp_w, places=2)
                self.assertAlmostEqual(fb.preopen_actual_mm(color), exp_po, places=2)
                self.assertAlmostEqual(fb.preopen_command_m(color), exp_cmd, places=4)
                self.assertAlmostEqual(fb.close_stop_actual_mm(color), exp_stop, places=2)
                self.assertAlmostEqual(fb.close_stop_command_m(color), exp_stop_cmd, places=4)

        # Calibrated safe_grasp_z_m compensates 2F-140 delta(w): tips hit +2.5 mm at w_block (mid of 5.1/6.1 mm
        # flat blocks), stay >= +1.0 mm at close_stop on a miss, and stay >= +5.0 mm at preopen on descent!
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        fz = fc.z_at(cx, cy)
        for color, w_mm in (("blue", 46.5), ("beige", 40.9)):
            gz = fb.safe_grasp_z_m(cx, cy, width_mm=w_mm)
            tips_at_blk = (gz - FINGERTIP_BELOW_TCP_M) + gc.delta_m(w_mm) - fz
            tips_at_stop = (gz - FINGERTIP_BELOW_TCP_M) + gc.delta_m(fb.close_stop_actual_mm(color)) - fz
            tips_at_pre = (gz - FINGERTIP_BELOW_TCP_M) + gc.delta_m(fb.preopen_actual_mm(color)) - fz
            self.assertAlmostEqual(tips_at_blk, 0.0025, places=4)
            self.assertGreaterEqual(tips_at_stop, 0.0010 - 1e-6)
            self.assertGreaterEqual(tips_at_pre, 0.0050 - 1e-6)

        # Calibrated check_grasp_width: RS PRO (~69.2 mm) & WTN 4/beige (~63.0 mm) pass; close-stop misses
        # (~61.5 mm RS PRO & ~56.0 mm WTN 4/beige), RS PRO width on beige, empty (<19 mm), and double FAIL!
        ok_rs, msg_rs = cal_check_grasp_width(0.0692, gripper_calib=gc, color="blue")
        ok_rs_miss, _ = cal_check_grasp_width(gc.reading_m_for_actual_mm(39.5), gripper_calib=gc, color="blue")
        ok_wtn, msg_wtn = cal_check_grasp_width(0.0630, gripper_calib=gc, color="grey")
        ok_beige_wtn, _ = cal_check_grasp_width(0.0630, gripper_calib=gc, color="beige")
        ok_beige_miss, _ = cal_check_grasp_width(gc.reading_m_for_actual_mm(33.9), gripper_calib=gc, color="beige")
        ok_beige_rs_too_wide, _ = cal_check_grasp_width(0.0692, gripper_calib=gc, color="beige")
        ok_edge, msg_edge = cal_check_grasp_width(0.0245, gripper_calib=gc)
        ok_empty1, msg_e1 = cal_check_grasp_width(0.0159, gripper_calib=gc)
        ok_empty2, msg_e2 = cal_check_grasp_width(0.0185, gripper_calib=gc)
        ok_dbl, msg_dbl = cal_check_grasp_width(0.0800, gripper_calib=gc)
        self.assertTrue(ok_rs, msg_rs)
        self.assertIn("single_flat", msg_rs)
        self.assertFalse(ok_rs_miss)
        self.assertTrue(ok_wtn, msg_wtn)
        self.assertIn("single_flat", msg_wtn)
        self.assertTrue(ok_beige_wtn)
        self.assertFalse(ok_beige_miss)
        self.assertFalse(ok_beige_rs_too_wide)
        self.assertTrue(ok_edge, msg_edge)
        self.assertFalse(ok_empty1)
        self.assertIn("empty", msg_e1)
        self.assertFalse(ok_empty2)
        self.assertIn("empty", msg_e2)
        self.assertFalse(ok_dbl)
        self.assertIn("double", msg_dbl)

        # Legacy fallback when gripper_calib=None
        self.assertTrue(cal_check_grasp_width(0.0560, grasp_type="flat_rs", gripper_calib=None)[0])
        self.assertFalse(cal_check_grasp_width(0.0148, grasp_type="pinch", gripper_calib=None)[0])

    def test_wider_flat_preopen_wall_clearance_rejects_near_wall_on_real_bin(self) -> None:
        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        gz = fb.safe_grasp_z_m(cx, cy, width_mm=46.5)
        down = [1.0, 0.0, 0.0, 0.0]

        # Center passes even with wider 60.5 mm opening; shifting 15 mm toward x_max wall fails 60.5 mm
        # while the old 20 mm pinch opening would have falsely allowed it.
        self.assertTrue(fb.check_bin_wall_clearance(cx, cy, gz, quat=down)[0])
        ok_wide, reason_wide = fb.check_bin_wall_clearance(cx + 0.015, cy, gz, quat=down)
        ok_old_narrow, _ = fb.check_bin_wall_clearance(cx + 0.015, cy, gz, opening_mm=20.0, quat=down)
        self.assertFalse(ok_wide)
        self.assertIn("x=", reason_wide)
        self.assertTrue(ok_old_narrow)

    def test_safe_move_l_and_guarded_descend_ik_fallback_and_non_fallback(self) -> None:
        from cell_api import CellError, NoAnswer, Unreachable
        from forgis import fk
        from forgis.cell import MoveRefused, StopRequested

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        q_refused = np.radians([-130.7, -90.2, 125.1, -125.2, -89.9, -40.5])
        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"

        class _IKFallbackCell:
            def __init__(self, q0: np.ndarray, *, move_l_exc: Exception | None = None, contact_z_m: float | None = None) -> None:
                self.q = q0.copy()
                self.move_l_exc = move_l_exc
                self.contact_z_m = contact_z_m
                self.move_l_calls: list[list[float]] = []
                self.move_j_calls: list[list[float]] = []

            def state(self) -> dict:
                pose = TestFallbackPickReadyUnified._pose_from_q(self.q)
                st = {
                    "mode": "ready",
                    "position": self.q.tolist(),
                    "tcp_pose": pose,
                    "moving": False,
                }
                if self.contact_z_m is not None:
                    fz = -12.0 if pose[2] <= self.contact_z_m + 1e-4 else 0.0
                    st["tcp_wrench"] = [0.0, 0.0, fz, 0.0, 0.0, 0.0]
                return st

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.move_l_calls.append(list(pose))
                if self.move_l_exc is not None:
                    raise self.move_l_exc
                return "move_l ok"

            def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                self.move_j_calls.append(list(joints))
                self.q = np.asarray(joints, dtype=float).copy()
                return "move_j ok"

            def stop(self) -> str:
                return "stopped"

        # 1. _safe_move_l falls back to segmented IK move_j on UR pose refusal from exact refused pose -> z=0.25
        cell_lift = _IKFallbackCell(q_refused, move_l_exc=CellError(ur_refusal))
        fb = FallbackPolicyRunner(cell=cell_lift, estop_cell=cell_lift, floor=fc, gripper_calib=gc, dry_run_motions=False)
        start_pose = self._pose_from_q(q_refused)
        fb._safe_move_l(
            [start_pose[0], start_pose[1], 0.250],
            start_pose[3:7],
            threading.Event(),
            check_walls=False,
            monotonic_z_dir="up",
            label="post-grasp lift",
        )
        self.assertEqual(len(cell_lift.move_l_calls), 1)
        self.assertGreaterEqual(len(cell_lift.move_j_calls), 3)
        self.assertAlmostEqual(float(fk.fk(cell_lift.q)[2, 3]), 0.250, places=3)

        # 2. lift_straight_up also uses IK fallback on UR pose refusal
        cell_emg = _IKFallbackCell(q_refused, move_l_exc=CellError(ur_refusal))
        fb_emg = FallbackPolicyRunner(cell=cell_emg, estop_cell=cell_emg, floor=fc, gripper_calib=gc, dry_run_motions=False)
        msg_up = fb_emg.lift_straight_up(0.25)
        self.assertIn("move_j", msg_up)
        self.assertGreaterEqual(float(fk.fk(cell_emg.q)[2, 3]), 0.262 - 1e-3)

        # 3. _guarded_descend falls back to segmented IK during guarded steps & backs off +12 mm on wrench contact
        # Start at z=0.110 (well clear of 10 mm FK floor margin), descend to grasp_z=0.080 -> pre_z=0.095 ->
        # step 1 (0.092), step 2 (0.089 <= contact_z_m 0.0895 -> |Δfz|=12 N > 8 N -> back off +12 mm to 0.101 & abort!)
        cell_gd = _IKFallbackCell(q_refused, move_l_exc=CellError(ur_refusal), contact_z_m=0.0895)
        fb_gd = FallbackPolicyRunner(cell=cell_gd, estop_cell=cell_gd, floor=fc, gripper_calib=gc, dry_run_motions=False)
        desc_ok, desc_reason = fb_gd._guarded_descend(
            [start_pose[0], start_pose[1], 0.080],
            start_pose[3:7],
            threading.Event(),
            opening_mm=20.0,
        )
        self.assertFalse(desc_ok)
        self.assertIn("+12 mm", desc_reason)
        # pre-descent + step 1 + step 2 + 12 mm backoff = 4 move_l attempts, each succeeded via move_j IK fallback
        self.assertEqual(len(cell_gd.move_l_calls), 4)
        self.assertGreaterEqual(len(cell_gd.move_j_calls), 4)
        self.assertAlmostEqual(float(fk.fk(cell_gd.q)[2, 3]), 0.101, places=3)

        # 4. NEVER falls back on E-STOP, protective stop, timeout, connection error, or StopRequested
        for exc in (
            CellError("refused: e-stop active"),
            CellError("refused: protective stop"),
            TimeoutError("move_l timed out"),
            NoAnswer("gateway no answer"),
            Unreachable("cell isn't reachable: 10.0.0.2"),
            ConnectionError("connection refused: host unreachable"),
            StopRequested("stop requested"),
        ):
            with self.subTest(exc=repr(exc)):
                c_fatal = _IKFallbackCell(q_refused, move_l_exc=exc)
                fb_fatal = FallbackPolicyRunner(
                    cell=c_fatal, estop_cell=c_fatal, floor=fc, gripper_calib=gc, dry_run_motions=False
                )
                with self.assertRaises(type(exc)):
                    fb_fatal._safe_move_l(
                        [start_pose[0], start_pose[1], 0.250],
                        start_pose[3:7],
                        threading.Event(),
                        check_walls=False,
                    )
                self.assertEqual(len(c_fatal.move_l_calls), 1)
                self.assertEqual(c_fatal.move_j_calls, [])

        # 5. Uncalibrated/corrupt floor fails closed if IK fallback triggers (0 move_j calls)
        c_uncal = _IKFallbackCell(q_refused, move_l_exc=CellError(ur_refusal))
        fb_uncal = FallbackPolicyRunner(
            cell=c_uncal,
            estop_cell=c_uncal,
            floor=FloorConfig(source="corrupt:bad"),
            gripper_calib=gc,
            workspace=WorkspaceBox(x_min=-1.0, x_max=1.0, y_min=0.0, y_max=1.0, z_min=-0.2, z_max=1.0),
            dry_run_motions=False,
        )
        with self.assertRaises(MoveRefused):
            fb_uncal._safe_move_l(
                [start_pose[0], start_pose[1], 0.250],
                start_pose[3:7],
                threading.Event(),
                check_walls=False,
            )
        self.assertEqual(c_uncal.move_j_calls, [])

        # 6. dry_run_motions=True sends neither move_l nor move_j
        c_dry = _IKFallbackCell(q_refused, move_l_exc=CellError(ur_refusal))
        fb_dry = FallbackPolicyRunner(cell=c_dry, estop_cell=c_dry, floor=fc, gripper_calib=gc, dry_run_motions=True)
        fb_dry._safe_move_l([start_pose[0], start_pose[1], 0.250], start_pose[3:7], threading.Event(), check_walls=False)
        self.assertEqual(c_dry.move_l_calls, [])
        self.assertEqual(c_dry.move_j_calls, [])

    def test_orchestrator_uses_calibrated_grasp_width_for_69mm_rs_pro_reading(self) -> None:
        from forgis.orchestrator import StageResult

        gc = GripperCalibration.load()

        class _CalibratedStage2Runner(DryRunPolicyRunner):
            def __init__(self) -> None:
                super().__init__(step_delay_s=0.0)
                self.gripper_calib = gc

            def run_stage2(self, prompt, decision, stop_event, expected_color=None) -> StageResult:
                # Real RS PRO 46.5 mm held reading on config/gripper.json is ~69.2 mm (> legacy 65 mm max!)
                return StageResult(
                    ok=True,
                    reason="placed",
                    min_gripper_width_m=0.0692,
                    last_gripper_width_m=0.0906,
                )

        class _OneBlueInspector:
            def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                return InspectionVerdict("blue", True, 0.96, face="open")

        runner = _CalibratedStage2Runner()
        orch = KittingOrchestrator(
            runner=runner,
            fallback_runner=runner,
            inspector=_OneBlueInspector(),
            instruction="5 blue",
            inspect_log_dir=None,
        )
        orch.start()
        orch.wait(timeout=5.0)
        st = orch.snapshot()
        self.assertEqual(st["stage"], "complete")
        self.assertTrue(st["kit"]["history"][0]["grasp_ok"])
        self.assertIn("single_flat", st["kit"]["history"][0]["grasp_note"])

    def test_run_stage2_release_descent_and_lift_use_ik_fallback_and_per_color_preopen(self) -> None:
        from cell_api import CellError
        from forgis import cell as cellmod, fk

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        q_refused = np.radians([-130.7, -90.2, 125.1, -125.2, -89.9, -40.5])
        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"

        for color, exp_cmd_m, exp_held_m in (("blue", 0.0835, 0.0692), ("grey", 0.0779, 0.0630)):
            with self.subTest(color=color):
                class _KitFallbackCell:
                    def __init__(self) -> None:
                        self.q = q_refused.copy()
                        self.at_kit = False
                        self.width = gc.open_width_m
                        self.gripper_cmds: list[float] = []
                        self.kit_move_j_calls: list[list[float]] = []

                    def state(self) -> dict:
                        return {
                            "mode": "ready",
                            "position": self.q.tolist(),
                            "tcp_pose": TestFallbackPickReadyUnified._pose_from_q(self.q),
                            "moving": False,
                        }

                    def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                        if self.at_kit:
                            # Refuse release descent & post-release lift so IK fallback must handle both!
                            raise CellError(ur_refusal)
                        return "ok"

                    def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                        self.q = np.asarray(joints, dtype=float).copy()
                        if self.at_kit:
                            self.kit_move_j_calls.append(list(joints))
                        return "move_j ok"

                    def gripper_move(self, width, force) -> dict:
                        self.gripper_cmds.append(float(width))
                        # Stall at held block width when closing below block width (force-limited partial close)
                        self.width = exp_held_m if width <= exp_held_m else float(width)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                cell = _KitFallbackCell()

                def _fake_go_home(_cell, *, pose="home", **_kw):
                    self.assertEqual(pose, "kit_above")
                    cell.q = q_kit.copy()
                    cell.at_kit = True
                    return {"final_deg": np.degrees(q_kit).tolist()}

                cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
                cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
                fb = FallbackPolicyRunner(cell=cell, estop_cell=cell, floor=fc, gripper_calib=gc, dry_run_motions=False)
                fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])
                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                        mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home):
                    res = fb.run_stage2("pick and place", RouteDecision.KIT, threading.Event(), expected_color=color)
                self.assertTrue(res.ok, res.reason)
                # Pre-open used per-colour calibrated command (~83.5 mm blue, ~77.9 mm grey)
                self.assertAlmostEqual(cell.gripper_cmds[0], exp_cmd_m, places=4)
                # Grasp close used force-limited partial close_stop_command_m (NOT empty_close_m!)
                self.assertAlmostEqual(cell.gripper_cmds[1], fb.close_stop_command_m(color), places=4)
                self.assertGreater(cell.gripper_cmds[1], gc.empty_close_m + 0.030)
                # Release descent + post-release lift both executed via segmented IK move_j over kit_above
                self.assertGreaterEqual(len(cell.kit_move_j_calls), 6)
                # Ended back up at kit_above transit height
                self.assertAlmostEqual(float(fk.fk(cell.q)[2, 3]), float(fk.fk(q_kit)[2, 3]), places=3)

    def test_real_source_above_y_aligned_grasp_yaw_and_reject_above_grasp_z_ik_fallback(self) -> None:
        from cell_api import CellError
        from forgis import cell as cellmod, fk
        from forgis.cell import MoveRefused
        from forgis.fallback_pick import quat_xyzw_to_rotmat
        from forgis.ik_move import solve_pose_ik

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        sa_quat = list(poses["source_above"]["tcp_pose"][3:7])
        q_rej = np.radians(poses["reject_above"]["joints_deg"])
        sb = fc.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)

        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)

        # 1. Raw source_above yaw closes near X -> 0% pickable even at center; select_grasp_quat aligns tool_x to Y!
        for color, open_mm in (("blue", 60.5), ("grey", 54.9)):
            with self.subTest(color=color):
                gz = fb.safe_grasp_z_m(cx, cy, width_mm=fb.grasp_width_mm_for_color(color))
                self.assertFalse(fb.check_bin_wall_clearance(cx, cy, gz, opening_mm=open_mm, quat=sa_quat)[0])
                chosen_q, ok, reason = fb.select_grasp_quat(cx, cy, gz, sa_quat, opening_mm=open_mm)
                self.assertTrue(ok, reason)
                self.assertTrue(fb.check_bin_wall_clearance(cx, cy, gz, opening_mm=open_mm, quat=chosen_q)[0])
                R = quat_xyzw_to_rotmat(*chosen_q)
                tilt_deg = float(np.degrees(np.arccos(np.clip(-float(R[2, 2]), -1.0, 1.0))))
                self.assertLessEqual(tilt_deg, fb.MAX_WALL_TILT_DEG)
                # tool_x aligned cleanly with the long Y axis (near-zero X projection)
                self.assertLess(abs(float(R[0, 0])), 0.05)

        # Excessive tilt (> MAX_WALL_TILT_DEG = 10 deg) is still refused fail-closed by select_grasp_quat
        tilted_20_q = [float(np.cos(np.radians(10.0))), 0.0, 0.0, float(-np.sin(np.radians(10.0)))]  # 20 deg about X
        _, ok_tilted, reason_tilted = fb.select_grasp_quat(
            cx, cy, fb.safe_grasp_z_m(cx, cy, width_mm=46.5), tilted_20_q, opening_mm=60.5
        )
        self.assertFalse(ok_tilted)
        self.assertIn("tilted", reason_tilted)

        # 2. Live FallbackPolicyRunner: IK fallback succeeds from real grasp_z (+5 mm tips) AND over real reject_above!
        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        gz_blue = fb.safe_grasp_z_m(cx, cy, width_mm=46.5)
        grasp_quat, ok_q, _ = fb.select_grasp_quat(
            cx, cy, gz_blue, sa_quat, opening_mm=60.5, current_wrist3_rad=float(q_sa[5])
        )
        self.assertTrue(ok_q)
        q_seed = np.radians([-130.7, -90.2, 125.1, -125.2, -89.9, -40.5])
        q_at_grasp = solve_pose_ik(q_seed, [cx, cy, gz_blue] + grasp_quat, max_joint_jump_rad=float(np.pi))

        class _RealConfigIKCell:
            def __init__(self, q0: np.ndarray) -> None:
                self.q = q0.copy()
                self.width = gc.open_width_m
                self.move_l_poses: list[list[float]] = []
                self.move_j_calls: list[list[float]] = []

            def state(self) -> dict:
                return {
                    "mode": "ready",
                    "position": self.q.tolist(),
                    "tcp_pose": TestFallbackPickReadyUnified._pose_from_q(self.q),
                    "moving": False,
                }

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.move_l_poses.append(list(pose))
                raise CellError(ur_refusal)

            def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                self.move_j_calls.append(list(joints))
                self.q = np.asarray(joints, dtype=float).copy()
                return "move_j ok"

            def gripper_move(self, width, force) -> dict:
                self.width = 0.0692 if width <= 0.0680 else float(width)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.width = gc.open_width_m
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        # (a) Direct vertical lift from real grasp_z (+5 mm tips) up to transit_z via _safe_move_l IK fallback
        cell_grasp = _RealConfigIKCell(q_at_grasp)
        fb_live = FallbackPolicyRunner(cell=cell_grasp, estop_cell=cell_grasp, floor=fc, gripper_calib=gc, dry_run_motions=False)
        fb_live._safe_move_l(
            [cx, cy, fb_live._effective_transit_z_m()],
            grasp_quat,
            threading.Event(),
            opening_mm=60.5,
            monotonic_z_dir="up",
            label="post-grasp lift",
        )
        self.assertGreaterEqual(len(cell_grasp.move_j_calls), 5)
        self.assertAlmostEqual(float(fk.fk(cell_grasp.q)[2, 3]), fb_live._effective_transit_z_m(), places=3)

        # (b) Floor penetration (< 5 mm tips, e.g. +2 mm above bin floor) STILL refused by IK fallback!
        too_low_tcp_z = fc.z_at(cx, cy) + 0.002 + FINGERTIP_BELOW_TCP_M
        with self.assertRaises(MoveRefused):
            fb_live._safe_move_l(
                [cx, cy, too_low_tcp_z],
                grasp_quat,
                threading.Event(),
                check_walls=False,
                monotonic_z_dir="down",
            )

        # (c) Full run_stage2(REJECT) starting from source_above yaw -> Y-aligned approach/descent/lift ->
        #     release descent & post-release lift over real reject_above (x = +0.5433 m) with EVERY move_l refused!
        cell_full = _RealConfigIKCell(q_sa)
        fb_full = FallbackPolicyRunner(cell=cell_full, estop_cell=cell_full, floor=fc, gripper_calib=gc, dry_run_motions=False)
        fb_full._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb_full.h_c_m])

        def _fake_go_home(_cell, *, pose="home", **_kw):
            self.assertEqual(pose, "reject_above")
            cell_full.q = q_rej.copy()
            return {"final_deg": np.degrees(q_rej).tolist()}

        with mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home):
            res = fb_full.run_stage2("reject defective blue block", RouteDecision.REJECT, threading.Event(), expected_color="blue")
        self.assertTrue(res.ok, res.reason)
        # All 4 source-bin moves (approach, pre-descent, guarded descent, post-grasp lift) used the exact same Y-aligned quat
        chosen_live_quat = cell_full.move_l_poses[0][3:7]
        np.testing.assert_allclose(chosen_live_quat, grasp_quat, atol=1e-3)
        for pose_cmd in cell_full.move_l_poses[:4]:
            np.testing.assert_allclose(pose_cmd[3:7], chosen_live_quat, atol=1e-9)
        # Release descent + post-release lift over real reject_above (x=+0.5433 m) both ran via IK fallback & returned up
        self.assertAlmostEqual(float(fk.fk(cell_full.q)[0, 3]), float(fk.fk(q_rej)[0, 3]), places=3)
        self.assertAlmostEqual(float(fk.fk(cell_full.q)[2, 3]), float(fk.fk(q_rej)[2, 3]), places=3)

    def test_wrist3_nearest_to_home_yaw_branch_and_200_deg_cable_wrap_guard(self) -> None:
        from forgis import cell as cellmod
        from forgis.fallback_pick import quat_xyzw_to_rotmat

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        sb = fc.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        gz = fb.safe_grasp_z_m(cx, cy, width_mm=46.5)

        # Base orientation straight down with tool_x along +X (R = diag(1, -1, -1)):
        # R @ Rz(+90 deg) -> tool_x = (0, -1, 0); R @ Rz(-90 deg) -> tool_x = (0, +1, 0).
        down_x = [1.0, 0.0, 0.0, 0.0]

        # When current wrist_3 = +100 deg (above home -44.93 deg):
        #   +90 deg -> +190 deg (234.9 deg from home -> exceeds ±180 deg, rejected!)
        #   -90 deg -> +10 deg (54.9 deg from home -> chosen, unwinding toward home!)
        q_unwind_neg, ok_neg, _ = fb.select_grasp_quat(
            cx, cy, gz, down_x, opening_mm=60.5,
            current_wrist3_rad=float(np.radians(100.0)),
            home_wrist3_deg=-44.93,
        )
        self.assertTrue(ok_neg)
        R_neg = quat_xyzw_to_rotmat(*q_unwind_neg)
        # Rz(-90 deg) maps tool_x from (+1,0,0) -> (0, +1, 0)
        self.assertGreater(float(R_neg[1, 0]), 0.99)

        # When current wrist_3 = -100 deg (below home -44.93 deg):
        #   +90 deg -> -10 deg (34.9 deg from home -> chosen over -90 deg -> -190 deg = 145.1 deg from home!)
        q_unwind_pos, ok_pos, _ = fb.select_grasp_quat(
            cx, cy, gz, down_x, opening_mm=60.5,
            current_wrist3_rad=float(np.radians(-100.0)),
            home_wrist3_deg=-44.93,
        )
        self.assertTrue(ok_pos)
        R_pos = quat_xyzw_to_rotmat(*q_unwind_pos)
        # Rz(+90 deg) maps tool_x from (+1,0,0) -> (0, -1, 0)
        self.assertLess(float(R_pos[1, 0]), -0.99)

        # Live cycle/pick guard: |wrist_3 - home_wrist3| > 200 deg refuses BEFORE sending any command!
        wound_q = np.radians([-130.0, -104.0, 106.0, -92.5, -92.4, 200.0])  # 244.9 deg from -44.93 deg (> 200 deg)

        class _WoundCell:
            def __init__(self) -> None:
                self.moved = False

            def state(self) -> dict:
                return {
                    "mode": "ready",
                    "position": wound_q.tolist(),
                    "tcp_pose": [cx, cy, 0.35, 1.0, 0.0, 0.0, 0.0],
                    "moving": False,
                }

            def move_l(self, *_a, **_kw):
                self.moved = True
                raise AssertionError("move_l must not be called when wrist_3 > 200 deg from home")

            def move_j(self, *_a, **_kw):
                self.moved = True
                raise AssertionError("move_j must not be called when wrist_3 > 200 deg from home")

            def gripper_move(self, *_a, **_kw):
                self.moved = True
                raise AssertionError("gripper_move must not be called when wrist_3 > 200 deg from home")

        c_wound = _WoundCell()
        fb_live = FallbackPolicyRunner(cell=c_wound, estop_cell=c_wound, floor=fc, gripper_calib=gc, dry_run_motions=False)
        self.assertIsNotNone(fb_live.check_wrist3_cable_guard(c_wound.state()))

        with mock.patch.object(cellmod, "load_pose", return_value=[-134.89, -110.01, 105.48, -85.73, -89.86, -44.93]):
            r1 = fb_live.run_stage1("approach blue", threading.Event())
        self.assertFalse(r1.ok)
        self.assertEqual(r1.error_kind, "wrist3_cable_wrap")
        self.assertIn("unwind wrist_3", r1.reason)
        self.assertFalse(c_wound.moved)

        fb_live._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb_live.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[-134.89, -110.01, 105.48, -85.73, -89.86, -44.93]):
            r2 = fb_live.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertFalse(r2.ok)
        self.assertEqual(r2.error_kind, "wrist3_cable_wrap")
        self.assertIn("unwind wrist_3", r2.reason)
        self.assertFalse(c_wound.moved)

    def test_hover_only_runs_stage1_and_saves_images_never_calls_stage2(self) -> None:
        from forgis.orchestrator import StageResult

        class _HoverLiveLikeRunner:
            """Live-like runner (dry_run_motions=False) so PR #26 _save_inspect_image writes to disk."""

            dry_run_motions = False

            def __init__(self, *, stop_after: int | None = None, orch_ref=None) -> None:
                self.stage1_calls: list[tuple[str, list[str]]] = []
                self.inspect_calls: int = 0
                self.stage2_calls: int = 0
                self.stop_after = stop_after
                self.orch_ref = orch_ref
                self._target_candidate = None

            def telemetry(self) -> RobotTelemetry:
                return RobotTelemetry(connected=True, mode="ready")

            def capture_frame(self, _camera: str, flip_180: bool = False) -> bytes | None:
                return None

            def go_home(self) -> str:
                return "homed"

            def lift_straight_up(self, _z: float = 0.25) -> str:
                return "lifted"

            def soft_stop(self) -> str:
                return "soft_stopped"

            def emergency_stop(self) -> str:
                return "estopped"

            def run_stage1(self, prompt: str, stop_event: threading.Event, needed_colors=()) -> StageResult:
                self.stage1_calls.append((prompt, list(needed_colors)))
                col = needed_colors[0] if needed_colors else "blue"
                self._target_candidate = BlockDetection(col, 512.0, 384.0, 1200.0, 0.0, (480, 350, 64, 68))
                return StageResult(ok=True, reason="hovered")

            def hold_and_inspect(self, stop_event: threading.Event, inspect_fn):
                self.inspect_calls += 1
                jpeg = b"\xff\xd8\xffhover_test_jpeg\xff\xd9"
                verdict = inspect_fn(jpeg)
                if self.stop_after is not None and self.inspect_calls >= self.stop_after and self.orch_ref:
                    self.orch_ref[0].stop()
                return verdict, jpeg

            def run_stage2(self, *_a, **_kw) -> StageResult:
                self.stage2_calls += 1
                raise AssertionError("run_stage2 must NEVER be called in hover_only mode")

        class _GoodOpenInspector:
            def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                return InspectionVerdict("blue", True, 0.97, face="open", outline_ok=True)

        # 1. Runs exactly max_cycles=3, rotates requested needed_colors, saves 3 hover JPEGs, NEVER calls stage2
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            (log_dir / "label.txt").write_text("good\n", encoding="utf-8")
            runner = _HoverLiveLikeRunner()
            orch = KittingOrchestrator(
                runner=runner,
                fallback_runner=runner,
                inspector=_GoodOpenInspector(),
                instruction="2 blue, 2 black, 1 beige",
                max_cycles=3,
                inspect_log_dir=log_dir,
                hover_only=True,
            )
            self.assertTrue(orch.snapshot()["hover_only"])
            orch.start()
            orch.wait(timeout=5.0)

            self.assertEqual(len(runner.stage1_calls), 3)
            self.assertEqual(runner.inspect_calls, 3)
            self.assertEqual(runner.stage2_calls, 0)
            # Needed colours rotated cleanly across cycles so all requested colours get surveyed
            first_colors = [cols[0] for _, cols in runner.stage1_calls]
            self.assertEqual(len(set(first_colors)), 3)

            # Kit quotas remain untouched; every cycle logged as SKIP with reason "hover_only"
            st = orch.snapshot()
            self.assertEqual(st["stage"], "stopped")
            self.assertEqual(st["kit"]["placed_total"], 0)
            self.assertEqual(st["kit"]["skipped"], 3)
            self.assertEqual(len(st["kit"]["history"]), 3)
            for ev in st["kit"]["history"]:
                self.assertEqual(ev["decision"], "skip")
                self.assertEqual(ev["reason"], "hover_only")

            # PR #26 hover images + index.jsonl saved on disk for all 3 cycles
            jpgs = sorted(log_dir.rglob("*.jpg"))
            self.assertEqual(len(jpgs), 3)
            idx_lines = (jpgs[0].parent / "index.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(idx_lines), 3)
            self.assertEqual(json.loads(idx_lines[0])["label"], "good")

        # 2. Respects stop_event cleanly mid-run (aborts after 1 cycle out of max_cycles=5)
        with tempfile.TemporaryDirectory() as td:
            orch_ref: list[KittingOrchestrator] = []
            runner_stop = _HoverLiveLikeRunner(stop_after=1, orch_ref=orch_ref)
            orch_stop = KittingOrchestrator(
                runner=runner_stop,
                fallback_runner=runner_stop,
                inspector=_GoodOpenInspector(),
                max_cycles=5,
                inspect_log_dir=Path(td),
                hover_only=True,
            )
            orch_ref.append(orch_stop)
            orch_stop.start()
            orch_stop.wait(timeout=5.0)
            self.assertEqual(len(runner_stop.stage1_calls), 1)
            self.assertEqual(runner_stop.stage2_calls, 0)

        # 3. scripts/operator_ui.py exposes --hover-only CLI flag cleanly
        import subprocess, sys

        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "operator_ui.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--hover-only", proc.stdout)

    def test_detect_blocks_beige_close_before_open_and_hsv_bounds(self) -> None:
        # 1. Neutral grey bin floor produces zero false-positive detections
        grey_floor = np.full((768, 1024, 3), (155, 155, 155), dtype=np.uint8)
        self.assertEqual(detect_blocks(grey_floor), [])

        def _hsv_to_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
            px = cv2.cvtColor(np.array([[[h, s, v]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
            return (int(px[0]), int(px[1]), int(px[2]))

        # 2. Thin-walled open-face beige block (parallel 3 px beige partition walls separated by 2 px gaps,
        #    shadowed S~16, V~95 — matches the real open-face WTN 4 geometry).
        #    OPEN-before-CLOSE with a 5x5 ellipse erodes 3 px walls to 0; CLOSE-before-OPEN bridges them cleanly.
        shadow_beige_bgr = _hsv_to_bgr(20, 16, 95)
        open_img = grey_floor.copy()
        for ry in range(240, 300, 5):
            cv2.rectangle(open_img, (480, ry), (540, ry + 2), shadow_beige_bgr, -1)

        # Confirm the old OPEN-first morphology truly destroys this thin-walled mask
        hsv_crop = cv2.cvtColor(open_img[int(0.08 * 768):int(0.55 * 768), int(0.16 * 1024):int(0.84 * 1024)], cv2.COLOR_BGR2HSV)
        raw_mask = (
            (hsv_crop[..., 0] >= 8) & (hsv_crop[..., 0] <= 40)
            & (hsv_crop[..., 1] >= 14) & (hsv_crop[..., 1] <= 140)
            & (hsv_crop[..., 2] >= 90) & (hsv_crop[..., 2] <= 250)
        ).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        open_first = cv2.morphologyEx(cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
        self.assertEqual(int(open_first.sum()), 0)

        dets_open = detect_blocks(open_img)
        self.assertEqual(len(dets_open), 1)
        self.assertEqual(dets_open[0].color, "beige")
        self.assertAlmostEqual(dets_open[0].u, 510.0, delta=6.0)
        self.assertAlmostEqual(dets_open[0].v, 270.0, delta=6.0)

        # 3. Brightly lit closed-face beige block (V=250, S=18, H=20) is detected cleanly
        lit_beige_bgr = _hsv_to_bgr(20, 18, 250)
        closed_img = grey_floor.copy()
        cv2.rectangle(closed_img, (485, 245), (535, 295), lit_beige_bgr, -1)  # 50x50 = 2500 px
        dets_closed = detect_blocks(closed_img)
        self.assertEqual(len(dets_closed), 1)
        self.assertEqual(dets_closed[0].color, "beige")
        self.assertGreaterEqual(dets_closed[0].area_px, 2000.0)

    def test_detect_blocks_max_area_px_rejects_wall_shadows_and_scales(self) -> None:
        # 1. At 1024x768: 24,000 px dark blob + 20,000 px blue reject box are rejected by area cap,
        #    while a normal ~3,600 px black terminal block passes!
        img = np.full((768, 1024, 3), (155, 155, 155), dtype=np.uint8)
        cv2.rectangle(img, (210, 120), (360, 280), (12, 12, 14), -1)   # 150x160 = 24,000 px oversized dark region
        cv2.rectangle(img, (620, 80), (820, 180), (210, 60, 20), -1)   # 200x100 = 20,000 px reject box
        cv2.rectangle(img, (480, 250), (540, 310), (14, 14, 16), -1)   # 60x60 = 3,600 px real black block

        dets = detect_blocks(img)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].color, "black")
        self.assertAlmostEqual(dets[0].u, 510.0, delta=3.0)
        self.assertAlmostEqual(dets[0].v, 280.0, delta=3.0)
        self.assertGreater(dets[0].area_px, 3000.0)
        self.assertLess(dets[0].area_px, 4000.0)

        # 2. Explicit max_area_px override works in both directions
        self.assertEqual(detect_blocks(img, max_area_px=3000.0), [])
        dets_wide = detect_blocks(img, max_area_px=26000.0)
        self.assertEqual(len(dets_wide), 3)

        # 2b. Elongated wall shadow (100x240, aspect 2.4 > 2.2) is STILL rejected even with max_area_px=26000!
        img_strip = np.full((768, 1024, 3), (155, 155, 155), dtype=np.uint8)
        cv2.rectangle(img_strip, (220, 100), (320, 340), (12, 12, 14), -1)
        self.assertEqual(detect_blocks(img_strip, max_area_px=26000.0), [])

        # 3. Default cap scales cleanly with frame area for 640x480 and 320x240 synthetic frames
        for (fw, fh, blk_s, shad_w, shad_h) in [
            (640, 480, 50, 120, 70),   # cap=4687.5: 2500 passes, 8400 rejected
            (320, 240, 24, 60, 35),    # cap=1171.9: 576 passes, 2100 rejected
        ]:
            fimg = np.full((fh, fw, 3), (155, 155, 155), dtype=np.uint8)
            bx = int(0.45 * fw)
            by = int(0.28 * fh)
            cv2.rectangle(fimg, (bx, by), (bx + blk_s, by + blk_s), (15, 15, 18), -1)
            sx = int(0.20 * fw)
            sy = int(0.15 * fh)
            cv2.rectangle(fimg, (sx, sy), (sx + shad_w, sy + shad_h), (12, 12, 14), -1)
            fdets = detect_blocks(fimg)
            self.assertEqual(len(fdets), 1, f"failed area scaling at {fw}x{fh}: {fdets}")
            self.assertEqual(fdets[0].color, "black")

    def test_flat_block_kinematic_arc_grasp_descend_close_stop_and_lift_on_real_configs(self) -> None:
        from cell_api import CellError
        from forgis import fk
        from forgis.cell import MoveRefused
        from forgis.fallback_pick import check_grasp_width as cal_check_grasp_width
        from forgis.ik_move import solve_pose_ik

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        sa_quat = list(poses["source_above"]["tcp_pose"][3:7])
        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"
        sb = fc.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)

        class _RefusingCell:
            def __init__(self, q0: np.ndarray, width_m: float) -> None:
                self.q = q0.copy()
                self.width = float(width_m)
                self.move_j_calls = 0

            def state(self) -> dict:
                return {
                    "mode": "ready",
                    "position": self.q.tolist(),
                    "tcp_pose": TestFallbackPickReadyUnified._pose_from_q(self.q),
                    "moving": False,
                }

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def move_l(self, *_a, **_kw) -> str:
                raise CellError(ur_refusal)

            def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                self.q = np.asarray(joints, dtype=float).copy()
                self.move_j_calls += 1
                return "ok"

        fb0 = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        above_z = fb0._effective_transit_z_m()

        for color, exp_w_blk, exp_w_stop in (("blue", 46.5, 39.5), ("beige", 40.9, 33.9)):
            with self.subTest(color=color):
                w_blk = fb0.grasp_width_mm_for_color(color)
                w_pre = fb0.preopen_actual_mm(color)
                w_stop = fb0.close_stop_actual_mm(color)
                self.assertAlmostEqual(w_blk, exp_w_blk, places=2)
                self.assertAlmostEqual(w_stop, exp_w_stop, places=2)
                rd_held = gc.reading_m_for_actual_mm(w_blk)
                rd_miss = gc.reading_m_for_actual_mm(w_stop)
                self.assertTrue(cal_check_grasp_width(rd_held, gripper_calib=gc, color=color)[0])
                self.assertFalse(cal_check_grasp_width(rd_miss, gripper_calib=gc, color=color)[0])

                # Check across bin corners + centre on real tilted bin floor
                for dx, dy in ((0.0, 0.0), (-0.04, -0.04), (0.04, 0.04)):
                    x, y = cx + dx, cy + dy
                    gz = fb0.safe_grasp_z_m(x, y, width_mm=w_blk)
                    gquat, wok, why = fb0.select_grasp_quat(
                        x, y, gz, sa_quat, opening_mm=w_pre, current_wrist3_rad=float(q_sa[5])
                    )
                    self.assertTrue(wok, why)
                    q_above = solve_pose_ik(q_sa, [x, y, above_z] + gquat, max_joint_jump_rad=2.5)

                    # 1. Pre-open _guarded_descend succeeds via IK fallback (actual tips >= 5 mm)
                    c_desc = _RefusingCell(q_above, gc.reading_m_for_actual_mm(w_pre))
                    fb_desc = FallbackPolicyRunner(cell=c_desc, estop_cell=c_desc, floor=fc, gripper_calib=gc, dry_run_motions=False)
                    fb_desc._guarded_descend([x, y, gz], gquat, threading.Event(), opening_mm=w_pre, color=color)
                    self.assertAlmostEqual(float(fk.fk(c_desc.q)[2, 3]), gz, places=3)
                    self.assertGreaterEqual(c_desc.move_j_calls, 2)

                    # 2. lift_straight_up succeeds BOTH after held grasp (+2.5 mm tips) AND close-stop miss (+1.3 mm tips)
                    q_at_grasp = c_desc.q.copy()
                    for w_read in (rd_held, rd_miss):
                        c_up = _RefusingCell(q_at_grasp, w_read)
                        fb_up = FallbackPolicyRunner(cell=c_up, estop_cell=c_up, floor=fc, gripper_calib=gc, dry_run_motions=False)
                        fb_up.lift_straight_up(0.25)
                        self.assertAlmostEqual(float(fk.fk(c_up.q)[2, 3]), above_z, places=3)

                # 3. Negative safety checks: < 5 mm actual pre-open descent AND < 1 mm close-stop lift MUST refuse!
                gz_c = fb0.safe_grasp_z_m(cx, cy, width_mm=w_blk)
                gquat_c, _, _ = fb0.select_grasp_quat(
                    cx, cy, gz_c, sa_quat, opening_mm=w_pre, current_wrist3_rad=float(q_sa[5])
                )
                q_ab_c = solve_pose_ik(q_sa, [cx, cy, above_z] + gquat_c, max_joint_jump_rad=2.5)
                c_low_desc = _RefusingCell(q_ab_c, gc.reading_m_for_actual_mm(w_pre))
                fb_ld = FallbackPolicyRunner(cell=c_low_desc, estop_cell=c_low_desc, floor=fc, gripper_calib=gc, dry_run_motions=False)
                with self.assertRaises(MoveRefused):
                    fb_ld._guarded_descend([cx, cy, gz_c - 0.002], gquat_c, threading.Event(), opening_mm=w_pre, color=color)

                q_sub1 = solve_pose_ik(q_ab_c, [cx, cy, gz_c - 0.001] + gquat_c, max_joint_jump_rad=1.5)
                c_low_lift = _RefusingCell(q_sub1, rd_miss)
                fb_ll = FallbackPolicyRunner(cell=c_low_lift, estop_cell=c_low_lift, floor=fc, gripper_calib=gc, dry_run_motions=False)
                with self.assertRaises(MoveRefused):
                    fb_ll.lift_straight_up(0.25)

                # Closed empty tips (0 mm actual) at flat grasp_z have negative clearance -> refused by lift_straight_up!
                q_at_gz = solve_pose_ik(q_ab_c, [cx, cy, gz_c] + gquat_c, max_joint_jump_rad=1.5)
                c_empty_lift = _RefusingCell(q_at_gz, gc.empty_close_m)
                fb_el = FallbackPolicyRunner(cell=c_empty_lift, estop_cell=c_empty_lift, floor=fc, gripper_calib=gc, dry_run_motions=False)
                with self.assertRaises(MoveRefused):
                    fb_el.lift_straight_up(0.25)

    def test_high2_ik_fallback_lifts_for_go_home_move_pose_live_runner_and_hover_only_skip(self) -> None:
        from cell_api import CellError
        from forgis import fk
        from forgis.cell import load_pose

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        q_refused = np.radians([-130.7, -90.2, 125.1, -125.2, -89.9, -40.5])
        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"

        class _RefusingGoHomeCell:
            def __init__(self, q0: np.ndarray) -> None:
                self.q = q0.copy()
                self.move_l_calls = 0
                self.move_j_calls: list[list[float]] = []

            def capabilities(self) -> dict:
                return {
                    "joint_names": list(fk.JOINT_NAMES),
                    "joint_min": [-2 * math.pi] * 6,
                    "joint_max": [2 * math.pi] * 6,
                }

            def state(self) -> dict:
                return {
                    "mode": "ready",
                    "position": self.q.tolist(),
                    "tcp_pose": TestFallbackPickReadyUnified._pose_from_q(self.q),
                    "moving": False,
                }

            def gripper_state(self) -> dict:
                return {"width": gc.open_width_m}

            def move_l(self, *_a, **_kw) -> str:
                self.move_l_calls += 1
                raise CellError(ur_refusal)

            def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                self.q = np.asarray(joints, dtype=float).copy()
                self.move_j_calls.append(list(joints))
                return "move_j ok"

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        # 1. FallbackPolicyRunner.go_home() lifts via IK fallback FIRST then move_j to home!
        c_fb = _RefusingGoHomeCell(q_refused)
        fb = FallbackPolicyRunner(cell=c_fb, estop_cell=c_fb, floor=fc, gripper_calib=gc, dry_run_motions=False)
        msg_fb = fb.go_home()
        self.assertIn("moved to home", msg_fb)
        self.assertEqual(c_fb.move_l_calls, 1)  # ONLY 1 refused move_l inside lift_straight_up; go_home sent 0!
        self.assertGreaterEqual(len(c_fb.move_j_calls), 4)
        # Penultimate move_j finished straight-up lift >= transit_z, final move_j reached home!
        self.assertGreaterEqual(float(fk.fk(c_fb.move_j_calls[-2])[2, 3]), fb._effective_transit_z_m() - 0.002)
        np.testing.assert_allclose(np.degrees(c_fb.q), load_pose("home"), atol=1e-2)

        # 2. LiveCellPolicyRunner.lift_straight_up() and go_home() both lift cleanly via IK fallback!
        c_live = _RefusingGoHomeCell(q_refused)
        live = LiveCellPolicyRunner(cell=c_live, estop_cell=c_live, policy_fn=None)
        msg_live = live.go_home()
        self.assertIn("moved to home", msg_live)
        self.assertEqual(c_live.move_l_calls, 1)
        self.assertGreaterEqual(len(c_live.move_j_calls), 4)
        self.assertGreaterEqual(float(fk.fk(c_live.move_j_calls[-2])[2, 3]), 0.260)
        np.testing.assert_allclose(np.degrees(c_live.q), load_pose("home"), atol=1e-2)

        # 3. KittingOrchestrator lifts cleanly on BOTH hover_only cycles and RouteDecision.SKIP!
        for hover_only in (True, False):
            lifts: list[float] = []

            class _CountingRunner(DryRunPolicyRunner):
                def lift_straight_up(self, min_z_m: float = 0.25) -> str:
                    lifts.append(min_z_m)
                    return "lifted"

            class _ClosedSkipInspector:
                def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                    # Intact surplus colour (black when kit only needs blue) -> RouteDecision.SKIP!
                    return InspectionVerdict("black", True, 0.95, face="open")

            r_cnt = _CountingRunner(step_delay_s=0.0)
            orch = KittingOrchestrator(
                runner=r_cnt,
                fallback_runner=r_cnt,
                inspector=_ClosedSkipInspector(),
                instruction="5 blue",
                max_cycles=2,
                hover_only=hover_only,
                inspect_log_dir=None,
            )
            orch.start()
            orch.wait(timeout=5.0)
            self.assertEqual(len(lifts), 2, f"expected 2 post-cycle lifts for hover_only={hover_only}, got {lifts}")

    def test_high3_guarded_descent_contact_backs_off_12mm_and_aborts_stage2_without_closing(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.ik_move import solve_pose_ik

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        sa_quat = list(poses["source_above"]["tcp_pose"][3:7])
        sb = fc.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)
        fb0 = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        gz = fb0.safe_grasp_z_m(cx, cy, width_mm=46.5)
        pre_z = gz + fb0.guarded_step_m
        contact_thresh_z = pre_z - fb0.guarded_step_m * 0.35  # triggers on guarded step 2

        class _ContactCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = TestFallbackPickReadyUnified._pose_from_q(self.q)
                self.width = gc.open_width_m
                self.gripper_moves: list[float] = []
                self.move_l_zs: list[float] = []

            def state(self) -> dict:
                fz = -15.0 if self.tcp[2] <= contact_thresh_z else 0.0
                return {
                    "mode": "ready",
                    "position": self.q.tolist(),
                    "tcp_pose": list(self.tcp),
                    "tcp_wrench": [0.0, 0.0, fz, 0.0, 0.0, 0.0],
                    "moving": False,
                }

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = list(pose)
                self.move_l_zs.append(float(pose[2]))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.gripper_moves.append(float(width))
                self.width = float(width)
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c = _ContactCell()
        fb = FallbackPolicyRunner(cell=c, estop_cell=c, floor=fc, gripper_calib=gc, dry_run_motions=False)
        fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6):
            res = fb.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")

        self.assertFalse(res.ok)
        self.assertEqual(res.error_kind, "descent_contact")
        self.assertIn("+12 mm", res.reason)
        # ONLY pre-open was sent — ZERO close_stop command!
        self.assertEqual(len(c.gripper_moves), 1)
        self.assertAlmostEqual(c.gripper_moves[0], fb.preopen_command_m("blue"), places=4)
        # Backed off +12 mm from contact step, then lifted all the way to transit_z!
        z_contact = c.move_l_zs[-3]
        z_backoff = c.move_l_zs[-2]
        z_final = c.move_l_zs[-1]
        self.assertAlmostEqual(z_backoff - z_contact, 0.012, places=4)
        self.assertGreaterEqual(z_final, fb._effective_transit_z_m() - 1e-4)

    def test_high4_calibrated_release_above_rim_pile_bump_xy_spread_and_beige_reopen(self) -> None:
        from forgis import cell as cellmod

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        kit_tcp = TestFallbackPickReadyUnified._pose_from_q(np.radians(poses["kit_above"]["joints_deg"]))
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        sb = fc.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)

        class _CalReleaseCell:
            def __init__(self, held_m: float, reopen_stuck: bool = False) -> None:
                self.tcp = TestFallbackPickReadyUnified._pose_from_q(q_sa)
                self.q = q_sa.copy()
                self.width = gc.open_width_m
                self.held_m = held_m
                self.reopen_stuck = reopen_stuck
                self.gripper_open_called = False
                self.gripper_moves: list[float] = []
                self.release_poses: list[list[float]] = []
                self.at_dest = False

            def state(self) -> dict:
                return {"mode": "ready", "position": self.q.tolist(), "tcp_pose": list(self.tcp), "moving": False}

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = list(pose)
                if self.at_dest:
                    self.release_poses.append(list(pose))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.gripper_moves.append(float(width))
                if width <= self.held_m:
                    self.width = self.held_m
                elif not self.reopen_stuck:
                    self.width = gc.reading_m_for_actual_mm(
                        gc.actual_mm_for_reading_m(float(width))
                    ) if False else float(width)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.gripper_open_called = True
                self.width = gc.open_width_m
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        # 1. Three consecutive KIT drops with beige WTN 4 (preopen_mm=54.9 -> reading ~78.2 mm < 80 mm!):
        #    verify rim clearance (> 63 mm), +6 mm/drop height bump, ±15 mm XY spread, calibrated release (no gripper_open),
        #    and beige 78.2 mm reopen PASSING both Stage 2 AND KittingOrchestrator!
        beige_held_m = gc.reading_m_for_actual_mm(40.9)   # ~63.0 mm
        beige_preopen_rd = gc.reading_m_for_actual_mm(54.9)  # ~78.2 mm (< 80 mm legacy cut!)
        self.assertLess(beige_preopen_rd, 0.080)

        cell = _CalReleaseCell(held_m=beige_held_m)
        # Override gripper_move on release to return exact calibrated reading (~78.2 mm)
        orig_gm = cell.gripper_move

        def _cal_gm(width, force):
            res_gm = orig_gm(width, force)
            if width > beige_held_m:
                cell.width = beige_preopen_rd
                res_gm["width"] = beige_preopen_rd
            return res_gm

        cell.gripper_move = _cal_gm  # type: ignore[method-assign]
        fb = FallbackPolicyRunner(cell=cell, estop_cell=cell, floor=fc, gripper_calib=gc, dry_run_motions=False)

        def _fake_go_home(_c, *, pose="home", **_kw):
            cell.tcp = list(kit_tcp)
            cell.at_dest = True
            return {"final_deg": [0.0] * 6}

        drop_zs: list[float] = []
        drop_xys: list[tuple[float, float]] = []
        for drop_i in range(3):
            cell.at_dest = False
            cell.release_poses.clear()
            fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])
            with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                    mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home):
                res = fb.run_stage2("place beige", RouteDecision.KIT, threading.Event(), expected_color="beige")
            self.assertTrue(res.ok, f"drop {drop_i} failed: {res.reason}")
            self.assertFalse(cell.gripper_open_called)
            # Lowest pose in release_poses is the release descent target
            low_p = min(cell.release_poses, key=lambda p: p[2])
            drop_zs.append(low_p[2])
            drop_xys.append((low_p[0], low_p[1]))
            tips_above_table = (low_p[2] - FINGERTIP_BELOW_TCP_M) - fc.table_z_m
            self.assertGreater(tips_above_table, 0.063 + 0.020)  # strictly > 63 mm rim + 20 mm
            self.assertAlmostEqual(tips_above_table, 0.085 + 0.006 * drop_i, places=4)

        self.assertAlmostEqual(drop_xys[0][0], kit_tcp[0], places=4)
        self.assertAlmostEqual(drop_xys[1][0], kit_tcp[0] + 0.015, places=4)
        self.assertAlmostEqual(drop_xys[2][0], kit_tcp[0] - 0.015, places=4)
        fb.reset_drop_counts()
        self.assertEqual(fb._kit_drop_count, 0)
        self.assertEqual(fb._reject_drop_count, 0)

        # 2. KittingOrchestrator accepts beige 78.2 mm calibrated reopen AND rejects stuck 63.0 mm!
        for width_after, exp_placed in ((beige_preopen_rd, True), (beige_held_m, False)):
            class _BeigeReopenRunner(DryRunPolicyRunner):
                def __init__(self, wa: float) -> None:
                    super().__init__(step_delay_s=0.0)
                    self.gripper_calib = gc
                    self._wa = wa

                def run_stage2(self, prompt, decision, stop_event, expected_color=None):
                    from forgis.orchestrator import StageResult
                    return StageResult(ok=True, reason="placed", min_gripper_width_m=beige_held_m, last_gripper_width_m=self._wa)

            class _OneBeigeInspector:
                def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                    return InspectionVerdict("beige", True, 0.96, face="open")

            r_br = _BeigeReopenRunner(width_after)
            orch = KittingOrchestrator(
                runner=r_br,
                fallback_runner=r_br,
                inspector=_OneBeigeInspector(),
                instruction="5 beige",
                max_cycles=1,
                inspect_log_dir=None,
            )
            orch.start()
            orch.wait(timeout=5.0)
            hist = orch.snapshot()["kit"]["history"]
            self.assertEqual(hist[0]["placed_ok"], exp_placed, f"width_after={width_after}: {hist[0]}")

    def test_high5_shadow_rejection_and_4mm_apart_blocks_never_merge_seam(self) -> None:
        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        calib = FisheyeCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        sa_tcp = list(poses["source_above"]["tcp_pose"])
        fb = FallbackPolicyRunner(cell=None, calib=calib, floor=fc, gripper_calib=gc, dry_run_motions=True)

        # 1. Shadow rejections: elongated (aspect > 2.2), ROI-edge touching, soft bluish-grey shadow, L-shaped low solidity
        base = np.full((768, 1024, 3), (155, 155, 155), dtype=np.uint8)
        # (a) Soft bluish-grey floor shadow (HSV ~ 110, 35, 62 -> BGR ~ 62, 57, 53; p20(V) = 62 > 52)
        shad_bgr = tuple(int(v) for v in cv2.cvtColor(np.array([[[110, 35, 62]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0])
        img_shad = base.copy()
        cv2.rectangle(img_shad, (460, 220), (540, 300), shad_bgr, -1)
        self.assertEqual(detect_blocks(img_shad), [])

        # (b) ROI-edge touching dark shadow (left edge x0=163, top edge y0=61, right edge x1=860)
        for rect in ((160, 200, 230, 270), (460, 58, 530, 130), (795, 200, 865, 270)):
            img_edge = base.copy()
            cv2.rectangle(img_edge, (rect[0], rect[1]), (rect[2], rect[3]), (14, 14, 16), -1)
            self.assertEqual(detect_blocks(img_edge), [], f"edge blob {rect} should be rejected")

        # (c) L-shaped merged pair (low solidity < 0.78)
        img_l = base.copy()
        cv2.rectangle(img_l, (420, 180), (540, 225), (210, 60, 20), -1)
        cv2.rectangle(img_l, (420, 180), (465, 310), (210, 60, 20), -1)
        self.assertEqual(detect_blocks(img_l), [])

        # 2. Two same-colour blocks 4 mm apart (~8 px at survey height, ~13 px at hover height) stay 2 SEPARATE blocks!
        for color, bgr_val in (("blue", (210, 60, 20)), ("black", (15, 15, 18))):
            img_pair = base.copy()
            # Two 60x46.5 mm blocks at ~2 px/mm = 120x93 px separated by 8 px (= 4 mm gap)
            cv2.rectangle(img_pair, (360, 200), (453, 320), bgr_val, -1)
            cv2.rectangle(img_pair, (461, 200), (554, 320), bgr_val, -1)
            dets_pair = detect_blocks(img_pair)
            self.assertEqual(len(dets_pair), 2, f"{color} 4mm pair merged into {dets_pair}")
            us = sorted(d.u for d in dets_pair)
            self.assertAlmostEqual(us[0], 406.5, delta=3.0)
            self.assertAlmostEqual(us[1], 507.5, delta=3.0)
            # Neither detection sits on the seam at u=457!
            for d in dets_pair:
                self.assertGreater(abs(d.u - 457.0), 30.0)

        # 3. Physically touching (0 mm gap -> merged 93 x 60 mm single blob) is rejected by 3D _block_axes_base_xy!
        pinhole = FisheyeCalibration(
            image_size=(1024, 768),
            K=np.array([[800.0, 0.0, 512.0], [0.0, 800.0, 384.0], [0.0, 0.0, 1.0]]),
            D=np.zeros(4),
            tcp_T_camera=np.eye(4),
        )
        fb_pin = FallbackPolicyRunner(cell=None, calib=pinhole, floor=fc, gripper_calib=gc, dry_run_motions=True)
        # Camera 0.40 m above block top -> 2000 px/m -> merged 95x60 mm = 190x120 px (wait: 22,800 px > 12000 px,
        # also test at 0.55 m where 95x60 mm = 138x87 px = 12,000 px -> 130x82 = 10,660 px passes area cap!)
        tcp_55 = [0.22, 0.55, fc.bin_floor_z_m + 0.0051 + 0.55, 1.0, 0.0, 0.0, 0.0]
        img_touch = base.copy()
        cv2.rectangle(img_touch, (445, 220), (575, 302), (210, 60, 20), -1)  # 130x82 px = 89.4x56.4 mm -> > 75 mm!
        dets_touch = detect_blocks(img_touch)
        self.assertEqual(len(dets_touch), 1)
        axes_touch = fb_pin._block_axes_base_xy(dets_touch[0], 1024, 768, tcp_55)
        self.assertIsNotNone(axes_touch)
        assert axes_touch is not None
        self.assertGreater(axes_touch[1], 0.075)
        self.assertFalse(axes_touch[3])  # footprint_ok == False -> merged pair refused!

    def test_high6_and_122_1_3d_4corner_yaw_aligns_within_1deg_and_refuses_wall_clip(self) -> None:
        from forgis.fallback_pick import pose_to_matrix, quat_xyzw_to_rotmat

        fc_real = FloorConfig.load()
        gc = GripperCalibration.load()
        calib = FisheyeCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        sa_quat = list(poses["source_above"]["tcp_pose"][3:7])
        q_sa = np.radians(poses["source_above"]["joints_deg"])

        # Roomy bin (320 x 360 mm) so all 6 angles clear walls cleanly -> verify < 1 deg alignment on EVERY angle!
        sb_roomy = BinFootprint(
            x_min=0.06, x_max=0.38, y_min=0.40, y_max=0.76,
            wall_top_z_m=fc_real.source_bin.wall_top_z_m,
            has_wall_top_z=True,
            fingertip_from_tool0_m=fc_real.source_bin.fingertip_from_tool0_m,
        )
        fc_roomy = FloorConfig(
            plane_abc=fc_real.plane_abc,
            table_z_m=fc_real.table_z_m,
            source_bin=sb_roomy,
            source="config/floor.json",
            has_bin_floor=True,
            has_plane_abc=True,
            has_bin_floor_z=True,
            has_table_z=True,
            mean_bin_floor_z_m=fc_real.bin_floor_z_m,
        )
        fb = FallbackPolicyRunner(cell=None, calib=calib, floor=fc_roomy, gripper_calib=gc, dry_run_motions=True)

        # Hover camera pose directly over bin centre using real source_above orientation (includes real camera roll!)
        cx, cy = 0.22, 0.58
        hover_tcp = [cx, cy, fc_roomy.z_at(cx, cy) + 0.22] + sa_quat
        base_T_cam = pose_to_matrix(hover_tcp) @ calib.tcp_T_camera
        cam_T_base = np.linalg.inv(base_T_cam)
        iw, ih = 1024, 768
        K_s = calib.scaled_K(iw, ih)

        def _project_base_to_px(pts_base: np.ndarray) -> np.ndarray:
            pts_cam = (cam_T_base[:3, :3] @ pts_base.T).T + cam_T_base[:3, 3]
            uv, _ = cv2.fisheye.projectPoints(
                pts_cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K_s, calib.D
            )
            return uv.reshape(-1, 2)

        gz_rs = fb.safe_grasp_z_m(cx, cy, width_mm=46.5)
        z_top = fc_roomy.z_at(cx, cy) + 0.0051

        # 1. Test 0 / 30 / 45 / 60 / 90 / 135 deg rotated RS PRO (60 x 46.5 mm) through FULL cam2 projection +
        #    detect_blocks + _block_axes_base_xy + select_grasp_quat pipeline!
        for long_deg in (0, 30, 45, 60, 90, 135):
            with self.subTest(long_deg=long_deg):
                th = math.radians(long_deg)
                u_long = np.array([math.cos(th), math.sin(th)])
                u_short = np.array([-math.sin(th), math.cos(th)])
                exp_short_deg = (long_deg + 90.0) % 180.0
                # Exact 60.0 x 46.5 mm RS PRO block polygon in UR12e base frame
                corners_3d = []
                for sl, ss in ((-0.030, -0.02325), (0.030, -0.02325), (0.030, 0.02325), (-0.030, 0.02325)):
                    p_xy = np.array([cx, cy]) + sl * u_long + ss * u_short
                    corners_3d.append([float(p_xy[0]), float(p_xy[1]), z_top])
                poly_px = np.round(_project_base_to_px(np.asarray(corners_3d, dtype=float))).astype(np.int32)
                img = np.full((ih, iw, 3), (155, 155, 155), dtype=np.uint8)
                cv2.fillConvexPoly(img, poly_px, (210, 60, 20))  # blue RS PRO
                dets = detect_blocks(img, calib=calib)
                self.assertEqual(len(dets), 1, f"failed to detect rotated block at {long_deg} deg")
                axes = fb._block_axes_base_xy(dets[0], iw, ih, hover_tcp)
                self.assertIsNotNone(axes)
                assert axes is not None
                syaw, long_m, short_m, fp_ok = axes
                self.assertTrue(fp_ok)
                self.assertAlmostEqual(long_m, 0.060, delta=0.004)
                self.assertAlmostEqual(short_m, 0.0465, delta=0.004)

                gquat, wok, why = fb.select_grasp_quat(
                    cx, cy, gz_rs, sa_quat,
                    opening_mm=60.5, color="blue",
                    block_short_yaw_rad=syaw, current_wrist3_rad=float(q_sa[5]),
                )
                self.assertTrue(wok, why)
                R = quat_xyzw_to_rotmat(*gquat)
                # Pure level (tilt == 0 deg)
                tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2])))))
                self.assertLess(tilt_deg, 1e-3)
                # Gripper closing axis tool_x aligns within < 1.0 deg of the 46.5 mm short axis!
                tx_deg = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0]))) % 180.0
                ang_err = abs((tx_deg - exp_short_deg + 90.0) % 180.0 - 90.0)
                self.assertLess(ang_err, 1.0, f"long={long_deg} deg: tool_x={tx_deg:.2f} vs short={exp_short_deg:.2f}")

        # 2. Near a bin wall where RS PRO's short axis points straight into the wall: MUST REFUSE (never fall back
        #    to a block-agnostic Y-axis yaw that would clamp the 60 mm long ends!)
        fb_real = FallbackPolicyRunner(cell=None, calib=calib, floor=fc_real, gripper_calib=gc, dry_run_motions=True)
        sb = fc_real.source_bin
        x_near_wall = sb.x_min + 0.055  # 55 mm from X wall (< 114 mm open jaw span along X, > 36 mm across X!)
        y_mid = 0.5 * (sb.y_min + sb.y_max)
        gz_w = fb_real.safe_grasp_z_m(x_near_wall, y_mid, width_mm=46.5)
        _, ok_rs_wall, rsn_rs = fb_real.select_grasp_quat(
            x_near_wall, y_mid, gz_w, sa_quat,
            opening_mm=60.5, color="blue", block_short_yaw_rad=0.0,
        )
        self.assertFalse(ok_rs_wall, "RS PRO must refuse when short-axis closing clips wall (no block-agnostic fallback!)")
        self.assertIn("refused", rsn_rs)

        # 3. Square WTN 4 (beige, 44 x 40.9 mm) at the same wall-adjacent spot permits ±90 deg block-aligned yaw!
        gz_wtn = fb_real.safe_grasp_z_m(x_near_wall, y_mid, width_mm=40.9)
        q_wtn, ok_wtn, why_wtn = fb_real.select_grasp_quat(
            x_near_wall, y_mid, gz_wtn, sa_quat,
            opening_mm=54.9, color="beige", block_short_yaw_rad=0.0,
        )
        self.assertTrue(ok_wtn, why_wtn)
        R_wtn = quat_xyzw_to_rotmat(*q_wtn)
        self.assertLess(abs(float(R_wtn[0, 0])), 1e-3)  # rotated ±90 deg to Y axis, clearing X wall

    def test_high7_level_grasp_quat_and_tilted_hover_fail_closed(self) -> None:
        from forgis import cell as cellmod
        from forgis.fallback_pick import quat_xyzw_to_rotmat
        from forgis.ik_move import _R_to_quat_xyzw, _tilt_rotation

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        sb = fc.source_bin
        cx, cy = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)
        fb0 = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        gz = fb0.safe_grasp_z_m(cx, cy, width_mm=46.5)

        # 1. A 7 deg tilted hover quat (<= 10 deg) produces a PURE LEVEL (0 deg) grasp quat (never inherits 7 deg tilt!)
        q_tilt7 = list(_R_to_quat_xyzw(_tilt_rotation(7.0, yaw_deg=0.0)))
        q_lvl, ok_lvl, why_lvl = fb0.select_grasp_quat(cx, cy, gz, q_tilt7, opening_mm=60.5)
        self.assertTrue(ok_lvl, why_lvl)
        R_lvl = quat_xyzw_to_rotmat(*q_lvl)
        tilt_out = math.degrees(math.acos(max(-1.0, min(1.0, -float(R_lvl[2, 2])))))
        self.assertLess(tilt_out, 1e-3)

        # 2. run_stage2 starting at an 18 deg tilted learned-S1 hover pose (> 10 deg max) fails closed cleanly with
        #    error_kind="tilted_hover", lifts straight up, and sends ZERO gripper or descent commands!
        q_tilt18 = list(_R_to_quat_xyzw(_tilt_rotation(18.0, yaw_deg=0.0)))

        class _TiltedHoverCell:
            def __init__(self) -> None:
                self.tcp = [cx, cy, 0.14, *q_tilt18]
                self.lifted_to: list[float] = []
                self.gripper_moves = 0

            def state(self) -> dict:
                return {"mode": "ready", "position": [0.0] * 6, "tcp_pose": list(self.tcp), "moving": False}

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = list(pose)
                self.lifted_to.append(float(pose[2]))
                return "ok"

            def gripper_move(self, *_a, **_kw) -> dict:
                self.gripper_moves += 1
                return {"width": gc.open_width_m}

            def gripper_state(self) -> dict:
                return {"width": gc.open_width_m}

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_t = _TiltedHoverCell()
        fb_t = FallbackPolicyRunner(cell=c_t, estop_cell=c_t, floor=fc, gripper_calib=gc, dry_run_motions=False)
        fb_t._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb_t.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6):
            res_t = fb_t.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertFalse(res_t.ok)
        self.assertEqual(res_t.error_kind, "tilted_hover")
        self.assertEqual(c_t.gripper_moves, 0)
        self.assertEqual(len(c_t.lifted_to), 1)
        self.assertGreaterEqual(c_t.lifted_to[0], fb_t._effective_transit_z_m() - 1e-4)

    def test_122_2_step_by_step_live_grasp_verification_checkpoints(self) -> None:
        from forgis import cell as cellmod

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        kit_tcp = TestFallbackPickReadyUnified._pose_from_q(np.radians(poses["kit_above"]["joints_deg"]))
        sb = fc.source_bin
        cx, cy = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)

        w_ok1, w_ok2, w_ok3 = 0.0691, 0.0690, 0.0689
        w_miss = 0.0570  # close-stop miss width (below RS PRO 64.5..73.6 mm band)
        w_reopen = gc.reading_m_for_actual_mm(60.5)

        def _run_case(widths_seq: list[float]):
            moved_to_dest = False
            released = False
            lift_zs: list[float] = []

            class _CkptCell:
                def __init__(self) -> None:
                    self.tcp = TestFallbackPickReadyUnified._pose_from_q(q_sa)
                    self.width = gc.open_width_m
                    self._seq = list(widths_seq)
                    self._closed_once = False

                def state(self) -> dict:
                    return {"mode": "ready", "position": q_sa.tolist(), "tcp_pose": list(self.tcp), "moving": False}

                def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                    self.tcp = list(pose)
                    lift_zs.append(float(pose[2]))
                    return "ok"

                def gripper_move(self, width, force) -> dict:
                    nonlocal released
                    if width <= 0.068:
                        self._closed_once = True
                    elif moved_to_dest:
                        released = True
                    self.width = w_reopen if width > 0.068 else (self._seq[0] if self._seq else w_miss)
                    return {"width": self.width}

                def gripper_state(self) -> dict:
                    if self._closed_once and self._seq and self.width != w_reopen:
                        w_val = self._seq.pop(0)
                        return {"width": w_val}
                    return {"width": self.width}

                def stop(self) -> str:
                    return "stopped"

                def gripper_stop(self) -> str:
                    return "stopped"

            c = _CkptCell()

            def _fake_go_home(_cell, *, pose="home", **_kw):
                nonlocal moved_to_dest
                moved_to_dest = True
                c.tcp = list(kit_tcp)
                return {"final_deg": [0.0] * 6}

            fb = FallbackPolicyRunner(cell=c, estop_cell=c, floor=fc, gripper_calib=gc, dry_run_motions=False)
            fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])
            with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                    mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home):
                res = fb.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")
            return res, moved_to_dest, released, lift_zs

        # Step A failure: missed grasp right after close -> NO transit!
        res_a, moved_a, rel_a, _ = _run_case([w_miss])
        self.assertFalse(res_a.ok)
        self.assertEqual(res_a.error_kind, "missed_grasp")
        self.assertFalse(moved_a)
        self.assertFalse(rel_a)
        self.assertIn("close=57.0mm(FAIL)", res_a.reason)

        # Step B failure: held after close, dropped during +3 cm test lift -> NO transit!
        res_b, moved_b, rel_b, zs_b = _run_case([w_ok1, w_miss])
        self.assertFalse(res_b.ok)
        self.assertEqual(res_b.error_kind, "dropped_on_lift")
        self.assertFalse(moved_b)
        self.assertFalse(rel_b)
        self.assertIn("close=69.1mm(ok)", res_b.reason)
        self.assertIn("lift3cm=57.0mm(FAIL)", res_b.reason)

        # Step C failure: held at close & +3 cm lift, dropped in transit -> NO release!
        res_c, moved_c, rel_c, _ = _run_case([w_ok1, w_ok2, w_miss])
        self.assertFalse(res_c.ok)
        self.assertEqual(res_c.error_kind, "dropped_in_transit")
        self.assertTrue(moved_c)
        self.assertFalse(rel_c)
        self.assertIn("close=69.1mm(ok)", res_c.reason)
        self.assertIn("lift3cm=69.0mm(ok)", res_c.reason)
        self.assertIn("pre_release=57.0mm(FAIL)", res_c.reason)

        # Happy path: all 3 checkpoints verified & reported in StageResult.reason!
        res_ok, moved_ok, rel_ok, _ = _run_case([w_ok1, w_ok2, w_ok3])
        self.assertTrue(res_ok.ok, res_ok.reason)
        self.assertTrue(moved_ok)
        self.assertTrue(rel_ok)
        self.assertIn("close=69.1mm(ok), lift3cm=69.0mm(ok), pre_release=68.9mm(ok)", res_ok.reason)

    def test_verifier_127_fail_closed_post_cycle_lifts_and_reject_above_live_ik_lift(self) -> None:
        from cell_api import CellError
        from forgis import fk
        from forgis.ik_move import solve_pose_ik
        from forgis.orchestrator import StageResult

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_rej = np.radians(poses["reject_above"]["joints_deg"])
        p_rej = TestFallbackPickReadyUnified._pose_from_q(q_rej)
        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"

        # 1. Failing LiveCellPolicyRunner lift in hover_only AND SKIP halts in Stage.ERROR on cycle 1 (never runs cycle 2+!)
        for hover_only in (True, False):
            with self.subTest(runner="live", hover_only=hover_only):
                s1_calls = 0

                class _FailingMoveCell:
                    def state(self) -> dict:
                        return {
                            "mode": "ready",
                            "position": [0.0] * 6,
                            "tcp_pose": [0.22, 0.58, 0.14, 1.0, 0.0, 0.0, 0.0],
                            "moving": False,
                        }

                    def move_l(self, *_a, **_kw) -> str:
                        raise CellError("refused: protective stop active")

                    def stop(self) -> str:
                        return "stopped"

                class _LiveS1Stub(LiveCellPolicyRunner):
                    def run_stage1(self, prompt, stop_event, **_kw) -> StageResult:
                        nonlocal s1_calls
                        s1_calls += 1
                        return StageResult(ok=True, reason="hovered")

                    def hold_and_inspect(self, stop_event, inspect_fn):
                        return inspect_fn(b""), b""

                c_fail = _FailingMoveCell()
                live_r = _LiveS1Stub(cell=c_fail, estop_cell=c_fail, policy_fn=None)

                class _SurplusInspector:
                    def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                        return InspectionVerdict("black", True, 0.95, face="open")

                orch = KittingOrchestrator(
                    runner=live_r,
                    fallback_runner=live_r,
                    inspector=_SurplusInspector(),
                    instruction="5 blue",
                    max_cycles=3,
                    hover_only=hover_only,
                    stage1_mode="learned",
                    inspect_log_dir=None,
                )
                orch.start()
                orch.wait(timeout=5.0)
                snap = orch.snapshot()
                self.assertEqual(snap["stage"], Stage.ERROR.value, snap)
                self.assertEqual(s1_calls, 1, "must halt on cycle 1 when post-cycle lift fails")

        # 2. Non-ready FallbackPolicyRunner (mode="protective_stop") during post-cycle lift in hover_only AND SKIP
        #    halts fail-closed in Stage.ERROR on cycle 1!
        for hover_only in (True, False):
            with self.subTest(runner="fallback_nonready", hover_only=hover_only):
                s1_calls = 0

                class _NonReadyCell:
                    def state(self) -> dict:
                        return {
                            "mode": "protective_stop",
                            "position": [0.0] * 6,
                            "tcp_pose": [0.22, 0.58, 0.14, 1.0, 0.0, 0.0, 0.0],
                            "moving": False,
                        }

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                class _FbS1Stub(FallbackPolicyRunner):
                    def run_stage1(self, prompt, stop_event, **_kw) -> StageResult:
                        nonlocal s1_calls
                        s1_calls += 1
                        return StageResult(ok=True, reason="hovered")

                    def hold_and_inspect(self, stop_event, inspect_fn):
                        return inspect_fn(b""), b""

                c_nr = _NonReadyCell()
                fb_r = _FbS1Stub(cell=c_nr, estop_cell=c_nr, floor=fc, gripper_calib=gc, dry_run_motions=False)

                class _SurplusInspector2:
                    def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                        return InspectionVerdict("black", True, 0.95, face="open")

                orch_fb = KittingOrchestrator(
                    runner=fb_r,
                    fallback_runner=fb_r,
                    inspector=_SurplusInspector2(),
                    instruction="5 blue",
                    max_cycles=3,
                    hover_only=hover_only,
                    stage1_mode="scripted",
                    inspect_log_dir=None,
                )
                orch_fb.start()
                orch_fb.wait(timeout=5.0)
                snap_fb = orch_fb.snapshot()
                self.assertEqual(snap_fb["stage"], Stage.ERROR.value, snap_fb)
                self.assertEqual(s1_calls, 1, "must halt on cycle 1 when FallbackPolicyRunner is non-ready")

        # 3. LiveCellPolicyRunner.lift_straight_up IK fallback succeeds straight up over real reject_above (x = +0.543 m)!
        self.assertGreater(p_rej[0], fk.WORKSPACE_X_M[1])
        low_rej_pose = [p_rej[0], p_rej[1], 0.160] + p_rej[3:7]
        q_low_rej = solve_pose_ik(q_rej, low_rej_pose, max_joint_jump_rad=1.5)

        class _RejectAboveRefusingCell:
            def __init__(self, q0: np.ndarray) -> None:
                self.q = q0.copy()
                self.move_l_calls = 0
                self.move_j_calls: list[list[float]] = []

            def state(self) -> dict:
                return {
                    "mode": "ready",
                    "position": self.q.tolist(),
                    "tcp_pose": TestFallbackPickReadyUnified._pose_from_q(self.q),
                    "moving": False,
                }

            def move_l(self, *_a, **_kw) -> str:
                self.move_l_calls += 1
                raise CellError(ur_refusal)

            def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                self.q = np.asarray(joints, dtype=float).copy()
                self.move_j_calls.append(list(joints))
                return "move_j ok"

            def stop(self) -> str:
                return "stopped"

        c_rej = _RejectAboveRefusingCell(q_low_rej)
        live_rej = LiveCellPolicyRunner(cell=c_rej, estop_cell=c_rej, policy_fn=None)
        msg_rej = live_rej.lift_straight_up(0.25, raise_on_error=True)
        self.assertIn("move_j", msg_rej)
        self.assertEqual(c_rej.move_l_calls, 1)
        self.assertGreaterEqual(len(c_rej.move_j_calls), 3)
        self.assertAlmostEqual(float(fk.fk(c_rej.q)[0, 3]), p_rej[0], places=3)
        self.assertGreaterEqual(float(fk.fk(c_rej.q)[2, 3]), 0.260)


if __name__ == "__main__":
    unittest.main()
