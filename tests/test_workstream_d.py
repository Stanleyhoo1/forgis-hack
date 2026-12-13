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
    TiltFlipWaypoint,
    WorkspaceBox,
    _min_tool_z_offset_from_tcp,
    assess_held_slot_cam2,
    assess_post_release_empty_cam2,
    classify_held_block_cam2,
    detect_blocks,
    quat_xyzw_to_rotmat,
    rank_candidates,
    rotmat_to_quat_xyzw,
    verify_held_block_cam2,
    verify_jaws_empty_cam2,
)

_SYNTH_CAM2_CACHE: dict[tuple, bytes] = {}


def _synth_cam2_held_jpeg(
    color: str | None = "blue",
    *,
    held: bool = True,
    open_jaws: bool = False,
    hooked_color: str | None = None,
    exposure: float = 1.0,
    bg_v: int = 145,
    size: tuple[int, int] = (640, 480),
) -> bytes:
    """Deterministic synthetic wrist-cam2 JPEG with realistic pink fingertips and optional textured held/hooked block."""
    norm_col = (color or "blue").strip().lower()
    if norm_col in ("grey", "gray"):
        norm_col = "beige"
    norm_hook = None if hooked_color is None else ("beige" if hooked_color.lower() in ("grey", "gray") else hooked_color.lower())
    key = (norm_col, bool(held), bool(open_jaws), norm_hook, round(float(exposure), 3), int(bg_v), size)
    cached = _SYNTH_CAM2_CACHE.get(key)
    if cached is not None:
        return cached

    w, h = size
    img = np.full((h, w, 3), int(bg_v), dtype=np.uint8)
    # Pink soft fingertips (HSV H~162, S~160, V~235)
    pink_bgr = (170, 90, 235)
    if open_jaws:
        cv2.rectangle(img, (int(0.25 * w), int(0.55 * h)), (int(0.375 * w), int(0.69 * h)), pink_bgr, -1)
        cv2.rectangle(img, (int(0.625 * w), int(0.55 * h)), (int(0.75 * w), int(0.69 * h)), pink_bgr, -1)
    else:
        cv2.rectangle(img, (int(0.37 * w), int(0.51 * h)), (int(0.442 * w), int(0.63 * h)), pink_bgr, -1)
        cv2.rectangle(img, (int(0.558 * w), int(0.51 * h)), (int(0.63 * w), int(0.63 * h)), pink_bgr, -1)

    def _draw_textured_block(x0: int, y0: int, x1: int, y1: int, col_name: str) -> None:
        if col_name == "blue":
            base_bgr, rib_bgr = (205, 85, 25), (145, 50, 15)
        elif col_name == "black":
            base_bgr, rib_bgr = (24, 24, 24), (78, 78, 78)
        else:
            base_bgr, rib_bgr = (165, 198, 212), (95, 118, 128)
        cv2.rectangle(img, (x0, y0), (x1, y1), base_bgr, -1)
        # Moulded screw-terminal ribs + holes for realistic Sobel gradient & grad_NCC
        bw = max(8, x1 - x0)
        bh = max(8, y1 - y0)
        for frac_x in (0.25, 0.50, 0.75):
            rx = x0 + int(round(frac_x * bw))
            cv2.line(img, (rx, y0 + 2), (rx, y1 - 2), rib_bgr, 2)
        for frac_y in (0.30, 0.70):
            ry = y0 + int(round(frac_y * bh))
            cv2.circle(img, (x0 + bw // 2, ry), max(3, bw // 10), rib_bgr, -1)

    if held and not open_jaws:
        _draw_textured_block(int(0.456 * w), int(0.508 * h), int(0.542 * w), int(0.618 * h), norm_col)
    if open_jaws and norm_hook is not None:
        # Block hooked directly onto inner face of left open pink tip (mirrors 01:45 real incident!)
        _draw_textured_block(int(0.365 * w), int(0.465 * h), int(0.465 * w), int(0.620 * h), norm_hook)

    if abs(float(exposure) - 1.0) > 1e-4:
        img = np.clip(img.astype(np.float32) * float(exposure), 0.0, 255.0).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    out = enc.tobytes()
    _SYNTH_CAM2_CACHE[key] = out
    return out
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
    BlockInspectionState,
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

        # Stanley 19:31 UTC gate rules:
        # 1. Open face up & clean -> KIT directly (NO flip!)
        v_open_blue = InspectionVerdict("blue", True, 0.95, face="open", anomaly_score=0.9, anomaly_threshold=2.4, outline_ok=True)
        v_closed_blue = InspectionVerdict("blue", True, 0.95, face="closed", anomaly_score=0.8, anomaly_threshold=2.4, outline_ok=True)
        self.assertEqual(km.decide(v_open_blue).decision, RouteDecision.KIT)

        # 2. Closed face up & no visible defect -> FLIP for ALL needed colours (non-scarce blue/black AND scarce beige!),
        #    then post-flip open clean -> KIT; retries up to max_flip_attempts=2, then REJECT (never KIT without open!)
        self.assertEqual(km.decide(v_closed_blue).decision, RouteDecision.FLIP)
        self.assertEqual(km.decide(v_open_blue, faces_seen={"closed"}, flip_attempts=1).decision, RouteDecision.KIT)

        v_closed_black = InspectionVerdict("black", True, 0.95, face="closed", outline_ok=True)
        self.assertEqual(km.decide(v_closed_black).decision, RouteDecision.FLIP)

        # Defensive closed-side-only non-defect verdict (intact=False ONLY because "open side not seen" / "closed_side_only"
        # with outline_ok=True and anomaly < tau) -> still routes FLIP rather than REJECT!
        v_closed_only_msg = InspectionVerdict(
            "blue", False, 0.93, "open side not seen", face="closed", anomaly_score=0.7, anomaly_threshold=2.4, outline_ok=True
        )
        self.assertEqual(km.decide(v_closed_only_msg).decision, RouteDecision.FLIP)
        v_closed_only_tok = InspectionVerdict("black", False, 0.93, "closed_side_only", face="closed", outline_ok=True)
        self.assertEqual(km.decide(v_closed_only_tok).decision, RouteDecision.FLIP)
        # But a real visible defect on closed face (scratch, crack, broken outline, anomaly >= tau, or empty reason) -> REJECT!
        self.assertEqual(
            km.decide(InspectionVerdict("blue", False, 0.93, "closed-side scratch", face="closed", outline_ok=True)).decision,
            RouteDecision.REJECT,
        )
        self.assertEqual(
            km.decide(InspectionVerdict("blue", False, 0.93, "", face="closed", outline_ok=True)).decision,
            RouteDecision.REJECT,
        )
        self.assertEqual(
            km.decide(
                InspectionVerdict("blue", False, 0.93, "open side not seen", face="closed", anomaly_score=2.5, anomaly_threshold=2.4, outline_ok=True)
            ).decision,
            RouteDecision.REJECT,
        )

        # Failed flip (still closed): retries up to default max_flip_attempts=3, then REJECT (never KIT!)
        self.assertEqual(km.max_flip_attempts, 3)
        v_closed_beige = InspectionVerdict("beige", True, 0.95, face="closed", outline_ok=True)
        self.assertEqual(km.decide(v_closed_beige, flip_attempts=0).decision, RouteDecision.FLIP)
        self.assertEqual(km.decide(v_closed_beige, faces_seen={"closed"}, flip_attempts=1).decision, RouteDecision.FLIP)
        self.assertEqual(km.decide(v_closed_beige, faces_seen={"closed"}, flip_attempts=2).decision, RouteDecision.FLIP)
        self.assertEqual(km.decide(v_closed_beige, faces_seen={"closed"}, flip_attempts=3).decision, RouteDecision.REJECT)

        # 3. Unknown face: NEVER KIT without open face! SECOND_LOOK on attempt 1 -> FLIP on attempt 2 -> REJECT after max_flip_attempts
        v_unk = InspectionVerdict("blue", True, 0.95, face="unknown", outline_ok=True)
        self.assertEqual(km.decide(v_unk, attempt=1, flip_attempts=0).decision, RouteDecision.SECOND_LOOK)
        self.assertEqual(km.decide(v_unk, attempt=2, flip_attempts=0).decision, RouteDecision.FLIP)
        self.assertEqual(km.decide(v_unk, attempt=2, flip_attempts=2).decision, RouteDecision.FLIP)
        self.assertEqual(km.decide(v_unk, attempt=2, flip_attempts=3).decision, RouteDecision.REJECT)
        # Unknown face defective -> immediate REJECT
        self.assertEqual(
            km.decide(InspectionVerdict("blue", False, 0.95, "crack", face="unknown")).decision,
            RouteDecision.REJECT,
        )

        # Uncertain scarce beige -> SECOND_LOOK (REINSPECT) on attempt 1, then REJECT on attempt 2
        v_uncertain_beige = InspectionVerdict("beige", True, 0.72, face="open", outline_ok=True)
        self.assertEqual(km.decide(v_uncertain_beige, attempt=1).decision, RouteDecision.SECOND_LOOK)
        self.assertEqual(km.decide(v_uncertain_beige, attempt=1).decision, RouteDecision.REINSPECT)
        self.assertEqual(km.decide(v_uncertain_beige, attempt=2).decision, RouteDecision.REJECT)

        # Defect visible on face that is up -> immediate REJECT without flipping (anomaly >= tau, non-finite, outline broken)
        v_anom = InspectionVerdict("blue", True, 0.95, face="open", anomaly_score=2.8, anomaly_threshold=2.4, outline_ok=True)
        self.assertEqual(km.decide(v_anom).decision, RouteDecision.REJECT)
        v_nan = InspectionVerdict("blue", True, 0.95, face="open", anomaly_score=float("nan"), anomaly_threshold=2.4, outline_ok=True)
        self.assertEqual(km.decide(v_nan).decision, RouteDecision.REJECT)
        v_out = InspectionVerdict("blue", True, 0.95, face="closed", anomaly_score=0.5, anomaly_threshold=2.4, outline_ok=False)
        self.assertEqual(km.decide(v_out).decision, RouteDecision.REJECT)

        # Short clock visibly defective -> SKIP without grasp when unpicked (unless judge dropped OR already picked!)
        v_def = InspectionVerdict("black", False, 0.95, "missing screw", face="open")
        self.assertEqual(km.decide(v_def, short_on_time=True, judge_dropped=False).decision, RouteDecision.SKIP)
        self.assertEqual(km.decide(v_def, short_on_time=True, judge_dropped=True).decision, RouteDecision.REJECT)
        self.assertEqual(km.decide(v_def, short_on_time=True, picked=True).decision, RouteDecision.REJECT)

        # Colour quota full -> SKIP when unpicked, REJECT if already picked (never return to source!)
        km.placed["beige"] = 1
        self.assertEqual(km.decide(InspectionVerdict("beige", True, 0.95, face="open")).decision, RouteDecision.SKIP)
        self.assertEqual(
            km.decide(InspectionVerdict("beige", True, 0.95, face="open"), faces_seen={"closed"}, flip_attempts=1).decision,
            RouteDecision.REJECT,
        )

        # Opt-in require_both_faces=True mode still works if explicitly enabled
        km_both = KitStateManager("2 blue, 2 black, 1 beige", require_both_faces=True)
        self.assertEqual(km_both.decide(v_open_blue).decision, RouteDecision.FLIP)
        self.assertEqual(km_both.decide(v_closed_blue, faces_seen={"open"}, flip_attempts=1).decision, RouteDecision.KIT)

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
            # Calibrated gripper.json targets mid-block (+2.5 mm) at w_block while keeping actual tips at
            # preopen >= +5.0 mm over the 0.020 m floor (close_stop = w_block - 20 mm @ 40 N soft-tip squeeze).
            gz_cal = runner.safe_grasp_z_m(0.0, 0.0)
            w_blk = runner.grasp_width_mm_for_color()
            w_pre = runner.preopen_actual_mm()
            self.assertAlmostEqual(gz_cal - FINGERTIP_BELOW_TCP_M + grip.delta_m(w_blk), 0.020 + 0.0025, places=4)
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
            InspectionVerdict("blue", True, 0.96, face="open"),    # cycle 1: direct KIT -> miss grasp on pick 0 -> retry
            InspectionVerdict("blue", True, 0.96, face="open"),    # cycle 2: direct KIT blue 1/2 (0 flips!)
            InspectionVerdict("beige", True, 0.95, face="closed"), # cycle 3 pass 1 -> FLIP
            InspectionVerdict("beige", True, 0.95, face="open"),   # cycle 3 pass 2 -> KIT beige 1/1
            InspectionVerdict("beige", True, 0.95, face="open"),   # cycle 4: beige quota full -> SKIP (no grasp)
            InspectionVerdict("blue", True, 0.96, face="closed"),  # cycle 5 pass 1 (non-scarce blue closed!) -> FLIP
            InspectionVerdict("blue", True, 0.96, face="open"),    # cycle 5 pass 2 -> KIT blue 2/2
            InspectionVerdict("black", False, 0.92, "crack", face="open"), # cycle 6: immediate REJECT (no flip!)
            InspectionVerdict("black", True, 0.95, face="open"),   # cycle 7: direct KIT black 1/2 (0 flips!)
            InspectionVerdict("black", True, 0.95, face="closed"), # cycle 8 pass 1 -> FLIP
            InspectionVerdict("black", True, 0.95, face="open"),   # cycle 8 pass 2 -> KIT black 2/2 -> COMPLETE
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
            self.assertEqual(snap["kit"]["flipped"], 3)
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
            two_face_script = [
                InspectionVerdict("blue", True, 0.96, face="open"),
                InspectionVerdict("blue", True, 0.96, face="closed"),
                InspectionVerdict("blue", True, 0.96, face="closed"),
                InspectionVerdict("blue", True, 0.96, face="open"),
                InspectionVerdict("black", True, 0.95, face="open"),
                InspectionVerdict("black", True, 0.95, face="closed"),
                InspectionVerdict("black", True, 0.95, face="closed"),
                InspectionVerdict("black", True, 0.95, face="open"),
                InspectionVerdict("beige", True, 0.95, face="open"),
                InspectionVerdict("beige", True, 0.95, face="closed"),
            ]
            orch = KittingOrchestrator(
                runner=DryRunPolicyRunner(step_delay_s=0.01),
                inspector=MockInspector(script=two_face_script, delay_s=0.0),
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
        # Closed pink fingertips sit 85 mm above table for BOTH KIT (+22 mm over 63 mm Small Box 8 rim) and
        # REJECT (+22 mm over 63 mm Small Box 7 rim), rising +6 mm per tracked drop.
        self.assertAlmostEqual(kit_z - FINGERTIP_BELOW_TCP_M, fc.table_z_m + 0.085, places=6)
        self.assertAlmostEqual(rej_z - FINGERTIP_BELOW_TCP_M, fc.table_z_m + 0.085, places=6)
        self.assertAlmostEqual(rej_z, kit_z, places=6)
        kit_z_d2 = runner.safe_release_z_m(-0.0807, 0.5736, RouteDecision.KIT, drop_index=2)
        rej_z_d2 = runner.safe_release_z_m(0.5433, 0.5781, RouteDecision.REJECT, drop_index=2)
        self.assertAlmostEqual(kit_z_d2 - kit_z, 0.012, places=6)
        self.assertAlmostEqual(rej_z_d2 - rej_z, 0.012, places=6)
        # Negative override cannot drive fingertips under the floor + min_floor_clearance_m.
        clamped = runner.safe_release_z_m(-0.0807, 0.5736, RouteDecision.KIT, release_tips_above_table_m=-0.050)
        self.assertGreaterEqual(clamped - FINGERTIP_BELOW_TCP_M, fc.table_z_m + runner.min_floor_clearance_m - 1e-9)

    def test_controlled_release_descent_and_lift_live_kit_reject_and_flip(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.ik_move import _R_to_quat_xyzw

        fc = self._calibrated_floor(table_z=-0.0198, bin_z=-0.0165, wall_top_z=0.110)
        q_stage_real = np.radians([-163.95, -96.58, 108.69, -102.73, -89.11, -70.45])
        T_stage_real = fk.fk(q_stage_real)
        staging_real_tcp = list(T_stage_real[:3, 3]) + _R_to_quat_xyzw(T_stage_real[:3, :3]).tolist()
        dest_poses = {
            "kit_above": [-0.0807, 0.5736, 0.2972, 1.0, 0.0, 0.0, 0.0],
            "reject_above": [0.5433, 0.5781, 0.2972, 1.0, 0.0, 0.0, 0.0],
            "staging_above": staging_real_tcp,
        }
        dest_joints = {
            "staging_above": q_stage_real.tolist(),
        }

        class _Stage2Cell:
            def __init__(self, start_tcp: list[float], on_open=None) -> None:
                self.tcp = list(start_tcp)
                self.position: list[float] | None = None
                self.width = 0.1384
                self.events: list[tuple[str, Any]] = []
                self._on_open = on_open

            def state(self):
                st = {"tcp_pose": list(self.tcp), "mode": "ready", "moving": False}
                if self.position is not None:
                    st["position"] = list(self.position)
                return st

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

            def image(self, _cam: str) -> bytes:
                is_open = self.width >= 0.08
                return _synth_cam2_held_jpeg("blue", held=(not is_open), open_jaws=is_open)

            def stop(self):
                self.events.append(("stop", None))
                return "stopped"

            def gripper_stop(self):
                self.events.append(("gripper_stop", None))
                return "stopped"

        def _make_fake_go_home(cell_obj: _Stage2Cell):
            def _fake_go_home(_cell, *, pose="home", **_kw):
                cell_obj.tcp = list(dest_poses[pose])
                cell_obj.position = list(dest_joints[pose]) if pose in dest_joints else None
                cell_obj.events.append(("move_pose", pose))
                return {"final_deg": [0.0] * 6}
            return _fake_go_home

        # 1. KIT and REJECT both descend straight down, open, verify reopen, and lift straight back up.
        for decision, pose_name, expected_tips_above in (
            (RouteDecision.KIT, "kit_above", 0.085),
            (RouteDecision.REJECT, "reject_above", 0.085),
        ):
            with self.subTest(decision=decision.value):
                cell = _Stage2Cell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0])
                runner = FallbackPolicyRunner(
                    cell=cell,
                    estop_cell=cell,
                    floor=fc,
                    gripper_calib=GripperCalibration(source="config/gripper.json"),
                    dry_run_motions=False,
                    settle_s=0.0,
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
            settle_s=0.0,
        )
        expected_transit = runner_hi._effective_transit_z_m()
        self.assertGreater(expected_transit, dest_poses["kit_above"][2])
        runner_hi._target_xyz = np.array([0.20, 0.60, fc_high_rim.bin_floor_z_m + runner_hi.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", side_effect=_make_fake_go_home(cell_hi)):
            res_hi = runner_hi.run_stage2("pick and place", RouteDecision.KIT, threading.Event())
        self.assertTrue(res_hi.ok, res_hi.reason)
        self.assertAlmostEqual(cell_hi.events[-1][1][2], expected_transit, places=6)

        # 3. RouteDecision.FLIP (flip_mode="tilt") runs the 4-waypoint 105-deg tilt-release sequence and restores vertical orientation.
        cell_flip = _Stage2Cell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0])
        runner_flip = FallbackPolicyRunner(
            cell=cell_flip,
            estop_cell=cell_flip,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=False,
            flip_mode="tilt",
            push_over_standing=False,
            settle_s=0.0,
        )
        runner_flip._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + runner_flip.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", side_effect=_make_fake_go_home(cell_flip)):
            res_flip = runner_flip.run_stage2("flip block", RouteDecision.FLIP, threading.Event())
        self.assertTrue(res_flip.ok, res_flip.reason)
        pose_idx = next(i for i, e in enumerate(cell_flip.events) if e == ("move_pose", "staging_above"))
        # tilt_above_pad -> release_tilted -> gripper_open -> retreat_tilted -> restore_vertical
        self.assertEqual(
            [e[0] for e in cell_flip.events[pose_idx + 1 :]],
            ["move_l", "move_l", "gripper_open", "move_l", "move_l"],
        )
        # Final orientation restored back to staging_above vertical pose ready for post-flip cam2 inspection
        np.testing.assert_allclose(cell_flip.events[-1][1][3:7], dest_poses["staging_above"][3:7], atol=1e-6)

        # 4. Workspace guard on release descent refuses BEFORE opening gripper if dest_tcp is outside workspace.
        cell_oob = _Stage2Cell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0])
        runner_oob = FallbackPolicyRunner(
            cell=cell_oob,
            estop_cell=cell_oob,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            workspace=WorkspaceBox(x_min=-0.20, x_max=0.40, y_min=0.30, y_max=0.90, z_min=-0.05, z_max=0.70),
            dry_run_motions=False,
            settle_s=0.0,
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
            settle_s=0.0,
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
            (RouteDecision.REJECT, "reject_above", 0.085),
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

        # Per-colour flat grasp widths, pre-open commands, and w_block - 20 mm partial close-stop commands
        # (beige unified with WTN 4 40.9 mm; unknown/None defaults to RS PRO 46.5 mm; Yubo 00:41 approval)
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        for color, exp_w, exp_po, exp_cmd, exp_stop, exp_stop_cmd in (
            ("blue", 46.5, 60.5, 0.0835, 26.5, gc.command_m_for_actual_mm(26.5)),
            ("black", 46.5, 60.5, 0.0835, 26.5, gc.command_m_for_actual_mm(26.5)),
            ("beige", 40.9, 54.9, 0.0779, 20.9, gc.command_m_for_actual_mm(20.9)),
            ("grey", 40.9, 54.9, 0.0779, 20.9, gc.command_m_for_actual_mm(20.9)),
            ("gray", 40.9, 54.9, 0.0779, 20.9, gc.command_m_for_actual_mm(20.9)),
            (None, 46.5, 60.5, 0.0835, 26.5, gc.command_m_for_actual_mm(26.5)),
        ):
            with self.subTest(color=color):
                self.assertAlmostEqual(fb.grasp_width_mm_for_color(color), exp_w, places=2)
                self.assertAlmostEqual(fb.preopen_actual_mm(color), exp_po, places=2)
                self.assertAlmostEqual(fb.preopen_command_m(color), exp_cmd, places=4)
                self.assertAlmostEqual(fb.close_stop_actual_mm(color), exp_stop, places=2)
                self.assertAlmostEqual(fb.close_stop_command_m(color), exp_stop_cmd, places=4)

        # Calibrated safe_grasp_z_m compensates 2F-140 delta(w): tips hit +2.5 mm nominal at w_block (mid of
        # 5.1/6.1 mm flat blocks), stay >= +5.0 mm at preopen on descent, and flex only ~-0.7 mm (short/beige)
        # or ~-1.7 mm (long) at w_block - 20 mm on an empty miss (safe at 40 N with soft foam tips; Yubo 00:41).
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        fz = fc.z_at(cx, cy)
        for color, w_mm, exp_miss_flex in (("blue", 46.5, -0.00073), ("beige", 40.9, -0.00070)):
            gz = fb.safe_grasp_z_m(cx, cy, width_mm=w_mm)
            tips_at_blk = (gz - FINGERTIP_BELOW_TCP_M) + gc.delta_m(w_mm) - fz
            tips_at_stop = (gz - FINGERTIP_BELOW_TCP_M) + gc.delta_m(fb.close_stop_actual_mm(color)) - fz
            tips_at_pre = (gz - FINGERTIP_BELOW_TCP_M) + gc.delta_m(fb.preopen_actual_mm(color)) - fz
            self.assertAlmostEqual(tips_at_blk, 0.0025, places=4)
            self.assertAlmostEqual(tips_at_stop, exp_miss_flex, delta=0.0002)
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
            def __init__(self) -> None:
                self._n = 0

            def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                # Start closed -> FLIP -> open -> KIT so calibrated 69.2 mm check runs on BOTH flip & staging place!
                face = "closed" if (self._n % 2 == 0) else "open"
                self._n += 1
                return InspectionVerdict("blue", True, 0.96, face=face)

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
        self.assertEqual(st["kit"]["flipped"], 5)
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
                        self.tcp: list[float] | None = None
                        self.at_kit = False
                        self.width = gc.open_width_m
                        self.gripper_cmds: list[float] = []
                        self.kit_move_j_calls: list[list[float]] = []

                    def state(self) -> dict:
                        return {
                            "mode": "ready",
                            "position": self.q.tolist(),
                            "tcp_pose": (
                                list(self.tcp)
                                if self.tcp is not None
                                else TestFallbackPickReadyUnified._pose_from_q(self.q)
                            ),
                            "moving": False,
                        }

                    def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                        if self.at_kit:
                            # Refuse release descent & post-release lift so IK fallback must handle both!
                            raise CellError(ur_refusal)
                        self.tcp = list(pose)
                        return "ok"

                    def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                        self.q = np.asarray(joints, dtype=float).copy()
                        self.tcp = None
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

                    def image(self, _cam: str) -> bytes:
                        is_open = self.width >= gc.open_width_m - 0.01
                        return _synth_cam2_held_jpeg(color, held=(not is_open), open_jaws=is_open)

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                cell = _KitFallbackCell()

                def _fake_go_home(_cell, *, pose="home", **_kw):
                    self.assertEqual(pose, "kit_above")
                    cell.q = q_kit.copy()
                    cell.tcp = None
                    cell.at_kit = True
                    return {"final_deg": np.degrees(q_kit).tolist()}

                cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
                cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
                fb = FallbackPolicyRunner(cell=cell, estop_cell=cell, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])
                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                        mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home):
                    res = fb.run_stage2("pick and place", RouteDecision.KIT, threading.Event(), expected_color=color)
                self.assertTrue(res.ok, res.reason)
                # Pre-open used per-colour calibrated command (~83.5 mm blue, ~77.9 mm grey)
                self.assertAlmostEqual(cell.gripper_cmds[0], exp_cmd_m, places=4)
                # Grasp close used force-limited partial close_stop_command_m (NOT empty_close_m!)
                self.assertAlmostEqual(cell.gripper_cmds[1], fb.close_stop_command_m(color), places=4)
                self.assertGreater(cell.gripper_cmds[1], gc.empty_close_m + 0.020)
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

        # 1. Raw source_above yaw closes near X -> ~0% pickable (with the measured 58 mm outer fingers it clears the
        # walls only within a few mm of the center in x; with the twin's 64 mm not even there); select_grasp_quat
        # aligns tool_x to Y!
        for color, open_mm in (("blue", 60.5), ("grey", 54.9)):
            with self.subTest(color=color):
                gz = fb.safe_grasp_z_m(cx, cy, width_mm=fb.grasp_width_mm_for_color(color))
                for dx in (-0.005, 0.005):
                    self.assertFalse(fb.check_bin_wall_clearance(cx + dx, cy, gz, opening_mm=open_mm, quat=sa_quat)[0])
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

            def image(self, _cam: str) -> bytes:
                is_open = self.width >= gc.open_width_m - 0.01
                return _synth_cam2_held_jpeg("blue", held=(not is_open), open_jaws=is_open)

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
        fb_full = FallbackPolicyRunner(cell=cell_full, estop_cell=cell_full, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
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

        for color, exp_w_blk, exp_w_stop in (("blue", 46.5, 26.5), ("beige", 40.9, 20.9)):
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

                q_sub1 = solve_pose_ik(q_ab_c, [cx, cy, gz_c - 0.002] + gquat_c, max_joint_jump_rad=1.5)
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

            def image(self, _cam: str) -> bytes:
                is_open = self.width >= gc.open_width_m - 0.01
                return _synth_cam2_held_jpeg("beige", held=(not is_open), open_jaws=is_open)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        # 1. Three consecutive KIT drops with beige WTN 4:
        #    verify rim clearance (> 63 mm), +6 mm/drop height bump, ±15 mm XY spread, wide above-rim release (Yubo #154),
        #    and calibrated beige 78.2 mm reopen threshold PASSING KittingOrchestrator!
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
        fb = FallbackPolicyRunner(cell=cell, estop_cell=cell, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)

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
            self.assertTrue(cell.gripper_open_called)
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

        # 2. Near a bin wall where RS PRO's short axis points straight into the wall:
        #    - allow_long_axis=False MUST refuse (no block-agnostic fallback!)
        #    - allow_long_axis=True (default, #151) falls back cleanly to the 60.0 mm long axis (close_stop=40 mm) along Y!
        #    - In a tight corner where NEITHER short +-30 deg NOR long +-30 deg clears walls, MUST STILL refuse fail-closed!
        fb_real = FallbackPolicyRunner(cell=None, calib=calib, floor=fc_real, gripper_calib=gc, dry_run_motions=True)
        sb = fc_real.source_bin
        x_near_wall = sb.x_min + 0.055  # 55 mm from X wall (< 114 mm open jaw span along X, > 36 mm across X!)
        y_mid = 0.5 * (sb.y_min + sb.y_max)
        gz_w = fb_real.safe_grasp_z_m(x_near_wall, y_mid, width_mm=46.5)
        _, ok_rs_short_only, rsn_rs = fb_real.select_grasp_quat(
            x_near_wall, y_mid, gz_w, sa_quat,
            opening_mm=60.5, color="blue", block_short_yaw_rad=0.0, allow_long_axis=False,
        )
        self.assertFalse(ok_rs_short_only, "RS PRO must refuse when short-axis closing clips wall and long axis disabled!")
        self.assertIn("refused", rsn_rs)
        plan_long, ok_rs_long, why_long = fb_real.select_grasp_plan(
            x_near_wall, y_mid, sa_quat, color="blue", block_short_yaw_rad=0.0, allow_long_axis=True,
        )
        self.assertTrue(ok_rs_long, why_long)
        assert plan_long is not None
        self.assertEqual(plan_long.side, "long")
        self.assertAlmostEqual(plan_long.grasp_width_mm, 60.0, places=2)
        self.assertAlmostEqual(plan_long.close_stop_mm, 40.0, places=2)
        plan_corner, ok_corner, rsn_corner = fb_real.select_grasp_plan(
            sb.x_min + 0.025, sb.y_min + 0.025, sa_quat, color="blue", block_short_yaw_rad=0.0, allow_long_axis=True,
        )
        self.assertFalse(ok_corner, "Tight corner where neither short nor long clears walls must STILL refuse fail-closed!")
        self.assertIsNone(plan_corner)
        self.assertIn("refused", rsn_corner)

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

                def gripper_open(self) -> dict:
                    nonlocal released
                    if moved_to_dest:
                        released = True
                    self.width = gc.open_width_m
                    return {"width": self.width}

                def gripper_state(self) -> dict:
                    if self._closed_once and self._seq and self.width not in (w_reopen, gc.open_width_m):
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

            # Explicitly test legacy encoder-width opt-out path (default cam2 3-step path tested separately below)
            fb = FallbackPolicyRunner(
                cell=c,
                estop_cell=c,
                floor=fc,
                gripper_calib=gc,
                dry_run_motions=False,
                use_cam2_grasp_verify=False,
                use_post_release_empty_check=False,
            )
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

    def test_140_new_high1_gripper_preopen_verified_before_descent(self) -> None:
        from forgis import cell as cellmod

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        p_sa = TestFallbackPickReadyUnified._pose_from_q(q_sa)
        sb = fc.source_bin
        assert sb is not None
        cx, cy = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)

        class _PreopenCell:
            def __init__(self, width_after_move: float | None, start_z: float = 0.16) -> None:
                self.q = q_sa.copy()
                self.tcp = [cx, cy, start_z] + list(p_sa[3:7])
                self.width_after = width_after_move
                self.width: float | None = 0.0148
                self.gripper_moves: list[float] = []
                self.move_l_poses: list[list[float]] = []

            def state(self) -> dict:
                return {
                    "mode": "ready",
                    "position": self.q.tolist(),
                    "tcp_pose": list(self.tcp),
                    "moving": False,
                }

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = list(pose)
                self.move_l_poses.append(list(pose))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.gripper_moves.append(float(width))
                self.width = self.width_after
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                # 0 mm closed empty jaws (touching pink tips fill SLOT_CORE) so #222 Item 9b confirms empty jaws
                # before pre-open verification tests gripper_preopen_failed!
                img0 = np.full((480, 640, 3), 145, dtype=np.uint8)
                cv2.rectangle(img0, (250, 220), (390, 320), (170, 90, 235), -1)
                return cv2.imencode(".jpg", img0)[1].tobytes()

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        # 1. Calibrated blue/beige: stuck-closed (14.8 mm), under-opened (-6 mm), and missing width all REFUSE
        #    fail-closed BEFORE any approach/descent/close and lift straight up to transit_z!
        cases = [
            ("blue_stuck_closed", gc, "blue", 0.0148),
            ("blue_under_opened", gc, "blue", gc.reading_m_for_actual_mm(52.0)),  # 52.0 < 60.5 - 3.0
            ("beige_under_opened", gc, "beige", gc.reading_m_for_actual_mm(48.0)),  # 48.0 < 54.9 - 3.0
            ("unreadable_none", gc, "blue", None),
            ("uncalibrated_stuck_closed", GripperCalibration(source="config/gripper.json"), "blue", 0.0148),
        ]
        for label, cal_obj, color, w_after in cases:
            with self.subTest(case=label):
                c = _PreopenCell(width_after_move=w_after, start_z=0.16)
                fb = FallbackPolicyRunner(cell=c, estop_cell=c, floor=fc, gripper_calib=cal_obj, dry_run_motions=False)
                fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])
                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6):
                    res = fb.run_stage2(f"pick {color}", RouteDecision.KIT, threading.Event(), expected_color=color)
                self.assertFalse(res.ok, f"{label} must fail closed")
                self.assertEqual(res.error_kind, "gripper_preopen_failed", res)
                self.assertEqual(len(c.gripper_moves), 1, "must NOT send close after pre-open failure")
                # ONLY straight-up lift (strictly higher z than start_z), ZERO descent/approach!
                self.assertTrue(len(c.move_l_poses) >= 1, "must lift straight up on pre-open failure")
                for mp in c.move_l_poses:
                    self.assertGreaterEqual(mp[2], fb._effective_transit_z_m() - 1e-4)

        # 2. Calibrated blue (60.5 mm -> 83.5 mm cmd / 83.9 mm rd) and beige (54.9 mm -> 77.9 mm cmd / 78.2 mm rd)
        #    PASS pre-open verification cleanly!
        for color in ("blue", "beige"):
            with self.subTest(ok_color=color):
                fb_ok = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=False)
                pre_mm = fb_ok.preopen_actual_mm(color)
                for rd in (gc.command_m_for_actual_mm(pre_mm), gc.reading_m_for_actual_mm(pre_mm)):
                    c_ok = _PreopenCell(width_after_move=rd)
                    fb_ok.cell = c_ok
                    fb_ok.estop_cell = c_ok
                    ok, w_m, note = fb_ok._command_gripper_mm(pre_mm, verify_open_tol_mm=3.0)
                    self.assertTrue(ok, f"{color} rd={rd}: {note}")
                    self.assertAlmostEqual(w_m, rd, places=6)

        # 3. Direct PR #37 grasp_and_lift_from_bin() call ALSO fails closed on stuck pre-open!
        c_gal = _PreopenCell(width_after_move=0.0148, start_z=0.16)
        fb_gal = FallbackPolicyRunner(cell=c_gal, estop_cell=c_gal, floor=fc, gripper_calib=gc, dry_run_motions=False)
        res_gal = fb_gal.grasp_and_lift_from_bin(
            threading.Event(),
            expected_color="blue",
            target_xyz=[cx, cy, fc.z_at(cx, cy) + fb_gal.h_c_m],
            survey_if_needed=False,
        )
        self.assertFalse(res_gal.ok)
        self.assertEqual(res_gal.error_kind, "gripper_preopen_failed")
        self.assertEqual(len(c_gal.gripper_moves), 1)
        self.assertTrue(all(mp[2] >= fb_gal._effective_transit_z_m() - 1e-4 for mp in c_gal.move_l_poses))

    def test_140_new_high2_recoverable_stage2_errors_continue_and_fatal_halt(self) -> None:
        from forgis.orchestrator import RECOVERABLE_STAGE2_ERRORS, StageResult

        # 1. Every recoverable Stage-2 error_kind continues cleanly to cycle 2 and completes the kit!
        #    Note: dropped_in_transit is now FATAL (Stage.ERROR; Yubo 01:09 #162)!
        expected_recoverable = {
            "missed_grasp",
            "dropped_on_lift",
            "descent_contact",
            "wall_clearance",
            "tilted_hover",
            "hover_target_mismatch",
            "inspected_target_unpickable",
            "cam2_unavailable",
        }
        self.assertEqual(set(RECOVERABLE_STAGE2_ERRORS), expected_recoverable)
        for kind in sorted(expected_recoverable):
            with self.subTest(recoverable_kind=kind):
                lift_calls = 0

                class _RecoverOnceRunner(DryRunPolicyRunner):
                    def __init__(self, fail_kind: str) -> None:
                        super().__init__(step_delay_s=0.0)
                        self.s2_calls = 0
                        self.fail_kind = fail_kind

                    def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                        nonlocal lift_calls
                        lift_calls += 1
                        return f"lifted to {min_z_m}"

                    def run_stage2(self, prompt, decision, stop_event, expected_color=None) -> StageResult:
                        self.s2_calls += 1
                        if self.s2_calls == 1:
                            return StageResult(ok=False, reason=f"sim {self.fail_kind}", error_kind=self.fail_kind)
                        return StageResult(
                            ok=True, reason="placed", min_gripper_width_m=0.021, last_gripper_width_m=0.138
                        )

                class _BlueInsp:
                    def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                        return InspectionVerdict("blue", True, 0.95, face="open")

                r = _RecoverOnceRunner(kind)
                orch = KittingOrchestrator(
                    runner=r,
                    fallback_runner=r,
                    inspector=_BlueInsp(),
                    instruction="5 blue",
                    max_cycles=6,
                    max_grasp_retries=2,
                    inspect_log_dir=None,
                )
                orch.start()
                orch.wait(timeout=5.0)
                snap = orch.snapshot()
                self.assertEqual(snap["stage"], Stage.COMPLETE.value, f"{kind}: {snap}")
                self.assertEqual(r.s2_calls, 6)
                self.assertGreaterEqual(lift_calls, 1)
                self.assertEqual(snap["kit"]["placed"]["blue"], 5)
                self.assertEqual(len(snap["kit"]["history"]), 6)
                if kind in ("hover_target_mismatch", "inspected_target_unpickable", "cam2_unavailable"):
                    self.assertIsNone(snap["kit"]["history"][0]["grasp_ok"])
                    self.assertEqual(snap["kit"]["missed_grasps"], 0)
                    if kind == "cam2_unavailable":
                        self.assertEqual(snap["kit"]["skipped"], 1)
                else:
                    self.assertIs(snap["kit"]["history"][0]["grasp_ok"], False)
                    self.assertIs(snap["kit"]["history"][0]["placed_ok"], False)
                self.assertTrue(any(rec["kind"] == kind for rec in snap["recovery_log"]))

        # 2. Repeated recoverable failures > max_grasp_retries cleanly halt in Stage.ERROR (no infinite loop!).
        class _AlwaysMissRunner(DryRunPolicyRunner):
            def __init__(self) -> None:
                super().__init__(step_delay_s=0.0)
                self.s2_calls = 0

            def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                return "lifted"

            def run_stage2(self, prompt, decision, stop_event, expected_color=None) -> StageResult:
                self.s2_calls += 1
                return StageResult(ok=False, reason="missed close", error_kind="missed_grasp")

        r_miss = _AlwaysMissRunner()
        orch_cap = KittingOrchestrator(
            runner=r_miss,
            fallback_runner=r_miss,
            inspector=_BlueInsp(),
            instruction="5 blue",
            max_cycles=10,
            max_grasp_retries=2,
            inspect_log_dir=None,
        )
        orch_cap.start()
        orch_cap.wait(timeout=5.0)
        self.assertEqual(orch_cap.snapshot()["stage"], Stage.ERROR.value)
        self.assertEqual(r_miss.s2_calls, 3)  # retries=2 -> fails on 3rd consecutive miss

        # 3. Fatal Stage-2 error kinds (including dropped_in_transit, cam2_verify_failed, block_stuck_on_tip)
        #    STILL halt immediately on cycle 1 in Stage.ERROR!
        for fatal_kind in (
            "gripper_preopen_failed",
            "dropped_in_transit",
            "cam2_verify_failed",
            "block_stuck_on_tip",
            "uncalibrated",
            "not_ready",
            "wrist3_cable_wrap",
            "fk_violation",
            "timeout",
            "",
        ):
            with self.subTest(fatal_kind=fatal_kind):
                class _FatalRunner(DryRunPolicyRunner):
                    def __init__(self, fk_kind: str) -> None:
                        super().__init__(step_delay_s=0.0)
                        self.s2_calls = 0
                        self.fk_kind = fk_kind

                    def run_stage2(self, prompt, decision, stop_event, expected_color=None) -> StageResult:
                        self.s2_calls += 1
                        return StageResult(ok=False, reason=f"fatal {self.fk_kind}", error_kind=self.fk_kind)

                rf = _FatalRunner(fatal_kind)
                orch_f = KittingOrchestrator(
                    runner=rf,
                    fallback_runner=rf,
                    inspector=_BlueInsp(),
                    instruction="5 blue",
                    max_cycles=4,
                    max_grasp_retries=3,
                    inspect_log_dir=None,
                )
                orch_f.start()
                orch_f.wait(timeout=5.0)
                self.assertEqual(orch_f.snapshot()["stage"], Stage.ERROR.value, fatal_kind)
                self.assertEqual(rf.s2_calls, 1, f"{fatal_kind} must halt on cycle 1")

        # 4. flip_mode="rim" recovers cleanly from recoverable flip errors (e.g. descent_contact, wall_clearance)
        #    and halts immediately on fatal gripper_preopen_failed!
        for flip_err, expect_fatal in (("descent_contact", False), ("wall_clearance", False), ("gripper_preopen_failed", True)):
            with self.subTest(rim_flip_err=flip_err):
                class _RimFlipRunner(DryRunPolicyRunner):
                    def __init__(self, err: str) -> None:
                        super().__init__(step_delay_s=0.0)
                        self.s2_calls = 0
                        self.err = err

                    def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                        return "lifted"

                    def run_stage2(self, prompt, decision, stop_event, expected_color=None, **_kw) -> StageResult:
                        self.s2_calls += 1
                        if self.s2_calls == 1:
                            return StageResult(ok=False, reason=f"flip {self.err}", error_kind=self.err)
                        return StageResult(
                            ok=True, reason="flipped", min_gripper_width_m=0.021, last_gripper_width_m=0.138
                        )

                class _ClosedBlueInsp:
                    def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                        return InspectionVerdict("blue", True, 0.96, face="closed")

                rr = _RimFlipRunner(flip_err)
                orch_rf = KittingOrchestrator(
                    runner=rr,
                    fallback_runner=rr,
                    inspector=_ClosedBlueInsp(),
                    instruction="5 blue",
                    max_cycles=2,
                    max_grasp_retries=2,
                    flip_mode="rim",
                    inspect_log_dir=None,
                )
                orch_rf.start()
                orch_rf.wait(timeout=5.0)
                snap_rf = orch_rf.snapshot()
                if expect_fatal:
                    self.assertEqual(snap_rf["stage"], Stage.ERROR.value, snap_rf)
                    self.assertEqual(rr.s2_calls, 1)
                else:
                    self.assertEqual(snap_rf["stage"], Stage.STOPPED.value, snap_rf)
                    self.assertEqual(rr.s2_calls, 2)
                    self.assertEqual(snap_rf["kit"]["flipped"], 1)

    def test_140_new_high3_live_runner_stops_servo_before_post_cycle_lift_and_scripted_stage2(self) -> None:
        from forgis.cell import CellError
        from forgis.orchestrator import StageResult

        fc = FloorConfig.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        p_sa = TestFallbackPickReadyUnified._pose_from_q(q_sa)

        blank_jpg = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))[1].tobytes()

        class _ServoStrictCell:
            """Mock UR cell that refuses move_l/move_j while mode == 'servo', switching to 'ready' on servo_stop()."""

            def __init__(self) -> None:
                self.mode = "ready"
                self.q = q_sa.copy()
                self.tcp = list(p_sa)
                self.servo_starts = 0
                self.servo_stops = 0
                self.move_l_zs: list[float] = []

            def capabilities(self) -> dict:
                return {
                    "has_gripper": True,
                    "cameras": ["cam1", "cam2"],
                    "joint_names": [
                        "shoulder_pan_joint",
                        "shoulder_lift_joint",
                        "elbow_joint",
                        "wrist_1_joint",
                        "wrist_2_joint",
                        "wrist_3_joint",
                    ],
                    "joint_min": [-6.283] * 6,
                    "joint_max": [6.283] * 6,
                }

            def state(self) -> dict:
                return {
                    "mode": self.mode,
                    "position": self.q.tolist(),
                    "tcp_pose": list(self.tcp),
                    "stamp": time.monotonic(),
                    "moving": False,
                }

            def gripper_state(self) -> dict:
                return {"width": 0.100}

            def gripper_move(self, _w: float, _f: float) -> dict:
                return {"width": 0.100}

            def image(self, _cam: str) -> bytes:
                return blank_jpg

            def servo_start(self) -> str:
                self.mode = "servo"
                self.servo_starts += 1
                return "ok"

            def servo(self, _times, positions) -> str:
                if self.mode != "servo":
                    raise CellError("not in servo mode")
                self.q = np.asarray(positions[-1], dtype=float).copy()
                self.tcp = [p_sa[0], p_sa[1], 0.14] + list(p_sa[3:7])
                return "ok"

            def servo_stop(self) -> str:
                self.mode = "ready"
                self.servo_stops += 1
                return "ok"

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                if self.mode != "ready":
                    raise CellError(f"cannot move_l in mode={self.mode!r}")
                self.tcp = list(pose)
                self.move_l_zs.append(float(pose[2]))
                return "ok"

            def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                if self.mode != "ready":
                    raise CellError(f"cannot move_j in mode={self.mode!r}")
                self.q = np.asarray(joints, dtype=float).copy()
                self.tcp = TestFallbackPickReadyUnified._pose_from_q(self.q)
                return "ok"

            def stop(self) -> str:
                self.mode = "ready"
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        def _make_live_runner(cell_obj: _ServoStrictCell) -> LiveCellPolicyRunner:
            # Policy takes two gentle 0.03 rad steps per cycle (>= 0.05 disp), then holds still -> reaches
            # inspection pause (keep_servo_alive=True) without exceeding speed cap.
            state_box = {"start": None}

            def _policy(obs: dict, _prompt: str) -> tuple[np.ndarray, None]:
                pos = np.asarray(obs["position"], dtype=float)
                if state_box["start"] is None or float(np.max(np.abs(pos - state_box["start"]))) > 0.25:
                    state_box["start"] = pos.copy()
                disp_now = float(np.max(np.abs(pos - state_box["start"])))
                if disp_now < 0.055:
                    tgt = pos.copy()
                    tgt[0] += 0.02
                else:
                    tgt = pos.copy()
                return np.tile(tgt, (2, 1)), None

            orig_start = cell_obj.servo_start

            def _reset_on_servo_start() -> str:
                state_box["start"] = None
                return orig_start()

            cell_obj.servo_start = _reset_on_servo_start  # type: ignore[method-assign]

            return LiveCellPolicyRunner(
                cell=cell_obj,
                estop_cell=cell_obj,
                policy_fn=_policy,
                fk_checker=lambda _positions, **_kw: (True, "ok"),
                step_s=0.05,
                every_s=0.01,
                still_hold_s=0.02,
                stage1_timeout_s=3.0,
                floor_path=Path(__file__).resolve().parents[1] / "config" / "floor.json",
            )

        # 1. Learned Stage 1 + hover_only=True AND RouteDecision.SKIP both succeed across 2 cycles!
        for hover_only in (True, False):
            with self.subTest(learned_post_lift_hover_only=hover_only):
                c = _ServoStrictCell()
                live = _make_live_runner(c)

                class _SurplusInsp:
                    def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                        return InspectionVerdict("black", True, 0.96, face="open")

                orch = KittingOrchestrator(
                    runner=live,
                    fallback_runner=live,
                    inspector=_SurplusInsp(),
                    instruction="5 blue",
                    max_cycles=2,
                    hover_only=hover_only,
                    stage1_mode="learned",
                    stage2_mode="scripted",
                    inspect_log_dir=None,
                )
                orch.start()
                orch.wait(timeout=8.0)
                snap = orch.snapshot()
                self.assertEqual(snap["stage"], Stage.STOPPED.value, f"hover_only={hover_only}: {snap}")
                self.assertGreaterEqual(c.servo_starts, 2)
                self.assertGreaterEqual(c.servo_stops, 2)
                self.assertEqual(len(c.move_l_zs), 2, "must lift straight up after BOTH cycles")
                for z_lift in c.move_l_zs:
                    self.assertGreaterEqual(z_lift, 0.25)

        # 2. Hybrid learned Stage 1 -> scripted Stage 2 stops servo BEFORE scripted run_stage2 reads cell.state()!
        c_hyb = _ServoStrictCell()
        live_hyb = _make_live_runner(c_hyb)
        seen_modes: list[str] = []

        class _ScriptedS2Probe(DryRunPolicyRunner):
            def run_stage2(self, prompt, decision, stop_event, expected_color=None) -> StageResult:
                seen_modes.append(c_hyb.state()["mode"])
                return StageResult(ok=True, reason="placed", min_gripper_width_m=0.021, last_gripper_width_m=0.138)

        class _NeedBlueInsp:
            def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                return InspectionVerdict("blue", True, 0.96, face="open")

        orch_hyb = KittingOrchestrator(
            runner=live_hyb,
            fallback_runner=_ScriptedS2Probe(step_delay_s=0.0),
            inspector=_NeedBlueInsp(),
            instruction="5 blue",
            max_cycles=1,
            stage1_mode="learned",
            stage2_mode="scripted",
            inspect_log_dir=None,
        )
        orch_hyb.start()
        orch_hyb.wait(timeout=8.0)
        self.assertEqual(orch_hyb.snapshot()["stage"], Stage.STOPPED.value, orch_hyb.snapshot())
        self.assertEqual(seen_modes, ["ready"])

    def test_140_partial4_black_shaded_wall_and_soft_shadow_rejected(self) -> None:
        base = np.full((768, 1024, 3), (155, 155, 155), dtype=np.uint8)

        # 1. Uniform shaded reject-box side wall with p20(V) = 42 -> REJECTED!
        img_wall = base.copy()
        cv2.rectangle(img_wall, (460, 220), (540, 300), (42, 42, 42), -1)
        self.assertEqual(detect_blocks(img_wall), [])

        # 2. Mild sensor-noisy shaded wall (p20(V) ~ 42, interior grad < 14) -> REJECTED!
        rng = np.random.default_rng(42)
        img_noisy_wall = base.copy()
        patch = np.clip(43 + rng.integers(-2, 3, size=(80, 80, 1)), 0, 255).astype(np.uint8)
        img_noisy_wall[220:300, 460:540] = np.repeat(patch, 3, axis=2)
        self.assertEqual(detect_blocks(img_noisy_wall), [])

        # 3. Low-ring-contrast dark patch (V=35 bordered by shaded wall V=69 -> ring_dV = 34 < 35) -> REJECTED!
        img_shaded_surround = np.full((768, 1024, 3), (69, 69, 69), dtype=np.uint8)
        cv2.rectangle(img_shaded_surround, (460, 220), (540, 300), (35, 35, 35), -1)
        self.assertEqual(detect_blocks(img_shaded_surround), [])

        # 4. Blurred soft shadow (grad_edge < 55) -> REJECTED!
        img_blur = base.copy()
        cv2.rectangle(img_blur, (460, 220), (540, 300), (28, 28, 28), -1)
        img_blur = cv2.GaussianBlur(img_blur, (35, 35), 9.0)
        self.assertEqual(detect_blocks(img_blur), [])

        # 5. Crisp dark real black block on bright floor -> DETECTED!
        img_real_blk = base.copy()
        cv2.rectangle(img_real_blk, (460, 220), (540, 300), (14, 14, 16), -1)
        dets = detect_blocks(img_real_blk)
        self.assertEqual([d.color for d in dets], ["black"])

    def test_140_medium_a_reject_box_small_box_7_height_bump_spread_and_real_ik(self) -> None:
        from forgis import cell as cellmod
        from forgis.ik_move import plan_segmented_ik_path

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        q_rej = np.radians(poses["reject_above"]["joints_deg"])
        rej_tcp = TestFallbackPickReadyUnified._pose_from_q(q_rej)
        sb = fc.source_bin
        assert sb is not None
        cx, cy = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)

        blue_held_m = gc.reading_m_for_actual_mm(46.5)
        blue_pre_rd = gc.reading_m_for_actual_mm(60.5)

        class _RejectSpreadCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = TestFallbackPickReadyUnified._pose_from_q(q_sa)
                self.width = gc.open_width_m
                self.at_dest = False
                self.release_poses: list[list[float]] = []

            def state(self) -> dict:
                return {"mode": "ready", "position": self.q.tolist(), "tcp_pose": list(self.tcp), "moving": False}

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = list(pose)
                if self.at_dest:
                    self.release_poses.append(list(pose))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.width = blue_held_m if width <= blue_held_m else blue_pre_rd
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.width = gc.open_width_m
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                is_open = self.width >= gc.open_width_m - 0.01
                return _synth_cam2_held_jpeg("blue", held=(not is_open), open_jaws=is_open)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c = _RejectSpreadCell()
        fb = FallbackPolicyRunner(cell=c, estop_cell=c, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        self.assertAlmostEqual(fb.reject_release_tips_above_table_m, 0.085, places=6)

        def _fake_go_home(_cell, *, pose="home", **_kw):
            c.tcp = list(rej_tcp)
            c.at_dest = True
            return {"final_deg": [0.0] * 6}

        drop_xys: list[tuple[float, float]] = []
        for drop_i in range(3):
            c.at_dest = False
            c.release_poses.clear()
            fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])
            with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                    mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home):
                res = fb.run_stage2("reject blue", RouteDecision.REJECT, threading.Event(), expected_color="blue")
            self.assertTrue(res.ok, f"reject drop {drop_i}: {res.reason}")
            low_p = min(c.release_poses, key=lambda p: p[2])
            drop_xys.append((low_p[0], low_p[1]))
            tips_above = (low_p[2] - FINGERTIP_BELOW_TCP_M) - fc.table_z_m
            self.assertAlmostEqual(tips_above, 0.085 + 0.006 * drop_i, places=4)

        # Reject box (Small Box 7) keeps 0 mm XY spread (height bump only; Yubo #162)!
        for dx_r, dy_r in drop_xys:
            self.assertAlmostEqual(dx_r, rej_tcp[0], places=4)
            self.assertAlmostEqual(dy_r, rej_tcp[1], places=4)

        # Verify all 5 Small Box 7 reject drops pass real-config IK + FK!
        for idx in range(5):
            dx, dy = fb._release_xy_offset_m(RouteDecision.REJECT, drop_index=idx)
            rx, ry = rej_tcp[0] + dx, rej_tcp[1] + dy
            rz = fb.safe_release_z_m(rx, ry, RouteDecision.REJECT, drop_index=idx)
            plan = plan_segmented_ik_path(
                q_rej,
                [rx, ry, rz] + list(rej_tcp[3:7]),
                floor=fc.to_fk_floor_dict(),
                workspace_x_m=(-0.80, 0.70),
            )
            self.assertGreaterEqual(len(plan.joint_waypoints), 1)

    def test_140_medium_b_closeup_hover_redetect_wall_fail_never_falls_back_to_survey(self) -> None:
        from forgis import cell as cellmod
        from forgis.fallback_pick import pose_to_matrix

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        calib = FisheyeCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        p_sa = TestFallbackPickReadyUnified._pose_from_q(q_sa)
        sb = fc.source_bin
        assert sb is not None
        cx, cy = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)

        # Project a real 60 x 46.5 mm blue RS PRO block centered at (cx, cy) into a synthetic frame for cam2.
        def _blue_frame_for_tcp(tcp: list[float], x_m: float, y_m: float, scale: float = 1.0) -> bytes:
            iw, ih = 1024, 768
            img = np.full((ih, iw, 3), (155, 155, 155), dtype=np.uint8)
            z_m = fc.z_at(x_m, y_m) + 0.0012
            base_T_cam = pose_to_matrix(tcp) @ calib.tcp_T_camera
            cam_T_base = np.linalg.inv(base_T_cam)
            K_s = calib.scaled_K(iw, ih)
            hl, hs = 0.030 * scale, 0.02325 * scale
            pts_3d = np.array(
                [
                    [x_m - hl, y_m - hs, z_m],
                    [x_m + hl, y_m - hs, z_m],
                    [x_m + hl, y_m + hs, z_m],
                    [x_m - hl, y_m + hs, z_m],
                ],
                dtype=np.float64,
            )
            pts_cam = (cam_T_base[:3, :3] @ pts_3d.T).T + cam_T_base[:3, 3]
            uv, _ = cv2.fisheye.projectPoints(
                pts_cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K_s, calib.D
            )
            poly = np.round(uv.reshape(-1, 2)).astype(np.int32)
            cv2.fillConvexPoly(img, poly, (185, 70, 20))
            # Render realistic open pink fingertips in bottom half (y=0.60..0.74, outside detect_blocks ROI y<=0.55; #221 #3)
            cv2.rectangle(img, (int(0.25 * iw), int(0.60 * ih)), (int(0.375 * iw), int(0.74 * ih)), (170, 90, 235), -1)
            cv2.rectangle(img, (int(0.625 * iw), int(0.60 * ih)), (int(0.75 * iw), int(0.74 * ih)), (170, 90, 235), -1)
            return cv2.imencode(".jpg", img)[1].tobytes()

        class _RedetectCell:
            def __init__(self, start_tcp: list[float], scale: float = 1.0) -> None:
                self.q = q_sa.copy()
                self.tcp = list(start_tcp)
                self.scale = scale
                self.move_l_zs: list[float] = []
                self.gripper_moves: list[float] = []

            def state(self) -> dict:
                return {"mode": "ready", "position": self.q.tolist(), "tcp_pose": list(self.tcp), "moving": False}

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = list(pose)
                self.move_l_zs.append(float(pose[2]))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.gripper_moves.append(float(width))
                return {"width": float(width)}

            def gripper_state(self) -> dict:
                return {"width": gc.open_width_m}

            def image(self, _cam: str) -> bytes:
                return _blue_frame_for_tcp(self.tcp, cx, cy, scale=self.scale)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        # 1. run_stage1: survey passes, then close-up hover re-detection finds same block within 30 mm whose
        #    close-up yaw FAILS wall clearance -> MUST fail closed (error_kind="wall_clearance") and lift straight up!
        c1 = _RedetectCell(p_sa)
        fb1 = FallbackPolicyRunner(
            cell=c1, estop_cell=c1, calib=calib, floor=fc, gripper_calib=gc, settle_s=0.0, dry_run_motions=False
        )
        orig_select = fb1.select_grasp_plan
        call_n = {"n": 0}

        def _fail_on_hover_select(*args, **kwargs):
            call_n["n"] += 1
            if call_n["n"] == 1:
                return orig_select(*args, **kwargs)
            return None, False, "close-up yaw clips bin wall"

        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", return_value={"final_deg": [0.0] * 6}), \
                mock.patch.object(fb1, "select_grasp_plan", side_effect=_fail_on_hover_select):
            res1 = fb1.run_stage1("approach blue", threading.Event(), needed_colors=["blue"])
        self.assertFalse(res1.ok, "Stage 1 close-up wall fail must NOT fall back to survey XY/yaw")
        self.assertEqual(res1.error_kind, "wall_clearance", res1)
        self.assertIsNone(fb1._target_xyz)
        self.assertGreaterEqual(c1.move_l_zs[-1], fb1._effective_transit_z_m() - 1e-4)

        # 2. run_stage2: pre-descent hover re-detection finds same block within 30 mm whose close-up yaw FAILS
        #    wall clearance -> MUST fail closed (error_kind="wall_clearance"), lift straight up, 0 gripper moves!
        hover_tcp = list(fb1.hover_xyz(np.array([cx, cy, fc.z_at(cx, cy)]), p_sa)) + list(p_sa[3:7])
        c2 = _RedetectCell(hover_tcp)
        fb2 = FallbackPolicyRunner(
            cell=c2, estop_cell=c2, calib=calib, floor=fc, gripper_calib=gc, settle_s=0.0, dry_run_motions=False
        )
        fb2._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb2.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(
                    fb2, "select_grasp_plan", return_value=(None, False, "pre-descent yaw clips bin wall")
                ):
            res2 = fb2.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertFalse(res2.ok, "Stage 2 pre-descent wall fail must NOT fall back to survey XY/yaw")
        self.assertEqual(res2.error_kind, "wall_clearance", res2)
        self.assertIn("pre-descent hover re-detection refused", res2.reason)
        self.assertEqual(len(c2.gripper_moves), 0, "must NOT pre-open or close after pre-descent wall refusal")
        self.assertGreaterEqual(c2.move_l_zs[-1], fb2._effective_transit_z_m() - 1e-4)

    def test_140_medium_c_stop_during_hover_and_skip_wrapup_never_overwrites_stopped(self) -> None:
        from forgis.orchestrator import StageResult

        for hover_only in (True, False):
            with self.subTest(hover_only=hover_only):
                lift_called = 0
                orch_box: dict[str, KittingOrchestrator] = {}

                class _StopInWrapupRecorder:
                    def begin_cycle(self, **_kw) -> None:
                        pass

                    def mark_skill_start(self) -> float:
                        return 0.0

                    def log_skill(self, *_a, **_kw) -> None:
                        pass

                    def end_cycle(self, *, success: bool) -> None:
                        # Fire operator stop() right in the wrap-up window BEFORE VERIFYING & _post_cycle_lift!
                        orch_box["o"].stop()

                class _WrapupRunner(DryRunPolicyRunner):
                    def __init__(self) -> None:
                        super().__init__(step_delay_s=0.0)
                        self.s1_calls = 0

                    def run_stage1(self, prompt, stop_event, **_kw) -> StageResult:
                        self.s1_calls += 1
                        return StageResult(ok=True, reason="hovered")

                    def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                        nonlocal lift_called
                        lift_called += 1
                        return "lifted"

                class _SurplusInspC:
                    def inspect(self, _jpeg: bytes) -> InspectionVerdict:
                        return InspectionVerdict("black", True, 0.96, face="open")

                rw = _WrapupRunner()
                orch = KittingOrchestrator(
                    runner=rw,
                    fallback_runner=rw,
                    inspector=_SurplusInspC(),
                    instruction="5 blue",
                    max_cycles=3,
                    hover_only=hover_only,
                    recorder=_StopInWrapupRecorder(),  # type: ignore[arg-type]
                    inspect_log_dir=None,
                )
                orch_box["o"] = orch
                orch.start()
                orch.wait(timeout=5.0)
                snap = orch.snapshot()
                self.assertEqual(
                    snap["stage"],
                    Stage.STOPPED.value,
                    f"hover_only={hover_only}: Stop during wrap-up must NEVER be overwritten by VERIFYING ({snap})",
                )
                self.assertEqual(rw.s1_calls, 1)
                self.assertEqual(lift_called, 0, "must NOT lift after Stop fired in wrap-up")


class TestFlipEveryBlockAndTiltRelease(unittest.TestCase):
    """Tests for PLAN.md §5.3 (PR #27): flip-every-block gate, two-face orchestrator loop,
    100-110 deg staging-pad tilt-release kinematics, staging re-pick -> place, PR #26 hover logging,
    calibrated flat widths, and IK fallback wiring."""

    @staticmethod
    def _calibrated_floor(*, table_z: float = -0.0198, bin_z: float = -0.0165, wall_top_z: float = 0.110) -> FloorConfig:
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
                measured="2026-12-12 14:10:00 GMT",
                bin_floor_measured="2026-12-12 13:51:59 GMT",
            ),
            source="config/floor.json",
            has_bin_floor=True,
            has_plane_abc=True,
            has_bin_floor_z=True,
            has_table_z=True,
            mean_bin_floor_z_m=bin_z,
            table_points=((-0.20, 0.35, table_z), (0.65, 0.70, table_z)),
            bin_points=((0.20, 0.60, bin_z),),
            table_measured="2026-12-12 13:45:38 GMT",
            bin_floor_measured="2026-12-12 13:51:59 GMT",
        )

    def test_orchestrator_two_face_flip_scenarios(self) -> None:
        # Scenario 1: "open" clean -> immediate KIT (0 flips, run_stage2 called ONCE with from_staging=False!)
        dry1 = DryRunPolicyRunner(step_delay_s=0.0)
        orch1 = KittingOrchestrator(
            runner=dry1,
            inspector=MockInspector(
                script=[InspectionVerdict("blue", True, 0.96, face="open")],
                delay_s=0.0,
            ),
            instruction="1 blue, 2 black, 2 beige",
            max_cycles=1,
        )
        orch1.start()
        orch1.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry1.stage2_calls],
            [(RouteDecision.KIT, False)],
        )
        snap1 = orch1.snapshot()
        self.assertEqual(snap1["kit"]["placed"]["blue"], 1)
        self.assertEqual(snap1["kit"]["flipped"], 0)
        ev1 = snap1["kit"]["history"][0]
        self.assertEqual(ev1["decision"], "kit")
        self.assertEqual(ev1["faces_seen"], ["open"])
        self.assertFalse(ev1["flipped"])
        self.assertEqual(ev1["flip_attempts"], 0)

        # Scenario 2: "closed" clean (ALL needed colours, including non-scarce blue & black!) -> FLIP (tilt) -> "open" clean -> KIT
        for color in ("blue", "black", "beige"):
            with self.subTest(closed_clean_flip_color=color):
                dry2 = DryRunPolicyRunner(step_delay_s=0.0)
                orch2 = KittingOrchestrator(
                    runner=dry2,
                    inspector=MockInspector(
                        script=[
                            InspectionVerdict(color, True, 0.95, face="closed"),
                            InspectionVerdict(color, True, 0.96, face="open"),
                        ],
                        delay_s=0.0,
                    ),
                    instruction="2 blue, 2 black, 1 beige",
                    max_cycles=1,
                    flip_mode="tilt",
                )
                orch2.start()
                orch2.wait(timeout=2.0)
                self.assertEqual(
                    [(c["decision"], c["from_staging"]) for c in dry2.stage2_calls],
                    [(RouteDecision.FLIP, False), (RouteDecision.KIT, True)],
                )
                snap2 = orch2.snapshot()
                self.assertEqual(snap2["kit"]["placed"][color], 1)
                self.assertEqual(snap2["kit"]["skipped"], 0)
                self.assertEqual(snap2["kit"]["flipped"], 1)
                self.assertEqual(snap2["kit"]["history"][0]["faces_seen"], ["closed", "open"])
                self.assertTrue(snap2["kit"]["history"][0]["flipped"])
                self.assertEqual(snap2["kit"]["history"][0]["flip_attempts"], 1)

        # Scenario 2b: Defensive closed-side-only verdict (intact=False, reason="open side not seen", outline_ok=True,
        # anomaly < tau) -> FLIP (tilt) -> post-flip "open" clean -> KIT!
        dry2b = DryRunPolicyRunner(step_delay_s=0.0)
        orch2b = KittingOrchestrator(
            runner=dry2b,
            inspector=MockInspector(
                script=[
                    InspectionVerdict(
                        "blue", False, 0.94, "open side not seen", face="closed",
                        anomaly_score=0.6, anomaly_threshold=2.4, outline_ok=True,
                    ),
                    InspectionVerdict("blue", True, 0.96, face="open", anomaly_score=0.5, anomaly_threshold=2.4),
                ],
                delay_s=0.0,
            ),
            instruction="2 blue, 2 black, 1 beige",
            max_cycles=1,
            flip_mode="tilt",
        )
        orch2b.start()
        orch2b.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry2b.stage2_calls],
            [(RouteDecision.FLIP, False), (RouteDecision.KIT, True)],
        )
        self.assertEqual(orch2b.snapshot()["kit"]["placed"]["blue"], 1)

        # Scenario 3: "closed" clean -> FLIP (tilt) -> post-flip "open" DEFECTIVE -> REJECT (from_staging=True, never returns to source)
        dry3 = DryRunPolicyRunner(step_delay_s=0.0)
        orch3 = KittingOrchestrator(
            runner=dry3,
            inspector=MockInspector(
                script=[
                    InspectionVerdict("blue", True, 0.96, face="closed"),
                    InspectionVerdict("blue", False, 0.94, "missing metal terminal", face="open"),
                ],
                delay_s=0.0,
            ),
            instruction="2 blue, 2 black, 1 beige",
            max_cycles=1,
            flip_mode="tilt",
        )
        orch3.start()
        orch3.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry3.stage2_calls],
            [(RouteDecision.FLIP, False), (RouteDecision.REJECT, True)],
        )
        snap3 = orch3.snapshot()
        self.assertEqual(snap3["kit"]["placed"]["blue"], 0)
        self.assertEqual(snap3["kit"]["rejected"], 1)
        self.assertEqual(snap3["kit"]["flipped"], 1)
        self.assertEqual(snap3["kit"]["history"][0]["faces_seen"], ["closed"])
        self.assertTrue(snap3["kit"]["history"][0]["flipped"])

        # Scenario 4a: "open" DEFECTIVE on Pass 1 -> immediate REJECT (0 flips!)
        dry4 = DryRunPolicyRunner(step_delay_s=0.0)
        orch4 = KittingOrchestrator(
            runner=dry4,
            inspector=MockInspector(
                script=[InspectionVerdict("black", False, 0.95, "missing screw", face="open")],
                delay_s=0.0,
            ),
            instruction="2 blue, 2 black, 1 beige",
            max_cycles=1,
        )
        orch4.start()
        orch4.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry4.stage2_calls],
            [(RouteDecision.REJECT, False)],
        )
        snap4 = orch4.snapshot()
        self.assertEqual(snap4["kit"]["flipped"], 0)
        self.assertEqual(snap4["kit"]["rejected"], 1)
        self.assertFalse(snap4["kit"]["history"][0]["flipped"])
        self.assertEqual(snap4["kit"]["history"][0]["flip_attempts"], 0)

        # Scenario 4b: "closed" VISIBLY DEFECTIVE (broken outline / crack / anomaly >= tau) -> immediate REJECT (0 flips!)
        for bad_closed in (
            InspectionVerdict("blue", True, 0.95, face="closed", outline_ok=False),
            InspectionVerdict("blue", False, 0.95, "crack", face="closed", outline_ok=True),
            InspectionVerdict("blue", True, 0.95, face="closed", anomaly_score=2.9, anomaly_threshold=2.4),
        ):
            with self.subTest(bad_closed=bad_closed.defect_reason or bad_closed.outline_ok):
                dry4b = DryRunPolicyRunner(step_delay_s=0.0)
                orch4b = KittingOrchestrator(
                    runner=dry4b,
                    inspector=MockInspector(script=[bad_closed], delay_s=0.0),
                    instruction="2 blue, 2 black, 1 beige",
                    max_cycles=1,
                )
                orch4b.start()
                orch4b.wait(timeout=2.0)
                self.assertEqual(
                    [(c["decision"], c["from_staging"]) for c in dry4b.stage2_calls],
                    [(RouteDecision.REJECT, False)],
                )
                self.assertEqual(orch4b.snapshot()["kit"]["flipped"], 0)
                self.assertEqual(orch4b.snapshot()["kit"]["rejected"], 1)

        # Scenario 5: Failed flip ("closed" -> stays "closed" -> stays "closed") retries up to max_flip_attempts=2,
        # then REJECT (from_staging=True, NEVER KIT without seeing "open"!)
        dry5 = DryRunPolicyRunner(step_delay_s=0.0)
        orch5 = KittingOrchestrator(
            runner=dry5,
            inspector=MockInspector(
                script=[
                    InspectionVerdict("blue", True, 0.96, face="closed"),
                    InspectionVerdict("blue", True, 0.96, face="closed"),
                    InspectionVerdict("blue", True, 0.96, face="closed"),
                ],
                delay_s=0.0,
            ),
            instruction="2 blue, 2 black, 1 beige",
            max_flip_attempts=2,
            max_cycles=1,
            flip_mode="tilt",
        )
        orch5.start()
        orch5.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry5.stage2_calls],
            [(RouteDecision.FLIP, False), (RouteDecision.FLIP, True), (RouteDecision.REJECT, True)],
        )
        snap5 = orch5.snapshot()
        self.assertEqual(snap5["kit"]["placed"]["blue"], 0)
        self.assertEqual(snap5["kit"]["rejected"], 1)
        self.assertEqual(snap5["kit"]["flipped"], 2)
        self.assertEqual(snap5["kit"]["history"][0]["flip_attempts"], 2)

        # Scenario 6: Failed first flip succeeds on retry 2 ("closed" -> "closed" -> "open" -> KIT)
        dry6 = DryRunPolicyRunner(step_delay_s=0.0)
        orch6 = KittingOrchestrator(
            runner=dry6,
            inspector=MockInspector(
                script=[
                    InspectionVerdict("beige", True, 0.96, face="closed"),
                    InspectionVerdict("beige", True, 0.96, face="closed"),
                    InspectionVerdict("beige", True, 0.96, face="open"),
                ],
                delay_s=0.0,
            ),
            instruction="2 blue, 2 black, 1 beige",
            max_flip_attempts=2,
            max_cycles=1,
            flip_mode="tilt",
        )
        orch6.start()
        orch6.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry6.stage2_calls],
            [(RouteDecision.FLIP, False), (RouteDecision.FLIP, True), (RouteDecision.KIT, True)],
        )
        self.assertEqual(orch6.snapshot()["kit"]["placed"]["beige"], 1)
        self.assertEqual(orch6.snapshot()["kit"]["history"][0]["faces_seen"], ["closed", "open"])

        # Scenario 5b (default max_flip_attempts=3): 3 failed flips re-inspect after EVERY try (4 inspections total),
        # then fail-closed REJECT (from_staging=True, NEVER KIT without seeing "open"!)
        dry5b = DryRunPolicyRunner(step_delay_s=0.0)
        insp5b = MockInspector(
            script=[
                InspectionVerdict("blue", True, 0.96, face="closed"),
                InspectionVerdict("blue", True, 0.96, face="closed"),
                InspectionVerdict("blue", True, 0.96, face="closed"),
                InspectionVerdict("blue", True, 0.96, face="closed"),
            ],
            delay_s=0.0,
        )
        orch5b = KittingOrchestrator(
            runner=dry5b,
            inspector=insp5b,
            instruction="2 blue, 2 black, 1 beige",
            max_cycles=1,
            inspect_log_dir=None,
            flip_mode="tilt",
        )
        self.assertEqual(orch5b.kit.max_flip_attempts, 3)
        orch5b.start()
        orch5b.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry5b.stage2_calls],
            [
                (RouteDecision.FLIP, False),
                (RouteDecision.FLIP, True),
                (RouteDecision.FLIP, True),
                (RouteDecision.REJECT, True),
            ],
        )
        self.assertEqual(insp5b._idx, 4)
        snap5b = orch5b.snapshot()
        self.assertEqual(snap5b["kit"]["placed"]["blue"], 0)
        self.assertEqual(snap5b["kit"]["rejected"], 1)
        self.assertEqual(snap5b["kit"]["flipped"], 3)
        self.assertEqual(snap5b["kit"]["history"][0]["flip_attempts"], 3)

        # Scenario 6b (default max_flip_attempts=3): succeeds on retry #3 ("closed" x3 -> "open" -> KIT)
        dry6b = DryRunPolicyRunner(step_delay_s=0.0)
        insp6b = MockInspector(
            script=[
                InspectionVerdict("beige", True, 0.96, face="closed"),
                InspectionVerdict("beige", True, 0.96, face="closed"),
                InspectionVerdict("beige", True, 0.96, face="closed"),
                InspectionVerdict("beige", True, 0.96, face="open"),
            ],
            delay_s=0.0,
        )
        orch6b = KittingOrchestrator(
            runner=dry6b,
            inspector=insp6b,
            instruction="2 blue, 2 black, 1 beige",
            max_cycles=1,
            inspect_log_dir=None,
            flip_mode="tilt",
        )
        orch6b.start()
        orch6b.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry6b.stage2_calls],
            [
                (RouteDecision.FLIP, False),
                (RouteDecision.FLIP, True),
                (RouteDecision.FLIP, True),
                (RouteDecision.KIT, True),
            ],
        )
        self.assertEqual(insp6b._idx, 4)
        self.assertEqual(orch6b.snapshot()["kit"]["placed"]["beige"], 1)
        self.assertEqual(orch6b.snapshot()["kit"]["flipped"], 3)
        self.assertEqual(orch6b.snapshot()["kit"]["history"][0]["flip_attempts"], 3)

        # Scenario 7: Face detector returns "unknown" -> NEVER KIT without open! Takes SECOND_LOOK, flips, and if
        # still unknown after max_flip_attempts -> REJECT (fail-closed)
        dry7 = DryRunPolicyRunner(step_delay_s=0.0)
        orch7 = KittingOrchestrator(
            runner=dry7,
            inspector=MockInspector(
                script=[
                    InspectionVerdict("black", True, 0.96, face="unknown"),
                    InspectionVerdict("black", True, 0.96, face="unknown"),
                    InspectionVerdict("black", True, 0.95, face="unknown"),
                    InspectionVerdict("black", True, 0.95, face="unknown"),
                    InspectionVerdict("black", True, 0.95, face="unknown"),
                    InspectionVerdict("black", True, 0.95, face="unknown"),
                ],
                delay_s=0.0,
            ),
            instruction="2 blue, 2 black, 1 beige",
            max_flip_attempts=2,
            max_cycles=1,
            flip_mode="tilt",
        )
        orch7.start()
        orch7.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry7.stage2_calls],
            [(RouteDecision.FLIP, False), (RouteDecision.FLIP, True), (RouteDecision.REJECT, True)],
        )
        self.assertEqual(orch7.snapshot()["kit"]["placed"]["black"], 0)
        self.assertEqual(orch7.snapshot()["kit"]["rejected"], 1)

        # Scenario 8: Colour disagreement across flip ("closed" blue -> "open" black) -> REJECT (never KIT!)
        dry8 = DryRunPolicyRunner(step_delay_s=0.0)
        orch8 = KittingOrchestrator(
            runner=dry8,
            inspector=MockInspector(
                script=[
                    InspectionVerdict("blue", True, 0.96, face="closed"),
                    InspectionVerdict("black", True, 0.95, face="open"),
                ],
                delay_s=0.0,
            ),
            instruction="2 blue, 2 black, 1 beige",
            max_cycles=1,
            flip_mode="tilt",
        )
        orch8.start()
        orch8.wait(timeout=2.0)
        self.assertEqual(
            [(c["decision"], c["from_staging"]) for c in dry8.stage2_calls],
            [(RouteDecision.FLIP, False), (RouteDecision.REJECT, True)],
        )
        self.assertEqual(orch8.snapshot()["kit"]["rejected"], 1)
        self.assertEqual(orch8.snapshot()["kit"]["placed"]["blue"], 0)
        self.assertEqual(orch8.snapshot()["kit"]["placed"]["black"], 0)

    def test_tilt_release_flip_geometry_bounds_and_clearances(self) -> None:
        # Quaternion round-trip including diag(1, -1, -1) where trace == -1 and tilted orientations
        for yaw_deg in (0.0, 37.0, 90.0, -135.0):
            yw = np.radians(yaw_deg)
            R_yaw = np.array([[np.cos(yw), -np.sin(yw), 0.0], [np.sin(yw), np.cos(yw), 0.0], [0.0, 0.0, 1.0]])
            for tilt_deg in (0.0, 45.0, 100.0, 105.0, 110.0, 180.0):
                th = np.radians(tilt_deg)
                R = R_yaw @ np.array([[1.0, 0.0, 0.0], [0.0, -np.cos(th), np.sin(th)], [0.0, -np.sin(th), -np.cos(th)]])
                q = rotmat_to_quat_xyzw(R)
                np.testing.assert_allclose(quat_xyzw_to_rotmat(*q), R, atol=1e-9)

        fc = self._calibrated_floor(table_z=-0.0198, bin_z=-0.0165)
        runner = FallbackPolicyRunner(
            cell=None,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=True,
        )
        staging_tcp = [0.05, 0.40, 0.2972, 1.0, 0.0, 0.0, 0.0]

        # Tilt angle strictly validated in [85, 125] deg (default 105 deg flat orange pad; 90-125 deg supported)
        self.assertEqual(runner.flip_tilt_deg, 105.0)
        self.assertEqual(runner.staging_pad_height_m, 0.0)
        self.assertFalse(runner.pad_overhang_clear)
        for bad_tilt in (75.0, 84.9, 125.1, 130.0, float("nan")):
            with self.assertRaises(ValueError):
                runner.plan_tilt_release_flip(staging_tcp, flip_tilt_deg=bad_tilt)
            with self.assertRaises(ValueError):
                FallbackPolicyRunner(cell=None, floor=fc, dry_run_motions=True, flip_tilt_deg=bad_tilt)

        # Valid 85, 90, 105, 115, and 120 deg plans on flush pad — even with q_start=None, rigid TCP-frame clearance
        # protects 2F-140 body, cam2, wrist_3/flange, and wrist_2 (never outputs an unsafe ~60 mm release z!)
        for tilt_deg, min_expected_rel_z in ((85.0, 0.045), (90.0, 0.060), (105.0, 0.145), (115.0, 0.200), (120.0, 0.230)):
            with self.subTest(tilt_deg=tilt_deg):
                wps = runner.plan_tilt_release_flip(staging_tcp, flip_tilt_deg=tilt_deg, release_height_m=0.015)
                self.assertEqual(
                    [w.name for w in wps],
                    ["tilt_above_pad", "release_tilted", "retreat_tilted", "restore_vertical"],
                )
                self.assertEqual(wps[1].gripper_action, "open")
                self.assertGreaterEqual(wps[1].xyz[2], min_expected_rel_z)
                for wp in wps:
                    self.assertTrue(runner.workspace.contains(wp.xyz))
                    R_wp = quat_xyzw_to_rotmat(*wp.quat)
                    # Jaws stay horizontal (tool_x has zero vertical component) at every waypoint!
                    self.assertAlmostEqual(float(R_wp[2, 0]), 0.0, places=6)
                    tips_check = np.array(wp.xyz) + R_wp @ np.array([0.0, 0.0, FINGERTIP_BELOW_TCP_M])
                    np.testing.assert_allclose(tips_check, wp.tips_xyz, atol=1e-9)
                    self.assertGreaterEqual(wp.tips_xyz[2], fc.table_z_m + runner.min_floor_clearance_m - 1e-9)
                    self.assertGreaterEqual(wp.xyz[2], fc.table_z_m + runner.min_floor_clearance_m - 1e-9)
                    lowest_hw_z = wp.xyz[2] + _min_tool_z_offset_from_tcp(
                        R_wp, check_gripper_body=True, tcp_T_camera=runner.calib.tcp_T_camera
                    )
                    self.assertGreaterEqual(lowest_hw_z, fc.table_z_m + runner.min_floor_clearance_m - 1e-9)
                # Final waypoint restores exact staging_above orientation
                np.testing.assert_allclose(wps[-1].quat, staging_tcp[3:7], atol=1e-9)

        # With a raised staging pad (staging_pad_height_m=0.025 -> pad_z=+0.0052 m, wide pad default overhang=False),
        # check_gripper_body=True keeps ALL hardware >= pad_z + min_floor_clearance_m at EVERY waypoint!
        raised_runner = FallbackPolicyRunner(
            cell=None,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=True,
            staging_pad_height_m=0.025,
        )
        pad_z_raised = raised_runner.staging_pad_z_m()
        min_safe_pad = pad_z_raised + raised_runner.min_floor_clearance_m
        wps_raised = raised_runner.plan_tilt_release_flip(staging_tcp, flip_tilt_deg=115.0, release_height_m=0.015)
        for wp in wps_raised:
            R_wp = quat_xyzw_to_rotmat(*wp.quat)
            lowest_body_z = wp.xyz[2] + _min_tool_z_offset_from_tcp(
                R_wp, check_gripper_body=True, tcp_T_camera=raised_runner.calib.tcp_T_camera
            )
            self.assertGreaterEqual(lowest_body_z, min_safe_pad - 1e-9)
            self.assertGreaterEqual(wp.tips_xyz[2], min_safe_pad - 1e-9)
            self.assertGreaterEqual(wp.xyz[2], min_safe_pad - 1e-9)

        # Raised pedestal edge release (staging_pad_height_m=0.225, pad_overhang_clear=True):
        # old low staging_above (z=0.2972 m) MUST be refused fail-closed; re-saved z=0.40 m passes cleanly with
        # fingertips/blocks clearing the raised pad while overhanging body/wrist clear the flat table & side walls!
        ped_runner = FallbackPolicyRunner(
            cell=None,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=True,
            staging_pad_height_m=0.225,
            staging_pad_overhang_clear=True,
        )
        with self.assertRaisesRegex(ValueError, "re-save staging_above at TCP z ~0.40 m"):
            ped_runner.plan_tilt_release_flip(staging_tcp, flip_tilt_deg=115.0, release_height_m=0.015)
        staging_tcp_40 = [0.05, 0.40, 0.40, 1.0, 0.0, 0.0, 0.0]
        wps_ped = ped_runner.plan_tilt_release_flip(staging_tcp_40, flip_tilt_deg=115.0, release_height_m=0.015)
        self.assertGreaterEqual(wps_ped[1].tips_xyz[2], ped_runner.staging_pad_z_m() + ped_runner.min_floor_clearance_m - 1e-9)
        R_ped = quat_xyzw_to_rotmat(*wps_ped[1].quat)
        self.assertGreaterEqual(
            wps_ped[1].xyz[2] + _min_tool_z_offset_from_tcp(R_ped, check_gripper_body=True, tcp_T_camera=ped_runner.calib.tcp_T_camera),
            fc.table_z_m + ped_runner.min_floor_clearance_m - 1e-9,
        )
        # Much lower than requiring wrist_2 to clear a 22.5 cm wide pad!
        wps_wide_225 = ped_runner.plan_tilt_release_flip(
            staging_tcp_40, flip_tilt_deg=115.0, release_height_m=0.015, pad_overhang_clear=False
        )
        self.assertLess(wps_ped[1].xyz[2], wps_wide_225[1].xyz[2] - 0.15)

        # With explicit check_gripper_body=False (narrow pedestal ledge): at 105 deg fingertips sit at exact 1.5 cm
        # above pad; at 115 deg TCP >= pad_z + 5 mm puts fingertips at 5 mm + 32 mm*sin(25 deg) = 18.52 mm above pad.
        wps_tips_105 = raised_runner.plan_tilt_release_flip(
            staging_tcp, flip_tilt_deg=105.0, release_height_m=0.015, check_gripper_body=False
        )
        self.assertAlmostEqual(wps_tips_105[1].tips_above_pad_m, 0.015, places=6)
        self.assertGreaterEqual(wps_tips_105[1].tcp_above_pad_m, raised_runner.min_floor_clearance_m)
        wps_tips_115 = raised_runner.plan_tilt_release_flip(
            staging_tcp, flip_tilt_deg=115.0, release_height_m=0.015, check_gripper_body=False
        )
        self.assertAlmostEqual(
            wps_tips_115[1].tips_above_pad_m,
            raised_runner.min_floor_clearance_m + FINGERTIP_BELOW_TCP_M * np.sin(np.radians(25.0)),
            places=6,
        )
        self.assertAlmostEqual(wps_tips_115[1].tcp_above_pad_m, raised_runner.min_floor_clearance_m, places=6)

        # Live/FK fail-closed checks: missing q_start with require_fk=True OR mismatched FK(q_start) MUST raise!
        with self.assertRaises(ValueError):
            runner.plan_tilt_release_flip(staging_tcp, q_start=None, require_fk=True)
        with self.assertRaises(ValueError):
            runner.plan_tilt_release_flip(staging_tcp, q_start=[0.0] * 6, require_fk=False)

        # Out-of-workspace staging_tcp refused fail-closed
        with self.assertRaises(ValueError):
            runner.plan_tilt_release_flip([2.50, 0.40, 0.2972, 1.0, 0.0, 0.0, 0.0])

    def test_flip_refuses_missing_staging_pose_and_supports_dry_run_stop_and_staging_repick(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.ik_move import _R_to_quat_xyzw

        fc = self._calibrated_floor(table_z=-0.0198, bin_z=-0.0165)
        q_stage_real = np.radians([-163.95, -96.58, 108.69, -102.73, -89.11, -70.45])
        T_stage_real = fk.fk(q_stage_real)
        staging_real_tcp = list(T_stage_real[:3, 3]) + _R_to_quat_xyzw(T_stage_real[:3, :3]).tolist()

        class _RecordingCell:
            def __init__(self, tcp: list[float], *, on_move=None, position: list[float] | None = None) -> None:
                self.tcp = list(tcp)
                self.position = list(position) if position is not None else None
                self.width = 0.1384
                self.events: list[tuple[str, Any]] = []
                self._on_move = on_move

            def state(self):
                st = {"tcp_pose": list(self.tcp), "mode": "ready", "moving": False}
                if self.position is not None:
                    st["position"] = list(self.position)
                return st

            def move_l(self, pose, speed=0.0, acceleration=0.0):
                self.tcp = list(pose)
                self.events.append(("move_l", list(pose)))
                if self._on_move is not None:
                    self._on_move(pose)
                return "ok"

            def gripper_move(self, width, force):
                self.width = 0.0205 if width <= 0.016 else width
                self.events.append(("gripper_move", width))
                return {"width": self.width}

            def gripper_open(self):
                self.width = 0.1384
                self.events.append(("gripper_open", None))
                return {"width": self.width}

            def gripper_state(self):
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                is_open = self.width >= 0.08
                return _synth_cam2_held_jpeg("blue", held=(not is_open), open_jaws=is_open)

            def stop(self):
                return "stopped"

            def gripper_stop(self):
                return "stopped"

        # 1. Fail-closed if staging_above is missing from config/poses.json in live tilt-flip mode (ZERO motions!)
        cell_missing = _RecordingCell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0])
        fb_missing = FallbackPolicyRunner(
            cell=cell_missing,
            estop_cell=cell_missing,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=False,
            flip_mode="tilt",
        )
        fb_missing._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + fb_missing.h_c_m])
        with mock.patch.object(cellmod, "load_pose", side_effect=KeyError("no pose 'staging_above' in config/poses.json")):
            res_miss = fb_missing.run_stage2("flip", RouteDecision.FLIP, threading.Event())
        self.assertFalse(res_miss.ok)
        self.assertEqual(res_miss.error_kind, "missing_pose")
        self.assertIn("staging_above", res_miss.reason)
        self.assertEqual(cell_missing.events, [])

        # 2. Dry-run tilt FLIP logs all 4 tilt-release waypoints cleanly with ZERO cell motions
        cell_dry = _RecordingCell([0.05, 0.40, 0.2972, 1.0, 0.0, 0.0, 0.0])
        fb_dry = FallbackPolicyRunner(
            cell=cell_dry,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=True,
            flip_mode="tilt",
        )
        fb_dry._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + fb_dry.h_c_m])
        res_dry = fb_dry.run_stage2("flip", RouteDecision.FLIP, threading.Event())
        self.assertTrue(res_dry.ok, res_dry.reason)
        self.assertEqual(cell_dry.events, [])
        joined = "\n".join(fb_dry._planned_motions)
        for token in (
            "pose=staging_above",
            "flip:tilt_above_pad",
            "flip:release_tilted",
            "dry-run: gripper_open() (flip release)",
            "flip:retreat_tilted",
            "flip:restore_vertical",
        ):
            self.assertIn(token, joined)

        # 3. should_stop mid-flip aborts immediately before gripper_open / retreat (and missing position fails closed!)
        stop_flag = {"hit": False}
        poses_map = {
            "staging_above": staging_real_tcp,
            "kit_above": [-0.0807, 0.5736, 0.2972, 1.0, 0.0, 0.0, 0.0],
            "reject_above": [0.5433, 0.5781, 0.2972, 1.0, 0.0, 0.0, 0.0],
        }
        joints_map = {
            "staging_above": q_stage_real.tolist(),
        }

        def _stop_after_tilt(_pose):
            # Trigger stop once the first tilted move after move_pose("staging_above") finishes
            if any(e == ("move_pose", "staging_above") for e in cell_mid.events):
                stop_flag["hit"] = True

        cell_mid = _RecordingCell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0], on_move=_stop_after_tilt)
        fb_mid = FallbackPolicyRunner(
            cell=cell_mid,
            estop_cell=cell_mid,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=False,
            flip_mode="tilt",
            settle_s=0.0,
        )
        fb_mid._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + fb_mid.h_c_m])

        def _fake_go_home(cell_obj, *, include_position: bool = True):
            def _fn(_c, *, pose="home", **_kw):
                cell_obj.tcp = list(poses_map[pose])
                cell_obj.position = list(joints_map[pose]) if (include_position and pose in joints_map) else None
                cell_obj.events.append(("move_pose", pose))
                return {"final_deg": [0.0] * 6}
            return _fn

        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home(cell_mid)):
            res_mid = fb_mid.run_stage2(
                "flip", RouteDecision.FLIP, threading.Event(), should_stop=lambda: stop_flag["hit"]
            )
        self.assertFalse(res_mid.ok)
        self.assertEqual(res_mid.error_kind, "stopped")
        self.assertFalse(any(e[0] == "gripper_open" for e in cell_mid.events))

        # 3b. Live tilt FLIP fails closed if cell.state() omits 6-DOF 'position' (no blind move_l without FK check!)
        cell_noq = _RecordingCell([0.20, 0.60, 0.30, 1.0, 0.0, 0.0, 0.0])
        fb_noq = FallbackPolicyRunner(
            cell=cell_noq,
            estop_cell=cell_noq,
            floor=fc,
            gripper_calib=GripperCalibration(source="config/gripper.json"),
            dry_run_motions=False,
            flip_mode="tilt",
            settle_s=0.0,
        )
        fb_noq._target_xyz = np.array([0.20, 0.60, fc.bin_floor_z_m + fb_noq.h_c_m])
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home(cell_noq, include_position=False)):
            res_noq = fb_noq.run_stage2("flip", RouteDecision.FLIP, threading.Event())
        self.assertFalse(res_noq.ok)
        self.assertIn("position", res_noq.reason)
        self.assertFalse(any(e[0] == "gripper_open" for e in cell_noq.events))

        # 4. pick_from_staging_and_place(KIT & REJECT): picks from staging pad centre (0.561, 0.343 — outside source_bin!),
        # lifts to transit_z, transits to kit_above/reject_above, descends to safe_release_z_m, opens, and lifts back!
        for decision, dest_name, expected_tips_above in (
            (RouteDecision.KIT, "kit_above", 0.085),
            (RouteDecision.REJECT, "reject_above", 0.085),
        ):
            with self.subTest(staging_repick=decision.value):
                cell_st = _RecordingCell(poses_map["staging_above"], position=joints_map["staging_above"])
                fb_st = FallbackPolicyRunner(
                    cell=cell_st,
                    estop_cell=cell_st,
                    floor=fc,
                    gripper_calib=GripperCalibration(source="config/gripper.json"),
                    dry_run_motions=False,
                )
                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                        mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home(cell_st)):
                    res_st = fb_st.pick_from_staging_and_place(decision, threading.Event(), expected_color="blue")
                self.assertTrue(res_st.ok, res_st.reason)
                # Picked over real staging pad centre (0.561, 0.343) then moved to dest_name
                pose_idx = next(i for i, e in enumerate(cell_st.events) if e == ("move_pose", dest_name))
                pick_moves = [e[1] for e in cell_st.events[:pose_idx] if e[0] == "move_l"]
                self.assertGreaterEqual(len(pick_moves), 3)
                self.assertAlmostEqual(pick_moves[0][0], 0.561, places=3)
                self.assertAlmostEqual(pick_moves[0][1], 0.343, places=3)
                # Controlled release descent -> open -> post-release lift
                after_pose = cell_st.events[pose_idx + 1 :]
                self.assertEqual([e[0] for e in after_pose], ["move_l", "gripper_open", "move_l"])
                self.assertAlmostEqual(
                    after_pose[0][1][2] - FINGERTIP_BELOW_TCP_M,
                    fc.table_z_m + expected_tips_above,
                    places=6,
                )
                self.assertAlmostEqual(
                    after_pose[2][1][2],
                    max(poses_map[dest_name][2], fb_st._effective_transit_z_m()),
                    places=6,
                )

    def test_live_hover_image_log_saves_both_preflip_and_postflip_images(self) -> None:
        from forgis.orchestrator import RobotTelemetry, StageResult

        gc = GripperCalibration.load()

        class _LiveLikeTwoFaceRunner:
            """Non-DryRunPolicyRunner with dry_run_motions=False so PR #26's _save_inspect_image logs both passes."""

            dry_run_motions = False

            def __init__(self) -> None:
                self.gripper_calib = gc
                self._target_candidate = BlockDetection(
                    color="blue", u=420.0, v=310.0, area_px=1800.0, angle_deg=0.0, bbox=(400, 290, 40, 40)
                )
                self._hover_idx = 0
                self.stage2_calls: list[tuple[RouteDecision, bool]] = []

            def telemetry(self) -> RobotTelemetry:
                return RobotTelemetry(connected=True, mode="live-test")

            def capture_frame(self, camera: str, flip_180: bool = False) -> bytes | None:
                return b"\xff\xd8live"

            def go_home(self) -> str:
                return "homed"

            def clear_target(self) -> None:
                self._target_candidate = BlockDetection(
                    color="blue", u=420.0, v=310.0, area_px=1800.0, angle_deg=0.0, bbox=(400, 290, 40, 40)
                )

            def run_stage1(self, prompt: str, stop_event: threading.Event, **_: Any) -> StageResult:
                self._target_candidate = BlockDetection(
                    color="blue", u=420.0, v=310.0, area_px=1800.0, angle_deg=0.0, bbox=(400, 290, 40, 40)
                )
                return StageResult(ok=True, reason="hovered")

            def hold_and_inspect(self, stop_event: threading.Event, inspect_fn) -> tuple[InspectionVerdict, bytes | None]:
                self._hover_idx += 1
                jpg = f"\xff\xd8frame-{self._hover_idx}".encode("latin1")
                return inspect_fn(jpg), jpg

            def run_stage2(
                self,
                prompt: str,
                decision: RouteDecision,
                stop_event: threading.Event,
                *,
                expected_color: str | None = None,
                from_staging: bool = False,
            ) -> StageResult:
                self.stage2_calls.append((decision, bool(from_staging)))
                # Mirror real FallbackPolicyRunner.run_stage2 finally: clearing _target_candidate after FLIP
                self._target_candidate = None
                return StageResult(
                    ok=True,
                    reason=f"done {decision.value}",
                    min_gripper_width_m=0.0692,
                    last_gripper_width_m=0.0906,
                )

            def emergency_stop(self) -> str:
                return "stopped"

        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            (log_dir / "label.txt").write_text("good\n", encoding="utf-8")
            live_runner = _LiveLikeTwoFaceRunner()
            orch = KittingOrchestrator(
                runner=live_runner,
                fallback_runner=live_runner,
                inspector=MockInspector(
                    script=[
                        InspectionVerdict("blue", True, 0.96, face="closed"),
                        InspectionVerdict("blue", True, 0.95, face="open"),
                    ],
                    delay_s=0.0,
                ),
                instruction="1 blue, 2 black, 2 beige",
                max_cycles=1,
                inspect_log_dir=log_dir,
                flip_mode="tilt",
            )
            orch.start()
            orch.wait(timeout=3.0)
            self.assertEqual(
                live_runner.stage2_calls,
                [(RouteDecision.FLIP, False), (RouteDecision.KIT, True)],
            )
            day_dirs = [p for p in log_dir.iterdir() if p.is_dir()]
            self.assertEqual(len(day_dirs), 1)
            index_lines = (day_dirs[0] / "index.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(index_lines), 2)
            recs = [json.loads(line) for line in index_lines]
            self.assertEqual([r["pass"] for r in recs], ["initial", "flip1"])
            self.assertEqual([r["verdict"]["face"] for r in recs], ["closed", "open"])
            self.assertEqual([r["label"] for r in recs], ["good", "good"])
            self.assertEqual([r["target_color"] for r in recs], ["blue", "blue"])
            # Both distinct JPEG files exist on disk with their respective close-up payloads
            self.assertNotEqual(recs[0]["file"], recs[1]["file"])
            self.assertEqual((day_dirs[0] / recs[0]["file"]).read_bytes(), b"\xff\xd8frame-1")
            self.assertEqual((day_dirs[0] / recs[1]["file"]).read_bytes(), b"\xff\xd8frame-2")

    def test_flip_and_staging_repick_calibrated_flat_widths_and_ik_fallback(self) -> None:
        from cell_api import CellError
        from forgis import cell as cellmod, fk
        from forgis.orchestrator import StageResult

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        q_refused = np.radians([-130.7, -90.2, 125.1, -125.2, -89.9, -40.5])
        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"

        # 1. Staging re-pick uses calibrated flat pre-open widths (0.0835 m blue, 0.0779 m grey) and
        #    safe_staging_grasp_z_m(width_mm=grasp_width_mm_for_color(color)).
        for color, exp_cmd_m, exp_held_m in (
            ("blue", 0.0835, 0.0692),
            ("grey", 0.0779, 0.0630),
            ("beige", 0.0779, 0.0630),
        ):
            with self.subTest(staging_calibrated_color=color):
                class _StagingCalCell:
                    def __init__(self) -> None:
                        self.q = q_kit.copy()
                        self.tcp = TestFallbackPickReadyUnified._pose_from_q(self.q)
                        self.width = gc.open_width_m
                        self.gripper_cmds: list[float] = []
                        self.move_l_zs: list[float] = []

                    def state(self) -> dict:
                        return {
                            "mode": "ready",
                            "position": self.q.tolist(),
                            "tcp_pose": list(self.tcp),
                            "moving": False,
                        }

                    def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                        self.tcp = list(pose)
                        self.move_l_zs.append(float(pose[2]))
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        self.gripper_cmds.append(float(width))
                        # Stall on the held flat block when closing to force-limited close_stop_command_m (< preopen)
                        self.width = exp_held_m if width < exp_cmd_m - 0.005 else float(width)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        is_open = self.width >= gc.open_width_m - 0.01
                        return _synth_cam2_held_jpeg(color, held=(not is_open), open_jaws=is_open)

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                cell_sc = _StagingCalCell()
                fb_sc = FallbackPolicyRunner(cell=cell_sc, estop_cell=cell_sc, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)

                def _fake_go_home_kit(_cell, *, pose="home", **_kw):
                    cell_sc.q = q_kit.copy()
                    cell_sc.tcp = TestFallbackPickReadyUnified._pose_from_q(q_kit)
                    return {"final_deg": np.degrees(q_kit).tolist()}

                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                        mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home_kit):
                    res_sc = fb_sc.pick_from_staging_and_place(
                        RouteDecision.KIT, threading.Event(), expected_color=color
                    )
                self.assertTrue(res_sc.ok, res_sc.reason)
                self.assertAlmostEqual(cell_sc.gripper_cmds[0], exp_cmd_m, places=4)
                self.assertAlmostEqual(cell_sc.gripper_cmds[0], fb_sc.preopen_command_m(color), places=6)
                # Force-limited partial close uses close_stop_command_m (NOT empty_close_m!)
                self.assertAlmostEqual(cell_sc.gripper_cmds[1], fb_sc.close_stop_command_m(color), places=6)
                self.assertGreater(cell_sc.gripper_cmds[1], gc.empty_close_m + 0.020)
                # Calibrated staging grasp height targets +2.5 mm mid-block contact with >= 5 mm preopen!
                w_blk = fb_sc.grasp_width_mm_for_color(color)
                gz = fb_sc.safe_staging_grasp_z_m(0.561, 0.343, color=color)
                self.assertAlmostEqual(gz - FINGERTIP_BELOW_TCP_M + gc.delta_m(w_blk) - fc.table_z_m, 0.0025, places=4)
                self.assertGreaterEqual(
                    gz - FINGERTIP_BELOW_TCP_M + gc.delta_m(fb_sc.preopen_actual_mm(color)) - fc.table_z_m, 0.005 - 1e-6
                )
                self.assertGreaterEqual(
                    gz - FINGERTIP_BELOW_TCP_M + gc.delta_m(fb_sc.close_stop_actual_mm(color)) - fc.table_z_m, -0.0020
                )
                ok_w, note_w = fb_sc.check_grasp_width(res_sc.min_gripper_width_m, color=color)
                self.assertTrue(ok_w, note_w)
                self.assertIn("single_flat", note_w)

        # 2. Real-config integration test using PR #30's real `staging_above`
        #    (`[-163.95, -96.58, 108.69, -102.73, -89.11, -70.45]`), real `config/floor.json`, and real
        #    `config/gripper.json` at BOTH 115 deg and 120 deg via `_safe_move_l` -> `move_l_with_ik_fallback`!
        q_staging_real = np.radians(poses["staging_above"]["joints_deg"])
        rej_xy = np.array([0.5433, 0.5781], dtype=float)
        pad_xy = np.array([0.561, 0.343], dtype=float)
        v_to_rej = rej_xy - pad_xy
        v_to_rej /= float(np.linalg.norm(v_to_rej))
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)

        for tilt_deg, pad_h, overhang in ((90.0, 0.0, False), (90.0, 0.10, True), (115.0, 0.0, False), (120.0, 0.0, False)):
            with self.subTest(real_staging_flip_tilt_deg=tilt_deg, pad_h=pad_h, overhang=overhang):
                class _FlipIKCell:
                    def __init__(self) -> None:
                        self.q = q_refused.copy()
                        self.tcp: list[float] | None = None
                        self.at_staging = False
                        self.width = gc.open_width_m
                        self.flip_move_l_poses: list[list[float]] = []
                        self.flip_move_j_calls: list[list[float]] = []

                    def state(self) -> dict:
                        return {
                            "mode": "ready",
                            "position": self.q.tolist(),
                            "tcp_pose": (
                                list(self.tcp)
                                if self.tcp is not None
                                else TestFallbackPickReadyUnified._pose_from_q(self.q)
                            ),
                            "moving": False,
                        }

                    def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                        if self.at_staging:
                            self.flip_move_l_poses.append(list(pose))
                            raise CellError(ur_refusal)
                        self.tcp = list(pose)
                        return "ok"

                    def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                        self.q = np.asarray(joints, dtype=float).copy()
                        self.tcp = None
                        if self.at_staging:
                            self.flip_move_j_calls.append(list(joints))
                        return "move_j ok"

                    def gripper_move(self, width, force) -> dict:
                        self.width = 0.0692 if width < gc.command_m_for_actual_mm(50.0) else float(width)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        is_open = self.width >= gc.open_width_m - 0.01
                        return _synth_cam2_held_jpeg("blue", held=(not is_open), open_jaws=is_open)

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                cell_fik = _FlipIKCell()
                fb_fik = FallbackPolicyRunner(
                    cell=cell_fik,
                    estop_cell=cell_fik,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    flip_mode="tilt",
                    flip_tilt_deg=tilt_deg,
                    staging_pad_height_m=pad_h,
                    staging_pad_overhang_clear=overhang,
                    push_over_standing=False,
                    settle_s=0.0,
                )
                fb_fik._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb_fik.h_c_m])

                def _fake_go_home_staging(_cell, *, pose="home", **_kw):
                    self.assertEqual(pose, "staging_above")
                    cell_fik.q = q_staging_real.copy()
                    cell_fik.tcp = None
                    cell_fik.at_staging = True
                    return {"final_deg": np.degrees(q_staging_real).tolist()}

                with mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home_staging):
                    res_fik = fb_fik.run_stage2(
                        "flip blue", RouteDecision.FLIP, threading.Event(), expected_color="blue"
                    )
                self.assertTrue(res_fik.ok, res_fik.reason)
                # All 4 flip waypoints fell back cleanly to segmented IK move_j!
                # On flush pads, TCP targets pad centre (0.561, 0.343); on raised overhang pads, TCP shifts outward so
                # the pink fingertips stay >= 3.5 cm inside the platform while 2F-140 body clears the vertical side wall!
                self.assertEqual(len(cell_fik.flip_move_l_poses), 4)
                if pad_h > 0.02 and overhang:
                    R_rel_chk = quat_xyzw_to_rotmat(*cell_fik.flip_move_l_poses[1][3:7])
                    tips_rel = np.asarray(cell_fik.flip_move_l_poses[1][:3], dtype=float) + R_rel_chk @ np.array(
                        [0.0, 0.0, FINGERTIP_BELOW_TCP_M]
                    )
                    self.assertIsNotNone(fb_fik.staging_platform)
                    self.assertLessEqual(
                        fb_fik.staging_platform.footprint_distance_m(float(tips_rel[0]), float(tips_rel[1])), -0.034
                    )
                    # Final restore_vertical returns cleanly over pad centre (0.561, 0.343)
                    self.assertAlmostEqual(cell_fik.flip_move_l_poses[3][0], 0.561, places=3)
                    self.assertAlmostEqual(cell_fik.flip_move_l_poses[3][1], 0.343, places=3)
                else:
                    for fp in cell_fik.flip_move_l_poses:
                        self.assertAlmostEqual(fp[0], 0.561, places=3)
                        self.assertAlmostEqual(fp[1], 0.343, places=3)
                # Tilted release orientation points AWAY from blue reject box (0.5433, 0.5781) with horizontal jaws
                # (within staging_above's 0.8 deg hand-taught verticality: |R_rel[2,0]| <= 0.02)!
                R_rel = quat_xyzw_to_rotmat(*cell_fik.flip_move_l_poses[1][3:7])
                self.assertLessEqual(abs(float(R_rel[2, 0])), 0.02)
                tz_xy = R_rel[:2, 2]
                dot_rej = float(np.dot(tz_xy / np.linalg.norm(tz_xy), v_to_rej))
                self.assertLessEqual(dot_rej, 0.25)
                self.assertGreaterEqual(len(cell_fik.flip_move_j_calls), 8)
                # Final TCP restored above staging_above height over pad centre with vertical orientation
                T_final = fk.fk(cell_fik.q)
                self.assertGreaterEqual(float(T_final[2, 3]), float(fk.fk(q_staging_real)[2, 3]) - 1e-3)
                self.assertLess(float(T_final[2, 2]), -0.98)
                # Every single move_j joint step kept wrist_2, wrist_3, cam2, body & tips clear of the table AND away from reject box!
                for q_step in cell_fik.flip_move_j_calls:
                    pts = fk.link_points(np.asarray(q_step, dtype=float))
                    self.assertGreaterEqual(
                        float(pts["wrist_2"][2]) - fk.ARM_LINK_RADIUS_M, fc.table_z_m + fk.ARM_FLOOR_MARGIN_M - 1e-3
                    )
                    self.assertGreaterEqual(
                        float(pts["wrist_3"][2]) - fk.ARM_LINK_RADIUS_M, fc.table_z_m + fk.ARM_FLOOR_MARGIN_M - 1e-3
                    )
                    self.assertGreaterEqual(
                        float(pts["camera"][2]) - fk.CAMERA_RADIUS_M, fc.table_z_m + fk.CAMERA_FLOOR_MARGIN_M - 1e-3
                    )
                    self.assertGreaterEqual(
                        float(pts["fingertips"][2]), fc.table_z_m + pad_h + fb_fik.min_floor_clearance_m - 1e-3
                    )
                    self.assertGreaterEqual(
                        float(np.linalg.norm(pts["wrist_2"][:2] - rej_xy)), 0.18
                    )

        # 3. Orchestrator calibrated check_grasp_width catches empty/double grasp DURING FLIP (does not count as flipped!)
        class _FlipWidthRunner(DryRunPolicyRunner):
            def __init__(self, widths: list[float]) -> None:
                super().__init__(step_delay_s=0.0)
                self.gripper_calib = gc
                self._widths = list(widths)
                self._i = 0

            def run_stage2(self, prompt, decision, stop_event, *, expected_color=None, from_staging=False) -> StageResult:
                w = self._widths[min(self._i, len(self._widths) - 1)]
                self._i += 1
                return StageResult(ok=True, reason="ok", min_gripper_width_m=w, last_gripper_width_m=0.0906)

        # Pick 0 (FLIP on closed blue) gets double-grasp 80 mm -> refused as missed grasp (flipped stays 0!);
        # Pick 1 (FLIP on closed blue) gets calibrated 69.2 mm -> passes; Pick 2 (KIT from staging on open) gets 69.2 mm -> passes!
        runner_fw = _FlipWidthRunner([0.0800, 0.0692, 0.0692])
        orch_fw = KittingOrchestrator(
            runner=runner_fw,
            fallback_runner=runner_fw,
            inspector=MockInspector(
                script=[
                    InspectionVerdict("blue", True, 0.96, face="closed"),
                    InspectionVerdict("blue", True, 0.96, face="closed"),
                    InspectionVerdict("blue", True, 0.95, face="open"),
                ],
                delay_s=0.0,
            ),
            instruction="1 blue, 2 black, 2 beige",
            max_cycles=2,
            inspect_log_dir=None,
            flip_mode="tilt",
        )
        orch_fw.start()
        orch_fw.wait(timeout=3.0)
        snap_fw = orch_fw.snapshot()
        self.assertEqual(snap_fw["kit"]["placed"]["blue"], 1)
        self.assertEqual(snap_fw["kit"]["flipped"], 1)
        self.assertEqual(snap_fw["kit"]["missed_grasps"], 1)
        self.assertFalse(snap_fw["kit"]["history"][0]["grasp_ok"])
        self.assertIn("double", snap_fw["kit"]["history"][0]["grasp_note"])
        self.assertTrue(snap_fw["kit"]["history"][1]["grasp_ok"])
        self.assertIn("single_flat", snap_fw["kit"]["history"][1]["grasp_note"])


class TestRaisedStagingPlatformFlipPlan(unittest.TestCase):
    """Comprehensive tests for Stanley's H=22-24 cm raised-platform Flip Plan (#78 + #80)."""

    _ROOT = Path(__file__).resolve().parents[1]

    def _real_configs(self):
        fc = FloorConfig.load(self._ROOT / "config" / "floor.json")
        gc = GripperCalibration.load(self._ROOT / "config" / "gripper.json")
        poses = json.loads((self._ROOT / "config" / "poses.json").read_text(encoding="utf-8"))
        return fc, gc, poses

    def _resaved_staging_40(self, poses: dict, fc: FloorConfig, xy: tuple[float, float] = (0.561, 0.343)):
        from forgis import fk, ik_move
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        q_old = np.radians(poses["staging_above"]["joints_deg"])
        R_old = fk.fk(q_old)[:3, :3]
        q_vert = rotmat_to_quat_xyzw(R_old)
        pl = ik_move.plan_segmented_ik_path(
            q_old,
            [float(xy[0]), float(xy[1]), 0.40, *q_vert],
            floor=fc.to_fk_floor_dict(),
            min_fingertip_floor_m=0.005,
            workspace_x_m=(-0.75, 0.90),
        )
        q40 = np.asarray(pl.joint_waypoints[-1], dtype=float)
        T40 = fk.fk(q40)
        tcp40 = list(T40[:3, 3]) + rotmat_to_quat_xyzw(T40[:3, :3])
        return q40, tcp40

    def test_floor_json_staging_platform_parsing_kwarg_override_and_corrupt_refusal(self) -> None:
        fc_real, gc_real, _ = self._real_configs()
        with tempfile.TemporaryDirectory() as td:
            raw = json.loads((self._ROOT / "config" / "floor.json").read_text(encoding="utf-8"))
            raw["staging_platform"] = {
                "height_m": 0.23,
                "center_xy_m": [0.561, 0.343],
                "far_edge_m": 0.08,
                "near_extent_m": 0.14,
                "half_width_m": 0.12,
                "overhang_clear": True,
                "flip_tilt_deg": 115.0,
                "measured": "2026-12-12 20:40:00 UTC",
            }
            p_ok = Path(td) / "floor_plat.json"
            p_ok.write_text(json.dumps(raw), encoding="utf-8")

            fc_plat = FloorConfig.load(p_ok)
            self.assertIsNotNone(fc_plat.staging_platform)
            assert fc_plat.staging_platform is not None
            self.assertTrue(fc_plat.staging_platform.is_raised)
            self.assertAlmostEqual(fc_plat.staging_platform.height_m, 0.23, places=6)
            self.assertEqual(fc_plat.staging_platform.center_xy_m, (0.561, 0.343))
            self.assertTrue(fc_plat.staging_platform.overhang_clear)

            # Runner inherits staging_platform from floor.json cleanly
            r_cfg = FallbackPolicyRunner(cell=None, floor=fc_plat, gripper_calib=gc_real, dry_run_motions=True)
            self.assertAlmostEqual(r_cfg.staging_pad_height_m, 0.23, places=6)
            self.assertTrue(r_cfg.pad_overhang_clear)
            self.assertTrue(r_cfg.staging_pad_overhang_clear)
            self.assertEqual(r_cfg.staging_pad_xy, (0.561, 0.343))
            self.assertEqual(r_cfg.flip_tilt_deg, 115.0)

            # Explicit kwargs override floor.json cleanly (including pad_overhang_clear alias)
            r_ovr = FallbackPolicyRunner(
                cell=None,
                floor=fc_plat,
                gripper_calib=gc_real,
                dry_run_motions=True,
                staging_pad_height_m=0.24,
                pad_overhang_clear=False,
                flip_tilt_deg=110.0,
                staging_pad_xy=(0.55, 0.35),
            )
            self.assertAlmostEqual(r_ovr.staging_pad_height_m, 0.24, places=6)
            self.assertFalse(r_ovr.pad_overhang_clear)
            self.assertFalse(r_ovr.staging_pad_overhang_clear)
            self.assertEqual(r_ovr.flip_tilt_deg, 110.0)
            self.assertEqual(r_ovr.staging_pad_xy, (0.55, 0.35))

            # Conflicting alias kwargs raise ValueError
            with self.assertRaises(ValueError):
                FallbackPolicyRunner(
                    cell=None,
                    floor=fc_real,
                    gripper_calib=gc_real,
                    pad_overhang_clear=True,
                    staging_pad_overhang_clear=False,
                )

            # Corrupt staging_platform fields mark floor.source = "corrupt:..." and refuse live calibration!
            for bad_sp in (
                "not_a_dict",
                {"height_m": -0.05},
                {"height_m": float("nan")},
                {"height_m": 0.24, "overhang_clear": "yes"},
                {"height_m": 0.24, "flip_tilt_deg": 140.0},
                {"height_m": 0.24, "far_edge_m": 0.0},
            ):
                bad_raw = dict(raw)
                bad_raw["staging_platform"] = bad_sp
                p_bad = Path(td) / "floor_bad.json"
                p_bad.write_text(json.dumps(bad_raw, allow_nan=True), encoding="utf-8")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    fc_bad = FloorConfig.load(p_bad)
                self.assertTrue(fc_bad.source.startswith("corrupt:"), f"expected corrupt for {bad_sp!r}")
                r_bad = FallbackPolicyRunner(cell=None, floor=fc_bad, gripper_calib=gc_real, dry_run_motions=False)
                self.assertIsNotNone(r_bad._require_live_calibration())

        # Live fail-closed refusal when raised-platform overhang tilt flip / re-grasp is requested without calibrated height
        r_uncal = FallbackPolicyRunner(
            cell=None,
            floor=fc_real,
            gripper_calib=gc_real,
            dry_run_motions=False,
            flip_mode="tilt",
            pad_overhang_clear=True,
        )
        res_flip = r_uncal.run_stage2("flip blue", RouteDecision.FLIP, threading.Event(), expected_color="blue")
        self.assertFalse(res_flip.ok)
        self.assertEqual(res_flip.error_kind, "uncalibrated")
        self.assertIn("staging_platform", res_flip.reason)
        res_repick = r_uncal.pick_from_staging_and_place(RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertFalse(res_repick.ok)
        self.assertEqual(res_repick.error_kind, "uncalibrated")

    def test_raised_platform_heights_refuse_old_staging_above_and_use_pad_top_everywhere(self) -> None:
        from forgis import fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        q_old = np.radians(poses["staging_above"]["joints_deg"])
        T_old = fk.fk(q_old)
        tcp_old = list(T_old[:3, 3]) + rotmat_to_quat_xyzw(T_old[:3, :3])

        for H in (0.22, 0.24):
            with self.subTest(H=H):
                r = FallbackPolicyRunner(
                    cell=None,
                    floor=fc,
                    gripper_calib=gc,
                    flip_mode="tilt",
                    staging_pad_height_m=H,
                    pad_overhang_clear=True,
                    staging_pad_xy=(0.561, 0.343),
                    flip_tilt_deg=115.0,
                )
                pad_top = fc.table_z_m + H

                # 1. Transit z clears pad_top + FINGERTIP_BELOW_TCP_M + 0.08 (and >= +0.10) within workspace ceiling
                tr_z = r._effective_transit_z_m()
                self.assertGreaterEqual(tr_z, pad_top + FINGERTIP_BELOW_TCP_M + 0.08)
                self.assertLessEqual(tr_z, r.workspace.z_max - 0.02 + 1e-9)

                # 2. floor_under_m, safe_grasp_z_m, safe_release_z_m, hover_xyz ALL use pad_top_z over the platform!
                #    With calibrated gripper width_map, safe_grasp_z_m targets +2.5 mm mid-block contact above pad_top,
                #    >= +5.0 mm open tips at preopen, and >= +1.0 mm tips at close-stop!
                self.assertAlmostEqual(r.floor_under_m(0.561, 0.343), pad_top, places=5)
                gz_pad = r.safe_grasp_z_m(0.561, 0.343, color="blue")
                self.assertAlmostEqual(
                    gz_pad - FINGERTIP_BELOW_TCP_M + gc.delta_m(r.grasp_width_mm_for_color("blue")),
                    pad_top + 0.0025,
                    places=4,
                )
                self.assertGreaterEqual(
                    gz_pad - FINGERTIP_BELOW_TCP_M + gc.delta_m(r.preopen_actual_mm("blue")),
                    pad_top + r.min_floor_clearance_m - 1e-6,
                )
                self.assertGreaterEqual(
                    gz_pad - FINGERTIP_BELOW_TCP_M + gc.delta_m(r.close_stop_actual_mm("blue")),
                    pad_top - 0.0010,
                )
                self.assertGreaterEqual(
                    r.safe_release_z_m(0.561, 0.343, RouteDecision.KIT) - FINGERTIP_BELOW_TCP_M,
                    pad_top + r.release_tips_above_table_m - 1e-9,
                )
                # Even if a caller accidentally passes raw bin/table z inside hit[2], hover_xyz clamps to pad_top!
                h_pad = r.hover_xyz([0.561, 0.343, fc.bin_floor_z_m], tcp_old)
                self.assertGreaterEqual(h_pad[2], pad_top + r.inspect_height_m - 1e-6)
                # Outside platform (source_bin & kit_above) still use bin floor / table!
                cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
                cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
                self.assertAlmostEqual(r.floor_under_m(cx, cy), fc.z_at(cx, cy), places=5)
                self.assertLess(r.safe_grasp_z_m(cx, cy), 0.05)

                # 3. Old staging_above (z=0.3136 m) is REFUSED fail-closed by BOTH plan_tilt_release_flip /
                #    tilt_release_on_staging_pad AND live run_stage2(FLIP) BEFORE picking any block!
                with self.assertRaisesRegex(ValueError, "re-save staging_above at TCP z ~0.40 m"):
                    r.tilt_release_on_staging_pad(tcp_old, q_start=q_old, require_fk=True)
                res_preflight = r.run_stage2("flip blue", RouteDecision.FLIP, threading.Event(), expected_color="blue")
                self.assertFalse(res_preflight.ok)
                self.assertEqual(res_preflight.error_kind, "unsafe_pose")
                self.assertIn("~0.40 m", res_preflight.reason)

    def test_3d_platform_keepout_refuses_collisions_and_clears_all_10_real_transits(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        q40, tcp40 = self._resaved_staging_40(poses, fc, xy=(0.561, 0.343))
        r24 = FallbackPolicyRunner(
            cell=None,
            floor=fc,
            gripper_calib=gc,
            staging_pad_height_m=0.24,
            pad_overhang_clear=True,
            staging_pad_xy=(0.561, 0.343),
            flip_tilt_deg=115.0,
            dry_run_motions=True,
        )

        # 1. ALL 10 real pairwise transits clear the 3D platform keep-out box with >= +70 mm clearance!
        pose_map = {
            "home": np.radians(poses["home"]["joints_deg"]),
            "source_above": np.radians(poses["source_above"]["joints_deg"]),
            "kit_above": np.radians(poses["kit_above"]["joints_deg"]),
            "reject_above": np.radians(poses["reject_above"]["joints_deg"]),
            "staging_above@0.40": q40,
        }
        names = list(pose_map.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ok, clr, msg = r24.check_platform_transit_clear_joints(pose_map[names[i]], pose_map[names[j]])
                self.assertTrue(ok, f"{names[i]} <-> {names[j]} failed: {msg}")
                self.assertGreaterEqual(clr, 0.070, f"{names[i]} <-> {names[j]} tight clr={clr:.4f}")

        # 2. _safe_move_l refuses a sideways move crossing straight through the raised platform at z=0.18 m!
        class _StaticCell:
            def __init__(self, tcp: list[float], q: np.ndarray | None = None) -> None:
                self._tcp = list(tcp)
                self._q = q

            def state(self) -> dict:
                st = {"mode": "ready", "tcp_pose": list(self._tcp), "moving": False}
                if self._q is not None:
                    st["position"] = self._q.tolist()
                return st

        quat_down = list(tcp40[3:7])
        r24_cross = FallbackPolicyRunner(
            cell=_StaticCell([0.40, 0.343, 0.18, *quat_down]),
            floor=fc,
            gripper_calib=gc,
            staging_pad_height_m=0.24,
            pad_overhang_clear=True,
            staging_pad_xy=(0.561, 0.343),
            dry_run_motions=True,
        )
        with self.assertRaisesRegex(ValueError, "staging platform keep-out refused"):
            r24_cross._safe_move_l([0.70, 0.343, 0.18], quat_down, threading.Event(), check_walls=False)

        # 3. _move_pose refuses moving to a synthetic bad pose that intersects the raised platform box!
        from forgis import ik_move

        bad_pl = ik_move.plan_segmented_ik_path(
            q40,
            [0.561, 0.343, 0.18, *quat_down],
            floor=fc.to_fk_floor_dict(),
            min_fingertip_floor_m=0.005,
            workspace_x_m=(-0.75, 0.90),
        )
        q_bad = np.asarray(bad_pl.joint_waypoints[-1], dtype=float)
        r24_live = FallbackPolicyRunner(
            cell=_StaticCell(tcp40, q=q40),
            floor=fc,
            gripper_calib=gc,
            staging_pad_height_m=0.24,
            pad_overhang_clear=True,
            staging_pad_xy=(0.561, 0.343),
            dry_run_motions=False,
        )
        with mock.patch.object(cellmod, "load_pose", return_value=np.degrees(q_bad).tolist()):
            with self.assertRaisesRegex(ValueError, "staging platform keep-out refused"):
                r24_live._move_pose("bad_low_pad_pose")

        # 4. lift_straight_up refuses if the arm is somehow embedded inside the platform keep-out laterally
        r24_lift = FallbackPolicyRunner(
            cell=_StaticCell([0.561, 0.343, 0.18, *quat_down]),
            floor=fc,
            gripper_calib=gc,
            staging_pad_height_m=0.24,
            pad_overhang_clear=True,
            staging_pad_xy=(0.561, 0.343),
            dry_run_motions=False,
        )
        with self.assertRaisesRegex(ValueError, "staging platform keep-out refused"):
            r24_lift.lift_straight_up(0.25)

    def test_real_ur12e_raised_platform_115deg_flip_clearances_and_wide_wall_refusal(self) -> None:
        fc, gc, poses = self._real_configs()
        q40_pad, tcp40_pad = self._resaved_staging_40(poses, fc, xy=(0.561, 0.343))
        q40_old, tcp40_old = self._resaved_staging_40(poses, fc, xy=(0.5389, 0.3398))

        for H, min_expected_wall_mm in ((0.22, 15.0), (0.24, 8.0)):
            for start_name, q40, tcp40 in (("pad_xy", q40_pad, tcp40_pad), ("old_xy", q40_old, tcp40_old)):
                with self.subTest(H=H, start=start_name):
                    r = FallbackPolicyRunner(
                        cell=None,
                        floor=fc,
                        gripper_calib=gc,
                        staging_pad_height_m=H,
                        pad_overhang_clear=True,
                        staging_pad_xy=(0.561, 0.343),
                        flip_tilt_deg=115.0,
                    )
                    wps = r.plan_tilt_release_flip(tcp40, q_start=q40, require_fk=True)
                    self.assertEqual([w.name for w in wps], ["tilt_above_pad", "release_tilted", "retreat_tilted", "restore_vertical"])
                    info = r._last_flip_plan_info
                    self.assertGreaterEqual(info["min_wall_clearance_m"] * 1000.0, min_expected_wall_mm)
                    self.assertGreaterEqual(info["min_reject_clearance_m"], 0.18)
                    self.assertGreaterEqual(info["min_table_clearance_m"], 0.045)
                    self.assertGreaterEqual(info["min_pad_clearance_m"], 0.005)
                    self.assertLessEqual(info["wrist_1_max_deg"], -1.0 + 1e-6)
                    self.assertLessEqual(info["wrist_3_from_home_deg"], 60.0)
                    # Release fingertips sit safely inside platform top (>= 3.5 cm from edge)
                    assert r.staging_platform is not None
                    self.assertLessEqual(
                        r.staging_platform.footprint_distance_m(wps[1].tips_xyz[0], wps[1].tips_xyz[1]), -0.034
                    )
                    # Final restore_vertical returns to >= 0.40 m vertical over pad centre
                    self.assertGreaterEqual(wps[3].xyz[2], 0.399)
                    self.assertAlmostEqual(wps[3].xyz[0], 0.561, places=3)
                    self.assertAlmostEqual(wps[3].xyz[1], 0.343, places=3)

        # Oversized far_edge_m=0.25 m (gripper_body would clip the vertical platform wall!) MUST fail closed!
        r_wide_wall = FallbackPolicyRunner(
            cell=None,
            floor=fc,
            gripper_calib=gc,
            staging_pad_height_m=0.24,
            pad_overhang_clear=True,
            staging_pad_xy=(0.561, 0.343),
            staging_pad_far_edge_m=0.25,
            flip_tilt_deg=115.0,
        )
        with self.assertRaisesRegex(ValueError, "side wall|no IK/FK-safe"):
            r_wide_wall.plan_tilt_release_flip(tcp40_pad, q_start=q40_pad, require_fk=True)

    def test_post_flip_hover_reachability_platform_top_resurvey_and_repick(self) -> None:
        from forgis import cell as cellmod, fk, ik_move
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        q40_pad, tcp40_pad = self._resaved_staging_40(poses, fc, xy=(0.561, 0.343))
        q_vert = list(tcp40_pad[3:7])
        home_w3_deg = float(poses["home"]["joints_deg"][5])

        # 1. Verify post-flip hover IK/FK reachability & wrist_3 margin for BOTH H=0.22 m & H=0.24 m
        #    (at exact ~26 cm cam2-to-block staging_hover_xyz AND at high TCP z=0.50 m / 0.52 m)
        for H in (0.22, 0.24):
            r = FallbackPolicyRunner(
                cell=None,
                floor=fc,
                gripper_calib=gc,
                staging_pad_height_m=H,
                pad_overhang_clear=True,
                staging_pad_xy=(0.561, 0.343),
                flip_tilt_deg=115.0,
            )
            hxyz = r.staging_hover_xyz(tcp40_pad)
            pad_top = r.staging_pad_z_m()
            for hz in (hxyz[2], 0.50, 0.52):
                pl = ik_move.plan_segmented_ik_path(
                    q40_pad,
                    [hxyz[0], hxyz[1], hz, *q_vert],
                    floor=fc.to_fk_floor_dict(),
                    min_fingertip_floor_m=0.005,
                    workspace_x_m=(-0.75, 0.90),
                )
                qf = np.asarray(pl.joint_waypoints[-1], dtype=float)
                pts = fk.link_points(qf)
                self.assertLessEqual(abs(math.degrees(float(qf[5])) - home_w3_deg), 45.0)
                ok_p, clr_p, _ = r.check_platform_transit_clear_joints(q40_pad, pl.sampled_joints)
                self.assertTrue(ok_p)
                self.assertGreaterEqual(clr_p, 0.080)
                if abs(hz - hxyz[2]) < 1e-6:
                    # cam2 sits ~30.5 cm above pad_top (~26-28 cm above block, matching Stage-1 tau calibration!)
                    cam_above_pad = float(pts["camera"][2]) - pad_top
                    self.assertAlmostEqual(cam_above_pad, 0.305, delta=0.010)

        # 2. Synthesize a cam2 image with:
        #    - Target blue block tumbled 11 cm toward base on the platform top plane z = pad_top_z (H=0.24 m)
        #    - Distractor blue block sitting OUTSIDE the platform footprint (toward reject box)
        #    Verify prepare_post_flip_inspection + pick_from_staging_and_place deprojects onto z = pad_top_z,
        #    ignores the distractor, re-centres hover, grasps at pad_top_z + 0.037 m (NEVER bin floor!), and places!
        r24_cal = FallbackPolicyRunner(
            cell=None,
            floor=fc,
            gripper_calib=gc,
            staging_pad_height_m=0.24,
            pad_overhang_clear=True,
            staging_pad_xy=(0.561, 0.343),
            flip_tilt_deg=115.0,
        )
        pad_top = r24_cal.staging_pad_z_m()
        assert r24_cal.staging_platform is not None
        (ux, uy), (lx, ly) = r24_cal.staging_platform.axes_xy()
        tumbled_xy = (0.561 - 0.11 * ux, 0.343 - 0.11 * uy)  # 11 cm toward base on platform top!
        distractor_xy = (0.561 + 0.22 * lx, 0.343 + 0.22 * ly)  # outside platform footprint (near reject box)!

        calib = r24_cal.calib
        img_w, img_h = 1024, 768

        def _render_cam2_for_tcp(tcp_pose: list[float], *, empty: bool = False) -> bytes:
            canvas = np.full((img_h, img_w, 3), 245, dtype=np.uint8)
            if not empty:
                R_tcp = quat_xyzw_to_rotmat(*tcp_pose[3:7])
                base_T_tcp = np.eye(4)
                base_T_tcp[:3, :3] = R_tcp
                base_T_tcp[:3, 3] = tcp_pose[:3]
                cam_T_base = np.linalg.inv(base_T_tcp @ calib.tcp_T_camera)
                K_sc = calib.scaled_K(img_w, img_h)
                for bxy, bz in ((tumbled_xy, pad_top + r24_cal.h_c_m), (distractor_xy, pad_top + r24_cal.h_c_m)):
                    p_cam = cam_T_base @ np.array([bxy[0], bxy[1], bz, 1.0])
                    if p_cam[2] > 0.05:
                        pts_proj, _ = cv2.fisheye.projectPoints(
                            np.array([[[p_cam[0], p_cam[1], p_cam[2]]]], dtype=np.float64),
                            np.zeros(3),
                            np.zeros(3),
                            K_sc,
                            calib.D,
                        )
                        u, v = int(round(float(pts_proj[0, 0, 0]))), int(round(float(pts_proj[0, 0, 1])))
                        if 30 <= u < img_w - 30 and 30 <= v < img_h - 30:
                            cv2.rectangle(canvas, (u - 22, v - 16), (u + 22, v + 16), (220, 70, 20), -1)  # BGR blue
            ok_enc, enc = cv2.imencode(".jpg", canvas)
            assert ok_enc
            return enc.tobytes()

        class _StagingSurveyCell:
            def __init__(self, start_tcp: list[float], *, empty: bool = False) -> None:
                self.tcp = list(start_tcp)
                self.width = gc.open_width_m
                self.empty = empty
                self.move_l_targets: list[list[float]] = []

            def state(self) -> dict:
                return {"mode": "ready", "tcp_pose": list(self.tcp), "moving": False}

            def image(self, cam: str) -> bytes:
                if self.width < gc.open_width_m - 0.01:
                    return _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
                raw = _render_cam2_for_tcp(self.tcp, empty=self.empty)
                # Add realistic wide-open pink tips at bottom so post-release empty-jaw check sees open tips cleanly!
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                ih_s, iw_s = img.shape[:2]
                cv2.rectangle(img, (int(0.25 * iw_s), int(0.55 * ih_s)), (int(0.375 * iw_s), int(0.69 * ih_s)), (170, 90, 235), -1)
                cv2.rectangle(img, (int(0.625 * iw_s), int(0.55 * ih_s)), (int(0.75 * iw_s), int(0.69 * ih_s)), (170, 90, 235), -1)
                return cv2.imencode(".jpg", img)[1].tobytes()

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = [float(v) for v in pose]
                self.move_l_targets.append(list(self.tcp))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.width = 0.0692 if width < gc.command_m_for_actual_mm(50.0) else float(width)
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

        cell_ok = _StagingSurveyCell(tcp40_pad, empty=False)
        fb_ok = FallbackPolicyRunner(
            cell=cell_ok,
            estop_cell=cell_ok,
            floor=fc,
            gripper_calib=gc,
            staging_pad_height_m=0.24,
            pad_overhang_clear=True,
            staging_pad_xy=(0.561, 0.343),
            flip_tilt_deg=115.0,
            settle_s=0.0,
        )
        prep = fb_ok.prepare_post_flip_inspection(threading.Event(), expected_color="blue")
        self.assertTrue(prep["moved"])
        self.assertIsNotNone(prep["target_xyz"])
        # Deprojected onto platform top plane z = pad_top + h_c_m at tumbled XY (~11 cm toward base), NOT distractor!
        self.assertAlmostEqual(prep["target_xyz"][0], tumbled_xy[0], delta=0.015)
        self.assertAlmostEqual(prep["target_xyz"][1], tumbled_xy[1], delta=0.015)
        self.assertAlmostEqual(prep["target_xyz"][2], pad_top + fb_ok.h_c_m, places=5)

        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        T_kit = fk.fk(q_kit)
        kit_tcp = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])

        def _fake_go_home_kit(_cell, *, pose="home", **_kw):
            cell_ok.tcp = list(kit_tcp)
            return {"final_deg": poses["kit_above"]["joints_deg"]}

        with mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home_kit):
            res_repick = fb_ok.pick_from_staging_and_place(RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertTrue(res_repick.ok, res_repick.reason)
        # Grasp descent over tumbled block used calibrated mid-block safe_staging_grasp_z_m over pad_top (NEVER bin floor!)
        grasp_moves = [
            p for p in cell_ok.move_l_targets
            if math.hypot(p[0] - tumbled_xy[0], p[1] - tumbled_xy[1]) < 0.02
        ]
        self.assertGreaterEqual(len(grasp_moves), 2)
        min_grasp_z = min(p[2] for p in grasp_moves)
        self.assertAlmostEqual(min_grasp_z, fb_ok.safe_staging_grasp_z_m(*tumbled_xy, color="blue"), places=4)
        self.assertGreaterEqual(
            min_grasp_z - FINGERTIP_BELOW_TCP_M + gc.delta_m(fb_ok.preopen_actual_mm("blue")),
            pad_top + fb_ok.min_floor_clearance_m - 1e-4,
        )
        self.assertLess(min_grasp_z, pad_top + 0.040)

        # 3. Live raised platform with EMPTY cam2 frame fails closed (error_kind='no_target', never slams into empty pad!)
        #    — EVEN when a stale _staging_target_xyz remains from flip #1 before a retry flip!
        cell_empty = _StagingSurveyCell(tcp40_pad, empty=True)
        fb_empty = FallbackPolicyRunner(
            cell=cell_empty,
            estop_cell=cell_empty,
            floor=fc,
            gripper_calib=gc,
            staging_pad_height_m=0.24,
            pad_overhang_clear=True,
            staging_pad_xy=(0.561, 0.343),
            flip_tilt_deg=115.0,
            settle_s=0.0,
        )
        fb_empty._staging_target_xyz = np.array([tumbled_xy[0], tumbled_xy[1], pad_top + fb_empty.h_c_m])
        prep_empty = fb_empty.prepare_post_flip_inspection(threading.Event(), expected_color="blue")
        self.assertIsNone(prep_empty["target_xyz"])
        self.assertIsNone(fb_empty._staging_target_xyz)
        # Even if caller skips prepare_post_flip_inspection and stale target lingers, live empty cam2 frame STILL fails closed!
        fb_empty._staging_target_xyz = np.array([tumbled_xy[0], tumbled_xy[1], pad_top + fb_empty.h_c_m])
        with mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home_kit):
            res_empty = fb_empty.pick_from_staging_and_place(RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertFalse(res_empty.ok)
        self.assertEqual(res_empty.error_kind, "no_target")

        # 4. Orchestrator calls prepare_post_flip_inspection() right before post-flip hold_and_inspect(),
        #    AND Soft Stop raised inside prepare_post_flip_inspection enters Stage.STOPPED cleanly (no E-STOP latch)!
        prep_calls: list[str | None] = []

        class _PrepTrackingRunner(DryRunPolicyRunner):
            def prepare_post_flip_inspection(self, stop_event, expected_color=None, **_kw):
                prep_calls.append(expected_color)
                return {"moved": True, "target_xyz": [0.561, 0.343, 0.22]}

        r_track = _PrepTrackingRunner(step_delay_s=0.0)
        orch = KittingOrchestrator(
            runner=r_track,
            fallback_runner=r_track,
            inspector=MockInspector(
                script=[
                    InspectionVerdict("blue", True, 0.96, face="closed"),
                    InspectionVerdict("blue", True, 0.96, face="open"),
                ],
                delay_s=0.0,
            ),
            instruction="1 blue, 2 black, 2 beige",
            max_cycles=1,
            inspect_log_dir=None,
            flip_mode="tilt",
        )
        orch.start()
        orch.wait(timeout=3.0)
        self.assertEqual(prep_calls, ["blue"])

        class _SoftStopInPrepRunner(DryRunPolicyRunner):
            def __init__(self) -> None:
                super().__init__(step_delay_s=0.0)
                self.estop_calls = 0

            def emergency_stop(self) -> str:
                self.estop_calls += 1
                return super().emergency_stop()

            def prepare_post_flip_inspection(self, stop_event, expected_color=None, **_kw):
                stop_event.set()
                raise RuntimeError("stopped by operator")

        r_stop = _SoftStopInPrepRunner()
        orch_stop = KittingOrchestrator(
            runner=r_stop,
            fallback_runner=r_stop,
            inspector=MockInspector(
                script=[InspectionVerdict("blue", True, 0.96, face="closed")],
                delay_s=0.0,
            ),
            instruction="1 blue, 2 black, 2 beige",
            max_cycles=1,
            inspect_log_dir=None,
            flip_mode="tilt",
        )
        orch_stop.start()
        orch_stop.wait(timeout=3.0)
        snap_stop = orch_stop.snapshot()
        self.assertEqual(snap_stop["stage"], "stopped")
        self.assertFalse(snap_stop["estopped"])
        self.assertEqual(r_stop.estop_calls, 0)

    def test_operator_ui_raised_platform_cli_flags(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("operator_ui_cli_test", self._ROOT / "scripts" / "operator_ui.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        ap = mod._build_arg_parser()
        # Omitted flags default to flip_mode='rim', rim_wall='near', and None for staging_platform overrides
        args_default = ap.parse_args(["--dry-run"])
        self.assertEqual(
            mod._fallback_platform_kwargs(args_default),
            {
                "flip_mode": "rim",
                "rim_wall": "near",
                "staging_pad_height_m": None,
                "pad_overhang_clear": None,
                "flip_tilt_deg": None,
                "staging_pad_xy": None,
            },
        )
        # Explicit Stanley raised-platform Flip Plan CLI flags + --flip-mode tilt
        args_raised = ap.parse_args(
            [
                "--live",
                "--flip-mode", "tilt",
                "--staging-pad-height-m", "0.24",
                "--pad-overhang-clear",
                "--flip-tilt-deg", "115",
                "--staging-pad-xy", "0.561", "0.343",
            ]
        )
        self.assertEqual(
            mod._fallback_platform_kwargs(args_raised),
            {
                "flip_mode": "tilt",
                "rim_wall": "near",
                "staging_pad_height_m": 0.24,
                "pad_overhang_clear": True,
                "flip_tilt_deg": 115.0,
                "staging_pad_xy": (0.561, 0.343),
            },
        )
        # --no-pad-overhang-clear explicitly overrides floor.json to False
        args_no_ov = ap.parse_args(["--dry-run", "--no-pad-overhang-clear"])
        self.assertIs(mod._fallback_platform_kwargs(args_no_ov)["pad_overhang_clear"], False)

    def test_flat_orange_pad_default_90deg_real_configs_hover_and_resurvey(self) -> None:
        """Stanley's 22:40 CET default: flat orange pad (H=0.0, pad_overhang_clear=False, flip_tilt_deg=90.0)
        passes real config/floor.json (no staging_platform block) & real staging_above (z=0.3136 m), executes
        4-segment 90 deg IK/FK flip (~9.2 cm tips above pad), hovers at ~26 cm cam-to-block, re-surveys & re-picks."""
        from forgis import cell as cellmod, fk, ik_move
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        self.assertIsNone(fc.staging_platform)
        home_w3_deg = float(poses["home"]["joints_deg"][5])
        q_stage = np.radians(poses["staging_above"]["joints_deg"])
        T_stage = fk.fk(q_stage)
        q_vert = rotmat_to_quat_xyzw(T_stage[:3, :3])
        tcp_stage = list(T_stage[:3, 3]) + q_vert

        # 1. Defaults match flat orange pad (H=0.0, pad_overhang_clear=False, flip_tilt_deg=105.0)
        #    and live calibration passes cleanly without staging_platform in config/floor.json!
        r_flat = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=False)
        self.assertEqual(r_flat.staging_pad_height_m, 0.0)
        self.assertFalse(r_flat.pad_overhang_clear)
        self.assertFalse(r_flat.staging_pad_overhang_clear)
        self.assertEqual(r_flat.flip_tilt_deg, 105.0)
        self.assertIsNone(r_flat._require_live_calibration())
        self.assertIsNone(r_flat._require_staging_platform_calibration())

        # 2. Real staging_above (z=0.3136 m) PASSES 4-segment 105 deg (default) AND 90 deg IK/FK flip (require_fk=True)
        wps = r_flat.plan_tilt_release_flip(tcp_stage, q_start=q_stage, require_fk=True)
        self.assertEqual([w.name for w in wps], ["tilt_above_pad", "release_tilted", "retreat_tilted", "restore_vertical"])
        info = r_flat._last_flip_plan_info
        self.assertAlmostEqual(wps[1].tips_above_pad_m, 0.1806, delta=0.010)
        self.assertGreaterEqual(info["min_table_clearance_m"], 0.024)
        self.assertGreaterEqual(info["min_reject_clearance_m"], 0.20)
        self.assertLessEqual(info["wrist_3_from_home_deg"], 150.0)

        wps_90 = r_flat.plan_tilt_release_flip(tcp_stage, flip_tilt_deg=90.0, q_start=q_stage, require_fk=True)
        self.assertAlmostEqual(wps_90[1].tips_above_pad_m, 0.0916, delta=0.008)
        self.assertGreaterEqual(r_flat._last_flip_plan_info["min_table_clearance_m"], 0.030)

        # 3. Post-flip flat-pad staging_hover_xyz puts cam2 ~30.5 cm above table (~26-28 cm cam-to-block,
        #    no bin-rim wall lift!) and is cleanly IK/FK reachable with |w3 - home| <= 35 deg
        hxyz = r_flat.staging_hover_xyz(tcp_stage)
        self.assertAlmostEqual(hxyz[2], fc.table_z_m + r_flat.h_c_m + r_flat.inspect_height_m, places=4)
        pl_h = ik_move.plan_segmented_ik_path(
            q_stage,
            [*hxyz, *q_vert],
            floor=fc.to_fk_floor_dict(),
            min_fingertip_floor_m=0.005,
            workspace_x_m=(-0.75, 0.90),
        )
        qf_h = np.asarray(pl_h.joint_waypoints[-1], dtype=float)
        pts_h = fk.link_points(qf_h)
        self.assertAlmostEqual(float(pts_h["camera"][2]) - fc.table_z_m, 0.305, delta=0.010)
        self.assertLessEqual(abs(math.degrees(float(qf_h[5])) - home_w3_deg), 35.0)

        # 4. Flat-pad prepare_post_flip_inspection + re-survey + pick_from_staging_and_place(KIT):
        #    finds a block tumbled 10 cm on the flat orange pad, ignores a distractor inside source_bin,
        #    re-centres cam2 over it, grasps at flat-pad safe_staging_grasp_z_m, and places in kit_above!
        tumbled_xy = (0.485, 0.310)  # ~8.3 cm tumbled toward base on flat orange pad
        assert fc.source_bin is not None
        bin_distractor_xy = (
            0.5 * (fc.source_bin.x_min + fc.source_bin.x_max),
            0.5 * (fc.source_bin.y_min + fc.source_bin.y_max),
        )
        calib = r_flat.calib
        img_w, img_h = 1024, 768

        def _render_flat_cam2(tcp_pose: list[float]) -> bytes:
            canvas = np.full((img_h, img_w, 3), 245, dtype=np.uint8)
            R_tcp = quat_xyzw_to_rotmat(*tcp_pose[3:7])
            base_T_tcp = np.eye(4)
            base_T_tcp[:3, :3] = R_tcp
            base_T_tcp[:3, 3] = tcp_pose[:3]
            cam_T_base = np.linalg.inv(base_T_tcp @ calib.tcp_T_camera)
            K_sc = calib.scaled_K(img_w, img_h)
            for bxy in (tumbled_xy, bin_distractor_xy):
                p_cam = cam_T_base @ np.array([bxy[0], bxy[1], fc.table_z_m + r_flat.h_c_m, 1.0])
                if p_cam[2] > 0.05:
                    pts_proj, _ = cv2.fisheye.projectPoints(
                        np.array([[[p_cam[0], p_cam[1], p_cam[2]]]], dtype=np.float64),
                        np.zeros(3),
                        np.zeros(3),
                        K_sc,
                        calib.D,
                    )
                    u, v = int(round(float(pts_proj[0, 0, 0]))), int(round(float(pts_proj[0, 0, 1])))
                    if 30 <= u < img_w - 30 and 30 <= v < img_h - 30:
                        cv2.rectangle(canvas, (u - 22, v - 16), (u + 22, v + 16), (220, 70, 20), -1)
            ok_enc, enc = cv2.imencode(".jpg", canvas)
            assert ok_enc
            return enc.tobytes()

        class _FlatPadCell:
            def __init__(self) -> None:
                self.tcp = list(tcp_stage)
                self.width = gc.open_width_m
                self.move_l_targets: list[list[float]] = []

            def state(self) -> dict:
                return {"mode": "ready", "tcp_pose": list(self.tcp), "moving": False}

            def image(self, cam: str) -> bytes:
                if self.width < gc.open_width_m - 0.01:
                    return _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
                raw = _render_flat_cam2(self.tcp)
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                ih_f, iw_f = img.shape[:2]
                cv2.rectangle(img, (int(0.25 * iw_f), int(0.55 * ih_f)), (int(0.375 * iw_f), int(0.69 * ih_f)), (170, 90, 235), -1)
                cv2.rectangle(img, (int(0.625 * iw_f), int(0.55 * ih_f)), (int(0.75 * iw_f), int(0.69 * ih_f)), (170, 90, 235), -1)
                return cv2.imencode(".jpg", img)[1].tobytes()

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = [float(v) for v in pose]
                self.move_l_targets.append(list(self.tcp))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.width = 0.0692 if width < gc.command_m_for_actual_mm(50.0) else float(width)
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

        cell_f = _FlatPadCell()
        fb_f = FallbackPolicyRunner(cell=cell_f, estop_cell=cell_f, floor=fc, gripper_calib=gc, settle_s=0.0)
        prep_f = fb_f.prepare_post_flip_inspection(threading.Event(), expected_color="blue")
        self.assertTrue(prep_f["moved"])
        self.assertIsNotNone(prep_f["target_xyz"])
        self.assertAlmostEqual(prep_f["target_xyz"][0], tumbled_xy[0], delta=0.015)
        self.assertAlmostEqual(prep_f["target_xyz"][1], tumbled_xy[1], delta=0.015)
        self.assertAlmostEqual(prep_f["target_xyz"][2], fc.table_z_m + fb_f.h_c_m, places=5)

        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        T_kit = fk.fk(q_kit)
        kit_tcp = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])

        def _fake_go_home_kit(_cell, *, pose="home", **_kw):
            cell_f.tcp = list(kit_tcp)
            return {"final_deg": poses["kit_above"]["joints_deg"]}

        with mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home_kit):
            res_f = fb_f.pick_from_staging_and_place(RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertTrue(res_f.ok, res_f.reason)
        grasp_moves = [
            p for p in cell_f.move_l_targets
            if math.hypot(p[0] - tumbled_xy[0], p[1] - tumbled_xy[1]) < 0.02
        ]
        self.assertGreaterEqual(len(grasp_moves), 2)
        min_gz = min(p[2] for p in grasp_moves)
        self.assertAlmostEqual(min_gz, fb_f.safe_staging_grasp_z_m(*tumbled_xy, color="blue"), places=4)

        # 5. Real UR12e IK/FK staging re-pick (`move_l` refused -> `move_l_with_ik_fallback` with calibrated
        #    `gripper_tip_rise_m` + `close_stop_command_m`) passes cleanly for BOTH RS PRO (blue) & WTN 4 (beige)!
        from forgis.cell import CellError

        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"
        for col, held_w in (("blue", 0.0692), ("beige", 0.0630)):
            with self.subTest(flat_staging_ik_repick=col):
                class _StagingIKRepickCell:
                    def __init__(self) -> None:
                        self.q = q_stage.copy()
                        self.width = gc.open_width_m
                        self.move_j_count = 0
                        self.gripper_cmds: list[float] = []

                    def state(self) -> dict:
                        T_cur = fk.fk(self.q)
                        return {
                            "mode": "ready",
                            "position": self.q.tolist(),
                            "tcp_pose": list(T_cur[:3, 3]) + rotmat_to_quat_xyzw(T_cur[:3, :3]),
                            "moving": False,
                        }

                    def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                        raise CellError(ur_refusal)

                    def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
                        self.q = np.asarray(joints, dtype=float).copy()
                        self.move_j_count += 1
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        self.gripper_cmds.append(float(width))
                        self.width = held_w if width < gc.command_m_for_actual_mm(50.0) else float(width)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        is_open = self.width >= gc.open_width_m - 0.01
                        return _synth_cam2_held_jpeg(col, held=(not is_open), open_jaws=is_open)

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c_ik = _StagingIKRepickCell()
                fb_ik = FallbackPolicyRunner(cell=c_ik, estop_cell=c_ik, floor=fc, gripper_calib=gc, settle_s=0.0)

                def _go_kit(_cell, *, pose="home", **_kw):
                    c_ik.q = q_kit.copy()
                    return {"final_deg": poses["kit_above"]["joints_deg"]}

                with mock.patch.object(cellmod, "go_home", side_effect=_go_kit):
                    res_ik = fb_ik.pick_from_staging_and_place(RouteDecision.KIT, threading.Event(), expected_color=col)
                self.assertTrue(res_ik.ok, res_ik.reason)
                self.assertGreaterEqual(c_ik.move_j_count, 5)
                self.assertAlmostEqual(c_ik.gripper_cmds[1], fb_ik.close_stop_command_m(col), places=6)
                ok_gr, note_gr = fb_ik.check_grasp_width(res_ik.min_gripper_width_m, color=col)
                self.assertTrue(ok_gr, note_gr)

    def test_standing_block_detection_push_over_and_reject_box_guard(self) -> None:
        """PR #47 / #112: standing-sliver classification, closed-tip push-over at 3 cm & <= 2 cm/s,
        north-bounce reject-box refusal, and automatic push-over inside run_stage2(FLIP)."""
        from forgis import cell as cellmod, fk, ik_move
        from forgis.fallback_pick import (
            MAX_PUSH_OVER_SPEED_M_S,
            STAGING_PAD_PUSH_HALF_M,
            classify_pad_drop_bgr,
            rotmat_to_quat_xyzw,
        )

        fc, gc, poses = self._real_configs()
        q_stage = np.radians(poses["staging_above"]["joints_deg"])
        T_stage = fk.fk(q_stage)
        tcp_stage = list(T_stage[:3, 3]) + rotmat_to_quat_xyzw(T_stage[:3, :3])

        r = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=False)
        wps = r.plan_tilt_release_flip(tcp_stage, q_start=q_stage, require_fk=True)

        # 1. Synthesize cam2 frames at staging_above: static empty pad (with a static blue ruler off-pad),
        #    standing sliver on pad, flat block on pad, and north-bounced sliver near reject box (y=0.488).
        calib = r.calib
        img_w, img_h = 1024, 768
        base_T_tcp = np.eye(4)
        base_T_tcp[:3, :3] = T_stage[:3, :3]
        base_T_tcp[:3, 3] = T_stage[:3, 3]
        cam_T_base = np.linalg.inv(base_T_tcp @ calib.tcp_T_camera)
        K_sc = calib.scaled_K(img_w, img_h)

        def _proj_uv(xy: tuple[float, float]) -> tuple[int, int]:
            p_cam = cam_T_base @ np.array([xy[0], xy[1], fc.table_z_m + 0.03, 1.0])
            pts, _ = cv2.fisheye.projectPoints(
                np.array([[[p_cam[0], p_cam[1], p_cam[2]]]], dtype=np.float64),
                np.zeros(3),
                np.zeros(3),
                K_sc,
                calib.D,
            )
            return int(round(float(pts[0, 0, 0]))), int(round(float(pts[0, 0, 1])))

        ref_bgr = np.full((img_h, img_w, 3), 245, dtype=np.uint8)
        # Static distractor blue ruler right on the pad edge — diff against ref_bgr must cancel it!
        ru, rv = _proj_uv((0.52, 0.31))
        cv2.rectangle(ref_bgr, (ru - 25, rv - 4), (ru + 25, rv + 4), (220, 70, 20), -1)

        # Standing sliver (~48x9 px -> aspect ~5.3:1, area ~430 px) at pad centre (0.561, 0.343)
        standing_bgr = ref_bgr.copy()
        su, sv = _proj_uv((0.561, 0.343))
        cv2.rectangle(standing_bgr, (su - 24, sv - 4), (su + 24, sv + 5), (220, 70, 20), -1)
        kind_s, xy_s, _ = classify_pad_drop_bgr(
            standing_bgr, calib, tcp_stage, fc.table_z_m, (0.561, 0.343), ref_bgr=ref_bgr, source_bin=fc.source_bin
        )
        self.assertEqual(kind_s, "standing")
        self.assertIsNotNone(xy_s)
        assert xy_s is not None
        self.assertAlmostEqual(xy_s[0], 0.561, delta=0.015)
        self.assertAlmostEqual(xy_s[1], 0.343, delta=0.015)

        # Flat block (~36x28 px -> aspect ~1.3:1, area ~1000 px) at pad centre -> "flat"
        flat_bgr = ref_bgr.copy()
        cv2.rectangle(flat_bgr, (su - 18, sv - 14), (su + 18, sv + 14), (220, 70, 20), -1)
        kind_f, _, _ = classify_pad_drop_bgr(
            flat_bgr, calib, tcp_stage, fc.table_z_m, (0.561, 0.343), ref_bgr=ref_bgr, source_bin=fc.source_bin
        )
        self.assertEqual(kind_f, "flat")

        # North-bounced sliver at (0.561, 0.488) (> PAD_HALF=0.09 m, near reject box) -> "none"!
        north_bgr = ref_bgr.copy()
        nu, nv = _proj_uv((0.561, 0.488))
        cv2.rectangle(north_bgr, (nu - 24, nv - 4), (nu + 24, nv + 5), (220, 70, 20), -1)
        kind_n, xy_n, _ = classify_pad_drop_bgr(
            north_bgr, calib, tcp_stage, fc.table_z_m, (0.561, 0.343), ref_bgr=ref_bgr, source_bin=fc.source_bin
        )
        self.assertEqual(kind_n, "none")
        self.assertIsNone(xy_n)

        # 2. plan_push_over_standing_block: nominal PASSES (push_speed <= 0.02 m/s, tips +3.0 cm above table),
        #    while north bounce (0.561, 0.488) is REFUSED fail-closed by BOTH pad_half AND reject-box 18 cm guard!
        plan_ok = r.plan_push_over_standing_block(wps, at_xy=(0.561, 0.343))
        self.assertLessEqual(plan_ok["push_speed_m_s"], MAX_PUSH_OVER_SPEED_M_S)
        self.assertAlmostEqual(plan_ok["push_tcp_z"], fc.table_z_m + 0.030 + FINGERTIP_BELOW_TCP_M, places=6)
        self.assertEqual([w[0] for w in plan_ok["waypoints"]], ["P2", "P3", "P4", "P5"])
        self.assertLessEqual(plan_ok["waypoints"][2][3], MAX_PUSH_OVER_SPEED_M_S)

        with self.assertRaisesRegex(ValueError, "outside staging pad half-width"):
            r.plan_push_over_standing_block(wps, at_xy=(0.561, 0.488))
        # Even if pad_half_m were artificially widened, the 18 cm reject-box guard STILL refuses (0.561, 0.488)!
        with self.assertRaisesRegex(ValueError, "reject box"):
            r.plan_push_over_standing_block(wps, at_xy=(0.561, 0.488), pad_half_m=0.20)
        # Entering source_bin is also refused fail-closed
        with self.assertRaisesRegex(ValueError, "source_bin"):
            r.plan_push_over_standing_block(wps, at_xy=(0.30, 0.55), pad_half_m=0.50)

        # 3. End-to-end run_stage2(FLIP) with standing block detected post-drop triggers closed-tip push-over at <= 2 cm/s!
        ok_ref, ref_jpg = cv2.imencode(".jpg", ref_bgr)
        ok_st, st_jpg = cv2.imencode(".jpg", standing_bgr)
        assert ok_ref and ok_st

        class _StandingFlipCell:
            def __init__(self) -> None:
                self.q = q_stage.copy()
                self.tcp = list(tcp_stage)
                self.width = gc.open_width_m
                self.dropped = False
                self.moves: list[tuple[list[float], float]] = []
                self.gripper_events: list[tuple[str, float]] = []

            def state(self) -> dict:
                return {"mode": "ready", "tcp_pose": list(self.tcp), "position": self.q.tolist(), "moving": False}

            def image(self, cam: str) -> bytes:
                if not self.dropped and self.width < gc.open_width_m - 0.01:
                    return _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
                raw = st_jpg.tobytes() if self.dropped else ref_jpg.tobytes()
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                ih_st, iw_st = img.shape[:2]
                cv2.rectangle(img, (int(0.25 * iw_st), int(0.55 * ih_st)), (int(0.375 * iw_st), int(0.69 * ih_st)), (170, 90, 235), -1)
                cv2.rectangle(img, (int(0.625 * iw_st), int(0.55 * ih_st)), (int(0.75 * iw_st), int(0.69 * ih_st)), (170, 90, 235), -1)
                return cv2.imencode(".jpg", img)[1].tobytes()

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = [float(v) for v in pose]
                self.moves.append((list(self.tcp), float(speed)))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.width = 0.0692 if (not self.dropped and width < gc.command_m_for_actual_mm(50.0)) else float(width)
                self.gripper_events.append(("move", float(width)))
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.width = gc.open_width_m
                self.dropped = True
                self.gripper_events.append(("open", self.width))
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        cell_sf = _StandingFlipCell()
        fb_sf = FallbackPolicyRunner(
            cell=cell_sf, estop_cell=cell_sf, floor=fc, gripper_calib=gc, settle_s=0.0, move_l_speed=0.06, flip_mode="tilt"
        )
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        fb_sf._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb_sf.h_c_m])

        def _fake_go_home_st(_cell, *, pose="home", **_kw):
            cell_sf.q = q_stage.copy()
            cell_sf.tcp = list(tcp_stage)
            return {"final_deg": poses["staging_above"]["joints_deg"]}

        with mock.patch.object(cellmod, "go_home", side_effect=_fake_go_home_st):
            res_sf = fb_sf.run_stage2("flip blue", RouteDecision.FLIP, threading.Event(), expected_color="blue")
        self.assertTrue(res_sf.ok, res_sf.reason)
        self.assertIn("pushed standing block over", res_sf.reason)
        self.assertEqual(fb_sf._last_flip_pad_kind, "standing")
        # Verify P4 contact push move ran at push_tcp_z (~0.0422 m) and speed <= 0.02 m/s!
        push_z = fc.table_z_m + 0.030 + FINGERTIP_BELOW_TCP_M
        p4_moves = [(p, spd) for p, spd in cell_sf.moves if abs(p[2] - push_z) < 1e-4 and spd <= MAX_PUSH_OVER_SPEED_M_S + 1e-6]
        self.assertGreaterEqual(len(p4_moves), 1)
        # Gripper reopened after push-over so post-flip inspection is unobstructed
        self.assertEqual(cell_sf.gripper_events[-1][0], "open")

        # 4. Corrupt/empty JPEG in look_at_staging_pad never raises cv2.error
        class _CorruptCamCell(_StandingFlipCell):
            def image(self, cam: str) -> bytes:
                return b""

        fb_corrupt = FallbackPolicyRunner(cell=_CorruptCamCell(), floor=fc, gripper_calib=gc, settle_s=0.0)
        self.assertEqual(fb_corrupt.look_at_staging_pad(threading.Event())[:2], ("none", None))

    def test_flip_bench_safety_guards_ask_abort_and_corrupt_look(self) -> None:
        """Verify all 5 #111 safety fixes in scripts/flip_bench.py."""
        import ast
        import importlib.util

        bench_path = self._ROOT / "scripts" / "flip_bench.py"
        spec = importlib.util.spec_from_file_location("flip_bench_test", bench_path)
        assert spec is not None and spec.loader is not None
        fb_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fb_mod)

        # 1. Defaults match Stanley's 22:17 spec & #111 safety margins
        args_def = fb_mod._build_parser().parse_args([])
        self.assertEqual(args_def.tilt, 105.0)
        self.assertEqual(args_def.push_height, 0.030)
        self.assertEqual(fb_mod.PAD_HALF, 0.09)

        # 2. AST check: ZERO bare discarded `ask(...)` expression statements anywhere in scripts/flip_bench.py!
        tree = ast.parse(bench_path.read_text(encoding="utf-8"))
        bare_asks = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "ask"
        ]
        self.assertEqual(bare_asks, [], f"found unchecked ask() calls at lines {bare_asks}")

        # 3. Typing 'q' at ask() immediately aborts one_flip & pick_and_flip with ZERO cell motion!
        fc, gc, poses = self._real_configs()
        from forgis import fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        q_stage = np.radians(poses["staging_above"]["joints_deg"])
        T_stage = fk.fk(q_stage)
        tcp_stage = list(T_stage[:3, 3]) + rotmat_to_quat_xyzw(T_stage[:3, :3])

        class _NoMoveCell:
            def __init__(self) -> None:
                self.moved = False

            def state(self) -> dict:
                return {"mode": "ready", "tcp_pose": list(tcp_stage), "position": q_stage.tolist(), "moving": False}

            def image(self, cam: str) -> bytes:
                return b""

            def move_l(self, *a, **kw):
                self.moved = True
                raise AssertionError("should not move after 'q' abort")

            def move_j(self, *a, **kw):
                self.moved = True
                raise AssertionError("should not move after 'q' abort")

            def gripper_move(self, *a, **kw):
                self.moved = True
                raise AssertionError("should not actuate gripper after 'q' abort")

            def gripper_open(self, *a, **kw):
                self.moved = True
                raise AssertionError("should not open gripper after 'q' abort")

        c_nm = _NoMoveCell()
        r_nm = FallbackPolicyRunner(cell=c_nm, floor=fc, gripper_calib=gc, settle_s=0.0)
        args_run = fb_mod._build_parser().parse_args(["--mode", "empty"])
        with mock.patch.object(fb_mod, "ask", return_value=False):
            self.assertFalse(fb_mod.one_flip(c_nm, r_nm, threading.Event(), args_run, 1))
            self.assertFalse(fb_mod.pick_and_flip(c_nm, r_nm, threading.Event(), args_run, 1))
        self.assertFalse(c_nm.moved)

        # 4. look() safely handles empty AND corrupt JPEG bytes without crashing OpenCV
        self.assertEqual(fb_mod.look(c_nm, r_nm)[:2], ("none", None))

        class _BadJpgCell(_NoMoveCell):
            def image(self, cam: str) -> bytes:
                return b"\xff\xd8corrupt-bytes"

        self.assertEqual(fb_mod.look(_BadJpgCell(), r_nm)[:2], ("none", None))

        # 5. main(--mode empty) enforces wrist_3 cable guard BEFORE any motion (not only --mode pick!)
        class _WrappedWristCell:
            def __init__(self) -> None:
                self.q = q_stage.copy()
                self.q[5] = math.radians(240.0)  # > 200 deg from home (-44.93 deg)!

            def state(self) -> dict:
                return {"mode": "ready", "tcp_pose": list(tcp_stage), "position": self.q.tolist(), "moving": False}

            def jog_status(self) -> dict:
                return {"on": False}

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_wrap = _WrappedWristCell()
        with mock.patch.object(fb_mod, "connect", return_value=c_wrap):
            rc = fb_mod.main(["--mode", "empty"])
        self.assertEqual(rc, 1)


class TestRimLedgeFlipAndGraspOnly(unittest.TestCase):
    """Tests for Rim Ledge Flip (#123, #125, #126) and public grasp_and_lift_from_bin()."""

    _ROOT = Path(__file__).resolve().parents[1]

    def _real_configs(self):
        fc = FloorConfig.load(self._ROOT / "config" / "floor.json")
        gc = GripperCalibration.load(self._ROOT / "config" / "gripper.json")
        poses = json.loads((self._ROOT / "config" / "poses.json").read_text(encoding="utf-8"))
        return fc, gc, poses

    def test_plan_rim_ledge_flip_real_config_near_east_west_fk_and_wrist3(self) -> None:
        from forgis.fallback_pick import (
            DEFAULT_FLIP_MODE,
            DEFAULT_RIM_WALL,
            RimFlipConfig,
            quat_xyzw_to_rotmat,
        )

        fc, gc, poses = self._real_configs()
        home_w3_deg = float(poses["home"]["joints_deg"][5])
        q_source = np.radians(poses["source_above"]["joints_deg"])
        q_stage = np.radians(poses["staging_above"]["joints_deg"])

        # Real config/floor.json wall_lines parsed dynamically into BinFootprint
        self.assertIsNotNone(fc.source_bin)
        assert fc.source_bin is not None
        raw_floor = json.loads((self._ROOT / "config" / "floor.json").read_text(encoding="utf-8"))
        raw_wl = raw_floor["source_bin"]["wall_lines"]
        self.assertEqual(fc.source_bin.wall_y_min_line, tuple(float(v) for v in raw_wl["y_min"]))
        self.assertEqual(fc.source_bin.wall_x_min_line, tuple(float(v) for v in raw_wl["x_min"]))
        self.assertEqual(fc.source_bin.wall_x_max_line, tuple(float(v) for v in raw_wl["x_max"]))
        y_int, y_slope = fc.source_bin.wall_y_min_line
        self.assertGreater(y_int, 0.38)
        self.assertLess(y_int, 0.46)
        self.assertLess(abs(y_slope), 0.15)

        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=False)
        self.assertEqual(fb.flip_mode, DEFAULT_FLIP_MODE)
        self.assertEqual(fb.flip_mode, "rim")
        self.assertEqual(fb.rim_wall, DEFAULT_RIM_WALL)
        self.assertEqual(fb.rim_wall, "near")

        # 1. Near wall: dynamic wall_lines['y_min'] formula, 0 deg vertical tilt, wrist_3 ~ -49 deg, RS PRO & WTN 4,
        #    verified from BOTH source_above and staging_above with require_fk=True!
        exp_y_inner = y_int + y_slope * 0.24 - 0.0015
        exp_theta = math.atan(y_slope)
        for start_name, q_start in (("source_above", q_source), ("staging_above", q_stage)):
            for color, exp_w_mm in (("blue", 46.5), ("beige", 40.9)):
                with self.subTest(wall="near", start=start_name, color=color):
                    plan = fb.plan_rim_ledge_flip(
                        rim_wall="near", color=color, q_start=q_start, require_fk=True
                    )
                    self.assertTrue(plan.fk_verified)
                    self.assertEqual(plan.rim_wall, "near")
                    self.assertAlmostEqual(plan.x_m, 0.24, places=6)
                    self.assertAlmostEqual(plan.y_inner_edge_m, exp_y_inner, places=9)
                    self.assertAlmostEqual(plan.y_m, exp_y_inner + 0.008, places=9)
                    self.assertAlmostEqual(plan.theta_wall_rad, exp_theta, places=9)
                    self.assertAlmostEqual(plan.tilt_deg, 0.0, places=6)
                    R = quat_xyzw_to_rotmat(*plan.quat)
                    np.testing.assert_allclose(R[:, 2], [0.0, 0.0, -1.0], atol=1e-6)
                    # tool_x aligned along near wall, tool_y perpendicular into bin
                    self.assertGreater(abs(float(R[0, 0])), 0.999)
                    self.assertGreater(abs(float(R[1, 1])), 0.999)
                    # wrist_3 ~ -49 deg (close to home -44.93 deg, well within +-180 deg)
                    self.assertIsNotNone(plan.wrist3_deg)
                    assert plan.wrist3_deg is not None
                    self.assertAlmostEqual(plan.wrist3_deg, -48.5, delta=3.0)
                    self.assertLessEqual(abs(plan.wrist3_deg - home_w3_deg), 180.0)
                    # Release height: held tips +5.0 mm above wall_top_z, open tips >= +5.0 mm above wall_top_z
                    exp_rel_z = fc.source_bin.wall_top_z_m + 0.005 + FINGERTIP_BELOW_TCP_M - gc.delta_m(exp_w_mm)
                    self.assertAlmostEqual(plan.release_tcp_z_m, exp_rel_z, places=6)
                    self.assertGreaterEqual(plan.held_tips_above_rim_m, 0.005 - 1e-6)
                    self.assertGreaterEqual(plan.open_tips_above_rim_m, 0.005 - 1e-6)
                    self.assertGreaterEqual(plan.transit_z_m, fc.source_bin.wall_top_z_m + 0.12)
                    self.assertAlmostEqual(plan.pre_descend_z_m, plan.release_tcp_z_m + 0.03, places=6)
                    self.assertEqual([wp.name for wp in plan.waypoints], [
                        "transit_over_rim", "pre_descend", "release_over_rim", "post_release_lift"
                    ])
                    self.assertAlmostEqual(plan.waypoints[1].speed_m_s, 0.06, places=6)
                    self.assertAlmostEqual(plan.waypoints[2].speed_m_s, 0.01, places=6)
                    self.assertEqual(plan.waypoints[2].gripper_action, "open")
                    self.assertEqual(plan.waypoints[3].monotonic_z_dir, "up")
                    self.assertGreater(plan.min_tip_floor_clearance_m, 0.10)
                    self.assertLess(plan.max_cartesian_drift_m, 0.001)

        # Corner clamp: explicit x_m too close to x_min/x_max is clamped >= 6 cm inside bin corners
        p_left = fb.plan_rim_ledge_flip(rim_wall="near", x_m=fc.source_bin.x_min + 0.01, q_start=q_source, require_fk=True)
        self.assertAlmostEqual(p_left.x_m, fc.source_bin.x_min + 0.06, places=6)
        p_right = fb.plan_rim_ledge_flip(rim_wall="near", x_m=fc.source_bin.x_max - 0.01, q_start=q_source, require_fk=True)
        self.assertAlmostEqual(p_right.x_m, fc.source_bin.x_max - 0.06, places=6)

        # 2. East & West walls (#126, #132.3): dynamic wall_lines inner edge at y=0.590, 8 mm inward ->
        #    physical sanity bounds allow ~1-2 cm bin re-touch shifts without breaking tests;
        #    jaws open along Y so block long axis is along X, landing zone 70 mm inward, verified IK+FK!
        east_inner_x = fc.source_bin.east_wall_inner_edge_x(0.590)
        west_inner_x = fc.source_bin.west_wall_inner_edge_x(0.590)
        self.assertGreater(east_inner_x - 0.008, 0.30)
        self.assertLess(east_inner_x - 0.008, 0.40)
        self.assertGreater(west_inner_x + 0.008, 0.08)
        self.assertLess(west_inner_x + 0.008, 0.17)
        self.assertGreater(east_inner_x - west_inner_x, 0.22)
        self.assertLess(east_inner_x - west_inner_x, 0.28)
        for wall, exp_x, exp_land_x, exp_w3 in (
            ("east", east_inner_x - 0.008, east_inner_x - 0.070, -133.0),
            ("west", west_inner_x + 0.008, west_inner_x + 0.070, -116.0),
        ):
            for start_name, q_start in (("source_above", q_source), ("staging_above", q_stage)):
                with self.subTest(wall=wall, start=start_name):
                    p_side = fb.plan_rim_ledge_flip(
                        rim_wall=wall, color="blue", q_start=q_start, require_fk=True
                    )
                    self.assertTrue(p_side.fk_verified)
                    self.assertAlmostEqual(p_side.x_m, exp_x, places=6)
                    self.assertAlmostEqual(p_side.y_m, 0.590, places=6)
                    self.assertAlmostEqual(p_side.landing_xy[0], exp_land_x, places=6)
                    self.assertAlmostEqual(p_side.landing_xy[1], 0.590, places=6)
                    self.assertAlmostEqual(p_side.tilt_deg, 0.0, places=6)
                    R_s = quat_xyzw_to_rotmat(*p_side.quat)
                    np.testing.assert_allclose(R_s[:, 2], [0.0, 0.0, -1.0], atol=1e-6)
                    # Closing axis (tool_x) along Y, block long axis (tool_y) along X!
                    self.assertGreater(abs(float(R_s[1, 0])), 0.99)
                    self.assertGreater(abs(float(R_s[0, 1])), 0.99)
                    self.assertIsNotNone(p_side.wrist3_deg)
                    assert p_side.wrist3_deg is not None
                    self.assertAlmostEqual(p_side.wrist3_deg, exp_w3, delta=4.0)
                    self.assertLessEqual(abs(p_side.wrist3_deg - home_w3_deg), 180.0)
                    self.assertLess(p_side.max_cartesian_drift_m, 0.002)

        # 3. Fail-closed checks: missing source_bin, missing wall_top_z, missing q_start with require_fk, bad args
        fc_no_bin = FloorConfig(plane_abc=fc.plane_abc, table_z_m=fc.table_z_m, source_bin=None, source="test",
                                has_bin_floor=True, has_plane_abc=True, has_bin_floor_z=True, has_table_z=True)
        with self.assertRaisesRegex(ValueError, "source_bin"):
            FallbackPolicyRunner(cell=None, floor=fc_no_bin, gripper_calib=gc).plan_rim_ledge_flip()

        sb_no_z = BinFootprint(x_min=0.12, x_max=0.36, y_min=0.42, y_max=0.76, has_wall_top_z=False)
        fc_no_z = FloorConfig(plane_abc=fc.plane_abc, table_z_m=fc.table_z_m, source_bin=sb_no_z, source="test",
                              has_bin_floor=True, has_plane_abc=True, has_bin_floor_z=True, has_table_z=True)
        with self.assertRaisesRegex(ValueError, "wall_top_z_m"):
            FallbackPolicyRunner(cell=None, floor=fc_no_z, gripper_calib=gc).plan_rim_ledge_flip()

        with self.assertRaisesRegex(ValueError, "q_start"):
            fb.plan_rim_ledge_flip(require_fk=True)
        with self.assertRaises(ValueError):
            FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, flip_mode="invalid")
        with self.assertRaises(ValueError):
            FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, rim_wall="north")
        with self.assertRaises(ValueError):
            RimFlipConfig(rim_wall="south")

    def test_rim_ledge_flip_landing_zone_occupancy_shift_and_next_survey_preference(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import FisheyeCalibration, rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        q_source = np.radians(poses["source_above"]["joints_deg"])
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)

        # 1. Near-wall landing-zone occupancy shifts across (0.24, 0.20, 0.28) (#125.1)
        self.assertAlmostEqual(fb.plan_rim_ledge_flip(occupied_xy=[]).x_m, 0.24, places=4)
        self.assertAlmostEqual(fb.plan_rim_ledge_flip(occupied_xy=[(0.26, 0.45)]).x_m, 0.20, places=4)
        self.assertAlmostEqual(fb.plan_rim_ledge_flip(occupied_xy=[(0.22, 0.45)]).x_m, 0.28, places=4)
        # Dead-center occupied -> shifts away from 0.24 to clearest candidate
        self.assertNotAlmostEqual(fb.plan_rim_ledge_flip(occupied_xy=[(0.24, 0.45)]).x_m, 0.24, places=3)
        # Just-picked block excluded via exclude_xy does NOT trigger spurious shift
        self.assertAlmostEqual(
            fb.plan_rim_ledge_flip(occupied_xy=[(0.26, 0.45)], exclude_xy=(0.26, 0.45)).x_m, 0.24, places=4
        )

        # 2. East & West landing-zone occupancy shifts along Y (0.590, 0.555, 0.625) (#126.1)
        self.assertAlmostEqual(fb.plan_rim_ledge_flip(rim_wall="east", occupied_xy=[]).y_m, 0.590, places=4)
        self.assertAlmostEqual(
            fb.plan_rim_ledge_flip(rim_wall="east", occupied_xy=[(0.30, 0.61)]).y_m, 0.555, places=4
        )
        self.assertAlmostEqual(
            fb.plan_rim_ledge_flip(rim_wall="west", occupied_xy=[(0.17, 0.57)]).y_m, 0.625, places=4
        )

        # 3. Post-flip landing preference (#125.2) + strict wall-clearance gate (#126.2):
        #    When _last_rim_flip_xy is set to east landing zone ~(0.287, 0.590), next run_stage1 prioritizes
        #    a pickable block in the landing zone over a centered block, while STILL rejecting an unpickable
        #    near-wall block!
        calib = FisheyeCalibration.load()
        T_src = fk.fk(q_source)
        tcp_src = list(T_src[:3, 3]) + rotmat_to_quat_xyzw(T_src[:3, :3])

        def _base_to_uv(pt_xyz: tuple[float, float, float]) -> tuple[int, int]:
            # Invert pixel_to_plane_base via fisheye projectPoints
            p_base = np.array([pt_xyz[0], pt_xyz[1], pt_xyz[2], 1.0], dtype=np.float64)
            T_b_c = T_src @ calib.tcp_T_camera
            p_cam = np.linalg.inv(T_b_c) @ p_base
            K_s = calib.scaled_K(1024, 768)
            img_pts, _ = cv2.fisheye.projectPoints(
                p_cam[:3].reshape(1, 1, 3), np.zeros(3), np.zeros(3), K_s, calib.D
            )
            return int(round(float(img_pts[0, 0, 0]))), int(round(float(img_pts[0, 0, 1])))

        east_land_x = fc.source_bin.east_wall_inner_edge_x(0.590) - 0.070
        land_pt = (east_land_x, 0.590, fc.z_at(east_land_x, 0.590) + fb.h_c_m)
        far_pt = (0.240, 0.640, fc.z_at(0.240, 0.640) + fb.h_c_m)
        wall_pt = (fc.source_bin.x_min + 0.010, 0.590, fc.z_at(fc.source_bin.x_min + 0.010, 0.590) + fb.h_c_m)
        img = np.full((768, 1024, 3), (185, 185, 185), dtype=np.uint8)
        for pt in (land_pt, far_pt, wall_pt):
            u, v = _base_to_uv(pt)
            cv2.rectangle(img, (u - 16, v - 14), (u + 16, v + 14), (210, 75, 20), -1)
        ok_enc, enc = cv2.imencode(".jpg", img)
        self.assertTrue(ok_enc)
        jpg = enc.tobytes()

        class _SurveyCell:
            def state(self):
                return {"mode": "ready", "moving": False, "position": q_source.tolist(), "tcp_pose": list(tcp_src)}

            def image(self, _cam: str) -> bytes:
                return jpg

            def gripper_move(self, *_a, **_kw):
                return {"width": gc.open_width_m}

            def move_l(self, *_a, **_kw):
                return "ok"

        fb_s = FallbackPolicyRunner(cell=_SurveyCell(), floor=fc, gripper_calib=gc, dry_run_motions=True, settle_s=0.0)
        # First prefer east landing zone (pickable!) -> picks land_pt and clears _last_rim_flip_xy
        fb_s._last_rim_flip_xy = (land_pt[0], land_pt[1])
        res_s1 = fb_s.run_stage1("inspect blue", threading.Event(), needed_colors=("blue",))
        self.assertTrue(res_s1.ok, res_s1.reason)
        self.assertIsNotNone(fb_s._target_xyz)
        self.assertLess(math.hypot(float(fb_s._target_xyz[0]) - land_pt[0], float(fb_s._target_xyz[1]) - land_pt[1]), 0.03)
        self.assertIsNone(fb_s._last_rim_flip_xy)
        # _last_survey_blocks captured ALL in-bin detections (including the unpickable wall_pt for occupancy!)
        self.assertTrue(
            any(math.hypot(bx - wall_pt[0], by - wall_pt[1]) < 0.03 for bx, by in fb_s._last_survey_blocks)
        )

        # Next set _last_rim_flip_xy right on unpickable wall_pt -> STILL rejected by check_bin_wall_clearance!
        fb_s._last_rim_flip_xy = (wall_pt[0], wall_pt[1])
        res_s2 = fb_s.run_stage1("inspect blue", threading.Event(), needed_colors=("blue",))
        self.assertTrue(res_s2.ok, res_s2.reason)
        self.assertGreater(math.hypot(float(fb_s._target_xyz[0]) - wall_pt[0], float(fb_s._target_xyz[1]) - wall_pt[1]), 0.05)

    def test_rim_ledge_flip_held_block_execution_speeds_beige_reopen_and_dropped_abort(self) -> None:
        from forgis import fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        q_source = np.radians(poses["source_above"]["joints_deg"])
        T_src = fk.fk(q_source)
        tcp_src = list(T_src[:3, 3]) + rotmat_to_quat_xyzw(T_src[:3, :3])

        # 1. Live execution for BOTH blue (RS PRO 60.5 mm open -> 83.9 mm reading) and beige (WTN 4 54.9 mm -> 78.2 mm reading!)
        for color, held_m, wall in (("blue", 0.0692, "near"), ("beige", 0.0630, "near"), ("blue", 0.0692, "east")):
            with self.subTest(color=color, wall=wall):
                class _RimCell:
                    def __init__(self) -> None:
                        self.q = q_source.copy()
                        self.tcp = list(tcp_src)
                        self.width = held_m
                        self.moves: list[tuple[list[float], float]] = []
                        self.grip_cmds: list[float] = []
                        self.gripper_open_called = False

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                        self.tcp = list(pose)
                        self.moves.append((list(pose), float(speed)))
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        self.grip_cmds.append(float(width))
                        self.width = gc.reading_m_for_actual_mm(fb_rim.preopen_actual_mm(color))
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.gripper_open_called = True
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        is_open = self.width >= gc.open_width_m - 0.01
                        return _synth_cam2_held_jpeg(color, held=(not is_open), open_jaws=is_open)

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c_rim = _RimCell()
                fb_rim = FallbackPolicyRunner(
                    cell=c_rim, estop_cell=c_rim, floor=fc, gripper_calib=gc, dry_run_motions=False, rim_wall=wall, settle_s=0.0
                )
                # Also verify flip_block_on_rim alias (#126)
                fn = fb_rim.flip_block_on_rim if wall == "east" else fb_rim.rim_ledge_flip_held_block
                res = fn(threading.Event(), color=color, settle_s=0.0)
                self.assertTrue(res.ok, res.reason)
                self.assertTrue(res.verified_by_camera)
                self.assertEqual(len(c_rim.moves), 4)
                # Speeds: pre_descend == 0.06 m/s, final 3 cm release == 0.01 m/s
                self.assertAlmostEqual(c_rim.moves[1][1], 0.06, places=6)
                self.assertAlmostEqual(c_rim.moves[2][1], 0.01, places=6)
                # Final lift returned straight up to transit Z
                self.assertAlmostEqual(c_rim.moves[3][0][2], c_rim.moves[0][0][2], places=6)
                # Wide release opening above rim (Yubo #154) prevents w-20mm squeezed blocks hooking a tip!
                self.assertTrue(c_rim.gripper_open_called)
                # _last_rim_flip_xy populated to landing_xy for next survey
                self.assertIsNotNone(fb_rim._last_rim_flip_xy)
                self.assertEqual(fb_rim._last_rim_flip_xy, fb_rim._last_rim_flip_plan.landing_xy)

        # 2. Abort cleanly BEFORE descending if block was already dropped (empty gripper width)
        class _DroppedCell:
            def __init__(self) -> None:
                self.moves = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_source.tolist(), "tcp_pose": list(tcp_src)}

            def gripper_state(self) -> dict:
                return {"width": gc.empty_close_m}

            def move_l(self, *_a, **_kw) -> str:
                self.moves += 1
                return "ok"

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_drop = _DroppedCell()
        fb_drop = FallbackPolicyRunner(cell=c_drop, estop_cell=c_drop, floor=fc, gripper_calib=gc, dry_run_motions=False)
        res_drop = fb_drop.rim_ledge_flip_held_block(threading.Event(), color="blue", settle_s=0.0)
        self.assertFalse(res_drop.ok)
        self.assertEqual(res_drop.error_kind, "dropped_before_flip")
        self.assertEqual(c_drop.moves, 0)
        self.assertIsNone(fb_drop._last_rim_flip_xy)

        # 3. Dry-run logs all 4 rim-flip moves + preopen release with ZERO cell motions
        fb_dry = FallbackPolicyRunner(cell=c_drop, floor=fc, gripper_calib=gc, dry_run_motions=True)
        res_dry = fb_dry.rim_ledge_flip_held_block(threading.Event(), color="blue", settle_s=0.0)
        self.assertTrue(res_dry.ok, res_dry.reason)
        self.assertEqual(c_drop.moves, 0)
        joined = "\n".join(fb_dry._planned_motions)
        for tok in ("rim_flip:transit_over_rim", "rim_flip:pre_descend", "rim_flip:release_over_rim", "rim_flip:post_release_lift"):
            self.assertIn(tok, joined)

    def test_grasp_and_lift_from_bin_happy_chain_to_rim_flip_and_miss_drop_aborts(self) -> None:
        from forgis import fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        q_source = np.radians(poses["source_above"]["joints_deg"])
        T_src = fk.fk(q_source)
        tcp_src = list(T_src[:3, 3]) + rotmat_to_quat_xyzw(T_src[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        target_pt = [cx, cy, fc.z_at(cx, cy) + 0.0012]

        class _GraspCell:
            def __init__(self, widths_after_close: list[float], cam2_held_seq: list[bool] | None = None) -> None:
                self.q = q_source.copy()
                self.tcp = list(tcp_src)
                self.widths = list(widths_after_close)
                self.cam2_seq = list(cam2_held_seq) if cam2_held_seq is not None else [True, True, True]
                self.width = gc.open_width_m
                self.closed_once = False
                self.moves: list[tuple[list[float], float]] = []
                self.grip_cmds: list[float] = []
                self.grip_forces: list[float] = []

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                self.tcp = list(pose)
                self.moves.append((list(pose), float(speed)))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.grip_cmds.append(float(width))
                self.grip_forces.append(float(force))
                if width < gc.command_m_for_actual_mm(50.0):
                    self.closed_once = True
                    self.width = self.widths.pop(0) if self.widths else gc.empty_close_m
                else:
                    self.width = gc.reading_m_for_actual_mm(60.5)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.width = 0.138
                return {"width": self.width}

            def gripper_state(self) -> dict:
                if self.closed_once and self.widths:
                    w = self.width
                    self.width = self.widths.pop(0)
                    return {"width": w}
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                if self.width >= gc.open_width_m - 0.01:
                    return _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)
                held_flag = self.cam2_seq.pop(0) if self.cam2_seq else True
                return _synth_cam2_held_jpeg("blue", held=held_flag, open_jaws=False)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        # 1. Happy path: grasp_and_lift_from_bin -> closes at 40 N (w-20mm), cam2 verifies bottom + lifted transit,
        #    and chains directly into rim_ledge_flip_held_block!
        c_ok = _GraspCell([0.0492, 0.0492, 0.0492, 0.0492], cam2_held_seq=[True, True, True])
        fb_ok = FallbackPolicyRunner(cell=c_ok, estop_cell=c_ok, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        res_g = fb_ok.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertTrue(res_g.ok, res_g.reason)
        self.assertTrue(res_g.verified_by_camera)
        self.assertIn("close=49.2mm", res_g.reason)
        self.assertIn("lift_cam2=held", res_g.reason)
        self.assertAlmostEqual(c_ok.grip_forces[1], 40.0, places=2)
        self.assertGreaterEqual(c_ok.tcp[2], fb_ok._effective_transit_z_m() - 1e-4)
        # Chain directly into rim_ledge_flip_held_block!
        res_f = fb_ok.rim_ledge_flip_held_block(
            threading.Event(), color="blue", held_width_m=res_g.min_gripper_width_m, settle_s=0.0
        )
        self.assertTrue(res_f.ok, res_f.reason)
        self.assertTrue(res_f.verified_by_camera)

        # 2. Missed grasp (empty at bottom & after lift confirmed by cam2) -> opens WIDE at transit (#221 H.3), error_kind="missed_grasp"
        c_miss = _GraspCell([0.0492, 0.0492], cam2_held_seq=[False, False])
        fb_miss = FallbackPolicyRunner(cell=c_miss, estop_cell=c_miss, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        res_m = fb_miss.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertFalse(res_m.ok)
        self.assertEqual(res_m.error_kind, "missed_grasp")
        self.assertGreaterEqual(c_miss.width, 0.105, "empty missed_grasp MUST open WIDE at transit (#221 H.3)")
        self.assertGreaterEqual(c_miss.tcp[2], fb_miss._effective_transit_z_m() - 1e-4)

        # 3. Dropped on lift (occupied at bottom, empty after straight-up lift confirmed by cam2) -> opens WIDE (#221 H.3), error_kind="dropped_on_lift"
        c_drop3 = _GraspCell([0.0492, 0.0492], cam2_held_seq=[True, False])
        fb_drop3 = FallbackPolicyRunner(cell=c_drop3, estop_cell=c_drop3, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        res_d3 = fb_drop3.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertFalse(res_d3.ok)
        self.assertEqual(res_d3.error_kind, "dropped_on_lift")
        self.assertGreaterEqual(c_drop3.width, 0.105, "empty dropped_on_lift MUST open WIDE at transit (#221 H.3)")
        self.assertGreaterEqual(c_drop3.tcp[2], fb_drop3._effective_transit_z_m() - 1e-4)

    def test_default_flip_mode_rim_orchestrator_flow_and_cli_flags(self) -> None:
        import importlib.util
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw
        from forgis.orchestrator import StageResult

        fc, gc, poses = self._real_configs()
        q_source = np.radians(poses["source_above"]["joints_deg"])
        T_src = fk.fk(q_source)
        tcp_src = list(T_src[:3, 3]) + rotmat_to_quat_xyzw(T_src[:3, :3])

        # 1. Default flip_mode == "rim" in KittingOrchestrator: closed blue -> FLIP back into bin -> ends cycle
        #    cleanly (kit.flipped == 1, NO prepare_post_flip_inspection, NO from_staging=True!) -> Cycle 2 re-surveys
        #    bin -> sees open blue -> KIT!
        prep_calls: list[str | None] = []

        class _RimOrchRunner(DryRunPolicyRunner):
            def __init__(self) -> None:
                super().__init__(step_delay_s=0.0)
                self.gripper_calib = gc

            def prepare_post_flip_inspection(self, stop_event, expected_color=None, **_kw):
                prep_calls.append(expected_color)
                return {"moved": True}

            def run_stage2(self, prompt, decision, stop_event, *, expected_color=None, from_staging=False):
                self.stage2_calls.append({"decision": decision, "from_staging": from_staging, "color": expected_color})
                # Return beige calibrated open reading 78.2 mm (< 80 mm!) to verify calibrated reopen threshold too!
                if expected_color == "beige":
                    return StageResult(ok=True, reason="ok", min_gripper_width_m=0.0630, last_gripper_width_m=0.0782)
                return StageResult(ok=True, reason="ok", min_gripper_width_m=0.0692, last_gripper_width_m=0.0839)

        runner = _RimOrchRunner()
        with tempfile.TemporaryDirectory() as td:
            rec = DataEngineRecorder(None, skill_log_dir=td)
            orch = KittingOrchestrator(
                runner=runner,
                fallback_runner=runner,
                inspector=MockInspector(
                    script=[
                        InspectionVerdict("beige", True, 0.96, face="closed"),
                        InspectionVerdict("beige", True, 0.96, face="open"),
                    ],
                    delay_s=0.0,
                ),
                instruction="2 blue, 2 black, 1 beige",
                max_cycles=2,
                recorder=rec,
                inspect_log_dir=None,
            )
            self.assertEqual(orch.flip_mode, "rim")
            self.assertEqual(orch.rim_wall, "near")
            orch.start()
            orch.wait(timeout=3.0)
            snap = orch.snapshot()
            self.assertEqual(snap["flip_mode"], "rim")
            self.assertEqual(snap["rim_wall"], "near")
            self.assertEqual(snap["kit"]["flipped"], 1)
            self.assertEqual(snap["kit"]["placed"]["beige"], 1)
            self.assertEqual(prep_calls, [])
            # Cycle 1 FLIP (from_staging=False), Cycle 2 KIT (from_staging=False) — never staging-pad re-pick!
            self.assertEqual(
                [(c["decision"], c["from_staging"]) for c in runner.stage2_calls],
                [(RouteDecision.FLIP, False), (RouteDecision.KIT, False)],
            )
            # Verify "flip" skill logged cleanly in Cycle 1's skills.jsonl
            skill_files = sorted(Path(td).glob("*.skills.jsonl"))
            self.assertEqual(len(skill_files), 2)
            c1_skills = [json.loads(line)["skill"] for line in skill_files[0].read_text(encoding="utf-8").splitlines()]
            self.assertEqual(c1_skills, ["approach_inspect", "flip"])

        # 2. Default flip_mode="rim" in FallbackPolicyRunner.run_stage2(FLIP) does NOT require staging_above pose!
        class _NoStagingCell:
            def __init__(self) -> None:
                self.tcp = list(tcp_src)
                self.width = gc.open_width_m

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_source.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, *_a, **_kw) -> str:
                self.tcp = list(pose)
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.width = 0.0692 if width < gc.command_m_for_actual_mm(50.0) else 0.0839
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.width = gc.open_width_m
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                is_open = self.width >= gc.open_width_m - 0.01
                return _synth_cam2_held_jpeg("blue", held=(not is_open), open_jaws=is_open)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_ns = _NoStagingCell()
        fb_ns = FallbackPolicyRunner(cell=c_ns, estop_cell=c_ns, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        fb_ns._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb_ns.h_c_m])
        with mock.patch.object(cellmod, "load_pose", side_effect=KeyError("no pose 'staging_above'")):
            res_ns = fb_ns.run_stage2("flip blue", RouteDecision.FLIP, threading.Event(), expected_color="blue")
        self.assertTrue(res_ns.ok, res_ns.reason)
        self.assertIn("rim ledge flipped on near wall", res_ns.reason)

        # 3. CLI flags: operator_ui.py (--flip-mode default rim, --rim-wall default near) & flip_bench.py (--flip-mode, --rim-wall)
        spec_ui = importlib.util.spec_from_file_location("op_ui_rim_test", self._ROOT / "scripts" / "operator_ui.py")
        assert spec_ui is not None and spec_ui.loader is not None
        ui_mod = importlib.util.module_from_spec(spec_ui)
        spec_ui.loader.exec_module(ui_mod)
        ui_args = ui_mod._build_arg_parser().parse_args(["--dry-run"])
        self.assertEqual(ui_args.flip_mode, "rim")
        self.assertEqual(ui_args.rim_wall, "near")
        ui_args_east = ui_mod._build_arg_parser().parse_args(["--live", "--flip-mode", "rim", "--rim-wall", "east"])
        self.assertEqual(ui_mod._fallback_platform_kwargs(ui_args_east)["rim_wall"], "east")

        spec_fb = importlib.util.spec_from_file_location("flip_bench_rim_test", self._ROOT / "scripts" / "flip_bench.py")
        assert spec_fb is not None and spec_fb.loader is not None
        fb_mod = importlib.util.module_from_spec(spec_fb)
        spec_fb.loader.exec_module(fb_mod)
        fb_args = fb_mod._build_parser().parse_args(["--mode", "plan", "--flip-mode", "rim", "--rim-wall", "west"])
        self.assertEqual(fb_args.flip_mode, "rim")
        self.assertEqual(fb_args.rim_wall, "west")

        class _PlanOnlyCell:
            def state(self) -> dict:
                return {"mode": "ready", "position": q_source.tolist(), "tcp_pose": list(tcp_src)}

            def jog_status(self) -> dict:
                return {"on": False}

        with mock.patch.object(fb_mod, "connect", return_value=_PlanOnlyCell()):
            rc_plan = fb_mod.main(["--mode", "plan", "--flip-mode", "rim", "--rim-wall", "east"])
        self.assertEqual(rc_plan, 0)

    def test_132_wrist3_home_nearest_all_3_walls_x_6_block_yaws_no_windup(self) -> None:
        """#132.1 & #132.3: Real-config IK+FK matrix over all 3 walls (near/east/west) x 6 block yaws (0..150 deg)
        plus signed stress yaws (-90, -150 deg) verifies wrist_3 selects nearest HOME_WRIST3 and NEVER winds up."""
        from forgis import fk
        from forgis.ik_move import plan_segmented_ik_path
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_source = np.radians(poses["source_above"]["joints_deg"])
        home_w3_deg = float(poses["home"]["joints_deg"][5])
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=False)

        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        floor_c = fc.z_at(cx, cy)
        gz = fb.safe_grasp_z_m(cx, cy, color="blue")
        tz_pick = max(fb._effective_transit_z_m(), fc.source_bin.wall_top_z_m + 0.12 + FINGERTIP_BELOW_TCP_M)

        near_y = fc.source_bin.near_wall_inner_edge_y(0.24) + 0.008
        east_x = fc.source_bin.east_wall_inner_edge_x(0.590) - 0.008
        west_x = fc.source_bin.west_wall_inner_edge_x(0.590) + 0.008
        # Physical sanity bounds so future touch_off.py rim shifts stay green while catching gross geometry errors
        self.assertGreater(near_y, 0.39)
        self.assertLess(near_y, 0.46)
        self.assertGreater(east_x, 0.30)
        self.assertLess(east_x, 0.40)
        self.assertGreater(west_x, 0.08)
        self.assertLess(west_x, 0.17)
        self.assertGreater(east_x - west_x, 0.20)
        self.assertLess(east_x - west_x, 0.27)
        exp_xy = {
            "near": (0.2400, near_y),
            "east": (east_x, 0.5900),
            "west": (west_x, 0.5900),
        }
        exp_w3_primary = {"near": -48.5, "east": -133.0, "west": -116.0}

        for yaw_deg in (0, 30, 60, 90, 120, 150):
            syaw = math.radians(yaw_deg)
            tx_b = np.array([math.cos(syaw), math.sin(syaw), 0.0], dtype=float)
            tz_b = np.array([0.0, 0.0, -1.0], dtype=float)
            ty_b = np.cross(tz_b, tx_b)
            q_raw = rotmat_to_quat_xyzw(np.column_stack([tx_b, ty_b, tz_b]))
            p_pick = plan_segmented_ik_path(q_source, [cx, cy, tz_pick, *q_raw], floor=fb._fk_floor_arg())
            q_after = p_pick.joint_waypoints[-1]

            for wall in ("near", "east", "west"):
                with self.subTest(wall=wall, yaw_deg=yaw_deg):
                    plan = fb.plan_rim_ledge_flip(
                        rim_wall=wall,
                        color="blue",
                        q_start=q_after,
                        grasp_tcp_z_m=gz,
                        grasp_floor_z_m=floor_c,
                        require_fk=True,
                    )
                    self.assertTrue(plan.fk_verified)
                    self.assertTrue(plan.used_measured_grasp_offset)
                    self.assertAlmostEqual(plan.x_m, exp_xy[wall][0], delta=0.0005)
                    self.assertAlmostEqual(plan.y_m, exp_xy[wall][1], delta=0.0005)
                    self.assertIsNotNone(plan.wrist3_deg)
                    assert plan.wrist3_deg is not None
                    # Must pick home-nearest branch (near ~ -49, east ~ -133, west ~ -116), NEVER wind up to -217/-366!
                    self.assertAlmostEqual(plan.wrist3_deg, exp_w3_primary[wall], delta=4.0)
                    self.assertLessEqual(abs(plan.wrist3_deg - home_w3_deg), 180.0)
                    self.assertLess(plan.max_cartesian_drift_m, 0.002)

        # Signed stress yaws (-90, -150 deg) also never wind up beyond +-180 deg from HOME_WRIST3
        for yaw_deg in (-90, -150):
            syaw = math.radians(yaw_deg)
            tx_b = np.array([math.cos(syaw), math.sin(syaw), 0.0], dtype=float)
            tz_b = np.array([0.0, 0.0, -1.0], dtype=float)
            ty_b = np.cross(tz_b, tx_b)
            q_raw = rotmat_to_quat_xyzw(np.column_stack([tx_b, ty_b, tz_b]))
            p_pick = plan_segmented_ik_path(q_source, [cx, cy, tz_pick, *q_raw], floor=fb._fk_floor_arg())
            q_after = p_pick.joint_waypoints[-1]
            for wall in ("near", "east", "west"):
                with self.subTest(wall=wall, signed_yaw_deg=yaw_deg):
                    plan = fb.plan_rim_ledge_flip(rim_wall=wall, color="blue", q_start=q_after, require_fk=True)
                    self.assertTrue(plan.fk_verified)
                    assert plan.wrist3_deg is not None
                    self.assertLessEqual(abs(plan.wrist3_deg - home_w3_deg), 180.0)

        # Pure Cartesian branch selection (no q_start) on the 90 deg near-wall tie picks home-nearest wrist_3 (~-40 deg),
        # NEVER the -218 deg wind-up branch!
        R_90 = np.column_stack([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        tcp_90 = [cx, cy, tz_pick, *rotmat_to_quat_xyzw(R_90)]
        plan_tie = fb.plan_rim_ledge_flip(
            rim_wall="near",
            color="blue",
            start_tcp=tcp_90,
            current_wrist3_rad=math.radians(-128.0),
            home_wrist3_deg=home_w3_deg,
            require_fk=False,
        )
        self.assertIsNotNone(plan_tie.wrist3_deg)
        assert plan_tie.wrist3_deg is not None
        self.assertAlmostEqual(plan_tie.wrist3_deg, -36.62, delta=2.0)
        self.assertLess(abs(plan_tie.wrist3_deg - home_w3_deg), 20.0)

    def test_132_measured_grasp_tcp_z_offset_and_10mm_sanity_refusal(self) -> None:
        """#132.2: Rim release TCP Z uses measured (grasp_tcp_z - floor_z) offset (~27.5 mm), refuses > 10 mm
        deviations fail-closed in BOTH grasp_and_lift_from_bin() and plan_rim_ledge_flip(), and falls back cleanly
        to 0.032 - delta(w_block) for standalone bench calls."""
        from forgis import fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_source = np.radians(poses["source_above"]["joints_deg"])
        T_src = fk.fk(q_source)
        tcp_src = list(T_src[:3, 3]) + rotmat_to_quat_xyzw(T_src[:3, :3])
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=False)

        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        floor_c = fc.z_at(cx, cy)
        gz_blue = fb.safe_grasp_z_m(cx, cy, color="blue")

        # 1. Exact measured grasp offset (~27.5 mm) -> release_tcp_z = wall_top_z + 0.005 + (grasp_tcp_z - floor_z)
        p_meas = fb.plan_rim_ledge_flip(
            rim_wall="near",
            color="blue",
            q_start=q_source,
            grasp_tcp_z_m=gz_blue,
            grasp_floor_z_m=floor_c,
            require_fk=True,
        )
        exp_meas_z = fc.source_bin.wall_top_z_m + 0.005 + (gz_blue - floor_c)
        self.assertTrue(p_meas.used_measured_grasp_offset)
        self.assertAlmostEqual(gz_blue - floor_c, 0.0275, delta=0.0005)
        self.assertAlmostEqual(p_meas.release_tcp_z_m, exp_meas_z, places=6)
        self.assertGreaterEqual(p_meas.held_tips_above_rim_m, 0.005 - 1e-6)
        self.assertGreaterEqual(p_meas.open_tips_above_rim_m, 0.005 - 1e-6)

        # Small +4 mm measured shift is accepted and propagates directly into release_tcp_z_m
        p_shift = fb.plan_rim_ledge_flip(
            rim_wall="near",
            color="blue",
            q_start=q_source,
            grasp_tcp_z_m=gz_blue + 0.004,
            grasp_floor_z_m=floor_c,
            require_fk=True,
        )
        self.assertTrue(p_shift.used_measured_grasp_offset)
        self.assertAlmostEqual(p_shift.release_tcp_z_m, exp_meas_z + 0.004, places=6)

        # Standalone bench call (grasp_tcp_z_m=None) falls back to 0.032 - delta(w_block)
        p_stand = fb.plan_rim_ledge_flip(rim_wall="near", color="blue", q_start=q_source, require_fk=True)
        self.assertFalse(p_stand.used_measured_grasp_offset)
        self.assertAlmostEqual(
            p_stand.release_tcp_z_m,
            fc.source_bin.wall_top_z_m + 0.005 + FINGERTIP_BELOW_TCP_M - gc.delta_m(46.5),
            places=6,
        )

        # > 10 mm deviation in plan_rim_ledge_flip refuses fail-closed (both high and low)
        for bad_dz in (+0.012, -0.012):
            with self.subTest(bad_dz=bad_dz):
                with self.assertRaisesRegex(ValueError, "> 10 mm"):
                    fb.plan_rim_ledge_flip(
                        rim_wall="near",
                        color="blue",
                        q_start=q_source,
                        grasp_tcp_z_m=gz_blue + bad_dz,
                        grasp_floor_z_m=floor_c,
                        require_fk=True,
                    )

        # 2. Live grasp_and_lift_from_bin -> rim_ledge_flip_held_block handoff with +3 mm real offset vs +15 mm refusal
        class _GraspZCell:
            def __init__(self, z_bias_m: float) -> None:
                self.z_bias_m = float(z_bias_m)
                self.tcp = list(tcp_src)
                self.width = gc.open_width_m
                self.moves: list[list[float]] = []
                self.reopened_after_close = False
                self._closed_once = False

            def state(self) -> dict:
                reported_tcp = list(self.tcp)
                if self._closed_once and reported_tcp[2] < 0.05:
                    reported_tcp[2] += self.z_bias_m
                return {"mode": "ready", "moving": False, "position": q_source.tolist(), "tcp_pose": reported_tcp}

            def move_l(self, pose, *_a, **_kw) -> str:
                self.tcp = list(pose)
                self.moves.append(list(pose))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                if width < gc.command_m_for_actual_mm(50.0):
                    self._closed_once = True
                    self.width = 0.0692
                else:
                    if self._closed_once:
                        self.reopened_after_close = True
                    self.width = 0.0839
                return {"width": self.width}

            def gripper_open(self) -> dict:
                if self._closed_once:
                    self.reopened_after_close = True
                self.width = gc.open_width_m
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                is_open = self.width >= gc.open_width_m - 0.01
                return _synth_cam2_held_jpeg("blue", held=(not is_open), open_jaws=is_open)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        # 2a. Valid +3 mm measured grasp offset flows automatically into rim_ledge_flip_held_block & clears after release
        c_ok = _GraspZCell(z_bias_m=+0.003)
        fb_ok = FallbackPolicyRunner(cell=c_ok, estop_cell=c_ok, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        res_g = fb_ok.grasp_and_lift_from_bin(
            threading.Event(), target_xyz=(cx, cy, floor_c + fb_ok.h_c_m), expected_color="blue"
        )
        self.assertTrue(res_g.ok, res_g.reason)
        self.assertIsNotNone(fb_ok._last_grasp_tcp_z_m)
        assert fb_ok._last_grasp_tcp_z_m is not None
        self.assertAlmostEqual(fb_ok._last_grasp_tcp_z_m, gz_blue + 0.003, places=6)

        res_f = fb_ok.rim_ledge_flip_held_block(threading.Event(), rim_wall="near", color="blue", settle_s=0.0)
        self.assertTrue(res_f.ok, res_f.reason)
        assert fb_ok._last_rim_flip_plan is not None
        self.assertTrue(fb_ok._last_rim_flip_plan.used_measured_grasp_offset)
        self.assertAlmostEqual(fb_ok._last_rim_flip_plan.release_tcp_z_m, exp_meas_z + 0.003, places=6)
        # Cleared after release so stale grasp Z cannot bleed into a later standalone call
        self.assertIsNone(fb_ok._last_grasp_tcp_z_m)
        self.assertIsNone(fb_ok._last_grasp_floor_z_m)

        # 2b. Bad +15 mm (> 10 mm) grasp_tcp_z deviation refuses fail-closed, reopens, and lifts straight up!
        c_bad = _GraspZCell(z_bias_m=+0.015)
        fb_bad = FallbackPolicyRunner(cell=c_bad, estop_cell=c_bad, floor=fc, gripper_calib=gc, dry_run_motions=False)
        res_bad = fb_bad.grasp_and_lift_from_bin(
            threading.Event(), target_xyz=(cx, cy, floor_c + fb_bad.h_c_m), expected_color="blue"
        )
        self.assertFalse(res_bad.ok)
        self.assertEqual(res_bad.error_kind, "grasp_z_mismatch")
        self.assertIn("> 10 mm", res_bad.reason)
        self.assertTrue(c_bad.reopened_after_close)
        self.assertGreaterEqual(c_bad.tcp[2], fb_bad._effective_transit_z_m() - 1e-4)
        self.assertIsNone(fb_bad._last_grasp_tcp_z_m)


class TestLiveHardwareUpgrades151To162(unittest.TestCase):
    """Comprehensive tests for live-proven #151, #152, #154, #156, and #162 upgrades."""

    _ROOT = Path(__file__).resolve().parents[1]

    @classmethod
    def _real_configs(cls):
        fc = FloorConfig.load(cls._ROOT / "config" / "floor.json")
        gc = GripperCalibration.load(cls._ROOT / "config" / "gripper.json")
        poses = json.loads((cls._ROOT / "config" / "poses.json").read_text(encoding="utf-8"))
        return fc, gc, poses

    def test_151_squeeze_40n_cam2_held_pass_at_close_stop_and_orchestrator_accept(self) -> None:
        from cell_api import CellError
        from forgis import cell as cellmod, fk
        from forgis.cell import MoveRefused
        from forgis.fallback_pick import DEFAULT_CLOSE_FORCE_N, rotmat_to_quat_xyzw
        from forgis.ik_move import solve_pose_ik
        from forgis.orchestrator import StageResult

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        T_kit = fk.fk(q_kit)
        tcp_kit = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)

        fb0 = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        self.assertAlmostEqual(fb0.close_force_n, 40.0, places=3)
        self.assertAlmostEqual(DEFAULT_CLOSE_FORCE_N, 40.0, places=3)
        self.assertAlmostEqual(fb0.close_stop_actual_mm("blue"), 26.5, places=2)
        self.assertAlmostEqual(fb0.close_stop_actual_mm("blue", width_mm=60.0), 40.0, places=2)
        self.assertAlmostEqual(fb0.close_stop_actual_mm("beige"), 20.9, places=2)

        # 1. Live compressed close-stop reading (49.2 mm & 61.5 mm) + cam2 held PASSES run_stage2 at 40 N!
        for w_compressed in (gc.reading_m_for_actual_mm(26.5), 0.0615):
            with self.subTest(w_compressed=round(w_compressed, 4)):
                class _SqueezeCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.forces: list[float] = []

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                        self.tcp = list(pose)
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        self.forces.append(float(force))
                        if width < gc.command_m_for_actual_mm(50.0):
                            self.width = w_compressed
                        else:
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        is_open = self.width >= gc.open_width_m - 0.01
                        return _synth_cam2_held_jpeg("blue", held=(not is_open), open_jaws=is_open)

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c = _SqueezeCell()
                fb = FallbackPolicyRunner(cell=c, estop_cell=c, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])

                def _go_kit(_cell, *, pose="home", **_kw):
                    c.q = q_kit.copy()
                    c.tcp = list(tcp_kit)
                    return {"final_deg": poses["kit_above"]["joints_deg"]}

                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                        mock.patch.object(cellmod, "go_home", side_effect=_go_kit):
                    res = fb.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")
                self.assertTrue(res.ok, res.reason)
                self.assertTrue(res.verified_by_camera)
                self.assertAlmostEqual(c.forces[0], 18.0, places=2)  # pre-open at 18 N
                self.assertAlmostEqual(c.forces[1], 40.0, places=2)  # squeeze close at 40 N!

        # 2. KittingOrchestrator accepts verified_by_camera=True even with compressed 49.2 mm width (and still checks reopen!)
        for reopen_w, exp_ok in ((gc.open_width_m, True), (0.0492, False)):
            class _CamVerifiedRunner(DryRunPolicyRunner):
                def __init__(self, rw: float) -> None:
                    super().__init__(step_delay_s=0.0)
                    self.gripper_calib = gc
                    self._rw = rw

                def run_stage2(self, prompt, decision, stop_event, expected_color=None):
                    return StageResult(
                        ok=True,
                        reason="cam2 verified",
                        min_gripper_width_m=0.0492,
                        last_gripper_width_m=self._rw,
                        verified_by_camera=True,
                    )

            r_cv = _CamVerifiedRunner(reopen_w)
            orch = KittingOrchestrator(
                runner=r_cv,
                fallback_runner=r_cv,
                inspector=MockInspector(script=[InspectionVerdict("blue", True, 0.96, face="open")], delay_s=0.0),
                instruction="5 blue",
                max_cycles=1,
                inspect_log_dir=None,
            )
            orch.start()
            orch.wait(timeout=4.0)
            hist = orch.snapshot()["kit"]["history"]
            self.assertEqual(hist[0]["placed_ok"], exp_ok, f"reopen_w={reopen_w}: {hist[0]}")

        # 3. Straight-up IK fallback lift passes at close_stop (26.5 mm -> 49.2 mm reading), refuses at 0 mm empty!
        gz_blue = fb0.safe_grasp_z_m(cx, cy, width_mm=46.5)
        gquat, ok_q, _ = fb0.select_grasp_quat(cx, cy, gz_blue, tcp_sa[3:7], opening_mm=60.5, current_wrist3_rad=float(q_sa[5]))
        self.assertTrue(ok_q)
        q_at_grasp = solve_pose_ik(q_sa, [cx, cy, gz_blue, *gquat], max_joint_jump_rad=2.5)
        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"

        class _LiftOnlyCell:
            def __init__(self, w_m: float) -> None:
                self.q = q_at_grasp.copy()
                self.w_m = w_m

            def state(self) -> dict:
                T_c = fk.fk(self.q)
                return {
                    "mode": "ready",
                    "moving": False,
                    "position": self.q.tolist(),
                    "tcp_pose": list(T_c[:3, 3]) + rotmat_to_quat_xyzw(T_c[:3, :3]),
                }

            def move_l(self, *_a, **_kw) -> str:
                raise CellError(ur_refusal)

            def move_j(self, joints, **_kw) -> str:
                self.q = np.asarray(joints, dtype=float).copy()
                return "ok"

            def gripper_state(self) -> dict:
                return {"width": self.w_m}

        c_stop = _LiftOnlyCell(gc.reading_m_for_actual_mm(26.5))
        fb_stop = FallbackPolicyRunner(cell=c_stop, estop_cell=c_stop, floor=fc, gripper_calib=gc, dry_run_motions=False)
        fb_stop.lift_straight_up(0.25, raise_on_error=True)
        self.assertGreaterEqual(float(fk.fk(c_stop.q)[2, 3]), fb_stop._effective_transit_z_m() - 0.002)

        c_zero = _LiftOnlyCell(gc.empty_close_m)
        fb_zero = FallbackPolicyRunner(cell=c_zero, estop_cell=c_zero, floor=fc, gripper_calib=gc, dry_run_motions=False)
        with self.assertRaises(MoveRefused):
            fb_zero.lift_straight_up(0.25, raise_on_error=True)

    def test_151_cam2_verifier_traps_exposure_resolution_and_yubo_0034_fail_closed(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        # 1. Resolution invariance (640x480, 1024x768, 2048x1536) & Trap #2 (-45% exposure drop) across blue/black/beige!
        for col in ("blue", "black", "beige"):
            for sz in ((640, 480), (1024, 768)):
                ref = _synth_cam2_held_jpeg(col, held=True, open_jaws=False, exposure=1.0, size=sz)
                cur_dark = _synth_cam2_held_jpeg(col, held=True, open_jaws=False, exposure=0.55, size=sz)
                cur_bright = _synth_cam2_held_jpeg(col, held=True, open_jaws=False, exposure=1.30, size=sz)
                cur_empty = _synth_cam2_held_jpeg(col, held=False, open_jaws=False, exposure=1.0, size=sz)
                ok_d, r_d = verify_held_block_cam2(ref, cur_dark, col, stage="after_lift")
                ok_b, r_b = verify_held_block_cam2(ref, cur_bright, col, stage="before_release")
                ok_e, r_e = verify_held_block_cam2(ref, cur_empty, col, stage="after_lift")
                self.assertTrue(ok_d, f"{col} {sz} 0.55x failed: {r_d}")
                self.assertTrue(ok_b, f"{col} {sz} 1.30x failed: {r_b}")
                self.assertFalse(ok_e, f"{col} {sz} empty false positive: {r_e}")

        # 2. Trap #1: black block ref vs uniform dark table (V=22, g90=0), smooth shadowed bin wall (V=45, g90<10),
        #    and 0 mm fully-closed pink jaws filling SLOT_CORE (n_valid < 3456) MUST ALL reject!
        ref_blk = _synth_cam2_held_jpeg("black", held=True, open_jaws=False)
        dark_tbl = _synth_cam2_held_jpeg("black", held=False, open_jaws=False, bg_v=22)
        shad_bin = _synth_cam2_held_jpeg("black", held=False, open_jaws=False, bg_v=45)
        img_0mm = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_0mm, (250, 220), (390, 320), (170, 90, 235), -1)  # pink tips touching at 0 mm!
        zero_mm_jpg = cv2.imencode(".jpg", img_0mm)[1].tobytes()
        for lbl, cur_f in (("dark_table", dark_tbl), ("shadowed_bin", shad_bin), ("0mm_closed_pink", zero_mm_jpg)):
            ok_t, r_t = verify_held_block_cam2(ref_blk, cur_f, "black", stage="after_lift")
            self.assertFalse(ok_t, f"Trap #1 {lbl} false positive: {r_t}")

        # 3. Unreadable/corrupt cam2 at bottom, after lift, OR at destination -> cam2_verify_failed + ZERO high open!
        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        T_kit = fk.fk(q_kit)
        tcp_kit = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        held_jpg = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
        empty_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=False)

        for case_lbl, frames, exp_err, exp_high_opens in (
            ("corrupt_bottom", [b"not-a-jpeg", held_jpg], "cam2_verify_failed", 0),
            ("corrupt_after_lift", [held_jpg, b""], "cam2_verify_failed", 0),
            ("corrupt_at_dest", [held_jpg, held_jpg, b"corrupt"], "cam2_verify_failed", 0),
            ("dropped_in_transit", [held_jpg, held_jpg, empty_jpg], "dropped_in_transit", 0),
        ):
            with self.subTest(case=case_lbl):
                class _SeqCamCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.frames = list(frames)
                        self.closed_once = False
                        self.opens_after_close = 0

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if width < gc.command_m_for_actual_mm(50.0):
                            self.closed_once = True
                            self.width = 0.0492
                        else:
                            if self.closed_once:
                                self.opens_after_close += 1
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        if self.closed_once:
                            self.opens_after_close += 1
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        if not self.closed_once:
                            return _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)
                        return self.frames.pop(0) if self.frames else b""

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c = _SeqCamCell()
                fb = FallbackPolicyRunner(cell=c, estop_cell=c, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])

                def _go_kit(_cell, *, pose="home", **_kw):
                    c.q = q_kit.copy()
                    c.tcp = list(tcp_kit)
                    return {"final_deg": poses["kit_above"]["joints_deg"]}

                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                        mock.patch.object(cellmod, "go_home", side_effect=_go_kit):
                    res = fb.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")
                self.assertFalse(res.ok)
                self.assertEqual(res.error_kind, exp_err, res)
                self.assertEqual(c.opens_after_close, exp_high_opens, f"{case_lbl} must NEVER open over bin!")

        # 4. Gross stuck-open check after close (> preopen - 5 mm) -> missed_grasp at bottom!
        class _StuckOpenCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = gc.reading_m_for_actual_mm(60.5)
                self.wide_opened = False

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                return "ok"

            def gripper_move(self, width, force) -> dict:
                # Gripper refuses to close -> stays at preopen width!
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.wide_opened = True
                self.width = 0.138
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                # Up at transit height after gripper failed to close: jaws are empty (safe to reopen wide per R2!)
                return _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_so = _StuckOpenCell()
        fb_so = FallbackPolicyRunner(cell=c_so, estop_cell=c_so, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        res_so = fb_so.grasp_and_lift_from_bin(
            threading.Event(), expected_color="blue", target_xyz=[cx, cy, fc.z_at(cx, cy) + fb_so.h_c_m]
        )
        self.assertFalse(res_so.ok)
        self.assertEqual(res_so.error_kind, "missed_grasp")
        self.assertIn("stuck open", res_so.reason)
        self.assertTrue(c_so.wide_opened, "R2: confirmed-empty stuck_open MUST reopen WIDE at transit height!")
        self.assertGreaterEqual(c_so.width, 0.105)

    def test_151_dual_axis_short_to_long_and_30deg_widened_preopen_with_fail_closed_corner(self) -> None:
        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        sa_quat = list(poses["source_above"]["tcp_pose"][3:7])
        sb = fc.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)

        # 1. Center with short axis along Y -> prefers short (46.5 mm, 0 deg off, close_stop=26.5 mm, preopen=60.5 mm)
        p_short, ok_s, rsn_s = fb.select_grasp_plan(cx, cy, sa_quat, color="blue", block_short_yaw_rad=math.pi / 2.0)
        self.assertTrue(ok_s, rsn_s)
        assert p_short is not None
        self.assertEqual(p_short.side, "short")
        self.assertAlmostEqual(p_short.grasp_width_mm, 46.5, places=2)
        self.assertAlmostEqual(p_short.close_stop_mm, 26.5, places=2)
        self.assertAlmostEqual(p_short.align_off_deg, 0.0, places=2)

        # 2. Near X wall with short axis pointing into X wall -> falls back to long (60.0 mm, close_stop=40.0 mm,
        #    preopen=67.0 mm), passing check_bin_wall_clearance UNCHANGED, and _reopen_threshold_m scales for 60 mm!
        x_wall = sb.x_min + 0.055
        p_long, ok_l, rsn_l = fb.select_grasp_plan(x_wall, cy, sa_quat, color="blue", block_short_yaw_rad=0.0)
        self.assertTrue(ok_l, rsn_l)
        assert p_long is not None
        self.assertEqual(p_long.side, "long")
        self.assertAlmostEqual(p_long.grasp_width_mm, 60.0, places=2)
        self.assertAlmostEqual(p_long.close_stop_mm, 40.0, places=2)
        self.assertAlmostEqual(p_long.preopen_mm, 67.0, places=2)
        self.assertTrue(
            fb.check_bin_wall_clearance(x_wall, cy, p_long.grasp_z_m, opening_mm=p_long.preopen_mm, quat=p_long.quat)[0]
        )
        # Reopen threshold for 60 mm long grip is > 0.085 m (~87.5 mm), NOT clipped to 0.080 m!
        self.assertGreater(fb._reopen_threshold_m("blue", width_mm=60.0, preopen_mm=67.0), 0.085)

        # 3. Progressive <= 30 deg yaw relaxation with widened pre-open when exact 0 deg clips wall (beige square)!
        #    Position beige block at a yaw where 0 deg clips X wall, while rotating <= 30 deg widens pre-open & clears!
        found_relaxed = False
        for yaw_deg in range(5, 45, 3):
            p_rel, ok_r, _ = fb.select_grasp_plan(
                sb.x_min + 0.068, cy, sa_quat, color="beige", block_short_yaw_rad=math.radians(yaw_deg)
            )
            if ok_r and p_rel is not None and abs(p_rel.align_off_deg) > 0.0:
                self.assertLessEqual(abs(p_rel.align_off_deg), 30.0)
                self.assertGreater(p_rel.preopen_mm, fb.preopen_actual_mm("beige"))
                self.assertLessEqual(p_rel.preopen_mm, 67.0)
                self.assertTrue(
                    fb.check_bin_wall_clearance(
                        sb.x_min + 0.068, cy, p_rel.grasp_z_m, opening_mm=p_rel.preopen_mm, quat=p_rel.quat
                    )[0]
                )
                found_relaxed = True
                break
        self.assertTrue(found_relaxed, "expected <= 30 deg yaw relaxation with widened pre-open to find a wall-safe pose")

        # 4. Tight corner where NEITHER short +-30 deg NOR long +-30 deg clears walls -> still refuses fail-closed!
        p_fail, ok_f, _ = fb.select_grasp_plan(sb.x_min + 0.020, sb.y_min + 0.020, sa_quat, color="blue", block_short_yaw_rad=0.0)
        self.assertFalse(ok_f)
        self.assertIsNone(p_fail)

    def test_152_154_post_release_stuck_on_tip_shake_off_recovery_and_strong_blue_exclusion(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import MAX_WRIST3_FROM_HOME_DEG, rotmat_to_quat_xyzw

        # 1. Pure-CV post-release check (same-pose exposure-robust 0.65x..1.35x + pose-free)
        empty_ref = _synth_cam2_held_jpeg("black", held=False, open_jaws=True, exposure=1.0)
        for gain in (0.65, 1.0, 1.35):
            clean_f = _synth_cam2_held_jpeg("black", held=False, open_jaws=True, exposure=gain)
            stuck_f = _synth_cam2_held_jpeg("black", held=False, open_jaws=True, hooked_color="black", exposure=gain)
            ok_c, r_c = assess_post_release_empty_cam2(clean_f, empty_ref_bgr=empty_ref, color="black")
            ok_s, r_s = assess_post_release_empty_cam2(stuck_f, empty_ref_bgr=empty_ref, color="black")
            self.assertTrue(ok_c, f"same-pose clean gain={gain}: {r_c}")
            self.assertFalse(ok_s, f"same-pose stuck gain={gain}: {r_s}")
        self.assertTrue(assess_post_release_empty_cam2(empty_ref, empty_ref_bgr=None, color="black")[0])
        self.assertFalse(
            assess_post_release_empty_cam2(
                _synth_cam2_held_jpeg("black", held=False, open_jaws=True, hooked_color="black"),
                empty_ref_bgr=None,
                color="black",
            )[0]
        )

        # 2. Live KIT release: (a) hooked block CLEARS after shake-off recovery (relative wrist_3 clamped inside cable limits),
        #    (b) persistent hooked block HALTS fail-closed with error_kind="block_stuck_on_tip" & drop count NOT incremented!
        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        T_kit = fk.fk(q_kit)
        tcp_kit = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])
        home_w3_deg = float(poses["home"]["joints_deg"][5])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)

        for clear_after_n, exp_ok, exp_err in ((3, True, ""), (99, False, "block_stuck_on_tip")):
            with self.subTest(clear_after_n=clear_after_n):
                class _HookedReleaseCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.released = False
                        self.post_checks = 0
                        self.move_j_twists: list[float] = []

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        return "ok"

                    def move_j(self, joints, **_kw) -> str:
                        self.q = np.asarray(joints, dtype=float).copy()
                        self.move_j_twists.append(math.degrees(float(self.q[5])))
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if width < gc.command_m_for_actual_mm(50.0):
                            self.width = 0.0492
                        else:
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.released = True
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        if not self.released:
                            return _synth_cam2_held_jpeg("black", held=True, open_jaws=False)
                        self.post_checks += 1
                        still_hooked = self.post_checks <= clear_after_n
                        return _synth_cam2_held_jpeg(
                            "black", held=False, open_jaws=True, hooked_color=("black" if still_hooked else None)
                        )

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c = _HookedReleaseCell()
                fb = FallbackPolicyRunner(cell=c, estop_cell=c, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                fb._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb.h_c_m])

                def _go_kit(_cell, *, pose="home", **_kw):
                    c.q = q_kit.copy()
                    c.tcp = list(tcp_kit)
                    return {"final_deg": poses["kit_above"]["joints_deg"]}

                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                        mock.patch.object(cellmod, "go_home", side_effect=_go_kit):
                    res = fb.run_stage2("place black", RouteDecision.KIT, threading.Event(), expected_color="black")
                self.assertEqual(res.ok, exp_ok, res.reason)
                self.assertEqual(res.error_kind, exp_err)
                # Relative wrist_3 twists ran and stayed strictly within +-MAX_WRIST3_FROM_HOME_DEG of home!
                self.assertGreaterEqual(len(c.move_j_twists), 2)
                for j6_deg in c.move_j_twists:
                    self.assertLessEqual(abs(j6_deg - home_w3_deg), MAX_WRIST3_FROM_HOME_DEG + 1e-3)
                self.assertEqual(fb._kit_drop_count, 1 if exp_ok else 0)

        # 3. strong_blue (S >= 110) excluded from black mask (dark blue never reads as black; cool-LED black preserved!)
        #    + detect_blocks(..., target_color="blue") strictly isolates blue from closer black neighbour!
        img_col = np.full((768, 1024, 3), (155, 155, 155), dtype=np.uint8)
        # Dark shadowed blue block (HSV ~ H=115, S=165, V=48 -> overlaps old V<=68 black unless strong_blue excluded!)
        dark_blue_bgr = tuple(int(v) for v in cv2.cvtColor(np.array([[[115, 165, 48]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0])
        # Cool-LED black block (HSV ~ H=110, S=75, V=30 -> MUST still be detected as black!)
        cool_blk_bgr = tuple(int(v) for v in cv2.cvtColor(np.array([[[110, 75, 30]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0])
        cv2.rectangle(img_col, (340, 200), (430, 290), dark_blue_bgr, -1)
        cv2.rectangle(img_col, (500, 200), (590, 290), cool_blk_bgr, -1)
        dets_all = detect_blocks(img_col)
        self.assertEqual(sorted(d.color for d in dets_all), ["black", "blue"])
        dets_blue_only = detect_blocks(img_col, target_color="blue")
        self.assertEqual([d.color for d in dets_blue_only], ["blue"])
        dets_blk_only = detect_blocks(img_col, target_color="black")
        self.assertEqual([d.color for d in dets_blk_only], ["black"])

    def test_162_unconditional_servo_stop_exclusion_list_reject_xy_zero_and_sobel_res_invariance(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import EXCLUDED_TARGET_RADIUS_M, pose_to_matrix, rotmat_to_quat_xyzw
        from forgis.orchestrator import RECOVERABLE_STAGE2_ERRORS

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])

        # 1. Unconditional _safe_servo_stop() in BOTH LiveCellPolicyRunner AND FallbackPolicyRunner even when mode == "ready"!
        class _ReadyServoCell:
            def __init__(self) -> None:
                self.events: list[str] = []
                self.tcp = [0.22, 0.58, 0.14, *tcp_sa[3:7]]

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(self.tcp)}

            def servo_stop(self) -> str:
                self.events.append("servo_stop")
                return "ok"

            def move_l(self, pose, **_kw) -> str:
                self.events.append("move_l")
                self.tcp = list(pose)
                return "ok"

            def gripper_state(self) -> dict:
                return {"width": gc.open_width_m}

        c_live = _ReadyServoCell()
        lr = LiveCellPolicyRunner(cell=c_live, estop_cell=c_live, policy_fn=None)
        lr.lift_straight_up(0.25)
        self.assertEqual(c_live.events[:2], ["servo_stop", "move_l"])

        c_fb = _ReadyServoCell()
        fb_l = FallbackPolicyRunner(cell=c_fb, estop_cell=c_fb, floor=fc, gripper_calib=gc, dry_run_motions=False)
        fb_l.lift_straight_up(0.25)
        self.assertEqual(c_fb.events[:2], ["servo_stop", "move_l"])

        # 2. dropped_in_transit is NOT recoverable (must halt in Stage.ERROR!)
        self.assertNotIn("dropped_in_transit", RECOVERABLE_STAGE2_ERRORS)

        # 3. Per-run exclusion list (_excluded_targets_xy, 25 mm XY radius): after block A is excluded, survey skips A & picks B!
        calib = FisheyeCalibration.load()
        sb = fc.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)
        pt_a = (cx, cy - 0.045)
        pt_b = (cx, cy + 0.045)
        self.assertGreater(math.hypot(pt_a[0] - pt_b[0], pt_a[1] - pt_b[1]), 2.0 * EXCLUDED_TARGET_RADIUS_M)

        def _render_two_blocks(tcp: list[float]) -> bytes:
            iw, ih = 1024, 768
            img = np.full((ih, iw, 3), (155, 155, 155), dtype=np.uint8)
            base_T_cam = pose_to_matrix(tcp) @ calib.tcp_T_camera
            cam_T_base = np.linalg.inv(base_T_cam)
            K_s = calib.scaled_K(iw, ih)
            for bx, by in (pt_a, pt_b):
                bz = fc.z_at(bx, by) + 0.0012
                pts_3d = np.array(
                    [[bx - 0.023, by - 0.030, bz], [bx + 0.023, by - 0.030, bz], [bx + 0.023, by + 0.030, bz], [bx - 0.023, by + 0.030, bz]],
                    dtype=float,
                )
                pts_cam = (cam_T_base[:3, :3] @ pts_3d.T).T + cam_T_base[:3, 3]
                uv, _ = cv2.fisheye.projectPoints(pts_cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K_s, calib.D)
                cv2.fillConvexPoly(img, np.round(uv.reshape(-1, 2)).astype(np.int32), (205, 85, 25))
            # Render realistic open pink fingertips in bottom half (y=0.60..0.74, outside detect_blocks ROI; #221 #3)
            cv2.rectangle(img, (int(0.25 * iw), int(0.60 * ih)), (int(0.375 * iw), int(0.74 * ih)), (170, 90, 235), -1)
            cv2.rectangle(img, (int(0.625 * iw), int(0.60 * ih)), (int(0.75 * iw), int(0.74 * ih)), (170, 90, 235), -1)
            return cv2.imencode(".jpg", img)[1].tobytes()

        class _TwoBlockCell:
            def __init__(self) -> None:
                self.tcp = list(tcp_sa)

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                return "ok"

            def gripper_open(self) -> dict:
                return {"width": gc.open_width_m}

            def gripper_state(self) -> dict:
                return {"width": gc.open_width_m}

            def image(self, _cam: str) -> bytes:
                return _render_two_blocks(self.tcp)

        c2b = _TwoBlockCell()
        fb_ex = FallbackPolicyRunner(cell=c2b, estop_cell=c2b, calib=calib, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        fb_ex.record_excluded_target(pt_a)
        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", return_value={"final_deg": poses["source_above"]["joints_deg"]}):
            r1 = fb_ex.run_stage1("pick blue", threading.Event(), needed_colors=["blue"])
        self.assertTrue(r1.ok, r1.reason)
        assert fb_ex._target_xyz is not None
        self.assertLess(math.hypot(float(fb_ex._target_xyz[0]) - pt_b[0], float(fb_ex._target_xyz[1]) - pt_b[1]), 0.020)
        fb_ex.reset_flip_state()
        self.assertEqual(fb_ex._excluded_targets_xy, [])

        # 4. Reject release XY spread == (0.0, 0.0) for all drop indices; KIT still spreads +-15 mm!
        for idx in range(9):
            self.assertEqual(fb_ex._release_xy_offset_m(RouteDecision.REJECT, drop_index=idx), (0.0, 0.0))
        self.assertEqual(fb_ex._release_xy_offset_m(RouteDecision.KIT, drop_index=1), (0.015, 0.0))

        # 5. Resolution-invariant Sobel black-shadow rejection across 640x480, 1024x768, and 2048x1536!
        base_1024 = np.full((768, 1024, 3), (155, 155, 155), dtype=np.uint8)
        blur_1024 = base_1024.copy()
        cv2.rectangle(blur_1024, (460, 220), (540, 300), (28, 28, 28), -1)
        blur_1024 = cv2.GaussianBlur(blur_1024, (35, 35), 9.0)
        crisp_1024 = base_1024.copy()
        cv2.rectangle(crisp_1024, (460, 220), (540, 300), (14, 14, 16), -1)
        for wh in ((640, 480), (1024, 768), (2048, 1536)):
            interp = cv2.INTER_AREA if wh[0] < 1024 else cv2.INTER_LINEAR
            self.assertEqual(detect_blocks(cv2.resize(blur_1024, wh, interpolation=interp)), [], f"blur shadow leaked at {wh}")
            self.assertEqual(
                [d.color for d in detect_blocks(cv2.resize(crisp_1024, wh, interpolation=interp))],
                ["black"],
                f"crisp black missed at {wh}",
            )

    def test_167_reject_staging_wrist3_shake_pink_contact_and_inspector_signature(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import MAX_WRIST3_FROM_HOME_DEG, rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        home_w3_deg = float(poses["home"]["joints_deg"][5])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)

        # 1. Phase-2 wrist_3 shake-off executes move_j twists at BOTH real reject_above (x=+0.543 m) AND
        #    real staging_above (x=+0.539 m), passing workspace_x_m through _verify_samples_with_fk_fence!
        for pose_name, dec, fmode in (
            ("reject_above", RouteDecision.REJECT, "rim"),
            ("staging_above", RouteDecision.FLIP, "tilt"),
        ):
            with self.subTest(shake_station=pose_name):
                q_dest = np.radians(poses[pose_name]["joints_deg"])
                T_dest = fk.fk(q_dest)
                tcp_dest = list(T_dest[:3, 3]) + rotmat_to_quat_xyzw(T_dest[:3, :3])
                self.assertGreater(tcp_dest[0], 0.45, f"{pose_name} x must exceed default fk.WORKSPACE_X_M (+0.45)")

                class _OuterStationShakeCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.released = False
                        self.post_checks = 0
                        self.move_j_twists: list[float] = []

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        return "ok"

                    def move_j(self, joints, **_kw) -> str:
                        self.q = np.asarray(joints, dtype=float).copy()
                        self.move_j_twists.append(math.degrees(float(self.q[5])))
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        self.width = 0.0492 if width < gc.command_m_for_actual_mm(50.0) else gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.released = True
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        if not self.released:
                            return _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
                        self.post_checks += 1
                        still_hooked = self.post_checks <= 3  # clears on wrist_3 twist round 1!
                        return _synth_cam2_held_jpeg(
                            "blue", held=False, open_jaws=True, hooked_color=("blue" if still_hooked else None)
                        )

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c_sh = _OuterStationShakeCell()
                fb_sh = FallbackPolicyRunner(
                    cell=c_sh,
                    estop_cell=c_sh,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    flip_mode=fmode,
                    push_over_standing=False,
                    settle_s=0.0,
                )
                fb_sh._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb_sh.h_c_m])

                def _go_dest(_cell, *, pose="home", **_kw):
                    self.assertEqual(pose, pose_name)
                    c_sh.q = q_dest.copy()
                    c_sh.tcp = list(tcp_dest)
                    return {"final_deg": poses[pose_name]["joints_deg"]}

                with mock.patch.object(cellmod, "load_pose", return_value=list(poses[pose_name]["joints_deg"])), \
                        mock.patch.object(cellmod, "go_home", side_effect=_go_dest):
                    res_sh = fb_sh.run_stage2(f"drop {pose_name}", dec, threading.Event(), expected_color="blue")
                self.assertTrue(res_sh.ok, res_sh.reason)
                self.assertGreaterEqual(len(c_sh.move_j_twists), 3, f"{pose_name} skipped wrist_3 twists!")
                for j6_deg in c_sh.move_j_twists:
                    self.assertLessEqual(abs(j6_deg - home_w3_deg), MAX_WRIST3_FROM_HOME_DEG + 1e-3)

        # 2. Path 2B pink_contact: background blue block inside tip window (y=330..405) NOT touching pink tip
        #    MUST return empty_ok=True (0 FP), while a hooked blue block touching the pink tip returns empty_ok=False!
        w, h = 1024, 768
        img_bg_blue = np.full((h, w, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_bg_blue, (int(0.25 * w), int(0.55 * h)), (int(0.375 * w), int(0.69 * h)), (170, 90, 235), -1)
        cv2.rectangle(img_bg_blue, (int(0.625 * w), int(0.55 * h)), (int(0.75 * w), int(0.69 * h)), (170, 90, 235), -1)
        # Draw textured blue block in upper part of left tip window (x=395..485, y=335..400), > 20 px clear of pink tip (y>=422)
        cv2.rectangle(img_bg_blue, (395, 335), (485, 400), (205, 85, 25), -1)
        for rx in (415, 440, 465):
            cv2.line(img_bg_blue, (rx, 337), (rx, 398), (130, 45, 10), 2)
        ok_bg, rsn_bg = assess_post_release_empty_cam2(img_bg_blue, empty_ref_bgr=None, color="blue")
        self.assertTrue(ok_bg, f"background blue block not touching pink tip falsely flagged stuck: {rsn_bg}")

        hooked_blue = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True, hooked_color="blue", size=(1024, 768))
        ok_hk, rsn_hk = assess_post_release_empty_cam2(hooked_blue, empty_ref_bgr=None, color="blue")
        self.assertFalse(ok_hk, f"hooked blue block touching pink tip missed: {rsn_hk}")
        self.assertIn("contact=", rsn_hk)

        # 3. Orchestrator uses inspect.signature for expected_color: NEVER swallows an internal TypeError inside
        #    an expected_color-capable inspector, while 1-arg inspectors still run cleanly without expected_color!
        class _CandRunner(DryRunPolicyRunner):
            def __init__(self) -> None:
                super().__init__(step_delay_s=0.0)
                self._target_candidate = BlockDetection("blue", 320.0, 240.0, 1000.0, 0.0, (300, 220, 40, 40))

        class _BuggyExpectedColorInspector:
            def __init__(self) -> None:
                self.calls = 0

            def inspect(self, image_jpeg: bytes, *, expected_color: str | None = None) -> InspectionVerdict:
                self.calls += 1
                raise TypeError("internal bug inside expected_color-capable inspector")

        buggy_insp = _BuggyExpectedColorInspector()
        orch_bug = KittingOrchestrator(
            runner=_CandRunner(),
            fallback_runner=_CandRunner(),
            inspector=buggy_insp,
            instruction="5 blue",
            max_cycles=1,
            hover_only=True,
            inspect_log_dir=None,
        )
        orch_bug.start()
        orch_bug.wait(timeout=3.0)
        self.assertEqual(buggy_insp.calls, 1, "must NOT catch internal TypeError and retry without expected_color")
        self.assertEqual(orch_bug.snapshot()["stage"], Stage.ERROR.value)

        class _OneArgInspector:
            def __init__(self) -> None:
                self.calls = 0

            def inspect(self, image_jpeg: bytes) -> InspectionVerdict:
                self.calls += 1
                return InspectionVerdict("blue", True, 0.96, face="open")

        one_insp = _OneArgInspector()
        orch_1arg = KittingOrchestrator(
            runner=_CandRunner(),
            fallback_runner=_CandRunner(),
            inspector=one_insp,
            instruction="5 blue",
            max_cycles=1,
            hover_only=True,
            inspect_log_dir=None,
        )
        orch_1arg.start()
        orch_1arg.wait(timeout=3.0)
        self.assertEqual(one_insp.calls, 1)
        self.assertNotEqual(orch_1arg.snapshot()["stage"], Stage.ERROR.value)

    def test_189_m1_m2_m3_cam2_three_state_uncertain_never_opens_and_start_jaw_guard(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        target_pt = [cx, cy, fc.z_at(cx, cy) + 0.0012]

        # Helper: draw a black block rotated 25 deg in SLOT_CORE (textured dark block still held -> grad_ncc < 0.38!)
        def _rot25_black_jpeg() -> bytes:
            w, h = 640, 480
            img = np.full((h, w, 3), 145, dtype=np.uint8)
            cv2.rectangle(img, (int(0.35 * w), int(0.49 * h)), (int(0.44 * w), int(0.64 * h)), (170, 90, 235), -1)
            cv2.rectangle(img, (int(0.56 * w), int(0.49 * h)), (int(0.65 * w), int(0.64 * h)), (170, 90, 235), -1)
            patch = np.zeros((h, w, 3), dtype=np.uint8)
            mask = np.zeros((h, w), dtype=np.uint8)
            bx0, by0, bx1, by1 = int(0.452 * w), int(0.505 * h), int(0.544 * w), int(0.620 * h)
            cv2.rectangle(patch, (bx0, by0), (bx1, by1), (20, 20, 22), -1)
            cv2.rectangle(mask, (bx0, by0), (bx1, by1), 255, -1)
            # Distinctive diagonal ribs/screws so rotating 25 deg drops Sobel template NCC well below 0.38 while g90 stays high!
            for ry in range(by0 + 5, by1 - 4, 9):
                cv2.line(patch, (bx0 + 4, ry), (bx1 - 4, ry), (55, 55, 58), 2)
            M = cv2.getRotationMatrix2D((0.5 * (bx0 + bx1), 0.5 * (by0 + by1)), 25.0, 1.0)
            patch_r = cv2.warpAffine(patch, M, (w, h), flags=cv2.INTER_LINEAR)
            mask_r = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
            img[mask_r > 0] = patch_r[mask_r > 0]
            return cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()

        # Helper: smaller blue bottom ref (frac ~ 0.30) vs larger blue lifted frame (frac ~ 0.85 -> ratio ~ 2.8 > 2.2!)
        def _small_blue_ref_jpeg() -> bytes:
            w, h = 640, 480
            img = np.full((h, w, 3), 145, dtype=np.uint8)
            cv2.rectangle(img, (int(0.35 * w), int(0.49 * h)), (int(0.44 * w), int(0.64 * h)), (170, 90, 235), -1)
            cv2.rectangle(img, (int(0.56 * w), int(0.49 * h)), (int(0.65 * w), int(0.64 * h)), (170, 90, 235), -1)
            cv2.rectangle(img, (int(0.470 * w), int(0.525 * h)), (int(0.528 * w), int(0.590 * h)), (205, 85, 25), -1)
            return cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()

        ref_blk = _synth_cam2_held_jpeg("black", held=True, open_jaws=False)
        rot25_blk = _rot25_black_jpeg()
        small_blue = _small_blue_ref_jpeg()
        full_blue = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
        hooked_blue = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True, hooked_color="blue")
        empty_blk = _synth_cam2_held_jpeg("black", held=False, open_jaws=False)

        # M1a. Rotated-25 deg black block -> status == "uncertain" (NEVER "empty"!)
        st_rot, rsn_rot = classify_held_block_cam2(ref_blk, rot25_blk, "black", stage="after_lift")
        self.assertEqual(st_rot, "uncertain", rsn_rot)
        self.assertIn("grad_ncc", rsn_rot)
        ok_rot, _ = verify_held_block_cam2(ref_blk, rot25_blk, "black", stage="after_lift")
        self.assertFalse(ok_rot)

        # M1b. ratio > 2.2 colored block -> status == "uncertain" (NEVER "empty"!)
        st_hi, rsn_hi = classify_held_block_cam2(small_blue, full_blue, "blue", stage="after_lift")
        self.assertEqual(st_hi, "uncertain", rsn_hi)
        self.assertIn("ratio", rsn_hi)

        # M1c. Both unmatched mass in slot AND pure pink_contact (outside SLOT_CORE) -> status == "uncertain" (NEVER "empty"!)
        st_mass, rsn_mass = classify_held_block_cam2(full_blue, hooked_blue, "blue", stage="after_lift")
        self.assertEqual(st_mass, "uncertain", rsn_mass)
        img_pk_only = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_pk_only, (int(0.25 * 640), int(0.55 * 480)), (int(0.375 * 640), int(0.69 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_pk_only, (int(0.625 * 640), int(0.55 * 480)), (int(0.75 * 640), int(0.69 * 480)), (170, 90, 235), -1)
        # Hooked blue block touching inner face of left pink tip (x=240..284, strictly outside SLOT_CORE x=287..350!)
        cv2.rectangle(img_pk_only, (240, 235), (284, 305), (205, 85, 25), -1)
        for rx in (250, 262, 274):
            cv2.line(img_pk_only, (rx, 238), (rx, 302), (125, 45, 10), 2)
        pk_only_jpg = cv2.imencode(".jpg", img_pk_only, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        st_pk, rsn_pk = classify_held_block_cam2(full_blue, pk_only_jpg, "blue", stage="after_lift")
        self.assertEqual(st_pk, "uncertain", rsn_pk)
        self.assertIn("pink_contact", rsn_pk)

        # M1d. Clearly empty slot -> status == "empty"
        st_emp, rsn_emp = classify_held_block_cam2(ref_blk, empty_blk, "black", stage="after_lift")
        self.assertEqual(st_emp, "empty", rsn_emp)

        # M1d-2 (#198): Real-bench floor-corner blue (frac~0.18), shadowed bin wall (black frac~0.30), and small floor
        # blue behind closed tip (area ~ 3200 px @ 1024x768 < 5500 px) on missed lifts MUST cleanly return "empty"
        # (0 false "uncertain" halts), while heavy unmatched colored mass (frac~0.36) still returns "uncertain"!
        img_floor_corner_blue = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_floor_corner_blue, (int(0.35 * 640), int(0.49 * 480)), (int(0.44 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_floor_corner_blue, (int(0.56 * 640), int(0.49 * 480)), (int(0.65 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        # Small floor-blue corner in SLOT_CORE (frac ~ 0.18, s_med < 110 so cur.occupied=False, < 0.30 uncertain cutoff)
        cv2.rectangle(img_floor_corner_blue, (292, 244), (318, 270), (190, 125, 95), -1)
        fc_blue_jpg = cv2.imencode(".jpg", img_floor_corner_blue, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        st_fcb, rsn_fcb = classify_held_block_cam2(full_blue, fc_blue_jpg, "blue", stage="after_lift")
        self.assertEqual(st_fcb, "empty", rsn_fcb)

        img_small_floor_tip = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_small_floor_tip, (int(0.35 * 640), int(0.49 * 480)), (int(0.44 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_small_floor_tip, (int(0.56 * 640), int(0.49 * 480)), (int(0.65 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        # Small floor blue touching closed left tip outside SLOT_CORE: 30x40 = 1200 px @ 640x480 (~3072 px < 5500 @ 1024x768)
        cv2.rectangle(img_small_floor_tip, (265, 250), (295, 290), (205, 85, 25), -1)
        for rx in (272, 282):
            cv2.line(img_small_floor_tip, (rx, 252), (rx, 288), (125, 45, 10), 2)
        small_tip_jpg = cv2.imencode(".jpg", img_small_floor_tip, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        st_smt, rsn_smt = classify_held_block_cam2(full_blue, small_tip_jpg, "blue", stage="after_lift")
        self.assertEqual(st_smt, "empty", rsn_smt)

        img_shadow_wall = np.full((480, 640, 3), 145, dtype=np.uint8)
        # Out-of-focus shadowed dark bin wall covering ~20% of SLOT_CORE (matches real 013002 frac=0.21 < 0.22,
        # soft background edge so grad_ncc stays well below real held-block template match >= 0.45)
        cv2.fillPoly(
            img_shadow_wall,
            [np.array([[284, 234], [356, 241], [356, 255], [284, 249]], dtype=np.int32)],
            (22, 22, 24),
        )
        img_shadow_wall = cv2.GaussianBlur(img_shadow_wall, (9, 9), 0)
        cv2.rectangle(img_shadow_wall, (int(0.35 * 640), int(0.49 * 480)), (int(0.44 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_shadow_wall, (int(0.56 * 640), int(0.49 * 480)), (int(0.65 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        shad_wall_jpg = cv2.imencode(".jpg", img_shadow_wall, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        st_sw, rsn_sw = classify_held_block_cam2(ref_blk, shad_wall_jpg, "black", stage="after_lift")
        self.assertEqual(st_sw, "empty", rsn_sw)

        # Heavy unmatched blue mass (frac ~ 0.38 >= 0.30, muted blue saturation s_med ~ 107 in [105, 110) so
        # cur.occupied=False while above grey bin-floor S=53..56 gate (4)) -> "uncertain"
        img_heavy_unmatched = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_heavy_unmatched, (int(0.35 * 640), int(0.49 * 480)), (int(0.44 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_heavy_unmatched, (int(0.56 * 640), int(0.49 * 480)), (int(0.65 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_heavy_unmatched, (295, 245), (343, 285), (188, 126, 110), -1)
        for ry in range(250, 282, 6):
            cv2.line(img_heavy_unmatched, (297, ry), (341, ry), (150, 99, 87), 2)
        heavy_um_jpg = cv2.imencode(".jpg", img_heavy_unmatched, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        st_hum, rsn_hum = classify_held_block_cam2(full_blue, heavy_um_jpg, "blue", stage="after_lift")
        self.assertEqual(st_hum, "uncertain", rsn_hum)
        self.assertIn("unmatched", rsn_hum)

        # M1e. Live grasp_and_lift_from_bin: on "uncertain" (rotated-25 deg black, ratio > 2.2, pink_contact),
        #      jaws MUST STAY CLOSED (0 opens_after_close) & fatal cam2_verify_failed; ONLY opens on "empty"!
        for lbl, col, frames, exp_err, exp_opens in (
            ("rot25_black_uncertain", "black", [ref_blk, rot25_blk], "cam2_verify_failed", 0),
            ("ratio_gt_2.2_uncertain", "blue", [small_blue, full_blue], "cam2_verify_failed", 0),
            ("pink_contact_uncertain", "blue", [full_blue, hooked_blue], "cam2_verify_failed", 0),
            ("clean_empty_reopens", "black", [ref_blk, empty_blk], "dropped_on_lift", 1),
        ):
            with self.subTest(m1_case=lbl):
                class _M1Cell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.frames = list(frames)
                        self.closed_once = False
                        self.opens_after_close = 0

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if width < gc.command_m_for_actual_mm(50.0):
                            self.closed_once = True
                            self.width = 0.0492
                        else:
                            if self.closed_once:
                                self.opens_after_close += 1
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        if self.closed_once:
                            self.opens_after_close += 1
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        return self.frames.pop(0) if self.frames else b""

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c1 = _M1Cell()
                fb1 = FallbackPolicyRunner(cell=c1, estop_cell=c1, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                res1 = fb1.grasp_and_lift_from_bin(threading.Event(), expected_color=col, target_xyz=target_pt)
                self.assertFalse(res1.ok)
                self.assertEqual(res1.error_kind, exp_err, res1)
                self.assertEqual(c1.opens_after_close, exp_opens, f"{lbl}: opens_after_close mismatch")

        # M2a. rim_above "uncertain" (rotated-25 deg black block) -> fatal cam2_verify_failed (NOT dropped_before_flip!),
        #      jaws stay CLOSED, and KittingOrchestrator halts Stage.ERROR instead of looping to Stage 1!
        class _RimUncertainCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = 0.0492
                self.open_calls = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                return "ok"

            def gripper_open(self) -> dict:
                self.open_calls += 1
                self.width = 0.138
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return rot25_blk

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_ru = _RimUncertainCell()
        fb_ru = FallbackPolicyRunner(cell=c_ru, estop_cell=c_ru, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        res_ru = fb_ru.rim_ledge_flip_held_block(
            threading.Event(), color="black", ref_cam2=assess_held_slot_cam2(ref_blk, "black", stage="bottom"), settle_s=0.0
        )
        self.assertFalse(res_ru.ok)
        self.assertEqual(res_ru.error_kind, "cam2_verify_failed", res_ru)
        self.assertEqual(c_ru.open_calls, 0, "rim_above uncertain MUST keep jaws closed!")

        # M2b + M3 + #221 #2. Restart after fatal halt: closed held block, corrupt cam2, AND 138 mm hooked block ALL
        #                     refuse with jaws_occupied_at_start (0 opens); ONLY clean empty 138 mm open jaws proceed!
        clean_open_138 = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)
        for case_lbl, init_w, cam_bytes, exp_ok, exp_err, exp_opens in (
            ("closed_on_held_block_refused", 0.0492, full_blue, False, "jaws_occupied_at_start", 0),
            ("closed_corrupt_cam2_refused", 0.0492, b"corrupt-jpeg", False, "jaws_occupied_at_start", 0),
            ("wide_138mm_hooked_block_refused", 0.138, hooked_blue, False, "jaws_occupied_at_start", 0),
            ("already_wide_open_138mm_clean_allowed", 0.138, clean_open_138, False, "empty_survey", 1),
        ):
            with self.subTest(start_guard=case_lbl):
                class _RestartCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = init_w
                        self.open_calls = 0

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.open_calls += 1
                        self.width = 0.138
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        return cam_bytes

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c_rst = _RestartCell()
                fb_rst = FallbackPolicyRunner(cell=c_rst, estop_cell=c_rst, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                with mock.patch.object(cellmod, "load_pose", return_value=list(poses["source_above"]["joints_deg"])), \
                        mock.patch.object(cellmod, "go_home", return_value={"final_deg": poses["source_above"]["joints_deg"]}):
                    r_rst = fb_rst.run_stage1("pick blue", threading.Event(), needed_colors=["blue"])
                self.assertEqual(r_rst.ok, exp_ok)
                self.assertEqual(r_rst.error_kind, exp_err, r_rst)
                self.assertEqual(c_rst.open_calls, exp_opens, f"{case_lbl}: unexpected gripper_open count")

        # Verify KittingOrchestrator halts in Stage.ERROR on jaws_occupied_at_start (never retries / drops block!)
        c_orch_rst = _RimUncertainCell()
        c_orch_rst.image = lambda _cam: full_blue  # type: ignore[method-assign]
        fb_orch_rst = FallbackPolicyRunner(
            cell=c_orch_rst, estop_cell=c_orch_rst, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0
        )
        with mock.patch.object(cellmod, "load_pose", return_value=list(poses["source_above"]["joints_deg"])), \
                mock.patch.object(cellmod, "go_home", return_value={"final_deg": poses["source_above"]["joints_deg"]}):
            orch_rst = KittingOrchestrator(
                runner=fb_orch_rst,
                fallback_runner=fb_orch_rst,
                inspector=MockInspector(script=[InspectionVerdict("blue", True, 0.99, face="open")], delay_s=0.0),
                instruction="5 blue",
                max_cycles=2,
                inspect_log_dir=None,
            )
            orch_rst.start()
            orch_rst.wait(timeout=5.0)
        snap_rst = orch_rst.snapshot()
        self.assertEqual(snap_rst["stage"], Stage.ERROR.value)
        self.assertEqual(c_orch_rst.open_calls, 0, "orchestrator restart MUST NOT open occupied jaws!")

        # 0 mm closed empty jaws (touching pink tips fill SLOT_CORE: n_valid < min_valid_px) allowed cleanly!
        img_0mm = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_0mm, (250, 220), (390, 320), (170, 90, 235), -1)
        zero_jpg = cv2.imencode(".jpg", img_0mm)[1].tobytes()

        class _ClosedEmptyCell:
            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}

            def gripper_state(self) -> dict:
                return {"width": gc.empty_close_m}

            def image(self, _cam: str) -> bytes:
                return zero_jpg

        fb_ce = FallbackPolicyRunner(cell=_ClosedEmptyCell(), floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        ok_ce, note_ce = fb_ce._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")
        self.assertTrue(ok_ce, note_ce)

        # #198 HIGH #1 regression: shadowed grey bin wall (black frac ~ 0.35, g90 >= 40) & distant floor blue
        # (blue frac ~ 0.24) with 2 clean open pink tips at w = 84.0 mm & 90.6 mm (< 105 mm) MUST PASS start-jaw guard,
        # while a real held block (frac >= 0.65) at w = 49.2 mm & 84.0 mm MUST REFUSE!
        img_open_wall = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_open_wall, (int(0.25 * 640), int(0.55 * 480)), (int(0.375 * 640), int(0.69 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_open_wall, (int(0.625 * 640), int(0.55 * 480)), (int(0.75 * 640), int(0.69 * 480)), (170, 90, 235), -1)
        # Shadowed bin wall (~35% of SLOT_CORE y=240..261, x=287..350) with textured edge (g90 >= 40)
        cv2.rectangle(img_open_wall, (287, 240), (350, 261), (22, 22, 24), -1)
        cv2.line(img_open_wall, (287, 250), (350, 250), (65, 65, 68), 2)
        open_wall_jpg = cv2.imencode(".jpg", img_open_wall, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()

        img_open_floor_blue = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_open_floor_blue, (int(0.25 * 640), int(0.55 * 480)), (int(0.375 * 640), int(0.69 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_open_floor_blue, (int(0.625 * 640), int(0.55 * 480)), (int(0.75 * 640), int(0.69 * 480)), (170, 90, 235), -1)
        # Distant floor blue block (~24% of SLOT_CORE) clear of pink tips
        cv2.rectangle(img_open_floor_blue, (300, 252), (336, 276), (205, 85, 25), -1)
        open_fblue_jpg = cv2.imencode(".jpg", img_open_floor_blue, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()

        for w_test in (0.0840, 0.0906):
            for lbl_bg, jpg_bg in (("shadowed_bin_wall", open_wall_jpg), ("floor_blue", open_fblue_jpg)):
                class _BgOpenCell:
                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}
                    def gripper_state(self, _w=w_test) -> dict:
                        return {"width": _w}
                    def image(self, _cam: str, _j=jpg_bg) -> bytes:
                        return _j
                fb_bg = FallbackPolicyRunner(cell=_BgOpenCell(), floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                ok_bg, note_bg = fb_bg._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")
                self.assertTrue(ok_bg, f"{lbl_bg} at w={w_test*1000:.1f}mm falsely refused: {note_bg}")

        for w_held in (0.0492, 0.0840):
            class _HeldMidCell:
                def state(self) -> dict:
                    return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}
                def gripper_state(self, _w=w_held) -> dict:
                    return {"width": _w}
                def image(self, _cam: str) -> bytes:
                    return full_blue
            fb_hm = FallbackPolicyRunner(cell=_HeldMidCell(), floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
            ok_hm, note_hm = fb_hm._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")
            self.assertFalse(ok_hm, f"held block at w={w_held*1000:.1f}mm must refuse: {note_hm}")

        # Open wide post-release over bin-floor blocks (real 025851 black frac~0.33 & 023923 blue frac~0.24) MUST PASS!
        self.assertTrue(
            assess_post_release_empty_cam2(open_wall_jpg, empty_ref_bgr=None, color="black", held_ref=ref_blk)[0]
        )
        self.assertTrue(
            assess_post_release_empty_cam2(open_fblue_jpg, empty_ref_bgr=None, color="blue", held_ref=full_blue)[0]
        )

    def test_189_m4_m5_m7_m8_cam2_retry_hover_exclude_box_shake_and_pose_refs(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import (
            POST_RELEASE_BOX_SHAKE_OPEN_MM,
            rotmat_to_quat_xyzw,
        )

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)

        # M4. capture_settled_cam2 retries transient Unreachable/RPC exceptions cleanly (never aborts on 1st drop)
        #     and still lets KeyboardInterrupt pass immediately!
        valid_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)

        class _FlakyCamCell:
            def __init__(self, exc_to_raise: BaseException) -> None:
                self.calls = 0
                self.exc = exc_to_raise

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}

            def image(self, _cam: str) -> bytes:
                self.calls += 1
                if self.calls == 1:
                    raise self.exc
                return valid_jpg

        c_flaky = _FlakyCamCell(RuntimeError("Unreachable: transient Wi-Fi drop"))
        fb_m4 = FallbackPolicyRunner(cell=c_flaky, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        bgr_m4, raw_m4, _ = fb_m4.capture_settled_cam2(threading.Event(), retries=2)
        self.assertIsNotNone(bgr_m4)
        self.assertTrue(bool(raw_m4))
        self.assertEqual(c_flaky.calls, 2)

        c_kb = _FlakyCamCell(KeyboardInterrupt("ctrl-c"))
        fb_kb = FallbackPolicyRunner(cell=c_kb, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        with self.assertRaises(KeyboardInterrupt):
            fb_kb.capture_settled_cam2(threading.Event(), retries=2)

        # M5 + #221 #5. _acquire_hover_target enforces <= 15 mm from hover centre AND filters _excluded_targets_xy:
        #               Block A at 0 mm is acquired; once A is excluded, neighbour B at +30 mm (> 15 mm) is REFUSED
        #               with hover_target_mismatch (never routing uninspected B on A's verdict!).
        pinhole_calib = FisheyeCalibration(
            image_size=(640, 480),
            K=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
            D=np.zeros(4),
            tcp_T_camera=np.eye(4),
        )
        floor_m5 = FloorConfig(
            plane_abc=(0.0, 0.0, 0.005),
            table_z_m=0.0,
            source_bin=BinFootprint(-0.45, 0.15, 0.30, 0.90, wall_top_z_m=0.125, has_wall_top_z=True),
            source="floor.json",
            has_bin_floor=True,
            has_plane_abc=True,
            has_bin_floor_z=True,
            has_table_z=True,
            mean_bin_floor_z_m=0.005,
        )
        tcp_m5 = [-0.200, 0.600, 0.271, 1.0, 0.0, 0.0, 0.0]
        img_m5 = np.full((480, 640, 3), (170, 170, 170), dtype=np.uint8)
        cv2.rectangle(img_m5, (300, 220), (340, 260), (210, 60, 20), -1)  # Block A at u=320 -> x=-0.200 (0 mm)
        cv2.rectangle(img_m5, (360, 220), (400, 260), (210, 60, 20), -1)  # Block B at u=380 -> x=-0.170 (+30 mm > 15 mm!)
        jpg_m5 = cv2.imencode(".jpg", img_m5, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()

        class _HoverM5Cell:
            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": [0.0, -1.5, 1.8, -1.8, -1.57, -0.78], "tcp_pose": list(tcp_m5)}

            def image(self, _cam: str) -> bytes:
                return jpg_m5

        fb_m5 = FallbackPolicyRunner(
            cell=_HoverM5Cell(), calib=pinhole_calib, floor=floor_m5,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=True, settle_s=0.0,
        )
        hit_a = fb_m5._acquire_hover_target(threading.Event(), expected_color="blue")
        self.assertIsNotNone(hit_a)
        self.assertAlmostEqual(float(hit_a[0]), -0.200, delta=0.004)
        fb_m5.record_excluded_target(hit_a)
        hit_b = fb_m5._acquire_hover_target(threading.Event(), expected_color="blue")
        self.assertIsNone(hit_b)
        self.assertEqual(fb_m5._last_hover_acquire_error_kind, "hover_target_mismatch")
        hit_b_wide = fb_m5._acquire_hover_target(threading.Event(), expected_color="blue", max_offset_m=0.06)
        self.assertIsNotNone(hit_b_wide)
        self.assertAlmostEqual(float(hit_b_wide[0]), -0.170, delta=0.004)
        fb_m5.record_excluded_target(hit_b_wide)
        self.assertIsNone(fb_m5._acquire_hover_target(threading.Event(), expected_color="blue", max_offset_m=0.06))

        # M7 + #198 HIGH #2. REJECT (Small Box 7, 108 mm = +-54 mm) & KIT shake-off:
        #   - narrows to <= 85 mm (67 mm actual) FIRST before horizontal centering or descending into the box,
        #   - ZERO 140 mm gripper_open() during shake (at low Z OR while still hooked!),
        #   - descends to low safe release_z over box centre to shake/twist, then lifts straight back UP to dest_pose
        #     height BEFORE every cam2 check (NEVER calling cam2 down at 0.0972 m where Small Box 7 fills SLOT_CORE!),
        #   - NEVER diffs narrow 67 mm shake frames against a prior 138 mm wide-open pose ref,
        #   - once verified empty UP at dest_pose height, reopens wide cleanly (138 mm) and stores THAT wide-open ref!
        #   - on persistent block_stuck_on_tip: NEVER reopens wide, Stage.ERROR, ZERO kit/reject count increment!
        wide_open_ref_bgr = cv2.imdecode(
            np.frombuffer(_synth_cam2_held_jpeg("blue", held=False, open_jaws=True), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        small_box7_low_z_jpg = _synth_cam2_held_jpeg("blue", held=True, open_jaws=True)
        for pose_name, dec in (("reject_above", RouteDecision.REJECT), ("kit_above", RouteDecision.KIT)):
            with self.subTest(m7_box_shake=pose_name):
                q_dest = np.radians(poses[pose_name]["joints_deg"])
                T_dest = fk.fk(q_dest)
                tcp_dest = list(T_dest[:3, 3]) + rotmat_to_quat_xyzw(T_dest[:3, :3])
                check_up_z = max(float(tcp_dest[2]), FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)._effective_transit_z_m())

                def _narrow_shake_cam2_jpeg(hooked: bool) -> bytes:
                    # Simulate 67 mm narrow jaws (tips shifted inward relative to 138 mm wide_open_ref_bgr!)
                    img_n = np.full((480, 640, 3), 145, dtype=np.uint8)
                    cv2.rectangle(img_n, (int(0.35 * 640), int(0.55 * 480)), (int(0.43 * 640), int(0.69 * 480)), (170, 90, 235), -1)
                    cv2.rectangle(img_n, (int(0.57 * 640), int(0.55 * 480)), (int(0.65 * 640), int(0.69 * 480)), (170, 90, 235), -1)
                    if hooked:
                        cv2.rectangle(img_n, (275, 240), (315, 310), (205, 85, 25), -1)
                        for rx in (285, 295, 305):
                            cv2.line(img_n, (rx, 243), (rx, 307), (125, 45, 10), 2)
                    return cv2.imencode(".jpg", img_n, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()

                class _BoxShakeCell:
                    def __init__(self, clear_after: int) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.released = False
                        self.clear_after = clear_after
                        self.post_checks = 0
                        self.cleared = False
                        self.opens_during_shake = 0
                        self.post_clear_wide_opens = 0
                        self.shake_events: list[str] = []
                        self.shake_grip_cmds_m: list[float] = []
                        self.shake_move_zs: list[float] = []
                        self.post_cam2_zs: list[float] = []
                        self.move_j_twists: list[float] = []

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        if self.released and self.post_checks >= 1:
                            self.shake_move_zs.append(float(pose[2]))
                            self.shake_events.append(f"move_l:{float(pose[2]):.3f}")
                        return "ok"

                    def move_j(self, joints, **_kw) -> str:
                        self.q = np.asarray(joints, dtype=float).copy()
                        self.move_j_twists.append(math.degrees(float(self.q[5])))
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if self.released:
                            self.shake_grip_cmds_m.append(float(width))
                            self.shake_events.append(f"grip:{float(width):.4f}")
                        self.width = 0.0492 if width < gc.command_m_for_actual_mm(50.0) else gc.reading_m_for_actual_mm(67.0)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        if self.released:
                            if self.cleared and self.tcp[2] >= check_up_z - 0.002:
                                self.post_clear_wide_opens += 1
                            else:
                                self.opens_during_shake += 1
                            self.shake_events.append(f"open_wide:{self.tcp[2]:.3f}")
                        self.released = True
                        self.width = 0.138
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        if not self.released:
                            return _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
                        self.post_cam2_zs.append(float(self.tcp[2]))
                        # If cam2 is EVER captured down at low box height (0.0972 m), Small Box 7 fills SLOT_CORE!
                        if self.tcp[2] < check_up_z - 0.05:
                            return small_box7_low_z_jpg
                        self.post_checks += 1
                        if self.width >= 0.105:
                            hooked = self.post_checks <= self.clear_after
                            if not hooked:
                                self.cleared = True
                            return _synth_cam2_held_jpeg("blue", held=False, open_jaws=True, hooked_color=("blue" if hooked else None))
                        hooked = self.post_checks <= self.clear_after
                        if not hooked:
                            self.cleared = True
                        return _narrow_shake_cam2_jpeg(hooked=hooked)

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c_bs = _BoxShakeCell(clear_after=3)
                fb_bs = FallbackPolicyRunner(cell=c_bs, estop_cell=c_bs, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                fb_bs._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fb_bs.h_c_m])
                # Seed a prior-cycle 138 mm wide-open ref to prove 67 mm narrow shake checks NEVER false-diff against it!
                fb_bs._empty_jaw_refs_by_pose[pose_name] = wide_open_ref_bgr.copy()
                exp_rz = fb_bs.safe_release_z_m(tcp_dest[0], tcp_dest[1], dec)

                def _go_box(_cell, *, pose="home", **_kw):
                    c_bs.q = q_dest.copy()
                    c_bs.tcp = list(tcp_dest)
                    return {"final_deg": poses[pose_name]["joints_deg"]}

                with mock.patch.object(cellmod, "load_pose", return_value=list(poses[pose_name]["joints_deg"])), \
                        mock.patch.object(cellmod, "go_home", side_effect=_go_box):
                    res_bs = fb_bs.run_stage2(f"drop {pose_name}", dec, threading.Event(), expected_color="blue")
                self.assertTrue(res_bs.ok, res_bs.reason)
                # 1. Narrowed <= 85 mm FIRST before any horizontal centering or descent!
                self.assertTrue(c_bs.shake_events and c_bs.shake_events[0].startswith("grip:"), c_bs.shake_events[:4])
                # 2. ZERO 140 mm gripper_open() during inside-box shake OR after shake over BOTH kit_above AND reject_above
                #    ((7): both destination boxes are 108 mm Small Box 7 — NEVER open 140 mm at 0.297 m over either box!).
                self.assertEqual(c_bs.opens_during_shake, 0, f"{pose_name} MUST NOT open 140 mm during box shake!")
                self.assertEqual(
                    c_bs.post_clear_wide_opens,
                    0,
                    f"(7) {pose_name} MUST NEVER open 140 mm after box shake over 108 mm destination box!",
                )
                self.assertLess(c_bs.width, 0.105)
                self.assertTrue(c_bs.shake_grip_cmds_m)
                max_shake_cmd_m = gc.actual_mm_to_command_m(POST_RELEASE_BOX_SHAKE_OPEN_MM)
                for cmd_m in c_bs.shake_grip_cmds_m:
                    self.assertLessEqual(cmd_m, max_shake_cmd_m + 1e-6, f"shake command {cmd_m*1000:.1f} mm exceeds <=85 mm box cap!")
                # 3. EVERY post-release/post-shake cam2 check happened UP at check_up_z (NEVER down at 0.0972 m!)
                self.assertTrue(c_bs.post_cam2_zs)
                for z_cam in c_bs.post_cam2_zs:
                    self.assertGreaterEqual(z_cam, check_up_z - 0.002, f"cam2 called at low z={z_cam:.4f} < {check_up_z:.4f}")
                # 4. Descended to low release_z over box to shake/twist, then lifted cleanly back up >= check_up_z!
                self.assertTrue(any(abs(z - exp_rz) <= 0.002 for z in c_bs.shake_move_zs), c_bs.shake_move_zs)
                self.assertGreaterEqual(c_bs.tcp[2], check_up_z - 0.002)
                self.assertGreaterEqual(len(c_bs.move_j_twists), 3)
                # 5. (7): Post-shake wide-open ref capture is dropped over BOTH kit_above and reject_above (never wide-open over 108 mm boxes!).
                self.assertNotIn(pose_name, fb_bs._empty_jaw_refs_by_pose)

                # Persistent hooked block in KittingOrchestrator -> Stage.ERROR, ZERO wide opens, ZERO kit/reject counts!
                c_stuck = _BoxShakeCell(clear_after=99)
                fb_stuck = FallbackPolicyRunner(
                    cell=c_stuck, estop_cell=c_stuck, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0
                )
                fb_stuck.run_stage1 = lambda _p, _se, **_kw: (  # type: ignore[method-assign]
                    setattr(fb_stuck, "_target_xyz", np.array([cx, cy, fc.z_at(cx, cy) + fb_stuck.h_c_m]))
                    or StageResult(ok=True, reason="hovered")
                )
                fb_stuck.hold_and_inspect = lambda _se, fn: (fn(valid_jpg), valid_jpg)  # type: ignore[method-assign]
                verdict_m7 = (
                    InspectionVerdict("blue", True, 0.99, face="open", outline_ok=True)
                    if dec == RouteDecision.KIT
                    else InspectionVerdict("blue", False, 0.99, defect_reason="broken", face="open", outline_ok=False)
                )

                def _go_stuck(_cell, *, pose="home", **_kw):
                    c_stuck.q = q_dest.copy()
                    c_stuck.tcp = list(tcp_dest)
                    return {"final_deg": poses[pose_name]["joints_deg"]}

                with mock.patch.object(cellmod, "load_pose", return_value=list(poses[pose_name]["joints_deg"])), \
                        mock.patch.object(cellmod, "go_home", side_effect=_go_stuck):
                    orch_m7 = KittingOrchestrator(
                        runner=fb_stuck,
                        fallback_runner=fb_stuck,
                        inspector=MockInspector(script=[verdict_m7], delay_s=0.0),
                        instruction="5 blue",
                        max_cycles=1,
                        inspect_log_dir=None,
                    )
                    orch_m7.start()
                    orch_m7.wait(timeout=5.0)
                snap_m7 = orch_m7.snapshot()
                self.assertEqual(snap_m7["stage"], Stage.ERROR.value)
                self.assertEqual(c_stuck.opens_during_shake, 0)
                self.assertEqual(c_stuck.post_clear_wide_opens, 0)
                self.assertEqual(snap_m7["kit"]["placed"]["blue"], 0)
                self.assertEqual(snap_m7["kit"]["rejected"], 0)
                self.assertEqual(fb_stuck._kit_drop_count, 0)
                self.assertEqual(fb_stuck._reject_drop_count, 0)

        # M8. Rim-flip post-release NEVER diffs against a stale Stage-1 source_above survey frame (bin changed ->
        #     pixel diff would be >> 1500 px!), AND capture_empty_jaw_reference keys refs by pose_name!
        stale_survey = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(stale_survey, (int(0.25 * 640), int(0.55 * 480)), (int(0.375 * 640), int(0.69 * 480)), (170, 90, 235), -1)
        cv2.rectangle(stale_survey, (int(0.625 * 640), int(0.55 * 480)), (int(0.75 * 640), int(0.69 * 480)), (170, 90, 235), -1)
        # Simulate a bin-floor block present in Stage-1 survey inside left tip window that moved after the rim flip!
        cv2.rectangle(stale_survey, (245, 210), (305, 295), (25, 25, 28), -1)
        post_flip_clean = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True, bg_v=145)
        # Confirm that diffing post_flip_clean against stale_survey WOULD falsely flag stuck_on_tip if stale ref were used!
        self.assertFalse(verify_jaws_empty_cam2(post_flip_clean, empty_ref_bgr=stale_survey, color="blue")[0])

        class _RimM8Cell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = 0.0492
                self.released = False

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                return "ok"

            def gripper_open(self) -> dict:
                self.released = True
                self.width = 0.138
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return post_flip_clean if self.released else _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_m8 = _RimM8Cell()
        fb_m8 = FallbackPolicyRunner(cell=c_m8, estop_cell=c_m8, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        # Seed stale Stage-1 source_above ref explicitly to prove rim_ledge_flip_held_block invalidates & ignores it!
        fb_m8._empty_jaw_ref_bgr = stale_survey.copy()
        fb_m8._empty_jaw_ref_pose = fb_m8.source_pose
        fb_m8._empty_jaw_refs_by_pose[fb_m8.source_pose] = stale_survey.copy()
        res_m8 = fb_m8.rim_ledge_flip_held_block(threading.Event(), color="blue", settle_s=0.0)
        self.assertTrue(res_m8.ok, f"stale source_above ref must NEVER cause false hooked alert on rim flip: {res_m8}")
        self.assertNotIn(fb_m8.source_pose, fb_m8._empty_jaw_refs_by_pose)

        # capture_empty_jaw_reference stores pose-keyed reference when verified empty!
        with mock.patch.object(cellmod, "go_home", return_value={"final_deg": poses["kit_above"]["joints_deg"]}):
            ref_kit = fb_m8.capture_empty_jaw_reference(threading.Event(), pose_name="kit_above")
        self.assertIsNotNone(ref_kit)
        self.assertIn("kit_above", fb_m8._empty_jaw_refs_by_pose)
        self.assertNotIn("reject_above", fb_m8._empty_jaw_refs_by_pose)

    def test_173_detect_blocks_9block_wall_peel_blue_sat_small_survey_and_res_invariance(self) -> None:
        """#173: shaded-wall black peel, cool-grey S=60 / glare S=105 blue rejection, small survey blocks, multi-block res invariance."""
        def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
            px = cv2.cvtColor(np.array([[[h, s, v]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
            return (int(px[0]), int(px[1]), int(px[2]))

        floor = np.full((768, 1024, 3), (125, 125, 125), dtype=np.uint8)

        # 1. Black wall-peel (V=41..64 shaded bin-wall U-ring swallowing jet-black blocks):
        #    - Stage-1 (V<=48) recovers mid-wall jet-black block (V=22) touching V=54 shaded wall.
        #    - Stage-2 (V<=34) recovers deep near-wall jet-black block (V=15) embedded in V=42 shaded wall.
        #    - Shaded wall U-ring itself & small V=20 bin-handle cutout (~324 px) produce ZERO false positives.
        img_peel = floor.copy()
        # Internal shaded grey bin-wall U-ring (V=54, ~23,000 px > 12,000 px cap, does not touch ROI border)
        cv2.rectangle(img_peel, (290, 140), (350, 420), (54, 54, 54), -1)   # left shaded wall
        cv2.rectangle(img_peel, (600, 140), (660, 420), (54, 54, 54), -1)   # right shaded wall
        cv2.rectangle(img_peel, (290, 360), (660, 430), (54, 54, 54), -1)   # near shaded wall
        # Deeper V=42 shaded band along near wall + small V=20 bin-handle cutout (18x18 = 324 px)
        cv2.rectangle(img_peel, (360, 368), (590, 425), (42, 42, 42), -1)
        cv2.rectangle(img_peel, (305, 220), (323, 238), (20, 20, 20), -1)
        # Empty shaded wall U-ring -> ZERO detections!
        self.assertEqual(detect_blocks(img_peel), [], "empty shaded bin-wall U-ring leaked FPs")

        # Now place BLK2 (V=22, 36x32) abutting the V=54 wall and BLK3 (V=15, 36x32) inside the V=42 near-wall band
        cv2.rectangle(img_peel, (420, 332), (456, 364), (22, 22, 22), -1)   # center (438, 348)
        cv2.rectangle(img_peel, (490, 380), (526, 412), (15, 15, 15), -1)   # center (508, 396)
        dets_peel = detect_blocks(img_peel)
        self.assertEqual([d.color for d in dets_peel], ["black", "black"], f"wall-peel missed BLK2/BLK3: {dets_peel}")
        pts_peel = sorted((d.u, d.v) for d in dets_peel)
        self.assertAlmostEqual(pts_peel[0][0], 438.0, delta=4.0)
        self.assertAlmostEqual(pts_peel[0][1], 348.0, delta=4.0)
        self.assertAlmostEqual(pts_peel[1][0], 508.0, delta=4.0)
        self.assertAlmostEqual(pts_peel[1][1], 396.0, delta=4.0)

        # Uniform dark (V=16) L-shaped merged black pair (sol ~ 0.743 < 0.75) stays rejected (never wall-peeled!)
        img_blk_l = floor.copy()
        cv2.rectangle(img_blk_l, (420, 180), (540, 225), (16, 16, 16), -1)
        cv2.rectangle(img_blk_l, (420, 180), (465, 310), (16, 16, 16), -1)
        self.assertEqual(detect_blocks(img_blk_l), [])

        # 2. Cool-grey S=60 bin wall & S=105 glossy blue wall-reflection bridge rejection (BLUE_MIN_SAT=130):
        cool_wall_bgr = _hsv_bgr(111, 60, 92)
        blue_glare_bgr = _hsv_bgr(112, 105, 115)
        real_blue_bgr = _hsv_bgr(114, 210, 195)
        img_wall_only = floor.copy()
        cv2.rectangle(img_wall_only, (300, 160), (360, 340), cool_wall_bgr, -1)
        cv2.rectangle(img_wall_only, (360, 210), (400, 260), blue_glare_bgr, -1)
        self.assertEqual(detect_blocks(img_wall_only), [], "cool-grey S=60 wall / S=105 glare must be rejected")

        img_blue_bridge = img_wall_only.copy()
        cv2.rectangle(img_blue_bridge, (400, 212), (438, 246), real_blue_bgr, -1)  # true center (419, 229)
        dets_blue = detect_blocks(img_blue_bridge)
        self.assertEqual([d.color for d in dets_blue], ["blue"], f"wall-bridged blue missed: {dets_blue}")
        self.assertAlmostEqual(dets_blue[0].u, 419.0, delta=3.0)
        self.assertAlmostEqual(dets_blue[0].v, 229.0, delta=3.0)

        # 3. Small survey-scale ~440 px WTN 4 beige & ~830 px open-face black (with bright clamp notch) retained,
        #    while tiny speckles (< 120 px) stay rejected!
        beige_bgr = _hsv_bgr(20, 30, 175)
        img_small = floor.copy()
        cv2.rectangle(img_small, (480, 190), (502, 210), beige_bgr, -1)       # 22x20 = 440 px survey beige
        cv2.rectangle(img_small, (380, 190), (412, 218), (16, 16, 16), -1)    # 32x28 open-face black
        cv2.rectangle(img_small, (386, 202), (406, 206), (200, 200, 200), -1) # internal silver clamp bar
        # Tiny noise speckles
        cv2.rectangle(img_small, (560, 260), (568, 268), (15, 15, 15), -1)    # 64 px black speckle
        cv2.rectangle(img_small, (580, 260), (590, 270), real_blue_bgr, -1)   # 100 px blue speckle
        cv2.rectangle(img_small, (600, 260), (610, 270), beige_bgr, -1)       # 100 px beige speckle
        dets_small = detect_blocks(img_small)
        self.assertEqual(sorted(d.color for d in dets_small), ["beige", "black"], f"small survey check failed: {dets_small}")

        # 4. Synthetic 8-block multi-colour bin + 640x480 / 1024x768 / 2048x1536 resolution invariance:
        img_multi = img_peel.copy()  # already contains shaded U-ring + BLK2 (438,348) + BLK3 (508,396)
        cv2.rectangle(img_multi, (300, 160), (355, 340), cool_wall_bgr, -1)   # cool-grey S=60 wall
        cv2.rectangle(img_multi, (355, 210), (375, 250), blue_glare_bgr, -1)  # S=105 wall reflection
        cv2.rectangle(img_multi, (375, 212), (413, 246), real_blue_bgr, -1)   # blue #1 (wall-adjacent)
        cv2.rectangle(img_multi, (445, 265), (483, 299), real_blue_bgr, -1)   # blue #2
        cv2.rectangle(img_multi, (535, 285), (573, 319), real_blue_bgr, -1)   # blue #3
        cv2.rectangle(img_multi, (540, 210), (578, 244), real_blue_bgr, -1)   # blue #4
        cv2.rectangle(img_multi, (380, 165), (414, 195), (16, 16, 16), -1)    # black #1 (corner)
        cv2.rectangle(img_multi, (485, 185), (507, 205), beige_bgr, -1)       # beige #1 (~440 px)
        expected_cols = ["beige", "black", "black", "black", "blue", "blue", "blue", "blue"]
        for wh in ((640, 480), (1024, 768), (2048, 1536)):
            im_r = img_multi if wh == (1024, 768) else cv2.resize(
                img_multi, wh, interpolation=cv2.INTER_AREA if wh[0] < 1024 else cv2.INTER_LINEAR
            )
            dets_r = detect_blocks(im_r)
            self.assertEqual(
                sorted(d.color for d in dets_r),
                expected_cols,
                f"multi-block mismatch at {wh}: {[(d.color, round(d.u), round(d.v)) for d in dets_r]}",
            )

        # 5. Real cam2 blocks_real regression guard (37/37 hits, 0 black FPs on non-black frames)
        blocks_real_dir = Path(__file__).resolve().parent / "data" / "blocks_real"
        if blocks_real_dir.is_dir():
            jpgs = sorted(blocks_real_dir.glob("*.jpg"))
            self.assertGreaterEqual(len(jpgs), 37)
            for p in jpgs:
                bn = p.name.lower()
                exp = "blue" if "blue" in bn else ("black" if "black" in bn else "beige")
                im = cv2.imread(str(p))
                self.assertIsNotNone(im, f"failed to read {p}")
                cols = [d.color for d in detect_blocks(im)]
                self.assertIn(exp, cols, f"{p.name}: expected {exp} in {cols}")
                if exp != "black":
                    self.assertNotIn("black", cols, f"{p.name}: unexpected black FP in {cols}")

    def test_m6_640x480_black_touching_strong_blue(self) -> None:
        """Yubo M6 (#191): 640x480 black block touching strong_blue never loses solidity under scaled morphology."""
        def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
            px = cv2.cvtColor(np.array([[[h, s, v]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
            return (int(px[0]), int(px[1]), int(px[2]))

        floor = np.full((768, 1024, 3), (145, 145, 145), dtype=np.uint8)
        blue_bgr = _hsv_bgr(114, 210, 195)
        dark_blue_fringe = _hsv_bgr(112, 135, 50)  # shadowed blue fringe along contact edge (caught by strong_blue)
        cool_blk_bgr = _hsv_bgr(110, 75, 24)       # cool-LED black block

        # 1. Open-face RS PRO black block (48x72 @ 1024 -> 30x45 px @ 640x480) abutting a strong_blue block
        #    with shadowed-blue fringe thinning the shared black rim:
        img1024 = floor.copy()
        cv2.rectangle(img1024, (448, 224), (496, 296), cool_blk_bgr, -1)
        cv2.rectangle(img1024, (466, 240), (489, 280), (195, 195, 195), -1)  # internal metal clamp recess
        cv2.rectangle(img1024, (496, 224), (546, 296), blue_bgr, -1)
        cv2.rectangle(img1024, (494, 238), (498, 282), dark_blue_fringe, -1)  # strong_blue fringe bites rim
        img640 = cv2.resize(img1024, (640, 480), interpolation=cv2.INTER_AREA)

        # Confirm the old fixed 5x5 OPEN genuinely breaks the thinned rim at 640x480 (solidity < 0.70 < 0.78)
        x0, y0, x1, y1 = int(0.16 * 640), int(0.08 * 480), int(0.84 * 640), int(0.60 * 480)
        hsv640 = cv2.cvtColor(img640[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        ch, cs, cv_ = hsv640[..., 0], hsv640[..., 1], hsv640[..., 2]
        sb640 = (ch >= 92) & (ch <= 138) & (cs >= 110) & (cv_ >= 35)
        raw_blk640 = ((cv_ <= 68) & (cs <= 120) & ~sb640).astype(np.uint8) * 255
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        old_bm = cv2.morphologyEx(cv2.morphologyEx(raw_blk640, cv2.MORPH_OPEN, k5), cv2.MORPH_CLOSE, k3)
        old_cnts, _ = cv2.findContours(old_bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        old_sol = max(
            cv2.contourArea(c) / max(1.0, cv2.contourArea(cv2.convexHull(c)))
            for c in old_cnts
            if cv2.contourArea(c) > 100
        )
        self.assertLess(old_sol, 0.70, f"expected old 5x5 OPEN solidity collapse, got {old_sol:.3f}")

        # Resolution-scaled detect_blocks retains BOTH black and blue cleanly across 640x480, 1024x768, 2048x1536!
        for wh, im_in in (
            ((640, 480), img640),
            ((1024, 768), img1024),
            ((2048, 1536), cv2.resize(img1024, (2048, 1536), interpolation=cv2.INTER_LINEAR)),
        ):
            dets = detect_blocks(im_in)
            self.assertEqual(sorted(d.color for d in dets), ["black", "blue"], f"M6 failed at {wh}: {dets}")
            blk = next(d for d in dets if d.color == "black")
            self.assertAlmostEqual(blk.u * 1024.0 / wh[0], 472.0, delta=4.0)
            self.assertAlmostEqual(blk.v * 768.0 / wh[1], 260.0, delta=4.0)

        self.assertEqual([d.color for d in detect_blocks(img640, target_color="black")], ["black"])
        self.assertEqual([d.color for d in detect_blocks(img640, target_color="blue")], ["blue"])

        # 2. Rotated 25-deg 30x45 px black block at 640x480 with concave strong_blue corner/edge bite + camera blur
        img_rot = np.full((480, 640, 3), (140, 140, 140), dtype=np.uint8)
        cv2.fillConvexPoly(img_rot, cv2.boxPoints(((295, 162), (30, 45), 25)).astype(np.int32), cool_blk_bgr)
        cv2.fillConvexPoly(img_rot, cv2.boxPoints(((324, 174), (30, 45), 25)).astype(np.int32), blue_bgr)
        cv2.line(img_rot, (306, 146), (314, 184), dark_blue_fringe, 4)
        img_rot_blur = cv2.GaussianBlur(img_rot, (3, 3), 0.7)
        for tag, im_r in (("sharp", img_rot), ("cam_blur", img_rot_blur)):
            dets_r = detect_blocks(im_r)
            self.assertEqual(sorted(d.color for d in dets_r), ["black", "blue"], f"M6 rotated {tag} failed: {dets_r}")
            blk_r = next(d for d in dets_r if d.color == "black")
            self.assertAlmostEqual(blk_r.u, 294.0, delta=5.0)
            self.assertAlmostEqual(blk_r.v, 162.0, delta=5.0)

    def test_221_yubo_8_shaded_blue_near_wall_and_robot_shadow(self) -> None:
        """Yubo #8 (#221): shaded blue block (45% pixels S>=130, bulk S=105..125) recovered cleanly with 0 wall/glare FPs."""
        def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
            px = cv2.cvtColor(np.array([[[h, s, v]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
            return (int(px[0]), int(px[1]), int(px[2]))

        floor = np.full((768, 1024, 3), (125, 125, 125), dtype=np.uint8)
        cool_wall_bgr = _hsv_bgr(111, 58, 92)
        glare_bgr = _hsv_bgr(112, 112, 115)
        shaded_bulk_bgr = _hsv_bgr(113, 112, 54)
        shaded_core_bgr = _hsv_bgr(113, 140, 62)

        # 1. Shaded blue block in robot/wall shadow: 45% pixels S=140, 55% bulk S=112 (interleaved so S>=130 alone loses it!)
        rng = np.random.default_rng(7)
        img_shaded = floor.copy()
        cv2.rectangle(img_shaded, (295, 160), (355, 340), cool_wall_bgr, -1)  # cool-grey shaded bin wall
        patch = np.zeros((38, 48, 3), dtype=np.uint8)
        hi_mask = rng.random((38, 48)) < 0.45
        patch[hi_mask] = shaded_core_bgr
        patch[~hi_mask] = shaded_bulk_bgr
        img_shaded[220:258, 370:418] = patch  # center (394, 239)

        # Confirm pure S>=130 primary mask loses this shaded block (OPEN(5x5) destroys the 45% sparse S>=130 pixels)
        x0, y0, x1, y1 = int(0.16 * 1024), int(0.08 * 768), int(0.84 * 1024), int(0.60 * 768)
        hsv_c = cv2.cvtColor(img_shaded[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        m130 = ((hsv_c[..., 0] >= 92) & (hsv_c[..., 0] <= 138) & (hsv_c[..., 1] >= 130) & (hsv_c[..., 2] >= 35)).astype(np.uint8) * 255
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.assertEqual(int(cv2.morphologyEx(m130, cv2.MORPH_OPEN, k5).sum()), 0)

        # Stage-2 shaded-blue pass (BLUE_SHADED_MIN_SAT=100, p75(S)>=130) recovers it cleanly at 640/1024/2048!
        for wh in ((640, 480), (1024, 768), (2048, 1536)):
            im_r = img_shaded if wh == (1024, 768) else cv2.resize(
                img_shaded, wh, interpolation=cv2.INTER_AREA if wh[0] < 1024 else cv2.INTER_NEAREST
            )
            dets = detect_blocks(im_r)
            self.assertEqual([d.color for d in dets], ["blue"], f"shaded blue missed at {wh}: {dets}")
            self.assertAlmostEqual(dets[0].u * 1024.0 / wh[0], 394.0, delta=4.0)
            self.assertAlmostEqual(dets[0].v * 768.0 / wh[1], 239.0, delta=4.0)
        self.assertEqual([d.color for d in detect_blocks(img_shaded, target_color="blue")], ["blue"])
        self.assertEqual(detect_blocks(img_shaded, target_color="black"), [])

        # 2. Standalone cool-grey wall (S=58) + standalone glossy wall glare (S=112, p75<130) -> ZERO FPs across 640/1024/2048!
        img_glare = floor.copy()
        cv2.rectangle(img_glare, (295, 160), (355, 340), cool_wall_bgr, -1)
        cv2.rectangle(img_glare, (355, 210), (400, 260), glare_bgr, -1)
        for wh in ((640, 480), (1024, 768), (2048, 1536)):
            im_r = img_glare if wh == (1024, 768) else cv2.resize(
                img_glare, wh, interpolation=cv2.INTER_AREA if wh[0] < 1024 else cv2.INTER_LINEAR
            )
            self.assertEqual(detect_blocks(im_r), [], f"wall/glare FP leaked at {wh}")

        # 3. Wall-adjacent bright blue block with S=112 glare wing keeps exact unshifted S>=130 centroid (no duplication!)
        img_bright = img_glare.copy()
        cv2.rectangle(img_bright, (400, 212), (438, 246), _hsv_bgr(114, 210, 195), -1)  # true center (419, 229)
        dets_b = detect_blocks(img_bright)
        self.assertEqual([d.color for d in dets_b], ["blue"], f"bright wall-adjacent blue duplicated/missed: {dets_b}")
        self.assertAlmostEqual(dets_b[0].u, 419.0, delta=3.0)
        self.assertAlmostEqual(dets_b[0].v, 229.0, delta=3.0)

    def test_221_yubo_h_and_1_to_7_and_9b_all_hardening(self) -> None:
        """Yubo 04:04 + 04:08 (#221 + #222) comprehensive regressions for H, #1, #2, #3, #4, #5, #6, #7, and #9b."""
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw
        from forgis.orchestrator import StageResult

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)

        def _guard_run(w_m: float, jpg: bytes) -> tuple[bool, str]:
            class _GCell:
                def state(self) -> dict:
                    return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}

                def gripper_state(self) -> dict:
                    return {"width": w_m}

                def image(self, _cam: str) -> bytes:
                    return jpg

            fb_g = FallbackPolicyRunner(cell=_GCell(), floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
            return fb_g._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")

        # H.1 + H.2: Grey bin floor (H=110, S=56) touching open pink tips at 83.5 / 90.6 / 138.0 mm MUST PASS,
        #            and small floor blue (< 5500 px @ 1024x768) at 83.5 mm PASSES while real hooked blue (S=210, 12k px) REFUSES!
        px_grey = cv2.cvtColor(np.array([[[110, 56, 120]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        img_gf = np.full((768, 1024, 3), (int(px_grey[0]), int(px_grey[1]), int(px_grey[2])), dtype=np.uint8)
        for rx in range(360, 660, 12):
            cv2.line(img_gf, (rx, 340), (rx, 540), (int(px_grey[0]) - 22, int(px_grey[1]) - 18, int(px_grey[2]) - 14), 2)
        cv2.rectangle(img_gf, (int(0.25 * 1024), int(0.55 * 768)), (int(0.375 * 1024), int(0.69 * 768)), (170, 90, 235), -1)
        cv2.rectangle(img_gf, (int(0.625 * 1024), int(0.55 * 768)), (int(0.75 * 1024), int(0.69 * 768)), (170, 90, 235), -1)
        gf_jpg = cv2.imencode(".jpg", img_gf, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        for w_mm in (83.5, 90.6, 138.0):
            ok_gf, rsn_gf = _guard_run(w_mm / 1000.0, gf_jpg)
            self.assertTrue(ok_gf, f"H.1 grey bin floor H=110,S=56 falsely refused at {w_mm}mm: {rsn_gf}")

        # Small floor blue (area ~ 3000 px < 5500 px) touching closed tip at 83.5 mm passes H.2
        img_sm_blue = np.full((768, 1024, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_sm_blue, (int(0.25 * 1024), int(0.55 * 768)), (int(0.375 * 1024), int(0.69 * 768)), (170, 90, 235), -1)
        cv2.rectangle(img_sm_blue, (int(0.625 * 1024), int(0.55 * 768)), (int(0.75 * 1024), int(0.69 * 768)), (170, 90, 235), -1)
        cv2.rectangle(img_sm_blue, (382, 430), (432, 490), (205, 85, 25), -1)  # 50x60 = 3000 px (< 5500, outside SLOT_CORE)
        for rx in (392, 407, 422):
            cv2.line(img_sm_blue, (rx, 432), (rx, 488), (125, 45, 10), 2)
        sm_blue_jpg = cv2.imencode(".jpg", img_sm_blue, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        self.assertTrue(_guard_run(0.0835, sm_blue_jpg)[0], "H.2 small 3000px floor blue at 83.5mm must pass")
        # Real-scale hooked blue at 83.5 mm AND 138.0 mm MUST REFUSE!
        hooked_blue_1024 = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True, hooked_color="blue", size=(1024, 768))
        hooked_blk_1024 = _synth_cam2_held_jpeg("black", held=False, open_jaws=True, hooked_color="black", size=(1024, 768))
        for w_chk in (0.0835, 0.138):
            self.assertFalse(_guard_run(w_chk, hooked_blue_1024)[0], f"hooked blue must refuse at {w_chk*1000:.1f}mm")
            self.assertFalse(_guard_run(w_chk, hooked_blk_1024)[0], f"hooked black must refuse at {w_chk*1000:.1f}mm")

        # #1: Closed-jaw start guard matches classifier occupancy: catches cos=0.35 & cos=0.50 tipped black, smooth
        #     black (g90=15), bright 2.5x black (v_p20=60), bright 2.0x beige (frac=0.17), and backlit H=12 beige!
        for cos_f in (0.35, 0.50):
            img_tip = np.full((480, 640, 3), 145, dtype=np.uint8)
            cv2.rectangle(img_tip, (int(0.35 * 640), int(0.49 * 480)), (int(0.44 * 640), int(0.64 * 480)), (170, 90, 235), -1)
            cv2.rectangle(img_tip, (int(0.56 * 640), int(0.49 * 480)), (int(0.65 * 640), int(0.64 * 480)), (170, 90, 235), -1)
            core_w = int((0.547 - 0.449) * 640)
            hw = max(6, int(0.5 * cos_f * core_w))
            cx_p = int(0.498 * 640)
            cv2.rectangle(img_tip, (cx_p - hw, int(0.500 * 480)), (cx_p + hw, int(0.625 * 480)), (18, 18, 20), -1)
            for ry in range(int(0.515 * 480), int(0.615 * 480), 8):
                cv2.line(img_tip, (cx_p - hw + 2, ry), (cx_p + hw - 2, ry), (48, 48, 50), 1)
            tip_jpg = cv2.imencode(".jpg", img_tip, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
            ok_t, rsn_t = _guard_run(0.0492, tip_jpg)
            self.assertFalse(ok_t, f"#1 tipped black cos={cos_f} must refuse: {rsn_t}")

        # Bright 2.5x black (v_p20=60) with intact pink tips & bright 2.0x beige & backlit H=12 beige (051415 style)
        img_br25 = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_br25, (int(0.35 * 640), int(0.49 * 480)), (int(0.44 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_br25, (int(0.56 * 640), int(0.49 * 480)), (int(0.65 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_br25, (int(0.452 * 640), int(0.505 * 480)), (int(0.544 * 640), int(0.620 * 480)), (60, 60, 60), -1)
        for ry in range(int(0.515 * 480), int(0.615 * 480), 10):
            cv2.line(img_br25, (int(0.458 * 640), ry), (int(0.538 * 640), ry), (120, 120, 120), 2)
        br25_jpg = cv2.imencode(".jpg", img_br25, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        ok_b25, rsn_b25 = _guard_run(0.0492, br25_jpg)
        self.assertFalse(ok_b25, f"#1 bright 2.5x black must refuse: {rsn_b25}")
        self.assertIn("black", rsn_b25)

        br_bge20 = _synth_cam2_held_jpeg("beige", held=True, open_jaws=False, exposure=2.0)
        self.assertFalse(_guard_run(0.0630, br_bge20)[0], "#1 bright 2.0x beige must refuse")

        # Backlit H=12, S=30 beige (matching live 051415.jpg) MUST refuse!
        px_bge12 = cv2.cvtColor(np.array([[[12, 30, 220]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        img_bge12 = np.full((480, 640, 3), 145, dtype=np.uint8)
        cv2.rectangle(img_bge12, (int(0.35 * 640), int(0.49 * 480)), (int(0.44 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_bge12, (int(0.56 * 640), int(0.49 * 480)), (int(0.65 * 640), int(0.64 * 480)), (170, 90, 235), -1)
        cv2.rectangle(img_bge12, (int(0.455 * 640), int(0.510 * 480)), (int(0.542 * 640), int(0.615 * 480)), tuple(int(c) for c in px_bge12), -1)
        for ry in range(int(0.520 * 480), int(0.605 * 480), 9):
            cv2.line(img_bge12, (int(0.460 * 640), ry), (int(0.538 * 640), ry), (90, 95, 110), 2)
        bge12_jpg = cv2.imencode(".jpg", img_bge12, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        self.assertFalse(_guard_run(0.0630, bge12_jpg)[0], "#1 backlit H=12 beige (051415 style) must refuse")

        # #3: Blank black / neutral grey / white frames at 90.6 mm AND 138.0 mm MUST REFUSE (zero stub-frame escape hatch!)
        for v_bl in (0, 145, 255):
            bl_jpg = cv2.imencode(".jpg", np.full((480, 640, 3), v_bl, dtype=np.uint8))[1].tobytes()
            for w_bl in (0.0906, 0.138):
                ok_bl, rsn_bl = _guard_run(w_bl, bl_jpg)
                self.assertFalse(ok_bl, f"#3 blank frame v={v_bl} at {w_bl*1000:.1f}mm must NEVER pass: {rsn_bl}")

        # (7): _finalize_box_shake_empty over kit_above NEVER opens to 140 mm and drops unused post-shake ref capture!
        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        T_kit = fk.fk(q_kit)
        tcp_kit = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])

        class _NoWideKitCell:
            def __init__(self) -> None:
                self.q = q_kit.copy()
                self.tcp = list(tcp_kit)
                self.width = 0.138
                self.checks = 0
                self.wide_opens = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                return "ok"

            def move_j(self, joints, **_kw) -> str:
                self.q = np.asarray(joints, dtype=float).copy()
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.width = 0.0492 if width < gc.command_m_for_actual_mm(50.0) else gc.reading_m_for_actual_mm(67.0)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.wide_opens += 1
                self.width = 0.138
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                self.checks += 1
                if self.checks == 1:
                    return hooked_blue_1024  # initial check -> hooked -> enters box_shake
                return _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)  # shake cycle 1 clears

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_ff = _NoWideKitCell()
        fb_ff = FallbackPolicyRunner(cell=c_ff, estop_cell=c_ff, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        ok_ff, note_ff = fb_ff._verify_post_release_empty_and_shake(
            threading.Event(),
            station_label="kit_above",
            color="blue",
            shake_center_xy=(tcp_kit[0], tcp_kit[1]),
            shake_z_m=fb_ff.safe_release_z_m(tcp_kit[0], tcp_kit[1], RouteDecision.KIT),
            lift_after_shake_z_m=tcp_kit[2],
            shake_max_open_mm=85.0,
            ref_pose_name="kit_above",
        )
        self.assertTrue(ok_ff, note_ff)
        self.assertEqual(c_ff.wide_opens, 0, "(7) kit_above MUST NEVER open 140 mm after box shake!")
        self.assertLess(c_ff.width, 0.105)

        # #5: Learned Stage 1 + Scripted Stage 2 neighbour-swap guard: excluded A (0 mm) + neighbour B (+30 mm)
        #     returns hover_target_mismatch (recoverable!) in run_stage2 -> orchestrator lifts & recovers, NEVER places B!
        pinhole_calib = FisheyeCalibration(
            image_size=(640, 480),
            K=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
            D=np.zeros(4),
            tcp_T_camera=np.eye(4),
        )
        floor_h5 = FloorConfig(
            plane_abc=(0.0, 0.0, 0.005),
            table_z_m=0.0,
            source_bin=BinFootprint(-0.45, 0.15, 0.30, 0.90, wall_top_z_m=0.125, has_wall_top_z=True),
            source="floor.json",
            has_bin_floor=True,
            has_plane_abc=True,
            has_bin_floor_z=True,
            has_table_z=True,
            mean_bin_floor_z_m=0.005,
        )
        tcp_h5 = [-0.200, 0.600, 0.271, 1.0, 0.0, 0.0, 0.0]
        img_h5 = np.full((480, 640, 3), (170, 170, 170), dtype=np.uint8)
        cv2.rectangle(img_h5, (300, 220), (340, 260), (210, 60, 20), -1)  # Block A at 0 mm
        cv2.rectangle(img_h5, (360, 220), (400, 260), (210, 60, 20), -1)  # Uninspected neighbour B at +30 mm
        jpg_h5 = cv2.imencode(".jpg", img_h5, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()

        class _H5Cell:
            def __init__(self) -> None:
                self.grip_moves = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": [0.0, -1.5, 1.8, -1.8, -1.57, -0.78], "tcp_pose": list(tcp_h5)}

            def gripper_state(self) -> dict:
                return {"width": 0.138}

            def gripper_move(self, *_a, **_kw) -> dict:
                self.grip_moves += 1
                return {"width": 0.0835}

            def move_l(self, *_a, **_kw) -> str:
                return "ok"

            def image(self, _cam: str) -> bytes:
                return jpg_h5

        c_h5 = _H5Cell()
        fb_h5 = FallbackPolicyRunner(
            cell=c_h5, estop_cell=c_h5, calib=pinhole_calib, floor=floor_h5,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=True, settle_s=0.0,
        )
        fb_h5.record_excluded_target((-0.200, 0.600))
        fb_h5._target_xyz = None  # simulates learned Stage 1 hover -> scripted Stage 2 acquisition
        res_h5 = fb_h5.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertFalse(res_h5.ok)
        self.assertEqual(res_h5.error_kind, "hover_target_mismatch", res_h5)
        self.assertEqual(c_h5.grip_moves, 0)

        # #6: hold_and_inspect transient cam2 RPC failure:
        #     (a) 2 failed RPCs -> 3rd succeeds cleanly!
        #     (b) 3 failed RPCs -> cam2_unavailable -> KittingOrchestrator routes to SKIP (0 REJECT, 0 Stage-2 calls)!
        good_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)

        class _FlakyInspectCell:
            def __init__(self, fail_n: int) -> None:
                self.fail_n = fail_n
                self.calls = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}

            def image(self, _cam: str) -> bytes:
                self.calls += 1
                if self.calls <= self.fail_n:
                    raise RuntimeError("transient cam2 RPC drop")
                return good_jpg

        c_rec = _FlakyInspectCell(fail_n=2)
        fb_rec = FallbackPolicyRunner(cell=c_rec, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        v_rec, jpg_rec = fb_rec.hold_and_inspect(
            threading.Event(), lambda _b: InspectionVerdict("blue", True, 0.99, face="open")
        )
        self.assertTrue(v_rec.intact)
        self.assertTrue(bool(jpg_rec))
        self.assertEqual(c_rec.calls, 3)

        c_dead = _FlakyInspectCell(fail_n=10)
        fb_dead = FallbackPolicyRunner(cell=c_dead, estop_cell=c_dead, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        fb_dead.run_stage1 = lambda _p, _se, **_kw: StageResult(ok=True, reason="hovered")  # type: ignore[method-assign]
        fb_dead.lift_straight_up = lambda *_a, **_kw: "lifted"  # type: ignore[method-assign]
        s2_calls = {"n": 0}
        fb_dead.run_stage2 = lambda *_a, **_kw: (s2_calls.__setitem__("n", s2_calls["n"] + 1) or StageResult(ok=True))  # type: ignore[method-assign]
        orch_c6 = KittingOrchestrator(
            runner=fb_dead,
            fallback_runner=fb_dead,
            inspector=MockInspector(script=[InspectionVerdict(None, False, 0.0, "inspector not available")], delay_s=0.0),
            instruction="5 blue",
            max_cycles=1,
            inspect_log_dir=None,
        )
        orch_c6.start()
        orch_c6.wait(timeout=5.0)
        snap_c6 = orch_c6.snapshot()
        self.assertEqual(snap_c6["kit"]["rejected"], 0, "#6 cam2 RPC drop MUST NEVER route good block to REJECT!")
        self.assertEqual(snap_c6["kit"]["skipped"], 1, "#6 cam2 RPC drop MUST route to SKIP!")
        self.assertEqual(s2_calls["n"], 0)

        # #7: Bright-exposure (2.5x) held black block (v_p20=60, ratio=0.85..1.00, grad_ncc=0.95) -> "held" (NEVER "empty"!)
        ref_blk = _synth_cam2_held_jpeg("black", held=True, open_jaws=False, exposure=1.0)
        br_blk25 = _synth_cam2_held_jpeg("black", held=True, open_jaws=False, exposure=2.5)
        st_b7, rsn_b7 = classify_held_block_cam2(ref_blk, br_blk25, "black", stage="after_lift")
        self.assertEqual(st_b7, "held", f"#7 2.5x bright black must return held (never empty!): {rsn_b7}")
        self.assertIn("bright_black_template_override", rsn_b7)

        # #9b: Learned Stage 1 restart with held block in closed jaws (w=49.2 mm < preopen 83.9 mm) ->
        #      Stage-2 pre-open checks jaws FIRST and halts fatal jaws_occupied_at_start with 0 gripper moves!
        full_blue = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)

        class _HeldPreopenCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = 0.0492
                self.grip_calls = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def gripper_move(self, *_a, **_kw) -> dict:
                self.grip_calls += 1
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.grip_calls += 1
                return {"width": 0.138}

            def image(self, _cam: str) -> bytes:
                return full_blue

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_9b = _HeldPreopenCell()
        fb_9b = FallbackPolicyRunner(cell=c_9b, estop_cell=c_9b, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        res_9b = fb_9b.grasp_and_lift_from_bin(
            threading.Event(), expected_color="blue", target_xyz=[cx, cy, fc.z_at(cx, cy) + fb_9b.h_c_m]
        )
        self.assertFalse(res_9b.ok)
        self.assertEqual(res_9b.error_kind, "jaws_occupied_at_start", res_9b)
        self.assertEqual(c_9b.grip_calls, 0, "#9b Stage-2 pre-open MUST NOT open jaws when block is clamped!")

    def test_256_yubo_recheck6_r1_to_r3_medium_4_to_9_and_low_2_to_4(self) -> None:
        """Yubo 06:39 re-check 6 (#256) regressions: R1+(9), R2, R3, (4), (6), (7), (8), L2, L3, L4."""
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import (
            HELD_SINGLE_FRAME_BLACK_MIN_G90,
            POST_RELEASE_TIP_BLUE_MIN_SAT,
            _slot_has_ambiguous_occupancy,
            assess_held_slot_cam2,
            rotmat_to_quat_xyzw,
        )
        from forgis.inspector import CompositeInspector, MockInspector
        from forgis.kit_state import InspectionVerdict, RouteDecision
        from forgis.orchestrator import DryRunPolicyRunner, KittingOrchestrator, Stage, StageResult

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)

        # ---- R1 + (9) + (4): g90=20, wide-open w>=105mm skips slot occupancy but keeps pink-tip contact, S>=105 blue gate ----
        self.assertAlmostEqual(HELD_SINGLE_FRAME_BLACK_MIN_G90, 20.0, places=6)
        self.assertEqual(POST_RELEASE_TIP_BLUE_MIN_SAT, 105)

        # (4) Grey bin floor (HSV H~110, S~54, V~145) filling SLOT_CORE at w=0.068 <= 82 mm MUST NOT false-halt!
        img_grey_floor = np.full((768, 1024, 3), (150, 134, 118), dtype=np.uint8)  # cool grey S~54, H~105
        cv2.rectangle(img_grey_floor, (220, 415), (345, 575), (170, 90, 235), -1)
        cv2.rectangle(img_grey_floor, (679, 415), (804, 575), (170, 90, 235), -1)
        for ry in range(385, 475, 10):
            cv2.line(img_grey_floor, (465, ry), (555, ry), (132, 118, 104), 2)
        grey_floor_jpg = cv2.imencode(".jpg", img_grey_floor, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        s_grey = assess_held_slot_cam2(grey_floor_jpg, "blue", stage="before_release")
        self.assertFalse(s_grey.occupied, f"(4) grey bin floor S~54 must not occupy blue slot: {s_grey}")
        self.assertEqual(s_grey.frac, 0.0, f"(4) S>=105 gate should zero out S~54 grey floor: {s_grey}")
        self.assertIsNone(_slot_has_ambiguous_occupancy(s_grey, img_grey_floor, target_color="blue", stage="before_release"))

        # (R1/9) Low-texture dark wall (g90 ~ 14 < 20) does NOT trip closed-jaw black occupancy
        img_smooth_wall = np.full((768, 1024, 3), 150, dtype=np.uint8)
        cv2.rectangle(img_smooth_wall, (360, 400), (455, 560), (170, 90, 235), -1)
        cv2.rectangle(img_smooth_wall, (569, 400), (664, 560), (170, 90, 235), -1)
        cv2.rectangle(img_smooth_wall, (458, 384), (566, 480), (26, 26, 28), -1)
        cv2.rectangle(img_smooth_wall, (468, 394), (556, 470), (30, 30, 32), -1)
        smooth_wall_jpg = cv2.imencode(".jpg", img_smooth_wall, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        s_sw = assess_held_slot_cam2(smooth_wall_jpg, "black", stage="before_release")
        self.assertFalse(s_sw.occupied, f"R1/(9) g90=20 must reject low-texture dark wall: {s_sw}")

        # (R1/9) Wide open w=0.138 >= 0.105 skips slot occupancy (block visible in SLOT_CORE passes)
        #        while STILL catching a block hooked on a pink tip!
        img_wide_slot_block = _synth_cam2_held_jpeg("blue", held=True, open_jaws=True)
        img_wide_hooked = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True, hooked_color="blue")

        class _GuardCell:
            def __init__(self, width: float, jpg: bytes) -> None:
                self.width = width
                self.jpg = jpg

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return self.jpg

        fb_g_grey = FallbackPolicyRunner(cell=_GuardCell(0.068, grey_floor_jpg), floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        ok_grey, note_grey = fb_g_grey._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")
        self.assertTrue(ok_grey, f"(4) empty 68mm jaws over grey bin floor must pass: {note_grey}")

        fb_g_wide_bg = FallbackPolicyRunner(cell=_GuardCell(0.138, img_wide_slot_block), floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        ok_wbg, note_wbg = fb_g_wide_bg._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")
        self.assertTrue(ok_wbg, f"R1/(9) wide-open w=138mm must skip slot occupancy: {note_wbg}")

        fb_g_wide_hook = FallbackPolicyRunner(cell=_GuardCell(0.138, img_wide_hooked), floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        ok_whk, note_whk = fb_g_wide_hook._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")
        self.assertFalse(ok_whk, f"R1/(9) wide-open w=138mm MUST still catch pink-tip contact: {note_whk}")

        # ---- R2: Cycle 1 descent_contact or stuck_open -> lifts, confirms empty, reopens WIDE (138mm) -> Cycle 2 completes cleanly! ----
        for r2_mode in ("descent_contact", "stuck_open"):
            with self.subTest(r2_e2e=r2_mode):
                empty_open_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)
                held_blue_jpg = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
                fb0_r2 = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
                gz_r2 = fb0_r2.safe_grasp_z_m(cx, cy, width_mm=46.5)
                contact_z_r2 = gz_r2 + fb0_r2.guarded_step_m * 0.65

                class _R2Cell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = 0.138
                        self.cycle = 0
                        self.failed_once = False
                        self.closed_ok = False
                        self.released = False
                        self.widths_after_fail: list[float] = []

                    def state(self) -> dict:
                        fz = -15.0 if (r2_mode == "descent_contact" and self.cycle == 1 and self.tcp[2] <= contact_z_r2) else 0.0
                        return {
                            "mode": "ready",
                            "moving": False,
                            "position": self.q.tolist(),
                            "tcp_pose": list(self.tcp),
                            "tcp_wrench": [0.0, 0.0, fz, 0.0, 0.0, 0.0],
                        }

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        return "ok"

                    def move_j(self, joints, **_kw) -> str:
                        self.q = np.asarray(joints, dtype=float).copy()
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if width < gc.command_m_for_actual_mm(50.0):
                            if r2_mode == "stuck_open" and self.cycle == 1:
                                self.failed_once = True
                                return {"width": self.width}  # stuck at preopen 60.5mm!
                            self.closed_ok = True
                            self.width = 0.068
                        else:
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        if self.closed_ok:
                            self.released = True
                        self.width = 0.138
                        if self.cycle == 1:
                            self.widths_after_fail.append(self.width)
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        if self.closed_ok and not self.released:
                            return held_blue_jpg
                        return empty_open_jpg

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c_r2 = _R2Cell()
                fb_r2 = FallbackPolicyRunner(cell=c_r2, estop_cell=c_r2, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                q_kit = np.radians(poses["kit_above"]["joints_deg"])
                T_kit = fk.fk(q_kit)
                tcp_kit = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])

                def _r2_stage1(_prompt, stop_event, **_kw):
                    c_r2.cycle += 1
                    c_r2.closed_ok = False
                    c_r2.released = False
                    c_r2.q = q_sa.copy()
                    c_r2.tcp = list(tcp_sa)
                    # Simulate real Cycle-2 start jaw guard at source_above!
                    j_ok, j_note = fb_r2._check_jaws_empty_before_wide_open(stop_event, context="source_above")
                    if not j_ok:
                        return StageResult(ok=False, reason=j_note, error_kind="jaws_occupied_at_start")
                    # Pick slightly shifted x on cycle 2 so it isn't excluded from cycle 1's descent_contact
                    x_pick = cx if c_r2.cycle == 1 else cx + 0.035
                    fb_r2._target_xyz = np.array([x_pick, cy, fc.z_at(x_pick, cy) + fb_r2.h_c_m])
                    return StageResult(ok=True, reason="hovered")

                fb_r2.run_stage1 = _r2_stage1  # type: ignore[method-assign]
                fb_r2.hold_and_inspect = lambda _se, _fn: (InspectionVerdict("blue", True, 0.99, face="open"), empty_open_jpg)  # type: ignore[method-assign]

                def _go_r2(_cell, *, pose="home", **_kw):
                    if pose == "kit_above":
                        c_r2.q = q_kit.copy()
                        c_r2.tcp = list(tcp_kit)
                    else:
                        c_r2.q = q_sa.copy()
                        c_r2.tcp = list(tcp_sa)
                    return {"final_deg": poses.get(pose, poses["source_above"])["joints_deg"]}

                with mock.patch.object(cellmod, "load_pose", side_effect=lambda name: list(poses[name]["joints_deg"])), \
                        mock.patch.object(cellmod, "go_home", side_effect=_go_r2):
                    orch_r2 = KittingOrchestrator(
                        runner=fb_r2,
                        fallback_runner=fb_r2,
                        inspector=MockInspector(script=[InspectionVerdict("blue", True, 0.99, face="open")] * 3, delay_s=0.0),
                        instruction="5 blue",
                        max_cycles=2,
                        max_grasp_retries=2,
                        inspect_log_dir=None,
                    )
                    orch_r2.start()
                    orch_r2.wait(timeout=8.0)
                snap_r2 = orch_r2.snapshot()
                self.assertNotEqual(snap_r2["stage"], Stage.ERROR.value, f"R2 {r2_mode} must NEVER hit Stage.ERROR on Cycle 2: {snap_r2}")
                self.assertTrue(c_r2.widths_after_fail and c_r2.widths_after_fail[-1] >= 0.105, f"R2 {r2_mode} must reopen WIDE!")
                self.assertEqual(snap_r2["kit"]["placed"]["blue"], 1, f"R2 {r2_mode} Cycle 2 must pick & place cleanly: {snap_r2}")

        # ---- R3: 90 mm off-centre learned hover PASSES when matching inspected block; neighbour B & wrong colour REFUSED! ----
        pinhole_calib = FisheyeCalibration(
            image_size=(640, 480),
            K=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
            D=np.zeros(4),
            tcp_T_camera=np.eye(4),
        )
        floor_r3 = FloorConfig(
            plane_abc=(0.0, 0.0, 0.005),
            table_z_m=0.0,
            source_bin=BinFootprint(-0.45, 0.15, 0.30, 0.90, wall_top_z_m=0.125, has_wall_top_z=True),
            source="floor.json",
            has_bin_floor=True,
            has_plane_abc=True,
            has_bin_floor_z=True,
            has_table_z=True,
            mean_bin_floor_z_m=0.005,
        )
        # Camera at z=0.271 m above z_plane=0.005+0.016=0.021 m -> dz=0.250 m -> 500 px/m * 0.090 m / 0.250 = 180 px!
        # Wait: dx = (u - 320) * dz / fx -> for 90 mm = 0.090 m, u - 320 = 0.090 * 500 / 0.250 = 180 px -> u = 500!
        tcp_r3 = [-0.200, 0.600, 0.271, 1.0, 0.0, 0.0, 0.0]

        def _make_r3_jpg(blocks: list[tuple[int, int, tuple[int, int, int]]]) -> bytes:
            im = np.full((480, 640, 3), (170, 170, 170), dtype=np.uint8)
            for bu, bv, bgr_col in blocks:
                cv2.rectangle(im, (bu - 18, bv - 18), (bu + 18, bv + 18), bgr_col, -1)
            return cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()

        blue_bgr = (210, 60, 20)
        beige_bgr = (140, 185, 210)
        jpg_90mm_blue = _make_r3_jpg([(500, 240, blue_bgr)])  # 90 mm off image centre (u=500)
        jpg_90mm_neighbour_only = _make_r3_jpg([(440, 240, blue_bgr)])  # neighbour B at 60 mm (30 mm from inspected 90 mm!)
        jpg_90mm_wrong_color = _make_r3_jpg([(500, 240, beige_bgr)])  # beige at inspected blue's 90 mm XY!

        class _R3Cell:
            def __init__(self, jpg: bytes) -> None:
                self.jpg = jpg

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": [0.0, -1.5, 1.8, -1.8, -1.57, -0.78], "tcp_pose": list(tcp_r3)}

            def image(self, _cam: str) -> bytes:
                return self.jpg

        c_r3 = _R3Cell(jpg_90mm_blue)
        fb_r3 = FallbackPolicyRunner(
            cell=c_r3, estop_cell=c_r3, calib=pinhole_calib, floor=floor_r3,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=True, settle_s=0.0,
        )
        # Hold & inspect with explicit block_center_px records the 90 mm off-centre blue block's projected XY!
        v_r3, _ = fb_r3.hold_and_inspect(
            threading.Event(),
            lambda _b: InspectionVerdict("blue", True, 0.98, face="open", block_center_px=(500.0, 240.0)),
        )
        self.assertIsNotNone(fb_r3._inspected_hover_xy)
        assert fb_r3._inspected_hover_xy is not None
        # ~95-100 mm off image centre (well inside Yubo's 76-107 mm learned hover offset range!)
        self.assertGreater(abs(fb_r3._inspected_hover_xy[0] - (-0.200)), 0.085)
        self.assertLess(abs(fb_r3._inspected_hover_xy[0] - (-0.200)), 0.110)
        # 1. Matching 90 mm off-centre block PASSES cleanly!
        hit_r3 = fb_r3._acquire_hover_target(threading.Event(), expected_color="blue")
        self.assertIsNotNone(hit_r3, f"R3 90 mm off-centre inspected block must PASS: {fb_r3._last_hover_acquire_error}")
        assert hit_r3 is not None
        self.assertAlmostEqual(float(hit_r3[0]), fb_r3._inspected_hover_xy[0], delta=0.005)
        # 2. Only neighbour B (+30 mm away from inspected block) -> REFUSED hover_target_mismatch!
        c_r3.jpg = jpg_90mm_neighbour_only
        hit_nb = fb_r3._acquire_hover_target(threading.Event(), expected_color="blue")
        self.assertIsNone(hit_nb)
        self.assertEqual(fb_r3._last_hover_acquire_error_kind, "hover_target_mismatch")
        # 3. Wrong colour (beige) at the exact inspected blue XY -> REFUSED hover_target_mismatch (colour mismatch)!
        c_r3.jpg = jpg_90mm_wrong_color
        hit_wc = fb_r3._acquire_hover_target(threading.Event(), expected_color="blue")
        self.assertIsNone(hit_wc)
        self.assertEqual(fb_r3._last_hover_acquire_error_kind, "hover_target_mismatch")
        self.assertIn("colour mismatch", fb_r3._last_hover_acquire_error)
        # 4. CompositeInspector maps defect_fn block_center_px from 0.65 centre crop back to exact full-frame (u, v)!
        comp_r3 = CompositeInspector(
            defect_fn=lambda _crop: {
                "color": "blue",
                "intact": True,
                "confidence": 0.99,
                "face": "open",
                "block_center_px": (250.0, 175.0),
            },
            crop_frac=0.65,
        )
        v_comp_r3 = comp_r3.inspect(jpg_90mm_blue)
        self.assertIsNotNone(v_comp_r3.block_center_px)
        assert v_comp_r3.block_center_px is not None
        # 640*0.65=416 -> x0=112; 480*0.65=312 -> y0=84 => full-frame (362.0, 259.0)
        self.assertAlmostEqual(v_comp_r3.block_center_px[0], 362.0, places=3)
        self.assertAlmostEqual(v_comp_r3.block_center_px[1], 259.0, places=3)

        # ---- (6): box_shake with stalled 140 mm gripper -> refuses fail-closed with 0 descent calls! ----
        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        T_kit = fk.fk(q_kit)
        tcp_kit = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])
        hooked_blue_1024 = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True, hooked_color="blue")

        class _StalledGripperBoxCell:
            def __init__(self) -> None:
                self.q = q_kit.copy()
                self.tcp = list(tcp_kit)
                self.width = 0.140  # stalled wide open!
                self.descents = 0

            def state(self) -> dict:
                return {
                    "mode": "ready",
                    "moving": False,
                    "position": self.q.tolist(),
                    "tcp_pose": list(self.tcp),
                    "gripper_width_m": self.width,
                }

            def move_l(self, pose, **_kw) -> str:
                if float(pose[2]) < float(self.tcp[2]) - 0.005:
                    self.descents += 1
                self.tcp = list(pose)
                return "ok"

            def gripper_move(self, width, force) -> dict:
                # Stalled at 140 mm — ignores narrow command!
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return hooked_blue_1024

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_st = _StalledGripperBoxCell()
        fb_st = FallbackPolicyRunner(cell=c_st, estop_cell=c_st, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        ok_st, note_st = fb_st._verify_post_release_empty_and_shake(
            threading.Event(),
            station_label="kit_above",
            color="blue",
            shake_center_xy=(tcp_kit[0], tcp_kit[1]),
            shake_z_m=fb_st.safe_release_z_m(tcp_kit[0], tcp_kit[1], RouteDecision.KIT),
            lift_after_shake_z_m=tcp_kit[2],
            shake_max_open_mm=85.0,
        )
        self.assertFalse(ok_st, f"(6) stalled 140 mm gripper MUST refuse box_shake: {note_st}")
        self.assertEqual(c_st.descents, 0, "(6) stalled 140 mm gripper MUST make ZERO descents into 108 mm box!")
        self.assertIn("exceeds narrow box limit", note_st)

        # ---- (8): after-lift verification uses w_lift -> clamped jaws NEVER open 140 mm even if cam2 says "empty"! ----
        empty_blk_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=False)
        full_blue_jpg = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)

        class _ClampedLiftCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = 0.138
                self.closed_once = False
                self.opens_after_close = 0
                self.img_calls = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                return "ok"

            def gripper_move(self, width, force) -> dict:
                if width < gc.command_m_for_actual_mm(50.0):
                    self.closed_once = True
                    self.width = 0.068  # firmly clamped on 46.5 mm block (>> close_stop 49.2 mm)!
                else:
                    if self.closed_once:
                        self.opens_after_close += 1
                    self.width = gc.reading_m_for_actual_mm(60.5)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                if self.closed_once:
                    self.opens_after_close += 1
                self.width = 0.138
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                self.img_calls += 1
                # Bottom sees block, after-lift cam2 erroneously looks "empty" while w_lift is still 68 mm clamped!
                return full_blue_jpg if self.img_calls == 1 else empty_blk_jpg

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_w8 = _ClampedLiftCell()
        fb_w8 = FallbackPolicyRunner(cell=c_w8, estop_cell=c_w8, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        res_w8 = fb_w8.grasp_and_lift_from_bin(
            threading.Event(), expected_color="blue", target_xyz=[cx, cy, fc.z_at(cx, cy) + fb_w8.h_c_m]
        )
        self.assertFalse(res_w8.ok)
        self.assertEqual(res_w8.error_kind, "cam2_verify_failed", res_w8)
        self.assertIn("still clamped", res_w8.reason)
        self.assertEqual(c_w8.opens_after_close, 0, "(8) clamped w_lift MUST NEVER open jaws at lift height!")

        # ---- L2: Post-flip RouteDecision.SKIP records outcome, calls end_cycle, and lifts cleanly! ----
        rec_l2_events: list[tuple[str, bool | None]] = []

        class _FakeRecorderL2:
            def begin_cycle(self, **_kw) -> None:
                rec_l2_events.append(("begin", None))

            def mark_skill_start(self) -> float:
                return 0.0

            def log_skill(self, *_a, **_kw) -> None:
                pass

            def end_cycle(self, success: bool = False) -> None:
                rec_l2_events.append(("end", success))

        l2_lifts = {"n": 0}

        class _L2Runner(DryRunPolicyRunner):
            def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                l2_lifts["n"] += 1
                return f"lifted {min_z_m}"

            def prepare_post_flip_inspection(self, *_a, **_kw) -> None:
                pass

        r_l2 = _L2Runner(step_delay_s=0.0)
        # Pass 1: closed blue -> FLIP; post-flip pass 2: cam2_unavailable -> RouteDecision.SKIP!
        insp_l2 = MockInspector(
            script=[
                InspectionVerdict("blue", True, 0.99, face="closed"),
                InspectionVerdict(None, False, 0.0, "cam2_unavailable", source="cam2_unavailable", face="unknown"),
            ],
            delay_s=0.0,
        )
        orch_l2 = KittingOrchestrator(
            runner=r_l2,
            fallback_runner=r_l2,
            inspector=insp_l2,
            recorder=_FakeRecorderL2(),  # type: ignore[arg-type]
            instruction="5 blue",
            flip_mode="tilt",
            max_cycles=1,
            inspect_log_dir=None,
        )
        orch_l2.start()
        orch_l2.wait(timeout=5.0)
        snap_l2 = orch_l2.snapshot()
        self.assertEqual(snap_l2["kit"]["skipped"], 1, f"L2 post-flip SKIP must record_outcome: {snap_l2}")
        self.assertEqual(len(snap_l2["kit"]["history"]), 1)
        self.assertIsNone(orch_l2.kit.active_block)
        self.assertIn(("end", True), rec_l2_events, f"L2 post-flip SKIP must call end_cycle(True): {rec_l2_events}")
        self.assertGreaterEqual(l2_lifts["n"], 1, "L2 post-flip SKIP must lift cleanly!")

        # ---- L3: hover_target_mismatch does NOT count as missed_grasp, yet stays bounded ----
        class _MismatchThenOkRunner(DryRunPolicyRunner):
            def __init__(self, fail_n: int) -> None:
                super().__init__(step_delay_s=0.0)
                self.fail_n = fail_n
                self.s2_n = 0

            def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                return f"lifted {min_z_m}"

            def run_stage2(self, prompt, decision, stop_event, expected_color=None, **_kw) -> StageResult:
                self.s2_n += 1
                if self.s2_n <= self.fail_n:
                    return StageResult(ok=False, reason="neighbour mismatch", error_kind="hover_target_mismatch")
                return StageResult(ok=True, reason="placed", min_gripper_width_m=0.021, last_gripper_width_m=0.138)

        # 2 mismatches with max_grasp_retries=1 MUST NOT abort on grasp misses and places on cycle 3!
        r_l3_ok = _MismatchThenOkRunner(fail_n=2)
        orch_l3_ok = KittingOrchestrator(
            runner=r_l3_ok,
            fallback_runner=r_l3_ok,
            inspector=MockInspector(script=[InspectionVerdict("blue", True, 0.99, face="open")] * 4, delay_s=0.0),
            instruction="5 blue",
            max_cycles=3,
            max_grasp_retries=1,
            inspect_log_dir=None,
        )
        orch_l3_ok.start()
        orch_l3_ok.wait(timeout=5.0)
        snap_l3_ok = orch_l3_ok.snapshot()
        self.assertNotEqual(snap_l3_ok["stage"], Stage.ERROR.value, f"L3 mismatch must not trip max_grasp_retries=1: {snap_l3_ok}")
        self.assertEqual(snap_l3_ok["kit"]["placed"]["blue"], 1)
        self.assertEqual(snap_l3_ok["kit"]["missed_grasps"], 0)

        # > max(max_grasp_retries, 3) consecutive hover_target_mismatches stays bounded -> Stage.ERROR
        r_l3_cap = _MismatchThenOkRunner(fail_n=10)
        orch_l3_cap = KittingOrchestrator(
            runner=r_l3_cap,
            fallback_runner=r_l3_cap,
            inspector=MockInspector(script=[InspectionVerdict("blue", True, 0.99, face="open")] * 10, delay_s=0.0),
            instruction="5 blue",
            max_cycles=10,
            max_grasp_retries=1,
            inspect_log_dir=None,
        )
        orch_l3_cap.start()
        orch_l3_cap.wait(timeout=5.0)
        snap_l3_cap = orch_l3_cap.snapshot()
        self.assertEqual(snap_l3_cap["stage"], Stage.ERROR.value, f"L3 repeated mismatch must stay bounded: {snap_l3_cap}")
        self.assertEqual(snap_l3_cap["kit"]["missed_grasps"], 0)
        self.assertEqual(r_l3_cap.s2_n, 4)

        # ---- L4: _acquire_hover_target retries transient cam2 RPC drops (3x) and returns recoverable cam2_unavailable ----
        class _FlakyHoverCell:
            def __init__(self, fail_n: int) -> None:
                self.fail_n = fail_n
                self.calls = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": [0.0, -1.5, 1.8, -1.8, -1.57, -0.78], "tcp_pose": list(tcp_r3)}

            def image(self, _cam: str) -> bytes:
                self.calls += 1
                if self.calls <= self.fail_n:
                    raise RuntimeError("transient cam2 rpc drop")
                return jpg_90mm_blue

        c_l4_ok = _FlakyHoverCell(fail_n=2)
        fb_l4_ok = FallbackPolicyRunner(
            cell=c_l4_ok, estop_cell=c_l4_ok, calib=pinhole_calib, floor=floor_r3,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=True, settle_s=0.0,
        )
        fb_l4_ok.set_inspected_hover_target((-0.200 + 0.090, 0.600), color="blue")
        hit_l4 = fb_l4_ok._acquire_hover_target(threading.Event(), expected_color="blue")
        self.assertIsNotNone(hit_l4, "L4: 2 transient cam2 drops should recover on 3rd try!")
        self.assertEqual(c_l4_ok.calls, 3)

        c_l4_dead = _FlakyHoverCell(fail_n=10)
        fb_l4_dead = FallbackPolicyRunner(
            cell=c_l4_dead, estop_cell=c_l4_dead, calib=pinhole_calib, floor=floor_r3,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=True, settle_s=0.0,
        )
        fb_l4_dead.set_inspected_hover_target((-0.200 + 0.090, 0.600), color="blue")
        hit_l4_dead = fb_l4_dead._acquire_hover_target(threading.Event(), expected_color="blue")
        self.assertIsNone(hit_l4_dead)
        self.assertEqual(fb_l4_dead._last_hover_acquire_error_kind, "cam2_unavailable")
        self.assertEqual(c_l4_dead.calls, 3)

        # ---- (5): Bright exposure (x1.6..x2.5) black & beige start guard + colour-agnostic grad_ncc>=0.45 after-lift ----
        from forgis.fallback_pick import (
            BLUE_SHADED_MAX_MED_SAT,
            BLUE_SHADED_MAX_PRIM_FRAC,
            _bright_exposure_slot_note,
        )

        self.assertAlmostEqual(BLUE_SHADED_MAX_PRIM_FRAC, 0.78, places=6)
        self.assertAlmostEqual(BLUE_SHADED_MAX_MED_SAT, 155.0, places=6)

        # (5a) Bright beige (glared out so cur.occupied=False) with ref->cur*2.2 returns "uncertain" (NEVER "empty"!)
        ref_beige_jpg = _synth_cam2_held_jpeg("beige", held=True, open_jaws=False, exposure=1.0)
        ref_beige_bgr = cv2.imdecode(np.frombuffer(ref_beige_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        br_beige_bgr = np.clip(ref_beige_bgr.astype(np.float32) * 2.2, 0, 255).astype(np.uint8)
        st_5a_bg, rsn_5a_bg = classify_held_block_cam2(ref_beige_bgr, br_beige_bgr, "beige", stage="after_lift")
        self.assertNotEqual(st_5a_bg, "empty", f"(5a) bright 2.2x beige MUST NOT return empty: {rsn_5a_bg}")

        # (5b) Start guard at w=49.2 mm catches bright x2.0 held black (pixels V=75..120 > 64, outer_v50>=150)
        #      AND blown-out bright beige (warm + glare), while empty bright bin floor stays clear!
        img_br_blk = np.full((768, 1024, 3), 215, dtype=np.uint8)  # bright ambient outer_v50=215 >= 150 -> v_cap=124.7
        cv2.rectangle(img_br_blk, (360, 400), (455, 560), (170, 90, 235), -1)
        cv2.rectangle(img_br_blk, (569, 400), (664, 560), (170, 90, 235), -1)
        cv2.rectangle(img_br_blk, (462, 388), (562, 476), (82, 82, 86), -1)  # V=86 > 64 (would miss old cv<=64!)
        for ry in range(394, 472, 10):
            cv2.line(img_br_blk, (466, ry), (558, ry), (115, 115, 118), 2)
        br_blk_note = _bright_exposure_slot_note(img_br_blk)
        self.assertIsNotNone(br_blk_note, "(5b) _bright_exposure_slot_note must catch x2.0 bright black (V=86..118)!")
        self.assertIn("bright_black", br_blk_note or "")
        br_blk_jpg = cv2.imencode(".jpg", img_br_blk, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        fb_5b_blk = FallbackPolicyRunner(cell=_GuardCell(0.0492, br_blk_jpg), floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        ok_5b_blk, note_5b_blk = fb_5b_blk._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")
        self.assertFalse(ok_5b_blk, f"(5b) start guard MUST catch bright x2.0 held black: {note_5b_blk}")

        img_br_beige = np.full((768, 1024, 3), 210, dtype=np.uint8)
        cv2.rectangle(img_br_beige, (360, 400), (455, 560), (170, 90, 235), -1)
        cv2.rectangle(img_br_beige, (569, 400), (664, 560), (170, 90, 235), -1)
        # Blown-out beige block in SLOT_CORE: mostly glare (V>245, S<25) + warm beige border ribs
        cv2.rectangle(img_br_beige, (462, 388), (562, 476), (248, 250, 253), -1)
        cv2.rectangle(img_br_beige, (462, 388), (478, 476), (175, 200, 220), -1)
        cv2.rectangle(img_br_beige, (546, 388), (562, 476), (175, 200, 220), -1)
        br_beige_note = _bright_exposure_slot_note(img_br_beige)
        self.assertIsNotNone(br_beige_note, "(5b) _bright_exposure_slot_note must catch blown-out beige!")
        self.assertIn("bright_beige", br_beige_note or "")

        # Empty bright grey floor still returns None from _bright_exposure_slot_note
        img_br_empty = np.full((768, 1024, 3), 205, dtype=np.uint8)
        cv2.rectangle(img_br_empty, (360, 400), (455, 560), (170, 90, 235), -1)
        cv2.rectangle(img_br_empty, (569, 400), (664, 560), (170, 90, 235), -1)
        self.assertIsNone(_bright_exposure_slot_note(img_br_empty))

        # ---- L1: Stage-2 shaded-blue rejects bright unshaded (>92% S>=130) shapes while keeping genuinely shaded blues ----
        img_l1 = np.full((768, 1024, 3), 175, dtype=np.uint8)
        # 1. Elongated bright bar (140x62 -> aspect=2.26 > 2.2 rejected by Stage-1) + 2 px S~118 halo
        #    (140x66 -> aspect=2.12 <= 2.2, prim_frac=62/66=0.939 > 0.92 -> L1 REJECTS!)
        cv2.rectangle(img_l1, (260, 200), (400, 266), (220, 145, 118), -1)  # S~118 outer
        cv2.rectangle(img_l1, (260, 202), (400, 264), (220, 55, 25), -1)    # S~226 inner (93.9% of area!)
        # 2. Genuinely shaded blue block (56x44): bulk S~117 with 41% inner S~201 (prim_frac~0.41 <= 0.92 -> Stage-2 RECOVERS!)
        cv2.rectangle(img_l1, (560, 210), (616, 254), (210, 138, 114), -1)  # S~117 shaded bulk
        cv2.rectangle(img_l1, (570, 218), (606, 246), (215, 75, 45), -1)    # S~201 core (~41% area -> p75>=130, prim_frac~0.41)
        dets_l1 = [d for d in detect_blocks(img_l1) if d.color == "blue"]
        self.assertEqual(len(dets_l1), 1, f"L1 must reject >92% unshaded bar and keep shaded block: {dets_l1}")
        self.assertGreater(dets_l1[0].u, 520.0, f"L1 kept wrong detection: {dets_l1}")

        # ---- #258 Addendum: inspected-block lock refusals -> hover_target_mismatch -> RECOVERING (keeps _excluded_targets_xy!),
        #      and corrupt/empty cam2 frames -> cam2_unavailable (SKIP), NEVER REJECT/ERROR! ----
        # 1. Disappeared block & excluded target under inspected-block lock BOTH return hover_target_mismatch (NEVER no_target!)
        jpg_empty_bin = _make_r3_jpg([])
        c_r3.jpg = jpg_empty_bin
        fb_r3.set_inspected_hover_target((-0.200 + 0.093, 0.600), color="blue")
        self.assertIsNone(fb_r3._acquire_hover_target(threading.Event(), expected_color="blue"))
        self.assertEqual(fb_r3._last_hover_acquire_error_kind, "hover_target_mismatch")

        c_r3.jpg = jpg_90mm_blue
        fb_r3.record_excluded_target(fb_r3._inspected_hover_xy)
        self.assertIsNone(fb_r3._acquire_hover_target(threading.Event(), expected_color="blue"))
        self.assertEqual(fb_r3._last_hover_acquire_error_kind, "hover_target_mismatch")
        self.assertIn("excluded", fb_r3._last_hover_acquire_error)

        # 2. E2e orchestrator with _acquire_hover_target inspected-block lock refusal enters Stage.RECOVERING and re-inspects cleanly!
        c_258 = _R3Cell(jpg_90mm_blue)
        fb_258 = FallbackPolicyRunner(
            cell=c_258, estop_cell=c_258, calib=pinhole_calib, floor=floor_r3,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=True, settle_s=0.0,
        )
        fb_258.lift_straight_up = lambda *_a, **_kw: "lifted"  # type: ignore[method-assign]
        s1_258_calls = {"n": 0}

        def _s1_258(_p, _se, **_kw):
            s1_258_calls["n"] += 1
            # Cycle 1 hover frame has blue at 90mm, then before Stage-2 acquire block disappears (empty frame -> mismatch -> RECOVERING!)
            c_258.jpg = jpg_90mm_blue
            fb_258._target_xyz = None
            return StageResult(ok=True, reason="learned hover")

        fb_258.run_stage1 = _s1_258  # type: ignore[method-assign]
        orig_hold_258 = fb_258.hold_and_inspect

        def _hold_258(se, fn):
            v_h, j_h = orig_hold_258(se, fn)
            if s1_258_calls["n"] == 1:
                c_258.jpg = jpg_90mm_wrong_color  # colour mismatch on Stage-2 acquire!
            return v_h, j_h

        fb_258.hold_and_inspect = _hold_258  # type: ignore[method-assign]
        seen_stages_258: list[str] = []
        orch_258 = KittingOrchestrator(
            runner=fb_258,
            fallback_runner=fb_258,
            inspector=MockInspector(
                script=[InspectionVerdict("blue", True, 0.99, face="open", block_center_px=(500.0, 240.0))] * 3,
                delay_s=0.0,
            ),
            instruction="5 blue",
            max_cycles=2,
            inspect_log_dir=None,
        )
        orig_set_state_258 = orch_258._set_state

        def _track_state_258(stage, *args, **kwargs):
            seen_stages_258.append(stage.value)
            return orig_set_state_258(stage, *args, **kwargs)

        orch_258._set_state = _track_state_258  # type: ignore[method-assign]
        orch_258.start()
        orch_258.wait(timeout=5.0)
        snap_258 = orch_258.snapshot()
        self.assertIn(Stage.RECOVERING.value, seen_stages_258, f"#258 mismatch MUST enter RECOVERING: {seen_stages_258}")
        self.assertNotEqual(snap_258["stage"], Stage.ERROR.value, f"#258 mismatch MUST NOT halt in ERROR: {snap_258}")
        self.assertEqual(snap_258["kit"]["missed_grasps"], 0)
        self.assertGreaterEqual(s1_258_calls["n"], 2, "#258 must re-inspect cleanly on Cycle 2!")

        # 3. Corrupt cam2 frame in hold_and_inspect routes as cam2_unavailable -> SKIP (0 REJECT, NEVER ERROR)!
        c_corrupt = _R3Cell(b"corrupt-non-jpeg-bytes")
        fb_corrupt = FallbackPolicyRunner(
            cell=c_corrupt, estop_cell=c_corrupt, calib=pinhole_calib, floor=floor_r3,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=False, settle_s=0.0,
        )
        fb_corrupt.run_stage1 = lambda _p, _se, **_kw: StageResult(ok=True, reason="hovered")  # type: ignore[method-assign]
        fb_corrupt.lift_straight_up = lambda *_a, **_kw: "lifted"  # type: ignore[method-assign]
        orch_corrupt = KittingOrchestrator(
            runner=fb_corrupt,
            fallback_runner=fb_corrupt,
            inspector=CompositeInspector(),
            instruction="5 blue",
            max_cycles=1,
            inspect_log_dir=None,
        )
        orch_corrupt.start()
        orch_corrupt.wait(timeout=5.0)
        snap_corrupt = orch_corrupt.snapshot()
        self.assertEqual(snap_corrupt["kit"]["skipped"], 1, f"#258 corrupt cam2 must route to SKIP: {snap_corrupt}")
        self.assertEqual(snap_corrupt["kit"]["rejected"], 0, "#258 corrupt cam2 MUST NEVER REJECT!")
        self.assertNotEqual(snap_corrupt["stage"], Stage.ERROR.value)

        # ---- #267 R2 regression: _safe_wide_reopen_at_transit at preopen w=0.0605m & w=0.0782m ----
        # Dark bin wall covering ~35% of SLOT_CORE (frac~0.35 < 0.45) with textured edge (g90 >= 25) PASSES & reopens
        # wide (138 mm), while a wedged/held block (frac >= 0.45) OR hooked pink tip STILL refuses fail-closed!
        img_wall35 = np.full((768, 1024, 3), 155, dtype=np.uint8)
        # Preopen tips (gap ~ 0.12 < 0.19, matching real hover_* preopen frames!)
        cv2.rectangle(img_wall35, (320, 405), (430, 565), (170, 90, 235), -1)
        cv2.rectangle(img_wall35, (594, 405), (704, 565), (170, 90, 235), -1)
        # Shadowed dark bin wall covering ~35% of SLOT_CORE (y=384..418 of 384..480 -> ~35% height)
        cv2.rectangle(img_wall35, (460, 384), (560, 417), (22, 22, 24), -1)
        wall35_jpg = cv2.imencode(".jpg", img_wall35, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
        s_w35 = assess_held_slot_cam2(wall35_jpg, "black", stage="before_release")
        self.assertGreater(s_w35.frac, 0.25, f"test wall35 fixture frac too small: {s_w35}")
        self.assertLess(s_w35.frac, 0.44, f"test wall35 fixture frac too big: {s_w35}")

        class _ReopenTransitCell:
            def __init__(self, width: float, jpg: bytes) -> None:
                self.width = width
                self.jpg = jpg
                self.wide_opens = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.wide_opens += 1
                self.width = 0.138
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return self.jpg

        for pre_w in (0.0605, 0.0782):
            with self.subTest(r2_reopen_preopen_w=pre_w):
                c_ok_w35 = _ReopenTransitCell(pre_w, wall35_jpg)
                fb_ok_w35 = FallbackPolicyRunner(cell=c_ok_w35, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                ok_re, note_re = fb_ok_w35._safe_wide_reopen_at_transit(
                    threading.Event(), 60.5, context="descent_contact_reopen"
                )
                self.assertTrue(ok_re, f"#267 wall35 at w={pre_w} must pass & reopen wide: {note_re}")
                self.assertEqual(c_ok_w35.wide_opens, 1)
                self.assertGreaterEqual(c_ok_w35.width, 0.105)

                # Wedged/held block (frac >= 0.45) at preopen width -> MUST REFUSE fail-closed (0 wide opens)!
                c_wedged = _ReopenTransitCell(pre_w, full_blue_jpg)
                fb_wedged = FallbackPolicyRunner(cell=c_wedged, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                ok_wg, note_wg = fb_wedged._safe_wide_reopen_at_transit(
                    threading.Event(), 60.5, context="descent_contact_reopen"
                )
                self.assertFalse(ok_wg, f"#267 wedged block at w={pre_w} MUST refuse: {note_wg}")
                self.assertEqual(c_wedged.wide_opens, 0)

                # Hooked tip at preopen width -> MUST REFUSE fail-closed (0 wide opens)!
                c_hook = _ReopenTransitCell(pre_w, img_wide_hooked)
                fb_hook = FallbackPolicyRunner(cell=c_hook, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
                ok_hk, note_hk = fb_hook._safe_wide_reopen_at_transit(
                    threading.Event(), 60.5, context="stuck_open_reopen"
                )
                self.assertFalse(ok_hk, f"#267 hooked tip at w={pre_w} MUST refuse: {note_hk}")
                self.assertEqual(c_hook.wide_opens, 0)

    def test_306_yubo_recheck7_all_mediums_1_to_8_and_lows_1_to_3(self) -> None:
        """Yubo 08:56 re-check 7 (#306 + #307 + #309): ALL Mediums #1-#8 + Lows 1-3."""
        import inspect as _inspect
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import (
            OPEN_JAW_SKIP_SLOT_RAW_M,
            rotmat_to_quat_xyzw,
        )
        from forgis.inspector import MockInspector
        from forgis.kit_state import InspectionVerdict, RouteDecision
        from forgis.orchestrator import DryRunPolicyRunner, KittingOrchestrator, Stage, StageResult

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)

        # ---- #1 + Low 3 (updated for Re-Check 8 H1): w>=115 mm skips slot occupancy; 85-115 mm uses same-width empty_ref (else fail-closed!), no dead kwarg ----
        self.assertAlmostEqual(OPEN_JAW_SKIP_SLOT_RAW_M, 0.115, places=6)
        self.assertNotIn(
            "allow_wide_reopen_after_shake",
            _inspect.signature(FallbackPolicyRunner._verify_post_release_empty_and_shake).parameters,
            "Low 3: ignored allow_wide_reopen_after_shake parameter should be removed",
        )
        # Open jaws at 90.6 mm (post-box-shake) with a REAL wedged black block inside SLOT_CORE between open tips:
        #   - WITHOUT same-width empty_ref: REFUSED fail-closed (H1: 0/759 wedged blocks allowed!)
        #   - WITH matching same-width empty_ref (same empty 90.6 mm frame): PASSES & reopens 138 mm!
        clean_90_open_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)
        _wedged_blk_bgr = cv2.imdecode(np.frombuffer(clean_90_open_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        cv2.rectangle(_wedged_blk_bgr, (282, 236), (358, 304), (24, 24, 24), -1)
        for _rx in (300, 320, 340):
            cv2.line(_wedged_blk_bgr, (_rx, 240), (_rx, 300), (78, 78, 78), 2)
        slot_blk_open_jpg = cv2.imencode(".jpg", _wedged_blk_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()
        hooked_open_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True, hooked_color="blue")

        class _PostShakeCell:
            def __init__(self, jpg: bytes) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = gc.reading_m_for_actual_mm(67.0)  # 90.6 mm raw left after KIT box shake!
                self.jpg = jpg
                self.wide_opens = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.wide_opens += 1
                self.width = 0.138
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return self.jpg

        c_ps_wedged = _PostShakeCell(slot_blk_open_jpg)
        fb_ps_wedged = FallbackPolicyRunner(cell=c_ps_wedged, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        ok_psw, note_psw = fb_ps_wedged.reopen_wide_at_safe_pose(threading.Event(), context="source_above")
        self.assertFalse(ok_psw, f"H1 uncached 90.6 mm wedged block MUST be refused fail-closed: {note_psw}")
        self.assertEqual(c_ps_wedged.wide_opens, 0)

        c_ps_ok = _PostShakeCell(clean_90_open_jpg)
        fb_ps_ok = FallbackPolicyRunner(cell=c_ps_ok, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        fb_ps_ok.record_empty_jaw_reference(clean_90_open_jpg, pose_name="source_above", width_m=c_ps_ok.width)
        ok_ps, note_ps = fb_ps_ok.reopen_wide_at_safe_pose(threading.Event(), context="source_above")
        self.assertTrue(ok_ps, f"H1 post-shake 90.6 mm matching same-width empty_ref MUST pass: {note_ps}")
        self.assertEqual(c_ps_ok.wide_opens, 1)
        self.assertGreaterEqual(c_ps_ok.width, 0.115, "#1 MUST reopen WIDE to 138 mm at source_above!")

        # Hooked pink tip at 90.6 mm is STILL refused fail-closed (0 wide opens)!
        c_ps_hook = _PostShakeCell(hooked_open_jpg)
        fb_ps_hook = FallbackPolicyRunner(cell=c_ps_hook, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        ok_psh, note_psh = fb_ps_hook.reopen_wide_at_safe_pose(threading.Event(), context="source_above")
        self.assertFalse(ok_psh, f"#1 hooked pink tip at 90.6 mm MUST still refuse: {note_psh}")
        self.assertEqual(c_ps_hook.wide_opens, 0)

        # ---- #2: Near-wall descent_contact with dark wall at z_clear retries at source_above -> reopens WIDE & continues Cycle 2! ----
        full_blue_slot_jpg = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)  # triggers slot_occupied at z_clear!
        clean_open_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)
        fb0_2 = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        gz_2 = fb0_2.safe_grasp_z_m(cx, cy, width_mm=46.5)
        contact_z_2 = gz_2 + fb0_2.guarded_step_m * 0.65

        class _NearWallDescentCell:
            def __init__(self, clear_at_sa: bool = True) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = 0.138
                self.at_sa = False
                self.clear_at_sa = clear_at_sa
                self.moved_to_sa = 0
                self.wide_opens = 0

            def state(self) -> dict:
                fz = -15.0 if self.tcp[2] <= contact_z_2 else 0.0
                return {
                    "mode": "ready",
                    "moving": False,
                    "position": self.q.tolist(),
                    "tcp_pose": list(self.tcp),
                    "tcp_wrench": [0.0, 0.0, fz, 0.0, 0.0, 0.0],
                }

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                self.at_sa = False
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.width = gc.reading_m_for_actual_mm(60.5)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.wide_opens += 1
                self.width = 0.138
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                # Over wall at z_clear -> slot_occupied; once moved to source_above -> clear (if clear_at_sa)
                if self.at_sa and self.clear_at_sa:
                    return clean_open_jpg
                return full_blue_slot_jpg

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_nw = _NearWallDescentCell(clear_at_sa=True)
        fb_nw = FallbackPolicyRunner(cell=c_nw, estop_cell=c_nw, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)

        def _go_sa_nw(_cell, *, pose="home", **_kw):
            c_nw.at_sa = True
            c_nw.moved_to_sa += 1
            c_nw.q = q_sa.copy()
            c_nw.tcp = list(tcp_sa)
            return {"final_deg": poses["source_above"]["joints_deg"]}

        with mock.patch.object(cellmod, "load_pose", side_effect=lambda name: list(poses[name]["joints_deg"])), \
                mock.patch.object(cellmod, "go_home", side_effect=_go_sa_nw):
            res_nw = fb_nw.grasp_and_lift_from_bin(
                threading.Event(), expected_color="blue", target_xyz=[cx, cy, fc.z_at(cx, cy) + fb_nw.h_c_m]
            )
        self.assertFalse(res_nw.ok)
        self.assertEqual(res_nw.error_kind, "descent_contact", f"#2 near-wall slot retry must return recoverable descent_contact: {res_nw}")
        self.assertGreaterEqual(c_nw.moved_to_sa, 1, "#2 must retry at source_above on slot_occupied at z_clear!")
        self.assertEqual(c_nw.wide_opens, 1, "#2 must reopen WIDE at source_above once clear!")
        self.assertGreaterEqual(c_nw.width, 0.105)

        # M2 (#367): If slot stays occupied/wedged EVEN at source_above, halt fail-closed IMMEDIATELY as cam2_verify_failed
        # (0 wide opens; NEVER return a bogus 'recoverable' that leaves preopen jaws to die on jaws_occupied_at_start next cycle)!
        c_nw_amb = _NearWallDescentCell(clear_at_sa=False)
        fb_nw_amb = FallbackPolicyRunner(cell=c_nw_amb, estop_cell=c_nw_amb, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        with mock.patch.object(cellmod, "load_pose", side_effect=lambda name: list(poses[name]["joints_deg"])), \
                mock.patch.object(cellmod, "go_home", side_effect=lambda *_a, **_kw: (setattr(c_nw_amb, "at_sa", True) or {"final_deg": poses["source_above"]["joints_deg"]})):
            res_nw_amb = fb_nw_amb.grasp_and_lift_from_bin(
                threading.Event(), expected_color="blue", target_xyz=[cx, cy, fc.z_at(cx, cy) + fb_nw_amb.h_c_m]
            )
        self.assertFalse(res_nw_amb.ok)
        self.assertEqual(res_nw_amb.error_kind, "cam2_verify_failed", f"M2 wedged slot even at source_above MUST halt fail-closed: {res_nw_amb}")
        self.assertEqual(c_nw_amb.wide_opens, 0)

        # ---- #5 (#307): Learned Stage 1 mismatch -> per-RUN scripted Stage 1 fallback -> completes 5-block kit! ----
        class _LearnedS1Stub(DryRunPolicyRunner):
            def __init__(self) -> None:
                super().__init__(step_delay_s=0.0)
                self.s1_calls = 0

            def run_stage1(self, prompt, stop_event, **_kw) -> StageResult:
                self.s1_calls += 1
                return StageResult(ok=True, reason="learned hover")

            def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                return f"lifted {min_z_m}"

        class _ScriptedS1S2Stub(DryRunPolicyRunner):
            def __init__(self) -> None:
                super().__init__(step_delay_s=0.0)
                self.s1_calls = 0
                self.s2_calls = 0

            def run_stage1(self, prompt, stop_event, **_kw) -> StageResult:
                self.s1_calls += 1
                return StageResult(ok=True, reason="scripted survey+hover")

            def run_stage2(self, prompt, decision, stop_event, **_kw) -> StageResult:
                self.s2_calls += 1
                if self.s2_calls == 1:
                    # Cycle 1 learned hover -> hover_target_mismatch!
                    return StageResult(ok=False, reason="learned hover drifted", error_kind="hover_target_mismatch")
                return StageResult(ok=True, reason="placed", min_gripper_width_m=0.021, last_gripper_width_m=0.138)

            def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                return f"lifted {min_z_m}"

        r_learned = _LearnedS1Stub()
        r_scripted = _ScriptedS1S2Stub()
        orch_5 = KittingOrchestrator(
            runner=r_learned,
            fallback_runner=r_scripted,
            inspector=MockInspector(script=[InspectionVerdict("blue", True, 0.99, face="open")] * 8, delay_s=0.0),
            stage1_mode="learned",
            stage2_mode="scripted",
            instruction="5 blue",
            max_cycles=7,
            inspect_log_dir=None,
        )
        orch_5.start()
        orch_5.wait(timeout=5.0)
        snap_5 = orch_5.snapshot()
        self.assertEqual(snap_5["stage"], Stage.COMPLETE.value, f"#5 must switch to scripted S1 and complete kit: {snap_5}")
        self.assertEqual(r_learned.s1_calls, 1, "#5 learned Stage 1 must be disabled for the ENTIRE rest of the run after 1st mismatch!")
        self.assertEqual(r_scripted.s1_calls, 5, "#5 scripted Stage 1 must run for all 5 remaining cycles!")
        self.assertEqual(snap_5["kit"]["placed"]["blue"], 5)
        self.assertTrue(
            any(rec["kind"] == "stage1_scripted_fallback" for rec in snap_5["recovery_log"]),
            f"#5 must explicitly log stage1_scripted_fallback: {snap_5['recovery_log']}",
        )

        # ---- #7: Inspected block failing wall clearance is EXCLUDED + reported as inspected_target_unpickable (NOT neighbour!) ----
        pinhole_calib = FisheyeCalibration(
            image_size=(640, 480),
            K=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
            D=np.zeros(4),
            tcp_T_camera=np.eye(4),
        )
        floor_7 = FloorConfig(
            plane_abc=(0.0, 0.0, 0.005),
            table_z_m=0.0,
            source_bin=BinFootprint(-0.22, 0.02, 0.40, 0.80, wall_top_z_m=0.125, has_wall_top_z=True),
            source="floor.json",
            has_bin_floor=True,
            has_plane_abc=True,
            has_bin_floor_z=True,
            has_table_z=True,
            mean_bin_floor_z_m=0.005,
        )
        # Hover directly over (-0.205, 0.600) — only 15 mm from west wall (-0.22), so select_grasp_plan refuses wall_ok=False!
        # Put a second valid blue neighbour at +80 mm (u=480 -> x=-0.125, well inside bin)!
        tcp_7 = [-0.205, 0.600, 0.271, 1.0, 0.0, 0.0, 0.0]
        im_7 = np.full((480, 640, 3), (170, 170, 170), dtype=np.uint8)
        cv2.rectangle(im_7, (302, 222), (338, 258), (210, 60, 20), -1)  # inspected block at wall (-0.205, 0.600)
        cv2.rectangle(im_7, (462, 222), (498, 258), (210, 60, 20), -1)  # uninspected neighbour at +80 mm
        jpg_7 = cv2.imencode(".jpg", im_7, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()

        class _StaticHoverCell:
            def __init__(self, tcp: list[float], jpg: bytes) -> None:
                self.tcp = list(tcp)
                self.jpg = jpg

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": [0.0, -1.5, 1.8, -1.8, -1.57, -0.78], "tcp_pose": list(self.tcp)}

            def image(self, _cam: str) -> bytes:
                return self.jpg

        c_7 = _StaticHoverCell(tcp_7, jpg_7)
        fb_7 = FallbackPolicyRunner(
            cell=c_7, estop_cell=c_7, calib=pinhole_calib, floor=floor_7,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=True, settle_s=0.0,
        )
        fb_7.record_inspected_hover_target(
            InspectionVerdict("blue", True, 0.99, face="open", block_center_px=(320.0, 240.0)), jpg_7, tcp_7
        )
        self.assertEqual(len(fb_7._excluded_targets_xy), 0)
        hit_7 = fb_7._acquire_hover_target(threading.Event(), expected_color="blue")
        self.assertIsNone(hit_7)
        self.assertEqual(
            fb_7._last_hover_acquire_error_kind,
            "inspected_target_unpickable",
            f"#7 wall-blocked inspected block MUST report inspected_target_unpickable (not neighbour!): {fb_7._last_hover_acquire_error}",
        )
        self.assertNotIn("neighbour", fb_7._last_hover_acquire_error)
        self.assertEqual(len(fb_7._excluded_targets_xy), 1, "#7 MUST add unpickable inspected block to _excluded_targets_xy!")
        self.assertAlmostEqual(fb_7._excluded_targets_xy[0][0], -0.205, delta=0.006)

        # ---- #8: Lock fallback without block_center_px enforces <= 15 mm from image centre (102 mm off-centre REFUSED!) ----
        floor_8 = FloorConfig(
            plane_abc=(0.0, 0.0, 0.005),
            table_z_m=0.0,
            source_bin=BinFootprint(-0.45, 0.15, 0.30, 0.90, wall_top_z_m=0.125, has_wall_top_z=True),
            source="floor.json",
            has_bin_floor=True,
            has_plane_abc=True,
            has_bin_floor_z=True,
            has_table_z=True,
            mean_bin_floor_z_m=0.005,
        )
        tcp_8 = [-0.200, 0.600, 0.271, 1.0, 0.0, 0.0, 0.0]
        # Block at (480, 120) -> hypot(160, 120)=200 px -> ~103 mm off image centre (strictly inside ROI, >> 15 mm!)
        im_8 = np.full((480, 640, 3), (170, 170, 170), dtype=np.uint8)
        cv2.rectangle(im_8, (462, 102), (498, 138), (210, 60, 20), -1)
        jpg_8 = cv2.imencode(".jpg", im_8, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()
        c_8 = _StaticHoverCell(tcp_8, jpg_8)
        fb_8 = FallbackPolicyRunner(
            cell=c_8, estop_cell=c_8, calib=pinhole_calib, floor=floor_8,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=True, settle_s=0.0,
        )
        # Verdict has block_center_px=None -> MUST NOT lock onto 102 mm off-centre block!
        rec_xy_8 = fb_8.record_inspected_hover_target(
            InspectionVerdict("blue", True, 0.99, face="open", block_center_px=None), jpg_8, tcp_8
        )
        self.assertIsNone(rec_xy_8, f"#8 without block_center_px must not lock >15 mm off centre: {rec_xy_8}")
        self.assertIsNone(fb_8._inspected_hover_xy)
        hit_8 = fb_8._acquire_hover_target(threading.Event(), expected_color="blue")
        self.assertIsNone(hit_8, "#8 102 mm off-centre block without block_center_px MUST be refused!")
        self.assertEqual(fb_8._last_hover_acquire_error_kind, "hover_target_mismatch")

        # ---- #3: _check_pink_tip_contact per-tip filtered mask + V<=40 + 5000px + 35px inner strip >= 3000px ----
        from forgis.fallback_pick import (
            BLUE_SHADED_MAX_MED_SAT,
            BLUE_SHADED_MAX_PRIM_FRAC,
            MIN_BLOB_SOLIDITY_SOLID,
            POST_RELEASE_TIP_BLOB_BLACK_PX_1024X768,
            _bright_exposure_slot_note,
            _check_pink_tip_contact,
            assess_held_slot_cam2,
            classify_held_block_cam2,
            detect_blocks,
        )

        self.assertEqual(POST_RELEASE_TIP_BLOB_BLACK_PX_1024X768, 4500)

        def _base_wide_tips_img() -> np.ndarray:
            # 1024x768 grey background with two valid wide-open pink tips (left x=240..330, right x=694..784, y=420..580)
            im = np.full((768, 1024, 3), 135, dtype=np.uint8)
            cv2.rectangle(im, (240, 420), (330, 580), (170, 90, 235), -1)  # left pink tip (area > 1500)
            cv2.rectangle(im, (694, 420), (784, 580), (170, 90, 235), -1)  # right pink tip (area > 1500)
            return im

        # 3a: Stray background pink speckle 70 px inside left tip window + dark blob touching ONLY the speckle -> CLEAR!
        im_3a = _base_wide_tips_img()
        cv2.rectangle(im_3a, (395, 360), (415, 380), (170, 90, 235), -1)  # tiny stray pink speckle (< 1500 area)
        cv2.rectangle(im_3a, (365, 340), (435, 470), (22, 22, 22), -1)  # dark blob away from real tip (x>=365 vs tip x<=330)
        for ry in range(345, 465, 10):
            cv2.line(im_3a, (368, ry), (432, ry), (55, 55, 55), 1)
        ok_3a, note_3a, _ = _check_pink_tip_contact(im_3a, None, require_two_tips=True)
        self.assertTrue(ok_3a, f"#3a stray pink speckle MUST NOT trigger tip contact: {note_3a}")

        # 3b (H2/#386): Shaded dark-grey bin wall (V=46 > 44 under normal ambient outer_v50=110, mirroring
        # empty_ref_053107/053325/054356) stays CLEAR, while hooked black V=42 (<= 44) IS CAUGHT!
        im_3b_grey = np.full((768, 1024, 3), 110, dtype=np.uint8)
        cv2.rectangle(im_3b_grey, (240, 420), (330, 580), (170, 90, 235), -1)
        cv2.rectangle(im_3b_grey, (694, 420), (784, 580), (170, 90, 235), -1)
        cv2.rectangle(im_3b_grey, (331, 340), (425, 480), (46, 46, 46), -1)
        for ry in range(346, 476, 10):
            cv2.line(im_3b_grey, (334, ry), (422, ry), (70, 70, 70), 1)
        ok_3b_grey, note_3b_grey, _ = _check_pink_tip_contact(im_3b_grey, None, require_two_tips=True)
        self.assertTrue(ok_3b_grey, f"H2/#386 shaded dark-grey wall V=46 under normal ambient MUST stay clear: {note_3b_grey}")

        im_3b_blk42 = _base_wide_tips_img()
        cv2.rectangle(im_3b_blk42, (331, 340), (425, 480), (42, 42, 42), -1)
        for ry in range(346, 476, 10):
            cv2.line(im_3b_blk42, (334, ry), (422, ry), (75, 75, 75), 1)
        ok_3b_blk42, note_3b_blk42, _ = _check_pink_tip_contact(im_3b_blk42, None, require_two_tips=True)
        self.assertFalse(ok_3b_blk42, f"H2/#386 hooked black V=42 MUST be caught (V<=44): {note_3b_blk42}")

        # 3c: Dark black wall blob (V=22) touching tip at a tiny corner (area>=6000 px, but 35px inner strip < 1500 px) -> CLEAR!
        im_3c = _base_wide_tips_img()
        cv2.rectangle(im_3c, (331, 350), (366, 375), (22, 22, 22), -1)
        cv2.rectangle(im_3c, (366, 350), (438, 475), (22, 22, 22), -1)
        for ry in range(356, 470, 12):
            cv2.line(im_3c, (370, ry), (434, ry), (60, 60, 60), 1)
        ok_3c, note_3c, _ = _check_pink_tip_contact(im_3c, None, require_two_tips=True)
        self.assertTrue(ok_3c, f"#3c outer-corner black blob with <3000px in 35px strip MUST stay clear: {note_3c}")

        # 3d: Real hooked black block (V=22, area>=7000 px, 35px inner strip >= 4500 px, textured) -> REFUSED!
        im_3d = _base_wide_tips_img()
        cv2.rectangle(im_3d, (331, 340), (415, 480), (22, 22, 22), -1)
        for ry in range(348, 476, 12):
            cv2.line(im_3d, (335, ry), (410, ry), (55, 55, 55), 1)
        ok_3d, note_3d, _ = _check_pink_tip_contact(im_3d, None, require_two_tips=True)
        self.assertFalse(ok_3d, f"#3d real hooked black block MUST be refused: {note_3d}")
        self.assertIn("stuck_on_tip(black", note_3d)

        # ---- #4: Held-only muted/shaded blue fallback in classify_held_block_cam2 (start-guard S>=105 UNTOUCHED!) ----
        blue_ref_jpg = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False, exposure=1.0)
        blue_ref_bgr = cv2.imdecode(np.frombuffer(blue_ref_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)

        def _scale_sat_bgr(bgr: np.ndarray, factor: float) -> np.ndarray:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        muted_blue_bgr = _scale_sat_bgr(blue_ref_bgr, 0.45)
        mb_slot_ref = assess_held_slot_cam2(muted_blue_bgr, "blue", stage="bottom")
        self.assertFalse(mb_slot_ref.occupied, "#4 start-guard S>=105 must stay False on S<105 muted blue")
        self.assertTrue(mb_slot_ref.muted_blue_occ, "#4 Cam2HeldSlot must precompute muted_blue_occ=True")
        st_4_raw, rsn_4_raw = classify_held_block_cam2(muted_blue_bgr, muted_blue_bgr, color="blue", stage="after_lift")
        self.assertEqual(st_4_raw, "held", f"#4 raw muted blue pair must be held: {rsn_4_raw}")
        st_4_slot, rsn_4_slot = classify_held_block_cam2(mb_slot_ref, muted_blue_bgr, color="blue", stage="after_lift")
        self.assertEqual(st_4_slot, "held", f"#4 Cam2HeldSlot muted blue pair must be held: {rsn_4_slot}")
        st_4_s2b, rsn_4_s2b = classify_held_block_cam2(mb_slot_ref, blue_ref_bgr, color="blue", stage="after_lift")
        self.assertEqual(st_4_s2b, "held", f"#4 shaded->bright blue must be held: {rsn_4_s2b}")
        b_slot_ref = assess_held_slot_cam2(blue_ref_bgr, "blue", stage="bottom")
        st_4_b2s, rsn_4_b2s = classify_held_block_cam2(b_slot_ref, muted_blue_bgr, color="blue", stage="after_lift")
        self.assertEqual(st_4_b2s, "held", f"#4 bright->shaded blue must be held: {rsn_4_b2s}")
        grey_floor_hsv = np.full((768, 1024, 3), (110, 54, 110), dtype=np.uint8)
        grey_floor_bgr = cv2.cvtColor(grey_floor_hsv, cv2.COLOR_HSV2BGR)
        cv2.rectangle(grey_floor_bgr, (350, 400), (445, 560), (170, 90, 235), -1)
        cv2.rectangle(grey_floor_bgr, (579, 400), (674, 560), (170, 90, 235), -1)
        gf_slot = assess_held_slot_cam2(grey_floor_bgr, "blue", stage="bottom")
        self.assertFalse(gf_slot.occupied)
        self.assertFalse(gf_slot.muted_blue_occ, "#4 grey bin floor S=54 (< 68) MUST NOT trip muted_blue_occ!")
        st_4_gf, _ = classify_held_block_cam2(grey_floor_bgr, grey_floor_bgr, color="blue", stage="after_lift")
        self.assertEqual(st_4_gf, "empty")

        # ---- #6: Global MIN_BLOB_SOLIDITY_SOLID=0.75 UNCHANGED; locked_px + locked_color relaxes to 0.55 ONLY locally! ----
        self.assertAlmostEqual(MIN_BLOB_SOLIDITY_SOLID, 0.75, places=6)
        im_6 = np.full((480, 640, 3), 175, dtype=np.uint8)

        def _draw_open_face_black_u(img: np.ndarray, cx: int, cy: int) -> None:
            cv2.rectangle(img, (cx - 24, cy - 22), (cx + 24, cy + 22), (18, 18, 18), -1)
            cv2.rectangle(img, (cx - 6, cy - 14), (cx + 25, cy + 14), (185, 185, 185), -1)

        _draw_open_face_black_u(im_6, 320, 240)
        _draw_open_face_black_u(im_6, 160, 160)
        dets_6_global = [d for d in detect_blocks(im_6, target_color=None) if d.color == "black"]
        self.assertEqual(len(dets_6_global), 0, f"#6 global solidity=0.75 MUST reject open-face solidity~0.62: {dets_6_global}")
        dets_6_wrong_col = [
            d for d in detect_blocks(im_6, target_color=None, locked_px=(320.0, 240.0), locked_color="blue")
            if d.color == "black"
        ]
        self.assertEqual(len(dets_6_wrong_col), 0, "#6 locked_color='blue' MUST NOT relax black solidity!")
        dets_6_locked = [
            d for d in detect_blocks(im_6, target_color=None, locked_px=(320.0, 240.0), locked_color="black")
            if d.color == "black"
        ]
        self.assertEqual(len(dets_6_locked), 1, f"#6 locked_px+locked_color MUST recover ONLY the locked block: {dets_6_locked}")
        self.assertLess(math.hypot(dets_6_locked[0].u - 320.0, dets_6_locked[0].v - 240.0), 20.0)
        jpg_6 = cv2.imencode(".jpg", im_6, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()
        c_6 = _StaticHoverCell(tcp_8, jpg_6)
        fb_6 = FallbackPolicyRunner(
            cell=c_6, estop_cell=c_6, calib=pinhole_calib, floor=floor_8,
            gripper_calib=GripperCalibration(source="gripper.json"), dry_run_motions=True, settle_s=0.0,
        )
        fb_6.record_inspected_hover_target(
            InspectionVerdict("black", True, 0.99, face="open", block_center_px=(320.0, 240.0)), jpg_6, tcp_8
        )
        hit_6 = fb_6._acquire_hover_target(threading.Event(), expected_color="black")
        self.assertIsNotNone(hit_6, f"#6 _acquire_hover_target MUST recover locked open-face black: {fb_6._last_hover_acquire_error}")

        # ---- Low 1: _bright_exposure_slot_note tightened (rfrac>=0.45, rlarg>=0.35, rv_p20<=0.45*outer_v50) + colour skip ----
        im_l1_floor = np.full((768, 1024, 3), 215, dtype=np.uint8)
        cv2.rectangle(im_l1_floor, (360, 400), (455, 560), (170, 90, 235), -1)
        cv2.rectangle(im_l1_floor, (569, 400), (664, 560), (170, 90, 235), -1)
        cv2.rectangle(im_l1_floor, (462, 388), (562, 476), (112, 112, 112), -1)
        for ry in range(394, 472, 10):
            cv2.line(im_l1_floor, (466, ry), (558, ry), (145, 145, 145), 2)
        self.assertIsNone(
            _bright_exposure_slot_note(im_l1_floor, target_color=None),
            "Low 1: mid-grey bright floor (rv_p20 > 0.45*outer_v50) MUST return None!",
        )
        im_l1_blk = np.full((768, 1024, 3), 215, dtype=np.uint8)
        cv2.rectangle(im_l1_blk, (360, 400), (455, 560), (170, 90, 235), -1)
        cv2.rectangle(im_l1_blk, (569, 400), (664, 560), (170, 90, 235), -1)
        cv2.rectangle(im_l1_blk, (462, 388), (562, 476), (80, 80, 82), -1)
        for ry in range(394, 472, 10):
            cv2.line(im_l1_blk, (466, ry), (558, ry), (115, 115, 118), 2)
        self.assertIsNotNone(_bright_exposure_slot_note(im_l1_blk, target_color=None))
        self.assertIsNotNone(_bright_exposure_slot_note(im_l1_blk, target_color="black"))
        self.assertIsNone(_bright_exposure_slot_note(im_l1_blk, target_color="blue"), "Low 1: Clause 1 MUST skip for target_color='blue'!")
        im_l1_bg = np.full((768, 1024, 3), 215, dtype=np.uint8)
        cv2.rectangle(im_l1_bg, (360, 400), (455, 560), (170, 90, 235), -1)
        cv2.rectangle(im_l1_bg, (569, 400), (664, 560), (170, 90, 235), -1)
        cv2.rectangle(im_l1_bg, (462, 388), (562, 476), (254, 254, 254), -1)
        cv2.rectangle(im_l1_bg, (468, 394), (495, 468), (150, 180, 200), -1)
        self.assertIsNotNone(_bright_exposure_slot_note(im_l1_bg, target_color=None))
        self.assertIsNotNone(_bright_exposure_slot_note(im_l1_bg, target_color="beige"))
        self.assertIsNone(_bright_exposure_slot_note(im_l1_bg, target_color="blue"), "Low 1: Clause 2 MUST skip for target_color='blue'!")
        self.assertIsNone(_bright_exposure_slot_note(im_l1_bg, target_color="black"), "Low 1: Clause 2 MUST skip for target_color='black'!")

        # ---- Low 2: Stage-2 shaded blue tightened (BLUE_SHADED_MAX_PRIM_FRAC=0.78, BLUE_SHADED_MAX_MED_SAT=155.0) ----
        self.assertAlmostEqual(BLUE_SHADED_MAX_PRIM_FRAC, 0.78, places=6)
        self.assertAlmostEqual(BLUE_SHADED_MAX_MED_SAT, 155.0, places=6)
        im_l2_hsv = np.full((480, 640, 3), (0, 0, 175), dtype=np.uint8)
        # Shape 1 (bright unshaded leak around x=200): 2 skinny S=195 strips (44x9, aspect 4.9>4.2 rejected by Stage-1)
        # joined by a 4px S=115 seam -> merged 44x22 has prim_frac~0.82>0.78, S_med~195>155 -> REJECTED by Low 2!
        im_l2_hsv[220:229, 178:222] = (110, 195, 160)
        im_l2_hsv[229:233, 178:222] = (110, 115, 150)
        im_l2_hsv[233:242, 178:222] = (110, 195, 160)
        # Shape 2 (genuine shaded blue block around x=440): alternating 4px bands of S=112 & S=142 over 36x32
        # -> Stage-1 rejects skinny strips, Stage-2 merges (prim_frac=0.50<=0.78, S_med=127<=155, p75=142>=130) -> RECOVERED!
        for row_i in range(0, 32, 8):
            im_l2_hsv[224 + row_i : 228 + row_i, 422:458] = (110, 112, 120)
            im_l2_hsv[228 + row_i : 232 + row_i, 422:458] = (110, 142, 130)
        im_l2_bgr = cv2.cvtColor(im_l2_hsv, cv2.COLOR_HSV2BGR)
        dets_l2 = [d for d in detect_blocks(im_l2_bgr, target_color="blue") if d.color == "blue"]
        self.assertEqual(len(dets_l2), 1, f"Low 2 MUST reject bright S=195/prim=0.82 leak and keep shaded blue: {dets_l2}")
        self.assertGreater(dets_l2[0].u, 380.0, f"Low 2 kept wrong detection: {dets_l2}")

    def test_367_yubo_recheck8_h1_h2_m1_m2_m3_m4(self) -> None:
        """Yubo Re-Check 8 (#367): H1, H2, M1, M2, M3, M4 regressions and 2-cycle e2e safety checks."""
        from forgis import cell as cellmod, defect as defect_mod, fk
        from forgis.fallback_pick import (
            EMPTY_REF_WIDTH_TOL_M,
            HELD_CLOSED_TIP_CONTACT_COLOR_PX_1024X768,
            OPEN_JAW_SKIP_SLOT_RAW_M,
            _bright_exposure_slot_note,
            _check_pink_tip_contact,
            classify_held_block_cam2,
            rotmat_to_quat_xyzw,
        )
        from forgis.inspector import CompositeInspector, MockInspector
        from forgis.kit_state import InspectionVerdict, KitStateManager, RouteDecision
        from forgis.orchestrator import DryRunPolicyRunner, KittingOrchestrator, Stage, StageResult

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)

        # ---- H1: OPEN_JAW_SKIP_SLOT_RAW_M=0.115 + same-width empty_ref (|ref_w - w| <= 15 mm) vs uncached 90.6 mm ----
        self.assertAlmostEqual(OPEN_JAW_SKIP_SLOT_RAW_M, 0.115, places=6)
        self.assertAlmostEqual(EMPTY_REF_WIDTH_TOL_M, 0.015, places=6)
        empty_90_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=True)
        _w90_bgr = cv2.imdecode(np.frombuffer(empty_90_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        cv2.rectangle(_w90_bgr, (282, 236), (358, 304), (205, 85, 25), -1)
        for _rx in (300, 320, 340):
            cv2.line(_w90_bgr, (_rx, 240), (_rx, 300), (145, 50, 15), 2)
        wedged_90_jpg = cv2.imencode(".jpg", _w90_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()

        class _W90Cell:
            def __init__(self, width_m: float, jpg: bytes) -> None:
                self.width = width_m
                self.jpg = jpg
                self.wide_opens = 0

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.wide_opens += 1
                self.width = 0.138
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return self.jpg

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}

        # H1a: Mismatched-width ref (138 mm vs 90.6 mm: |diff|=47.4 mm > 15 mm) is ignored -> wedged block REFUSED!
        c_h1_mis = _W90Cell(0.0906, wedged_90_jpg)
        fb_h1_mis = FallbackPolicyRunner(cell=c_h1_mis, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        fb_h1_mis.record_empty_jaw_reference(empty_90_jpg, pose_name="source_above", width_m=0.138)
        self.assertIsNone(fb_h1_mis.get_empty_jaw_reference("source_above", 0.0906))
        ok_h1m, _ = fb_h1_mis.reopen_wide_at_safe_pose(threading.Event(), context="source_above")
        self.assertFalse(ok_h1m, "H1a wedged block at 90.6 mm with mismatched 138 mm ref MUST refuse!")
        self.assertEqual(c_h1_mis.wide_opens, 0)

        # H1b: Same-width empty_ref (90.6 mm) cached -> clean 90.6 mm PASSES & reopens 138 mm; wedged block REFUSED!
        c_h1_ok = _W90Cell(0.0906, empty_90_jpg)
        fb_h1_ok = FallbackPolicyRunner(cell=c_h1_ok, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        fb_h1_ok.record_empty_jaw_reference(empty_90_jpg, pose_name="source_above", width_m=0.0906)
        ok_h1o, note_h1o = fb_h1_ok.reopen_wide_at_safe_pose(threading.Event(), context="source_above")
        self.assertTrue(ok_h1o, f"H1b clean 90.6 mm matching same-width ref MUST pass: {note_h1o}")
        self.assertEqual(c_h1_ok.wide_opens, 1)

        c_h1_w = _W90Cell(0.0906, wedged_90_jpg)
        fb_h1_w = FallbackPolicyRunner(cell=c_h1_w, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        fb_h1_w.record_empty_jaw_reference(empty_90_jpg, pose_name="source_above", width_m=0.0906)
        ok_h1w, note_h1w = fb_h1_w.reopen_wide_at_safe_pose(threading.Event(), context="source_above")
        self.assertFalse(ok_h1w, f"H1b wedged block at 90.6 mm vs same-width empty_ref MUST refuse: {note_h1w}")
        self.assertEqual(c_h1_w.wide_opens, 0)

        # H1c (#386 adversarial bypass regressions): isoluminant blue over grey floor, black over dark wall (V=40),
        # and bright-beige gain-collapse (gain=0.38) MUST ALL BE REFUSED vs same-width empty_ref, while genuine
        # clean x0.75 & x1.30 exposure shifts PASS!
        ref_iso_bgr = np.full((768, 1024, 3), 85, dtype=np.uint8)
        cv2.rectangle(ref_iso_bgr, (240, 420), (330, 580), (170, 90, 235), -1)
        cv2.rectangle(ref_iso_bgr, (694, 420), (784, 580), (170, 90, 235), -1)
        # 1) Isoluminant blue block (BGR=(200,82,30) -> gray~83 == ref gray 85!) pasted in SLOT_CORE -> REFUSED via BGR+Sat!
        cur_iso_blue = ref_iso_bgr.copy()
        cv2.rectangle(cur_iso_blue, (460, 392), (564, 474), (200, 82, 30), -1)
        for _ry in range(400, 470, 12):
            cv2.line(cur_iso_blue, (466, _ry), (558, _ry), (145, 55, 20), 2)
        ok_iso_b, note_iso_b = FallbackPolicyRunner._check_slot_against_same_width_empty_ref(ref_iso_bgr, cur_iso_blue)
        self.assertFalse(ok_iso_b, f"H1c isoluminant blue MUST NOT bypass same-width empty_ref: {note_iso_b}")
        # 2) Black block over dark wall (both V~40!) -> REFUSED via Sobel gradient correlation + slot_cur!
        ref_dark_wall = np.full((768, 1024, 3), 120, dtype=np.uint8)
        cv2.rectangle(ref_dark_wall, (240, 420), (330, 580), (170, 90, 235), -1)
        cv2.rectangle(ref_dark_wall, (694, 420), (784, 580), (170, 90, 235), -1)
        cv2.rectangle(ref_dark_wall, (445, 380), (579, 488), (40, 40, 40), -1)  # smooth dark wall
        cur_dark_blk = ref_dark_wall.copy()
        cv2.rectangle(cur_dark_blk, (460, 392), (564, 474), (32, 32, 32), -1)
        for _rx in (480, 512, 544):
            cv2.line(cur_dark_blk, (_rx, 396), (_rx, 470), (78, 78, 78), 2)
        ok_dark_k, note_dark_k = FallbackPolicyRunner._check_slot_against_same_width_empty_ref(ref_dark_wall, cur_dark_blk)
        self.assertFalse(ok_dark_k, f"H1c black-on-dark-wall MUST NOT bypass same-width empty_ref: {note_dark_k}")
        # 3) Bright beige block causing outer gain collapse (~0.38) -> REFUSED!
        ref_dim = np.full((768, 1024, 3), 75, dtype=np.uint8)
        cv2.rectangle(ref_dim, (240, 420), (330, 580), (170, 90, 235), -1)
        cv2.rectangle(ref_dim, (694, 420), (784, 580), (170, 90, 235), -1)
        cur_br_bg = np.full((768, 1024, 3), 205, dtype=np.uint8)
        cv2.rectangle(cur_br_bg, (240, 420), (330, 580), (170, 90, 235), -1)
        cv2.rectangle(cur_br_bg, (694, 420), (784, 580), (170, 90, 235), -1)
        cv2.rectangle(cur_br_bg, (460, 392), (564, 474), (135, 178, 204), -1)
        for _ry in range(400, 470, 10):
            cv2.line(cur_br_bg, (466, _ry), (558, _ry), (95, 130, 155), 2)
        ok_gain_bg, note_gain_bg = FallbackPolicyRunner._check_slot_against_same_width_empty_ref(ref_dim, cur_br_bg)
        self.assertFalse(ok_gain_bg, f"H1c gain-collapse bright beige MUST NOT bypass same-width empty_ref: {note_gain_bg}")
        # 4) Clean exposure shifts (x0.75 & x1.30) on empty jaws MUST PASS!
        for _ef in (0.75, 1.30):
            cur_shift = np.clip(ref_dark_wall.astype(np.float32) * _ef, 0, 255).astype(np.uint8)
            ok_sh, note_sh = FallbackPolicyRunner._check_slot_against_same_width_empty_ref(ref_dark_wall, cur_shift)
            self.assertTrue(ok_sh, f"H1c clean exposure shift x{_ef:.2f} MUST pass same-width empty_ref: {note_sh}")

        # ---- H2: Hooked lit black (V=60 under bright ambient) + compact hooked beige (<5500 px) caught at BOTH 1500 & 5500 px ----
        im_h2_lit_blk = np.full((768, 1024, 3), 175, dtype=np.uint8)  # bright ambient outer_v50=175 >= 150
        cv2.rectangle(im_h2_lit_blk, (240, 420), (330, 580), (170, 90, 235), -1)
        cv2.rectangle(im_h2_lit_blk, (694, 420), (784, 580), (170, 90, 235), -1)
        cv2.rectangle(im_h2_lit_blk, (331, 340), (425, 480), (60, 60, 60), -1)  # lit black V=60 <= 0.48*175=84!
        for ry in range(348, 476, 12):
            cv2.line(im_h2_lit_blk, (335, ry), (420, ry), (92, 92, 92), 2)
        for px_gate in (1500, HELD_CLOSED_TIP_CONTACT_COLOR_PX_1024X768):
            ok_lb, note_lb, _ = _check_pink_tip_contact(im_h2_lit_blk, None, require_two_tips=True, min_color_px_1024=px_gate)
            self.assertFalse(ok_lb, f"H2 lit hooked black V=60 MUST be caught at gate={px_gate}: {note_lb}")

        im_h2_bg = np.full((768, 1024, 3), 135, dtype=np.uint8)
        cv2.rectangle(im_h2_bg, (240, 420), (330, 580), (170, 90, 235), -1)
        cv2.rectangle(im_h2_bg, (694, 420), (784, 580), (170, 90, 235), -1)
        # Compact hooked beige block: 45x55 = 2475 px (<< 5500, >= 1500!)
        cv2.rectangle(im_h2_bg, (331, 415), (376, 470), (135, 175, 198), -1)
        for ry in range(420, 468, 8):
            cv2.line(im_h2_bg, (334, ry), (373, ry), (95, 130, 155), 2)
        for px_gate in (1500, HELD_CLOSED_TIP_CONTACT_COLOR_PX_1024X768):
            ok_bg, note_bg, _ = _check_pink_tip_contact(im_h2_bg, None, require_two_tips=True, min_color_px_1024=px_gate)
            self.assertFalse(ok_bg, f"H2 compact hooked beige (2475 px) MUST be caught at gate={px_gate}: {note_bg}")

        # ---- M1: Bright held black in holding geometry (metal-split rfrac~0.42, rlarg~0.24) NEVER reads 'empty' ----
        im_m1_split = np.full((768, 1024, 3), 235, dtype=np.uint8)  # bright ambient outer_v50=235
        cv2.rectangle(im_m1_split, (360, 400), (455, 560), (170, 90, 235), -1)  # holding-geometry tips (gap < 0.19)
        cv2.rectangle(im_m1_split, (569, 400), (664, 560), (170, 90, 235), -1)
        # Two black plastic halves separated by a bright silver busbar -> rfrac~0.44, rlarg~0.22 (< old 0.35!)
        cv2.rectangle(im_m1_split, (462, 392), (562, 418), (92, 92, 96), -1)
        cv2.rectangle(im_m1_split, (462, 444), (562, 472), (92, 92, 96), -1)
        for ry in (398, 410, 450, 464):
            cv2.line(im_m1_split, (466, ry), (558, ry), (140, 140, 145), 2)
        m1_note = _bright_exposure_slot_note(im_m1_split, target_color="black")
        self.assertIsNotNone(m1_note, "M1 metal-split bright held black in holding geometry MUST be caught!")
        ref_blk_jpg = _synth_cam2_held_jpeg("black", held=True, open_jaws=False, exposure=1.0)
        ref_blk_bgr = cv2.imdecode(np.frombuffer(ref_blk_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        st_m1, rsn_m1 = classify_held_block_cam2(ref_blk_bgr, im_m1_split, color="black", stage="after_lift")
        self.assertNotEqual(st_m1, "empty", f"M1 bright held black at lift MUST NOT return empty: {rsn_m1}")

        # ---- M2: 2-cycle e2e: Cycle 1 dark-wall z_clear -> source_above clears & reopens 138 mm -> Cycle 2 starts clean! ----
        full_blue_slot_jpg = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
        fb0_m2 = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        gz_m2 = fb0_m2.safe_grasp_z_m(cx, cy, width_mm=46.5)
        contact_z_m2 = gz_m2 + fb0_m2.guarded_step_m * 0.65

        class _TwoCycleM2Cell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = 0.138
                self.at_sa = True
                self.wide_opens = 0

            def state(self) -> dict:
                fz = -15.0 if self.tcp[2] <= contact_z_m2 else 0.0
                return {
                    "mode": "ready", "moving": False, "position": self.q.tolist(),
                    "tcp_pose": list(self.tcp), "tcp_wrench": [0.0, 0.0, fz, 0.0, 0.0, 0.0],
                }

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                self.at_sa = False
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.width = gc.reading_m_for_actual_mm(60.5)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.wide_opens += 1
                self.width = 0.138
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return empty_90_jpg if self.at_sa else full_blue_slot_jpg

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_m2 = _TwoCycleM2Cell()
        fb_m2 = FallbackPolicyRunner(cell=c_m2, estop_cell=c_m2, floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0)
        fb_m2.record_empty_jaw_reference(empty_90_jpg, pose_name="source_above", width_m=gc.reading_m_for_actual_mm(60.5))

        def _go_sa_m2(_cell, *, pose="home", **_kw):
            c_m2.at_sa = True
            c_m2.q = q_sa.copy()
            c_m2.tcp = list(tcp_sa)
            return {"final_deg": poses["source_above"]["joints_deg"]}

        with mock.patch.object(cellmod, "load_pose", side_effect=lambda name: list(poses[name]["joints_deg"])), \
                mock.patch.object(cellmod, "go_home", side_effect=_go_sa_m2):
            res_c1 = fb_m2.grasp_and_lift_from_bin(
                threading.Event(), expected_color="blue", target_xyz=[cx, cy, fc.z_at(cx, cy) + fb_m2.h_c_m]
            )
            self.assertFalse(res_c1.ok)
            self.assertEqual(res_c1.error_kind, "descent_contact")
            self.assertEqual(c_m2.wide_opens, 1)
            self.assertGreaterEqual(c_m2.width, 0.115)
            # Cycle 2 start-guard at source_above MUST PASS (zero jaws_occupied_at_start!)
            ok_c2, note_c2 = fb_m2._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")
            self.assertTrue(ok_c2, f"M2 Cycle 2 start-guard after recovery MUST pass cleanly: {note_c2}")

        # ---- M3: Good block at 0.28x off-centre with expected_color set returns no_block -> SKIP (NEVER REJECT!) ----
        # Construct 640x480 hover frame; 0.65 crop is 416x312 (diag ~ 520 px). Place a clean blue block at +0.29*min_dim
        # (~+115 px right of centre in crop -> 0.28*diag > 0.24x EXPECTED_COLOR_MAX_CENTER_DIST_FRAC!).
        im_m3 = np.full((480, 640, 3), 175, dtype=np.uint8)
        cv2.rectangle(im_m3, (430, 215), (485, 265), (210, 60, 20), -1)  # good blue block at ~0.29x crop off-centre
        jpg_m3 = cv2.imencode(".jpg", im_m3, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()

        comp_m3 = CompositeInspector(defect_fn=defect_mod.inspect, crop_frac=0.65)
        v_m3 = comp_m3.inspect(jpg_m3, expected_color="blue")
        self.assertFalse(v_m3.intact)
        self.assertIsNone(v_m3.color)
        self.assertIn("no blue block found", v_m3.defect_reason.lower())

        kit_m3 = KitStateManager("2 blue, 2 black, 1 beige")
        act_m3 = kit_m3.decide(v_m3)
        self.assertEqual(act_m3.decision, RouteDecision.SKIP, f"M3 no_block MUST route to SKIP, NEVER REJECT: {act_m3}")
        # Contrast: real defect verdict (centred block failed anomaly) STILL routes strictly to REJECT!
        v_real_def = InspectionVerdict("blue", False, 0.94, "anomaly score 4.10 >= tau 2.40", "forgis.defect",
                                       face="open", anomaly_score=4.10, anomaly_threshold=2.40, block_center_px=(320.0, 240.0))
        self.assertEqual(kit_m3.decide(v_real_def).decision, RouteDecision.REJECT)

        # End-to-end Orchestrator M3: good off-centre block with expected_color="blue" is NEVER placed in reject_box!
        class _M3HoverRunner(DryRunPolicyRunner):
            def __init__(self) -> None:
                super().__init__(step_delay_s=0.0)
                self._target_candidate = type("_Cand", (), {"color": "blue", "newly_appeared": False})()
                self.reject_calls = 0

            def capture_frame(self, cam: str = "cam2") -> bytes:
                return jpg_m3

            def run_stage2(self, prompt, decision, stop_event, **_kw) -> StageResult:
                if decision == RouteDecision.REJECT:
                    self.reject_calls += 1
                return super().run_stage2(prompt, decision, stop_event, **_kw)

        r_m3 = _M3HoverRunner()
        orch_m3 = KittingOrchestrator(
            runner=r_m3, fallback_runner=r_m3, inspector=comp_m3,
            stage1_mode="scripted", stage2_mode="scripted",
            instruction="2 blue, 2 black, 1 beige", max_cycles=1, inspect_log_dir=None,
        )
        orch_m3.start()
        orch_m3.wait(timeout=5.0)
        snap_m3 = orch_m3.snapshot()
        self.assertEqual(r_m3.reject_calls, 0, f"M3 good off-centre block MUST NEVER call Stage 2 REJECT: {snap_m3}")
        self.assertEqual(snap_m3["kit"]["rejected"], 0)
        self.assertEqual(snap_m3["kit"]["skipped"], 1)
        self.assertTrue(any(rec["kind"] == "hover_no_block" for rec in snap_m3["recovery_log"]))

        # ---- M4: Per-run scripted Stage 1 fallback on learned timeout / hover-miss handover & hover_no_block ----
        for m4_mode in ("timeout", "hover_no_block"):
            with self.subTest(m4_mode=m4_mode):
                class _LearnedM4Stub(DryRunPolicyRunner):
                    def __init__(self) -> None:
                        super().__init__(step_delay_s=0.0)
                        self.s1_calls = 0

                    def run_stage1(self, prompt, stop_event, **_kw) -> StageResult:
                        self.s1_calls += 1
                        if m4_mode == "timeout":
                            return StageResult(ok=False, reason="at hover height 2x over empty region", error_kind="timeout")
                        return StageResult(ok=True, reason="learned hover over empty region")

                    def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                        return f"lifted {min_z_m}"

                class _ScriptedM4Stub(DryRunPolicyRunner):
                    def __init__(self) -> None:
                        super().__init__(step_delay_s=0.0)
                        self.s1_calls = 0

                    def run_stage1(self, prompt, stop_event, **_kw) -> StageResult:
                        self.s1_calls += 1
                        return StageResult(ok=True, reason="scripted survey+hover")

                    def run_stage2(self, prompt, decision, stop_event, **_kw) -> StageResult:
                        return StageResult(ok=True, reason="placed", min_gripper_width_m=0.021, last_gripper_width_m=0.138)

                    def lift_straight_up(self, min_z_m: float = 0.25, **_kw) -> str:
                        return f"lifted {min_z_m}"

                r_l4 = _LearnedM4Stub()
                r_s4 = _ScriptedM4Stub()
                if m4_mode == "hover_no_block":
                    m4_script = [
                        InspectionVerdict(None, False, 0.0, "no blue block found near the image centre (fail-closed)", "forgis.defect", face="unknown", outline_ok=False),
                    ] + [InspectionVerdict("blue", True, 0.99, face="open")] * 6
                else:
                    m4_script = [InspectionVerdict("blue", True, 0.99, face="open")] * 6
                orch_m4 = KittingOrchestrator(
                    runner=r_l4, fallback_runner=r_s4,
                    inspector=MockInspector(script=m4_script, delay_s=0.0),
                    stage1_mode="learned", stage2_mode="scripted",
                    instruction="5 blue", max_cycles=7, inspect_log_dir=None,
                )
                orch_m4.start()
                orch_m4.wait(timeout=5.0)
                snap_m4 = orch_m4.snapshot()
                self.assertEqual(snap_m4["stage"], Stage.COMPLETE.value, f"M4 ({m4_mode}) must complete kit: {snap_m4}")
                self.assertEqual(r_l4.s1_calls, 1, f"M4 ({m4_mode}) learned Stage 1 must be disabled after Cycle 1!")
                self.assertEqual(r_s4.s1_calls, 5, f"M4 ({m4_mode}) scripted Stage 1 must run all 5 remaining picks!")
                self.assertEqual(snap_m4["kit"]["rejected"], 0)
                self.assertTrue(any(rec["kind"] == "stage1_scripted_fallback" for rec in snap_m4["recovery_log"]))


class TestTwoPhaseForceLimitedClose(unittest.TestCase):
    """Tests for Yubo 04:05 FINAL two-phase force-limited close & width+cam2 combined verdict (#221)."""

    _ROOT = Path(__file__).resolve().parent.parent

    def _real_configs(self):
        fc = FloorConfig.load(self._ROOT / "config" / "floor.json")
        gc = GripperCalibration.load(self._ROOT / "config" / "gripper.json")
        poses = json.loads((self._ROOT / "config" / "poses.json").read_text(encoding="utf-8"))
        return fc, gc, poses

    def test_two_phase_close_constants_forces_and_verdict_truth_table(self) -> None:
        from forgis.fallback_pick import (
            CLOSE_FORCE_LONG_N,
            CLOSE_FORCE_SHORT_N,
            CLOSE_FORCE_WTN4_N,
            TWO_PHASE_FREE_AIR_LIFT_M,
            TWO_PHASE_HELD_MARGIN_M,
            TWO_PHASE_LIFT_SPEED_M_S,
            TWO_PHASE_SETTLE_S,
            combine_two_phase_held_verdict,
        )

        fc, gc, _ = self._real_configs()
        self.assertAlmostEqual(CLOSE_FORCE_SHORT_N, 60.0, places=3)
        self.assertAlmostEqual(CLOSE_FORCE_LONG_N, 50.0, places=3)
        self.assertAlmostEqual(CLOSE_FORCE_WTN4_N, 50.0, places=3)
        self.assertAlmostEqual(TWO_PHASE_FREE_AIR_LIFT_M, 0.020, places=4)
        self.assertAlmostEqual(TWO_PHASE_LIFT_SPEED_M_S, 0.03, places=4)
        self.assertAlmostEqual(TWO_PHASE_SETTLE_S, 0.4, places=4)
        self.assertAlmostEqual(TWO_PHASE_HELD_MARGIN_M, 0.008, places=4)

        # Default is opt-in False (preserves single-phase 40 N default unless --two-phase-close / use_two_phase_close=True)!
        fb_default = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        self.assertFalse(fb_default.use_two_phase_close)
        self.assertFalse(fb_default.two_phase_close)
        for col, side in (("blue", "short"), ("blue", "long"), ("beige", "square")):
            self.assertAlmostEqual(fb_default.close_force_for_grip(col, side=side), 40.0, places=2)

        # Opt-in via either use_two_phase_close=True or two_phase_close=True alias
        fb_alias = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True, two_phase_close=True)
        self.assertTrue(fb_alias.use_two_phase_close)
        self.assertTrue(fb_alias.two_phase_close)

        fb = FallbackPolicyRunner(
            cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True, use_two_phase_close=True
        )
        self.assertTrue(fb.use_two_phase_close)
        self.assertAlmostEqual(fb.two_phase_settle_s, 0.4, places=3)
        self.assertAlmostEqual(fb.two_phase_full_close_command_m(), gc.command_m_for_actual_mm(0.0), places=6)
        self.assertAlmostEqual(fb.two_phase_full_close_command_m(), 0.0148, places=4)

        # Per-grip forces: 60 N RS PRO short, 50 N RS PRO long, 50 N WTN 4 beige/grey
        self.assertAlmostEqual(fb.close_force_for_grip("blue", side="short", width_mm=46.5), 60.0, places=2)
        self.assertAlmostEqual(fb.close_force_for_grip("black", side="short", width_mm=46.5), 60.0, places=2)
        self.assertAlmostEqual(fb.close_force_for_grip("blue", side="long", width_mm=60.0), 50.0, places=2)
        self.assertAlmostEqual(fb.close_force_for_grip("black", width_mm=60.0), 50.0, places=2)
        self.assertAlmostEqual(fb.close_force_for_grip("beige", side="square", width_mm=40.9), 50.0, places=2)
        self.assertAlmostEqual(fb.close_force_for_grip("grey", width_mm=40.9), 50.0, places=2)
        self.assertAlmostEqual(fb.close_force_for_grip("gray"), 50.0, places=2)

        fb_off = FallbackPolicyRunner(
            cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True, use_two_phase_close=False
        )
        for col, side in (("blue", "short"), ("blue", "long"), ("beige", "square")):
            self.assertAlmostEqual(fb_off.close_force_for_grip(col, side=side), 40.0, places=2)

        # Width held threshold: strictly > empty_close_m + 0.008 (~23.92 mm on real config)
        thresh = gc.empty_close_m + 0.008
        self.assertEqual(fb.is_two_phase_width_held(gc.empty_close_m)[0], False)
        self.assertEqual(fb.is_two_phase_width_held(thresh)[0], False)
        self.assertEqual(fb.is_two_phase_width_held(thresh + 0.0005)[0], True)
        self.assertEqual(fb.is_two_phase_width_held(0.0492)[0], True)
        self.assertIsNone(fb.is_two_phase_width_held(None)[0])
        self.assertIsNone(fb.is_two_phase_width_held(float("nan"))[0])
        self.assertIsNone(fb.is_two_phase_width_held(float("inf"))[0])

        # Complete 9-cell truth table for combine_two_phase_held_verdict
        expected_table = {
            (True, "held"): "held",
            (True, "empty"): "uncertain",
            (True, "uncertain"): "uncertain",
            (False, "held"): "uncertain",
            (False, "empty"): "empty",
            (False, "uncertain"): "uncertain",
            (None, "held"): "uncertain",
            (None, "empty"): "uncertain",
            (None, "uncertain"): "uncertain",
        }
        for (wh, cam_st), exp_st in expected_table.items():
            st, rsn = combine_two_phase_held_verdict(wh, cam_st)
            self.assertEqual(st, exp_st, f"({wh}, {cam_st}) -> {st} ({rsn}), expected {exp_st}")

        # Safety guard: two_phase_lift_m < 15 mm MUST be refused so 0 mm closed tips never touch the bin floor
        with self.assertRaises(ValueError):
            FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True, two_phase_lift_m=0.005)

    def test_two_phase_close_held_happy_path_per_grip_forces_and_real_ik_free_air_clearance(self) -> None:
        from cell_api import CellError
        from forgis import fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        fz = fc.z_at(cx, cy)
        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"

        # 1. RS PRO short (60 N), RS PRO long (50 N), and WTN 4 beige (50 N): verify exact Phase 1 -> +2 cm slow lift
        #    -> Phase 2 full close (0.0148 m) -> transit lift, AND real-IK FK clearance (0 mm closed tips >= +13 mm)!
        for lbl, col, target_xy, short_yaw, exp_force, exp_side, held_w_m in (
            ("rs_pro_short_blue", "blue", (cx, cy), 0.0, 60.0, "short", 0.0492),
            # Near east/west wall with short axis pointing into wall forces long-axis fallback (60 mm -> 50 N)!
            ("rs_pro_long_blue", "blue", (fc.source_bin.x_max - 0.050, cy), 0.0, 50.0, "long", 0.0621),
            ("wtn4_beige", "beige", (cx, cy), 0.0, 50.0, "square", 0.0436),
        ):
            with self.subTest(grip=lbl):
                tx, ty = target_xy
                t_fz = fc.z_at(tx, ty)

                class _TwoPhaseIKCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.width = gc.open_width_m
                        self.closed_once = False
                        self.grip_calls: list[tuple[float, float]] = []
                        self.move_l_calls: list[tuple[list[float], float]] = []
                        self.move_j_count = 0

                    def state(self) -> dict:
                        T_c = fk.fk(self.q)
                        return {
                            "mode": "ready",
                            "moving": False,
                            "position": self.q.tolist(),
                            "tcp_pose": list(T_c[:3, 3]) + rotmat_to_quat_xyzw(T_c[:3, :3]),
                        }

                    def move_l(self, pose, speed=0.0, acceleration=0.0) -> str:
                        self.move_l_calls.append((list(pose), float(speed)))
                        # Force REAL seeded-IK + fk.check_batch fallback on EVERY linear move!
                        raise CellError(ur_refusal)

                    def move_j(self, joints, **_kw) -> str:
                        self.move_j_count += 1
                        self.q = np.asarray(joints, dtype=float).copy()
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        self.grip_calls.append((float(width), float(force)))
                        if width <= gc.command_m_for_actual_mm(45.0):
                            self.closed_once = True
                            self.width = held_w_m
                        else:
                            self.width = gc.reading_m_for_actual_mm(67.0)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        is_open = not self.closed_once
                        return _synth_cam2_held_jpeg(col, held=(not is_open), open_jaws=is_open)

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c = _TwoPhaseIKCell()
                fb = FallbackPolicyRunner(
                    cell=c,
                    estop_cell=c,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    settle_s=0.0,
                    use_two_phase_close=True,
                )
                fb._target_short_yaw_rad = short_yaw
                res = fb.grasp_and_lift_from_bin(
                    threading.Event(), expected_color=col, target_xyz=[tx, ty, t_fz + 0.0012]
                )
                self.assertTrue(res.ok, f"{lbl}: {res.reason}")
                self.assertTrue(res.verified_by_camera)
                assert fb._last_grasp_plan is not None
                self.assertEqual(fb._last_grasp_plan.side, exp_side, fb._last_grasp_plan)

                # Gripper sequence: [0] pre-open (18 N), [1] Phase 1 close_stop @ exp_force, [2] Phase 2 0 mm @ exp_force
                self.assertEqual(len(c.grip_calls), 3, c.grip_calls)
                self.assertAlmostEqual(c.grip_calls[0][1], 18.0, places=2)
                self.assertAlmostEqual(
                    c.grip_calls[1][0],
                    fb.close_stop_command_m(col, width_mm=fb._last_grasp_plan.grasp_width_mm),
                    places=6,
                )
                self.assertAlmostEqual(c.grip_calls[1][1], exp_force, places=2)
                self.assertAlmostEqual(c.grip_calls[2][0], fb.two_phase_full_close_command_m(), places=6)
                self.assertAlmostEqual(c.grip_calls[2][1], exp_force, places=2)

                # Verify slow +2.0 cm free-air lift (speed == 0.03 m/s) puts 0 mm closed tips >= +13.0 mm over floor
                p2_moves = [m for m in c.move_l_calls if abs(m[1] - 0.03) < 1e-6]
                self.assertEqual(len(p2_moves), 1, c.move_l_calls)
                p2_z = p2_moves[0][0][2]
                grasp_z = fb._last_grasp_plan.grasp_z_m
                self.assertAlmostEqual(p2_z - grasp_z, 0.020, places=4)
                tips_0mm_clear_mm = (p2_z - FINGERTIP_BELOW_TCP_M - t_fz) * 1000.0
                self.assertGreaterEqual(tips_0mm_clear_mm, 13.0, f"{lbl} 0mm tip clearance={tips_0mm_clear_mm:.2f}mm")
                # Final transit lift reached >= transit_z via real IK fallback!
                self.assertGreater(c.move_j_count, 0)
                self.assertGreaterEqual(float(fk.fk(c.q)[2, 3]), fb._effective_transit_z_m() - 0.002)

    def test_two_phase_close_miss_and_slip_during_first_2cm_drop_to_empty_and_reopen_low(self) -> None:
        from forgis import fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        target_pt = [cx, cy, fc.z_at(cx, cy) + 0.0012]

        # Test all 3 recoverable empty outcomes (Yubo 11:31 MEDIUM):
        #   At ~0 mm closed jaws (w <= empty_close_m + 2mm), cam2 NEVER proves "empty" at transit height ->
        #   MUST NEVER wide-open at transit; instead descends to phase2_z (+2 cm over bin), opens ONLY low
        #   (wide=False), lifts straight back up to transit_z, and returns missed_grasp / dropped_on_lift!
        for case_name, w_p1, w_p2, w_lift, bottom_held, exp_err in (
            ("clean_miss_to_15_9mm", 0.0492, gc.empty_close_m, gc.empty_close_m, False, "missed_grasp"),
            ("slip_during_first_2cm_to_15_9mm", 0.0492, gc.empty_close_m, gc.empty_close_m, True, "dropped_on_lift"),
            ("slip_during_transit_lift_to_15_9mm", 0.0492, 0.0492, gc.empty_close_m, True, "dropped_on_lift"),
        ):
            with self.subTest(empty_case=case_name):
                class _EmptyOutcomeCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.phase = 0  # 0=preopen, 1=phase1, 2=phase2, 3=transit
                        self.wide_open_calls = 0
                        self.post_close_opens: list[tuple[str, float]] = []
                        self.cam2_zs: list[float] = []

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        if self.phase == 2 and float(pose[2]) > 0.15:
                            self.phase = 3
                            self.width = w_lift
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if width <= gc.empty_close_m + 0.002:
                            self.phase = 2
                            self.width = w_p2
                        elif width < gc.command_m_for_actual_mm(50.0):
                            self.phase = 1
                            self.width = w_p1
                        else:
                            if self.phase > 0:
                                self.post_close_opens.append(("move", float(self.tcp[2])))
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.wide_open_calls += 1
                        if self.phase > 0:
                            self.post_close_opens.append(("open", float(self.tcp[2])))
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        self.cam2_zs.append(float(self.tcp[2]))
                        if self.phase == 1:
                            return _synth_cam2_held_jpeg("blue", held=bottom_held, open_jaws=False)
                        return _synth_cam2_held_jpeg("blue", held=False, open_jaws=False)

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c = _EmptyOutcomeCell()
                fb = FallbackPolicyRunner(
                    cell=c,
                    estop_cell=c,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    settle_s=0.0,
                    use_two_phase_close=True,
                )
                res = fb.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
                self.assertFalse(res.ok)
                self.assertEqual(res.error_kind, exp_err, res)
                assert fb._last_grasp_plan is not None
                phase2_z = fb._last_grasp_plan.grasp_z_m + fb.two_phase_lift_m
                # NEVER wide-open at transit height; MUST open ONLY low at phase2_z then lift back to transit_z!
                self.assertEqual(c.wide_open_calls, 0, f"{case_name}: MUST NEVER wide-open at transit height!")
                self.assertEqual(len(c.post_close_opens), 1, c.post_close_opens)
                self.assertEqual(c.post_close_opens[0][0], "move")
                self.assertLessEqual(c.post_close_opens[0][1], phase2_z + 1e-3, c.post_close_opens)
                self.assertGreaterEqual(float(c.tcp[2]), fb._effective_transit_z_m() - 1e-4)
                # cam2 check happened ONLY at bottom and at full transit_z (>= +15 cm), NEVER down at +2 cm!
                self.assertEqual(len(c.cam2_zs), 2, c.cam2_zs)
                self.assertGreaterEqual(c.cam2_zs[1], fb._effective_transit_z_m() - 1e-4)

        # 4. Real-IK fallback on a miss (0 mm empty close at +2 cm -> UR refuses move_l on transit lift, low reopen
        #    descend, and post-reopen lift): MUST pass fk.check_batch cleanly with gripper_tip_rise_m=0.0, open ONLY
        #    low at phase2_z (wide_open_calls == 0), finish back at >= transit_z, and return missed_grasp!
        from cell_api import CellError

        ur_refusal = "refused: target pose unreachable or outside the robot's safety limits"

        class _MissIKCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.width = gc.open_width_m
                self.phase = 0
                self.wide_open_calls = 0
                self.post_close_opens: list[tuple[str, float]] = []
                self.move_j_count = 0

            def state(self) -> dict:
                T_c = fk.fk(self.q)
                return {
                    "mode": "ready",
                    "moving": False,
                    "position": self.q.tolist(),
                    "tcp_pose": list(T_c[:3, 3]) + rotmat_to_quat_xyzw(T_c[:3, :3]),
                }

            def move_l(self, *_a, **_kw) -> str:
                raise CellError(ur_refusal)

            def move_j(self, joints, **_kw) -> str:
                self.move_j_count += 1
                self.q = np.asarray(joints, dtype=float).copy()
                return "ok"

            def gripper_move(self, width, force) -> dict:
                if width <= gc.empty_close_m + 0.002:
                    self.phase = 2
                    self.width = gc.empty_close_m
                elif width < gc.command_m_for_actual_mm(50.0):
                    self.phase = 1
                    self.width = 0.0492
                else:
                    if self.phase > 0:
                        self.post_close_opens.append(("move", float(fk.fk(self.q)[2, 3])))
                    self.width = gc.reading_m_for_actual_mm(60.5)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.wide_open_calls += 1
                if self.phase > 0:
                    self.post_close_opens.append(("open", float(fk.fk(self.q)[2, 3])))
                self.width = gc.open_width_m
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return _synth_cam2_held_jpeg("blue", held=False, open_jaws=False)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c_mik = _MissIKCell()
        fb_mik = FallbackPolicyRunner(
            cell=c_mik,
            estop_cell=c_mik,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=False,
            settle_s=0.0,
            use_two_phase_close=True,
        )
        res_mik = fb_mik.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertFalse(res_mik.ok)
        self.assertEqual(res_mik.error_kind, "missed_grasp", res_mik)
        assert fb_mik._last_grasp_plan is not None
        phase2_z_mik = fb_mik._last_grasp_plan.grasp_z_m + fb_mik.two_phase_lift_m
        self.assertEqual(c_mik.wide_open_calls, 0)
        self.assertEqual(len(c_mik.post_close_opens), 1, c_mik.post_close_opens)
        self.assertEqual(c_mik.post_close_opens[0][0], "move")
        self.assertLessEqual(c_mik.post_close_opens[0][1], phase2_z_mik + 2e-3, c_mik.post_close_opens)
        self.assertGreater(c_mik.move_j_count, 0)
        self.assertGreaterEqual(float(fk.fk(c_mik.q)[2, 3]), fb_mik._effective_transit_z_m() - 0.002)

    def test_two_phase_close_real_0mm_n_valid_0_hooked_thin_pinch_refused_and_clean_miss_reopens_low(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import (
            _classify_single_frame_held_cam2,
            classify_held_block_cam2,
            rotmat_to_quat_xyzw,
        )

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        T_kit = fk.fk(q_kit)
        tcp_kit = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        target_pt = [cx, cy, fc.z_at(cx, cy) + 0.0012]

        def _make_real_0mm_cam2_jpeg(mode: str, col_name: str = "blue", *, bg_v: int = 145) -> bytes:
            """Real 0 mm touching pink fingertips filling SLOT_CORE (n_valid == 0) + black 2F-140 finger bases below."""
            img = np.full((480, 640, 3), int(bg_v), dtype=np.uint8)
            # Black aluminum 2F-140 finger bases below pink foam tips (y >= 300): must NOT false-positive clean 0 mm!
            cv2.rectangle(img, (255, 305), (385, 445), (26, 26, 26), -1)
            # Touching 0 mm pink fingertips covering all of SLOT_CORE (x=287..350, y=240..300) -> n_valid == 0!
            cv2.rectangle(img, (250, 220), (390, 320), (170, 90, 235), -1)

            def _draw_block(x0: int, y0: int, x1: int, y1: int, cname: str) -> None:
                if cname == "blue":
                    base_bgr, rib_bgr = (205, 85, 25), (145, 50, 15)
                elif cname == "black":
                    base_bgr, rib_bgr = (24, 24, 24), (78, 78, 78)
                elif cname == "matte_black":
                    # Real LED-lit matte black terminal block (V=52..55, exceeds old V<=40 cutoff!)
                    base_bgr, rib_bgr = (52, 52, 52), (96, 96, 96)
                else:
                    base_bgr, rib_bgr = (165, 198, 212), (95, 118, 128)
                cv2.rectangle(img, (x0, y0), (x1, y1), base_bgr, -1)
                bw = max(6, x1 - x0)
                for fx in (0.28, 0.55, 0.80):
                    rx = x0 + int(round(fx * bw))
                    cv2.line(img, (rx, y0 + 2), (rx, y1 - 2), rib_bgr, 2)

            if mode == "thin_pinch_top":
                # Thin pinched edge protruding from top closed pink seam
                _draw_block(302, 186, 338, 224, col_name)
            elif mode == "hooked_left":
                # Block hooked on OUTSIDE left face of closed 0 mm pink tip
                _draw_block(206, 212, 255, 272, col_name)
            elif mode == "hooked_right":
                # Block hooked on OUTSIDE right face of closed 0 mm pink tip
                _draw_block(385, 212, 434, 272, col_name)
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            assert ok
            return enc.tobytes()

        clean_0mm_jpg = _make_real_0mm_cam2_jpeg("clean")
        held_blue_jpg = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
        empty_bottom_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=False)

        # 1. Confirm REAL n_valid == 0 AND classify_held_block_cam2 NEVER returns "empty" on 0 mm closed tips!
        clean_slot = assess_held_slot_cam2(clean_0mm_jpg, "blue", stage="after_lift")
        self.assertEqual(clean_slot.n_valid, 0, f"expected real 0mm n_valid==0, got {clean_slot}")
        st_clean, rsn_clean = classify_held_block_cam2(empty_bottom_jpg, clean_0mm_jpg, "blue", stage="after_lift")
        self.assertEqual(st_clean, "uncertain", rsn_clean)
        self.assertIn("closed_slot_occluded_by_tips(", rsn_clean)
        st_single, rsn_single = _classify_single_frame_held_cam2(clean_0mm_jpg, "blue", stage="before_release")
        self.assertEqual(st_single, "uncertain", rsn_single)
        self.assertIn("closed_slot_occluded_by_tips(", rsn_single)

        for mode in ("thin_pinch_top", "hooked_left", "hooked_right"):
            for blk_col in ("blue", "black", "matte_black", "beige"):
                with self.subTest(classifier_0mm=f"{mode}_{blk_col}"):
                    jpg = _make_real_0mm_cam2_jpeg(mode, blk_col)
                    sl = assess_held_slot_cam2(jpg, "blue", stage="after_lift")
                    self.assertEqual(sl.n_valid, 0, f"{mode}_{blk_col}: expected n_valid==0, got {sl}")
                    # Even when target_color is "blue" and hooked block is beige/black/matte_black (V=52), MUST detect closed_tip_contact!
                    st_h, rsn_h = classify_held_block_cam2(held_blue_jpg, jpg, "blue", stage="after_lift")
                    self.assertEqual(st_h, "uncertain", f"{mode}_{blk_col}: {rsn_h}")
                    self.assertIn("closed_tip_contact(", rsn_h)

        # 2. Full two-phase close: thin pinch & outer-hooked blocks at REAL 0 mm (n_valid == 0) MUST BE REFUSED
        #    with fatal cam2_verify_failed and ZERO opens anywhere (jaws stay CLOSED)!
        for mode, blk_col, w_lift_m in (
            ("thin_pinch_top", "blue", gc.empty_close_m),
            ("thin_pinch_top", "black", 0.015),
            ("thin_pinch_top", "matte_black", 0.015),
            ("thin_pinch_top", "beige", 0.020),
            ("hooked_left", "blue", gc.empty_close_m),
            ("hooked_left", "matte_black", gc.empty_close_m),
            ("hooked_right", "black", 0.0148),
            ("hooked_right", "beige", gc.empty_close_m),
        ):
            with self.subTest(refuse_0mm=f"{mode}_{blk_col}_{w_lift_m:.4f}"):
                hook_jpg = _make_real_0mm_cam2_jpeg(mode, blk_col)

                class _Hooked0mmCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.phase = 0
                        self.opens_after_close = 0
                        self.wide_open_calls = 0

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        if self.phase == 2 and float(pose[2]) > 0.15:
                            self.phase = 3
                            self.width = w_lift_m
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if width <= gc.empty_close_m + 0.002:
                            self.phase = 2
                            self.width = w_lift_m
                        elif width < gc.command_m_for_actual_mm(50.0):
                            self.phase = 1
                            self.width = 0.0492
                        else:
                            if self.phase > 0:
                                self.opens_after_close += 1
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.wide_open_calls += 1
                        if self.phase > 0:
                            self.opens_after_close += 1
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        return empty_bottom_jpg if self.phase == 1 else hook_jpg

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                ch = _Hooked0mmCell()
                fbh = FallbackPolicyRunner(
                    cell=ch,
                    estop_cell=ch,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    settle_s=0.0,
                    use_two_phase_close=True,
                )
                resh = fbh.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
                self.assertFalse(resh.ok)
                self.assertEqual(resh.error_kind, "cam2_verify_failed", resh)
                self.assertEqual(ch.opens_after_close, 0, f"{mode}_{blk_col}: jaws MUST STAY CLOSED!")
                self.assertEqual(ch.wide_open_calls, 0)

        # 3. Clean REAL 0 mm (n_valid == 0) miss (including black 2F-140 finger bases below pink tips!):
        #    MUST NOT accept cam2 "empty" at transit height; lowers to phase2_z, opens ONLY low (wide=False),
        #    lifts back to transit_z, and returns recoverable missed_grasp / dropped_on_lift!
        for case_lbl, w_miss_m, bottom_occ, exp_err in (
            ("clean_0mm_15_9mm_miss", gc.empty_close_m, False, "missed_grasp"),
            ("clean_0mm_14_8mm_drop", 0.0148, True, "dropped_on_lift"),
        ):
            with self.subTest(clean_0mm=case_lbl):
                class _Clean0mmMissCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.phase = 0
                        self.wide_open_calls = 0
                        self.post_close_opens: list[tuple[str, float]] = []

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        if self.phase == 2 and float(pose[2]) > 0.15:
                            self.phase = 3
                            self.width = w_miss_m
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if width <= gc.empty_close_m + 0.002:
                            self.phase = 2
                            self.width = w_miss_m
                        elif width < gc.command_m_for_actual_mm(50.0):
                            self.phase = 1
                            self.width = 0.0492
                        else:
                            if self.phase > 0:
                                self.post_close_opens.append(("move", float(self.tcp[2])))
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        self.wide_open_calls += 1
                        if self.phase > 0:
                            self.post_close_opens.append(("open", float(self.tcp[2])))
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        if self.phase == 1:
                            return held_blue_jpg if bottom_occ else empty_bottom_jpg
                        return clean_0mm_jpg

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                cc = _Clean0mmMissCell()
                fbc = FallbackPolicyRunner(
                    cell=cc,
                    estop_cell=cc,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    settle_s=0.0,
                    use_two_phase_close=True,
                )
                resc = fbc.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
                self.assertFalse(resc.ok)
                self.assertEqual(resc.error_kind, exp_err, resc)
                assert fbc._last_grasp_plan is not None
                p2_z = fbc._last_grasp_plan.grasp_z_m + fbc.two_phase_lift_m
                self.assertEqual(cc.wide_open_calls, 0, "MUST NEVER wide-open at transit on 0 mm miss!")
                self.assertEqual(len(cc.post_close_opens), 1, cc.post_close_opens)
                self.assertEqual(cc.post_close_opens[0][0], "move")
                self.assertLessEqual(cc.post_close_opens[0][1], p2_z + 1e-3, cc.post_close_opens)
                self.assertGreaterEqual(float(cc.tcp[2]), fbc._effective_transit_z_m() - 1e-4)

        # 4. Start-guard _check_jaws_empty_before_wide_open on real 0 mm (n_valid == 0):
        #    clean 0 mm (incl. smooth shaded grey background V=48) passes; outer-hooked / top-pinched (incl. V=52 matte black) REFUSED!
        for sg_lbl, sg_jpg, exp_ok in (
            ("start_guard_clean_0mm", clean_0mm_jpg, True),
            ("start_guard_clean_0mm_shaded_grey_v48", _make_real_0mm_cam2_jpeg("clean", bg_v=48), True),
            ("start_guard_hooked_left_0mm", _make_real_0mm_cam2_jpeg("hooked_left", "blue"), False),
            ("start_guard_hooked_left_matte_black_v52", _make_real_0mm_cam2_jpeg("hooked_left", "matte_black"), False),
            ("start_guard_thin_pinch_matte_black_v52", _make_real_0mm_cam2_jpeg("thin_pinch_top", "matte_black"), False),
            ("start_guard_thin_pinch_0mm", _make_real_0mm_cam2_jpeg("thin_pinch_top", "beige"), False),
        ):
            with self.subTest(start_guard_0mm=sg_lbl):
                class _SG0mmCell:
                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}

                    def gripper_state(self) -> dict:
                        return {"width": gc.empty_close_m}

                    def image(self, _cam: str) -> bytes:
                        return sg_jpg

                fbsg = FallbackPolicyRunner(
                    cell=_SG0mmCell(), floor=fc, gripper_calib=gc, dry_run_motions=False, settle_s=0.0
                )
                ok_sg, note_sg = fbsg._check_jaws_empty_before_wide_open(threading.Event(), context="source_above")
                self.assertEqual(ok_sg, exp_ok, f"{sg_lbl}: {note_sg}")

        # 5. Step C at kit_above (run_stage2) with real 0 mm (n_valid == 0) frame MUST halt cam2_verify_failed (0 opens)!
        class _Dest0mmCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = gc.open_width_m
                self.closed_once = False
                self.at_dest = False
                self.opens_after_close = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                return "ok"

            def gripper_move(self, width, force) -> dict:
                if width < gc.command_m_for_actual_mm(50.0):
                    self.closed_once = True
                    self.width = 0.0492
                else:
                    if self.closed_once:
                        self.opens_after_close += 1
                    self.width = gc.reading_m_for_actual_mm(60.5)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                if self.closed_once:
                    self.opens_after_close += 1
                self.width = gc.open_width_m
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return clean_0mm_jpg if self.at_dest else held_blue_jpg

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        cd0 = _Dest0mmCell()
        fbd0 = FallbackPolicyRunner(
            cell=cd0,
            estop_cell=cd0,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=False,
            settle_s=0.0,
            use_two_phase_close=True,
        )
        fbd0._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fbd0.h_c_m])

        def _go_kit_0mm(_cell, *, pose="home", **_kw):
            cd0.q = q_kit.copy()
            cd0.tcp = list(tcp_kit)
            cd0.at_dest = True
            cd0.width = gc.empty_close_m
            return {"final_deg": poses["kit_above"]["joints_deg"]}

        with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                mock.patch.object(cellmod, "go_home", side_effect=_go_kit_0mm):
            res_d0 = fbd0.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")
        self.assertFalse(res_d0.ok)
        self.assertEqual(res_d0.error_kind, "cam2_verify_failed", res_d0)
        self.assertEqual(cd0.opens_after_close, 0)

    def test_two_phase_close_with_cam2_verify_disabled_runs_width_gated_phase2_and_logs(self) -> None:
        from forgis import fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        target_pt = [cx, cy, fc.z_at(cx, cy) + 0.0012]

        def _make_cell(w_p1: float | None, w_p2: float | None, w_lift: float | None):
            class _NoCam2TwoPhaseCell:
                def __init__(self) -> None:
                    self.q = q_sa.copy()
                    self.tcp = list(tcp_sa)
                    self.width: float | None = gc.open_width_m
                    self.phase = 0
                    self.grip_calls: list[tuple[float, float]] = []
                    self.move_l_calls: list[tuple[list[float], float]] = []
                    self.wide_open_calls = 0
                    self.post_close_opens: list[tuple[str, float]] = []

                def state(self) -> dict:
                    return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                def move_l(self, pose, speed=0.0, **_kw) -> str:
                    self.tcp = list(pose)
                    self.move_l_calls.append((list(pose), float(speed)))
                    if self.phase == 2 and float(pose[2]) > 0.15:
                        self.phase = 3
                        self.width = w_lift
                    return "ok"

                def gripper_move(self, width, force) -> dict:
                    self.grip_calls.append((float(width), float(force)))
                    if width <= gc.empty_close_m + 0.002:
                        self.phase = 2
                        self.width = w_p2
                    elif width < gc.command_m_for_actual_mm(50.0):
                        self.phase = 1
                        self.width = w_p1
                    else:
                        if self.phase > 0:
                            self.post_close_opens.append(("move", float(self.tcp[2])))
                        self.width = gc.reading_m_for_actual_mm(60.5)
                    return {"width": self.width}

                def gripper_open(self) -> dict:
                    self.wide_open_calls += 1
                    if self.phase > 0:
                        self.post_close_opens.append(("open", float(self.tcp[2])))
                    self.width = gc.open_width_m
                    return {"width": self.width}

                def gripper_state(self) -> dict:
                    return {"width": self.width}

                def stop(self) -> str:
                    return "stopped"

                def gripper_stop(self) -> str:
                    return "stopped"

            return _NoCam2TwoPhaseCell()

        # 1. Held happy path: logs explicit WARNING AND runs +2 cm slow lift + Phase 2 full close (0.0148 m @ 60 N)!
        c_ok = _make_cell(0.0492, 0.0492, 0.0492)
        fb_ok = FallbackPolicyRunner(
            cell=c_ok,
            estop_cell=c_ok,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=False,
            settle_s=0.0,
            use_cam2_grasp_verify=False,
            use_two_phase_close=True,
        )
        with self.assertLogs("forgis.fallback_pick", level="WARNING") as cm_log:
            res_ok = fb_ok.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertTrue(res_ok.ok, res_ok.reason)
        self.assertFalse(res_ok.verified_by_camera)
        self.assertTrue(any("use_cam2_grasp_verify=False" in m and "Phase 2" in m for m in cm_log.output), cm_log.output)
        self.assertEqual(len(c_ok.grip_calls), 3, c_ok.grip_calls)
        self.assertAlmostEqual(c_ok.grip_calls[2][0], fb_ok.two_phase_full_close_command_m(), places=6)
        self.assertAlmostEqual(c_ok.grip_calls[2][1], 60.0, places=2)
        self.assertEqual(len([m for m in c_ok.move_l_calls if abs(m[1] - 0.03) < 1e-6]), 1)

        # 2. Phase-2 miss (w_p2 = empty_close_m): reopens ONLY low at phase2_z, lifts to transit, returns missed_grasp!
        c_p2m = _make_cell(0.0492, gc.empty_close_m, gc.empty_close_m)
        fb_p2m = FallbackPolicyRunner(
            cell=c_p2m,
            estop_cell=c_p2m,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=False,
            settle_s=0.0,
            use_cam2_grasp_verify=False,
            use_two_phase_close=True,
        )
        with self.assertLogs("forgis.fallback_pick", level="WARNING"):
            res_p2m = fb_p2m.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertFalse(res_p2m.ok)
        self.assertEqual(res_p2m.error_kind, "missed_grasp", res_p2m)
        assert fb_p2m._last_grasp_plan is not None
        p2_z_nc = fb_p2m._last_grasp_plan.grasp_z_m + fb_p2m.two_phase_lift_m
        self.assertEqual(c_p2m.wide_open_calls, 0)
        self.assertEqual(len(c_p2m.post_close_opens), 1, c_p2m.post_close_opens)
        self.assertLessEqual(c_p2m.post_close_opens[0][1], p2_z_nc + 1e-3, c_p2m.post_close_opens)
        self.assertGreaterEqual(float(c_p2m.tcp[2]), fb_p2m._effective_transit_z_m() - 1e-4)

        # 3. Transit-lift drop (w_p2 held, w_lift empty): descends back to phase2_z, opens ONLY low, returns dropped_on_lift!
        c_drop = _make_cell(0.0492, 0.0492, gc.empty_close_m)
        fb_drop = FallbackPolicyRunner(
            cell=c_drop,
            estop_cell=c_drop,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=False,
            settle_s=0.0,
            use_cam2_grasp_verify=False,
            use_two_phase_close=True,
        )
        with self.assertLogs("forgis.fallback_pick", level="WARNING"):
            res_drop = fb_drop.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertFalse(res_drop.ok)
        self.assertEqual(res_drop.error_kind, "dropped_on_lift", res_drop)
        self.assertEqual(c_drop.wide_open_calls, 0)
        self.assertEqual(len(c_drop.post_close_opens), 1, c_drop.post_close_opens)
        self.assertLessEqual(c_drop.post_close_opens[0][1], p2_z_nc + 1e-3, c_drop.post_close_opens)
        self.assertGreaterEqual(float(c_drop.tcp[2]), fb_drop._effective_transit_z_m() - 1e-4)

        # 4. Unreadable width at Phase 1 / Phase 2 / after-lift -> fail-closed cam2_verify_failed, ZERO opens!
        for un_lbl, wp1, wp2, wl in (
            ("unreadable_phase1", None, 0.0492, 0.0492),
            ("unreadable_phase2", 0.0492, None, 0.0492),
            ("unreadable_lift", 0.0492, 0.0492, None),
        ):
            with self.subTest(width_unreadable=un_lbl):
                cu = _make_cell(wp1, wp2, wl)
                fbu = FallbackPolicyRunner(
                    cell=cu,
                    estop_cell=cu,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    settle_s=0.0,
                    use_cam2_grasp_verify=False,
                    use_two_phase_close=True,
                )
                with self.assertLogs("forgis.fallback_pick", level="WARNING"):
                    resu = fbu.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
                self.assertFalse(resu.ok)
                self.assertEqual(resu.error_kind, "cam2_verify_failed", resu)
                self.assertEqual(len(cu.post_close_opens), 0)
                self.assertEqual(cu.wide_open_calls, 0)

        # 5. Flag-off (use_two_phase_close=False, use_cam2_grasp_verify=False) remains single-phase 40 N unchanged!
        c_off = _make_cell(0.068, 0.068, 0.068)
        fb_off = FallbackPolicyRunner(
            cell=c_off,
            estop_cell=c_off,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=False,
            settle_s=0.0,
            use_cam2_grasp_verify=False,
            use_two_phase_close=False,
        )
        res_off = fb_off.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertTrue(res_off.ok, res_off.reason)
        self.assertEqual(len(c_off.grip_calls), 2, c_off.grip_calls)
        self.assertAlmostEqual(c_off.grip_calls[1][1], 40.0, places=2)

    def test_two_phase_close_width_vs_cam2_disagreement_and_unreadable_halt_fatal_jaws_closed(self) -> None:
        from forgis import cell as cellmod, fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        q_kit = np.radians(poses["kit_above"]["joints_deg"])
        T_kit = fk.fk(q_kit)
        tcp_kit = list(T_kit[:3, 3]) + rotmat_to_quat_xyzw(T_kit[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        target_pt = [cx, cy, fc.z_at(cx, cy) + 0.0012]
        held_jpg = _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)
        empty_jpg = _synth_cam2_held_jpeg("blue", held=False, open_jaws=False)

        # 1. After-lift disagreements & unreadable/inconsistent width -> fatal cam2_verify_failed + ZERO opens!
        for case_lbl, w_p2, w_lift, lift_jpg in (
            ("width_held_vs_cam2_empty", 0.0492, 0.0492, empty_jpg),
            ("width_empty_vs_cam2_held", gc.empty_close_m, gc.empty_close_m, held_jpg),
            ("width_held_vs_cam2_corrupt", 0.0492, 0.0492, b"not-a-jpeg"),
            ("width_unreadable_none_vs_cam2_held", None, 0.0492, held_jpg),
            ("width_inconsistent_empty_then_held", gc.empty_close_m, 0.0492, held_jpg),
        ):
            with self.subTest(lift_disagreement=case_lbl):
                class _DisagreeCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width: float | None = gc.open_width_m
                        self.phase = 0
                        self.opens_after_close = 0

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        if self.phase == 2 and float(pose[2]) > 0.15:
                            self.phase = 3
                            self.width = w_lift
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if width <= gc.empty_close_m + 0.002:
                            self.phase = 2
                            self.width = w_p2
                        elif width < gc.command_m_for_actual_mm(50.0):
                            self.phase = 1
                            self.width = 0.0492
                        else:
                            if self.phase > 0:
                                self.opens_after_close += 1
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        if self.phase > 0:
                            self.opens_after_close += 1
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        return held_jpg if self.phase == 1 else lift_jpg

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                c = _DisagreeCell()
                fb = FallbackPolicyRunner(
                    cell=c,
                    estop_cell=c,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    settle_s=0.0,
                    use_two_phase_close=True,
                )
                res = fb.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
                self.assertFalse(res.ok)
                self.assertEqual(res.error_kind, "cam2_verify_failed", res)
                self.assertEqual(c.opens_after_close, 0, f"{case_lbl}: jaws MUST STAY CLOSED on disagreement!")

        # 2. Destination Step C disagreements at kit_above (run_stage2) -> fatal cam2_verify_failed + ZERO opens!
        for dest_lbl, w_dest, dest_img in (
            ("kit_width_held_vs_cam2_empty", 0.0492, empty_jpg),
            ("kit_width_empty_vs_cam2_held", gc.empty_close_m, held_jpg),
        ):
            with self.subTest(dest_disagreement=dest_lbl):
                class _DestDisagreeCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = gc.open_width_m
                        self.closed_once = False
                        self.at_dest = False
                        self.opens_after_close = 0

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        return "ok"

                    def gripper_move(self, width, force) -> dict:
                        if width < gc.command_m_for_actual_mm(50.0):
                            self.closed_once = True
                            self.width = 0.0492
                        else:
                            if self.closed_once:
                                self.opens_after_close += 1
                            self.width = gc.reading_m_for_actual_mm(60.5)
                        return {"width": self.width}

                    def gripper_open(self) -> dict:
                        if self.closed_once:
                            self.opens_after_close += 1
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        return dest_img if self.at_dest else held_jpg

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                cd = _DestDisagreeCell()
                fbd = FallbackPolicyRunner(
                    cell=cd,
                    estop_cell=cd,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    settle_s=0.0,
                    use_two_phase_close=True,
                )
                fbd._target_xyz = np.array([cx, cy, fc.z_at(cx, cy) + fbd.h_c_m])

                def _go_kit(_cell, *, pose="home", **_kw):
                    cd.q = q_kit.copy()
                    cd.tcp = list(tcp_kit)
                    cd.at_dest = True
                    cd.width = w_dest
                    return {"final_deg": poses["kit_above"]["joints_deg"]}

                with mock.patch.object(cellmod, "load_pose", return_value=[0.0] * 6), \
                        mock.patch.object(cellmod, "go_home", side_effect=_go_kit):
                    res_d = fbd.run_stage2("pick blue", RouteDecision.KIT, threading.Event(), expected_color="blue")
                self.assertFalse(res_d.ok)
                self.assertEqual(res_d.error_kind, "cam2_verify_failed", res_d)
                self.assertEqual(cd.opens_after_close, 0, f"{dest_lbl}: jaws MUST STAY CLOSED at kit_above!")

        # 3. Rim-flip Step C disagreement at transit_over_rim -> fatal cam2_verify_failed + ZERO opens!
        for rim_lbl, w_rim, rim_img in (
            ("rim_width_held_vs_cam2_empty", 0.0492, empty_jpg),
            ("rim_width_empty_vs_cam2_held", gc.empty_close_m, held_jpg),
        ):
            with self.subTest(rim_disagreement=rim_lbl):
                class _RimDisagreeCell:
                    def __init__(self) -> None:
                        self.q = q_sa.copy()
                        self.tcp = list(tcp_sa)
                        self.width = 0.0492
                        self.open_calls = 0

                    def state(self) -> dict:
                        return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

                    def move_l(self, pose, **_kw) -> str:
                        self.tcp = list(pose)
                        self.width = w_rim
                        return "ok"

                    def gripper_open(self) -> dict:
                        self.open_calls += 1
                        self.width = gc.open_width_m
                        return {"width": self.width}

                    def gripper_state(self) -> dict:
                        return {"width": self.width}

                    def image(self, _cam: str) -> bytes:
                        return rim_img

                    def stop(self) -> str:
                        return "stopped"

                    def gripper_stop(self) -> str:
                        return "stopped"

                cr = _RimDisagreeCell()
                fbr = FallbackPolicyRunner(
                    cell=cr,
                    estop_cell=cr,
                    floor=fc,
                    gripper_calib=gc,
                    dry_run_motions=False,
                    settle_s=0.0,
                    use_two_phase_close=True,
                )
                res_r = fbr.rim_ledge_flip_held_block(
                    threading.Event(),
                    color="blue",
                    ref_cam2=assess_held_slot_cam2(held_jpg, "blue", stage="bottom"),
                    settle_s=0.0,
                )
                self.assertFalse(res_r.ok)
                self.assertEqual(res_r.error_kind, "cam2_verify_failed", res_r)
                self.assertEqual(cr.open_calls, 0, f"{rim_lbl}: jaws MUST STAY CLOSED over rim!")

    def test_two_phase_close_settle_interruptible_dry_run_logging_and_opt_out_flag(self) -> None:
        from forgis import fk
        from forgis.fallback_pick import rotmat_to_quat_xyzw

        fc, gc, poses = self._real_configs()
        assert fc.source_bin is not None
        q_sa = np.radians(poses["source_above"]["joints_deg"])
        T_sa = fk.fk(q_sa)
        tcp_sa = list(T_sa[:3, 3]) + rotmat_to_quat_xyzw(T_sa[:3, :3])
        cx = 0.5 * (fc.source_bin.x_min + fc.source_bin.x_max)
        cy = 0.5 * (fc.source_bin.y_min + fc.source_bin.y_max)
        target_pt = [cx, cy, fc.z_at(cx, cy) + 0.0012]

        # 1. Dry-run logging with use_two_phase_close=True logs Phase 1 (60 N), +2 cm lift (0.03 m/s),
        #    Phase 2 full close (0.0148 m <- 0.0 mm), and transit lift with ZERO hardware calls!
        class _DryReadOnlyCell:
            def __init__(self) -> None:
                self.hw_calls = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": q_sa.tolist(), "tcp_pose": list(tcp_sa)}

            def move_l(self, *_a, **_kw) -> str:
                self.hw_calls += 1
                raise AssertionError("dry-run must not call move_l")

            def gripper_move(self, *_a, **_kw) -> dict:
                self.hw_calls += 1
                raise AssertionError("dry-run must not call gripper_move")

            def gripper_open(self) -> dict:
                self.hw_calls += 1
                raise AssertionError("dry-run must not call gripper_open")

        c_dry = _DryReadOnlyCell()
        fb_dry = FallbackPolicyRunner(
            cell=c_dry, floor=fc, gripper_calib=gc, dry_run_motions=True, use_two_phase_close=True
        )
        res_dry = fb_dry.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertTrue(res_dry.ok, res_dry.reason)
        self.assertEqual(c_dry.hw_calls, 0)
        joined = "\n".join(fb_dry._planned_motions)
        self.assertIn("force=60.0", joined)
        self.assertIn("post-grasp +2cm free-air lift", joined)
        self.assertIn("speed=0.03", joined)
        self.assertIn("phase2_full_close=0.0148 m <- 0.0 mm", joined)
        self.assertIn("settle=0.40s", joined)
        self.assertIn("post-grasp lift", joined)

        # 2. Interruptible Phase-2 settle wait aborts promptly on stop_event with 0 opens!
        stop_ev = threading.Event()

        class _SettleStopCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = gc.open_width_m
                self.opens_after_close = 0

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                return "ok"

            def gripper_move(self, width, force) -> dict:
                if width <= gc.empty_close_m + 0.002:
                    self.width = 0.0492
                    threading.Timer(0.03, stop_ev.set).start()
                elif width < gc.command_m_for_actual_mm(50.0):
                    self.width = 0.0492
                else:
                    self.width = gc.reading_m_for_actual_mm(60.5)
                return {"width": self.width}

            def gripper_open(self) -> dict:
                self.opens_after_close += 1
                self.width = gc.open_width_m
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        cs = _SettleStopCell()
        fb_stop = FallbackPolicyRunner(
            cell=cs,
            estop_cell=cs,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=False,
            settle_s=0.0,
            use_two_phase_close=True,
            two_phase_settle_s=2.0,
        )
        t0 = time.monotonic()
        res_st = fb_stop.grasp_and_lift_from_bin(stop_ev, expected_color="blue", target_xyz=target_pt)
        dt = time.monotonic() - t0
        self.assertFalse(res_st.ok)
        self.assertEqual(res_st.error_kind, "stopped", res_st)
        self.assertLess(dt, 0.6, f"Phase-2 settle stop took too long ({dt:.2f}s)")
        self.assertEqual(cs.opens_after_close, 0)

        # 3. Opt-out flag use_two_phase_close=False preserves single-phase 40 N close & no Phase-2 0.0148 m call!
        class _SinglePhaseCell:
            def __init__(self) -> None:
                self.q = q_sa.copy()
                self.tcp = list(tcp_sa)
                self.width = gc.open_width_m
                self.grip_calls: list[tuple[float, float]] = []
                self.move_zs: list[float] = []

            def state(self) -> dict:
                return {"mode": "ready", "moving": False, "position": self.q.tolist(), "tcp_pose": list(self.tcp)}

            def move_l(self, pose, **_kw) -> str:
                self.tcp = list(pose)
                self.move_zs.append(float(pose[2]))
                return "ok"

            def gripper_move(self, width, force) -> dict:
                self.grip_calls.append((float(width), float(force)))
                self.width = 0.0492 if width < gc.command_m_for_actual_mm(50.0) else gc.reading_m_for_actual_mm(60.5)
                return {"width": self.width}

            def gripper_state(self) -> dict:
                return {"width": self.width}

            def image(self, _cam: str) -> bytes:
                return _synth_cam2_held_jpeg("blue", held=True, open_jaws=False)

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

        c1p = _SinglePhaseCell()
        fb_1p = FallbackPolicyRunner(
            cell=c1p,
            estop_cell=c1p,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=False,
            settle_s=0.0,
        )
        self.assertFalse(fb_1p.use_two_phase_close)
        res_1p = fb_1p.grasp_and_lift_from_bin(threading.Event(), expected_color="blue", target_xyz=target_pt)
        self.assertTrue(res_1p.ok, res_1p.reason)
        self.assertEqual(len(c1p.grip_calls), 2, c1p.grip_calls)  # pre-open + single Phase-1 close ONLY
        self.assertAlmostEqual(c1p.grip_calls[1][1], 40.0, places=2)

        # 4. scripts/operator_ui.py --two-phase-close CLI flag defaults to False and wires opt-in True cleanly!
        import importlib.util

        ui_spec = importlib.util.spec_from_file_location(
            "operator_ui_two_phase_test", self._ROOT / "scripts" / "operator_ui.py"
        )
        assert ui_spec is not None and ui_spec.loader is not None
        ui_mod = importlib.util.module_from_spec(ui_spec)
        ui_spec.loader.exec_module(ui_mod)

        args_default = ui_mod.build_arg_parser().parse_args([])
        self.assertFalse(args_default.two_phase_close)
        fb_cli_off = FallbackPolicyRunner(
            cell=None,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=True,
            use_two_phase_close=bool(args_default.two_phase_close),
            **ui_mod._fallback_platform_kwargs(args_default),
        )
        self.assertFalse(fb_cli_off.use_two_phase_close)

        args_on = ui_mod.build_arg_parser().parse_args(["--two-phase-close"])
        self.assertTrue(args_on.two_phase_close)
        fb_cli_on = FallbackPolicyRunner(
            cell=None,
            floor=fc,
            gripper_calib=gc,
            dry_run_motions=True,
            use_two_phase_close=bool(args_on.two_phase_close),
            **ui_mod._fallback_platform_kwargs(args_on),
        )
        self.assertTrue(fb_cli_on.use_two_phase_close)
        # Verify scripts/operator_ui.py main() wires args.two_phase_close into FallbackPolicyRunner
        ui_src = (self._ROOT / "scripts" / "operator_ui.py").read_text(encoding="utf-8")
        self.assertIn("use_two_phase_close=bool(args.two_phase_close)", ui_src)


if __name__ == "__main__":
    unittest.main()
