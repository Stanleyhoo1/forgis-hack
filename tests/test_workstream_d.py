"""Unit and integration tests for Workstream D (KitStateManager, Inspector, Orchestrator, Operator UI).

Run with standard library unittest (or pytest if installed):
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tempfile
from forgis.fallback_pick import (
    DEFAULT_TABLE_Z_M,
    FallbackPolicyRunner,
    FisheyeCalibration,
    FloorConfig,
    GripperCalibration,
    WorkspaceBox,
    detect_blocks,
)
from forgis.inspector import (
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
    stage2_prompt,
)
from forgis.orchestrator import DryRunPolicyRunner, KittingOrchestrator, Stage
from forgis.ui import start_server


class TestInstructionParser(unittest.TestCase):
    def test_standard_instruction(self) -> None:
        inst = parse_instruction("2 blue, 2 black, 1 beige")
        self.assertEqual(inst.counts, {"blue": 2, "black": 2, "beige": 1})
        self.assertEqual(inst.total, 5)
        self.assertEqual(inst.warnings, ())
        self.assertEqual(inst.canonical_text(), "2 blue, 2 black, 1 beige")

    def test_alternate_formats(self) -> None:
        inst = parse_instruction("Blue: 3 and 2 black blocks")
        self.assertEqual(inst.counts, {"blue": 3, "black": 2, "beige": 0})
        self.assertEqual(inst.total, 5)

    def test_beige_inventory_warning(self) -> None:
        inst = parse_instruction("2 blue, 1 black, 2 beige")
        self.assertEqual(inst.counts["beige"], 2)
        self.assertTrue(any("beige" in w.lower() for w in inst.warnings))

    def test_wrong_total_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_instruction("2 blue, 2 black")
        with self.assertRaises(ValueError):
            parse_instruction("")
        with self.assertRaises(ValueError):
            parse_instruction("5 purple")


class TestKitStateAndGrasp(unittest.TestCase):
    def test_recall_biased_gating(self) -> None:
        km = KitStateManager("2 blue, 2 black, 1 beige", min_confidence=0.85)

        # High confidence intact needed colour -> KIT
        v_good = InspectionVerdict("blue", True, 0.94, "", "cosmos")
        act = km.decide(v_good)
        self.assertEqual(act.decision, RouteDecision.KIT)
        self.assertEqual(act.prompt, "pick the blue terminal block and place it in the kit tray")

        # Defective -> REJECT
        v_def = InspectionVerdict("blue", False, 0.92, "snapped rail foot", "cosmos")
        act_def = km.decide(v_def)
        self.assertEqual(act_def.decision, RouteDecision.REJECT)
        self.assertEqual(act_def.prompt, "pick the blue terminal block and place it in the reject bin")

        # Low confidence intact -> recall-biased REJECT
        v_low = InspectionVerdict("blue", True, 0.72, "glare", "cosmos")
        self.assertEqual(km.decide(v_low).decision, RouteDecision.REJECT)

        # Unknown colour -> recall-biased REJECT
        v_unk = InspectionVerdict(None, True, 0.99, "", "cosmos")
        self.assertEqual(km.decide(v_unk).decision, RouteDecision.REJECT)

        # Fill beige quota (1) -> next intact beige is SKIPPED
        v_beige = InspectionVerdict("beige", True, 0.95, "", "cosmos")
        a_b = km.decide(v_beige)
        self.assertEqual(a_b.decision, RouteDecision.KIT)
        km.record_outcome(v_beige, a_b, grasp_ok=True, placed_ok=True)
        self.assertEqual(km.remaining()["beige"], 0)
        a_b2 = km.decide(v_beige)
        self.assertEqual(a_b2.decision, RouteDecision.SKIP)
        self.assertIsNone(a_b2.prompt)

    def test_grasp_width_calibration(self) -> None:
        # Empty close on UR12e_2 2F-140 is 14.8 mm (POS 228)
        ok, _ = check_grasp_width(0.0148)
        self.assertFalse(ok)
        # Holding a 5-6 mm terminal block reads ~20 mm
        ok, _ = check_grasp_width(0.0202)
        self.assertTrue(ok)
        # Wide open (138.4 mm) is not holding a block
        ok, _ = check_grasp_width(0.1384)
        self.assertFalse(ok)
        # Missing reading fails safe
        ok, _ = check_grasp_width(None)
        self.assertFalse(ok)

    def test_stage2_prompt_helper(self) -> None:
        self.assertEqual(stage2_prompt("beige", RouteDecision.KIT),
                         "pick the beige terminal block and place it in the kit tray")
        self.assertEqual(stage2_prompt("black", RouteDecision.REJECT),
                         "pick the black terminal block and place it in the reject bin")
        self.assertIsNone(stage2_prompt("blue", RouteDecision.SKIP))


class TestInspector(unittest.TestCase):
    def test_hsv_color_classification_with_glare(self) -> None:
        # Synthetic BGR patches (blue, black, beige) with a blown-out glare strip at top
        patches = {
            "blue": (210, 95, 25),
            "black": (28, 30, 32),
            "beige": (155, 198, 222),
        }
        for expected, bgr_color in patches.items():
            img = np.full((120, 120, 3), bgr_color, dtype=np.uint8)
            img[:25, :] = (255, 255, 255)  # 20% saturated glare
            color, conf = classify_color_hsv(img)
            self.assertEqual(color, expected, f"expected {expected}, got {color}")
            self.assertGreater(conf, 0.5)

    def test_parse_vlm_json_handles_think_and_fences(self) -> None:
        raw = '<think>Checking screws...</think>\n```json\n{"color":"black","intact":false,"confidence":0.91,"defect_reason":"missing screw"}\n```'
        parsed = parse_vlm_json(raw)
        self.assertEqual(parsed["color"], "black")
        self.assertFalse(parsed["intact"])

    def test_cosmos_fails_closed_when_unconfigured(self) -> None:
        insp = CosmosReason2Inspector(endpoint_url="")
        img = np.full((64, 64, 3), (200, 90, 20), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        v = insp.inspect(buf.tobytes())
        self.assertFalse(v.intact)
        self.assertEqual(v.confidence, 0.0)
        self.assertEqual(v.color, "blue")


class TestOrchestratorAndUI(unittest.TestCase):
    def test_full_dry_run_completes_kit_with_rejects_skips_and_retry(self) -> None:
        # Miss grasp on pick #0 so retry logic is exercised before completing the 5-block kit
        runner = DryRunPolicyRunner(step_delay_s=0.01, miss_grasp_indices={0})
        script = [
            InspectionVerdict("blue", True, 0.96, "", "mock"),    # pick #0 misses grasp -> not counted
            InspectionVerdict("blue", True, 0.96, "", "mock"),    # blue 1/2
            InspectionVerdict("black", False, 0.92, "missing screw", "mock"),  # reject #1
            InspectionVerdict("blue", True, 0.95, "", "mock"),    # blue 2/2
            InspectionVerdict("blue", True, 0.97, "", "mock"),    # quota full -> SKIP
            InspectionVerdict("beige", True, 0.94, "", "mock"),   # beige 1/1
            InspectionVerdict("black", True, 0.70, "uncertain", "mock"),       # low conf -> reject #2
            InspectionVerdict("black", True, 0.93, "", "mock"),   # black 1/2
            InspectionVerdict("black", True, 0.95, "", "mock"),   # black 2/2 -> COMPLETE
        ]
        orch = KittingOrchestrator(
            runner=runner,
            inspector=MockInspector(script=script, delay_s=0.0),
            instruction="2 blue, 2 black, 1 beige",
        )
        self.assertTrue(orch.start())
        orch.wait(timeout=5.0)
        snap = orch.snapshot()
        self.assertEqual(snap["stage"], Stage.COMPLETE.value)
        self.assertTrue(snap["kit"]["complete"])
        self.assertEqual(snap["kit"]["placed"], {"blue": 2, "black": 2, "beige": 1})
        self.assertEqual(snap["kit"]["rejected"], 2)
        self.assertEqual(snap["kit"]["skipped"], 1)
        self.assertEqual(snap["kit"]["missed_grasps"], 1)
        self.assertEqual(snap["kit"]["tries"], 1)
        self.assertEqual(snap["kit"]["successful_tries"], 1)

    def test_estop_interrupts_active_run(self) -> None:
        runner = DryRunPolicyRunner(step_delay_s=2.0)
        orch = KittingOrchestrator(runner=runner, inspector=MockInspector(delay_s=0.0))
        orch.start()
        time.sleep(0.05)
        msg = orch.emergency_stop()
        orch.wait(timeout=2.0)
        snap = orch.snapshot()
        self.assertIn("emergency stop", msg)
        self.assertTrue(snap["estopped"])
        self.assertEqual(snap["stage"], Stage.STOPPED.value)
        self.assertFalse(snap["running"])

    def test_operator_ui_http_endpoints(self) -> None:
        runner = DryRunPolicyRunner(step_delay_s=0.01)
        orch = KittingOrchestrator(runner=runner, inspector=MockInspector(delay_s=0.0))
        server, _ = start_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        try:
            # Dashboard HTML
            with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                self.assertEqual(r.status, 200)
                html = r.read().decode("utf-8")
                self.assertIn("E-STOP", html)

            # Set a custom judge instruction
            req = urllib.request.Request(
                f"{base}/api/instruction",
                data=json.dumps({"instruction": "3 blue, 2 black"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                res = json.loads(r.read())
                self.assertEqual(res["instruction"]["counts"], {"blue": 3, "black": 2, "beige": 0})

            # Start and wait for completion
            req = urllib.request.Request(f"{base}/api/start", data=b"{}", method="POST")
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertTrue(json.loads(r.read())["ok"])
            orch.wait(timeout=5.0)

            with urllib.request.urlopen(f"{base}/api/state", timeout=5) as r:
                st = json.loads(r.read())
                self.assertEqual(st["stage"], "complete")
                self.assertEqual(st["kit"]["placed"], {"blue": 3, "black": 2, "beige": 0})

            # Camera JPEG endpoints return valid JPEG bytes
            for cam in ("cam1", "cam2", "last_inspect"):
                with urllib.request.urlopen(f"{base}/api/camera/{cam}.jpg", timeout=5) as r:
                    data = r.read()
                    self.assertEqual(data[:2], b"\xff\xd8", f"{cam} did not return JPEG")

            # E-STOP endpoint works
            req = urllib.request.Request(f"{base}/api/estop", data=b"{}", method="POST")
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertTrue(json.loads(r.read())["ok"])
        finally:
            server.shutdown()
            server.server_close()


class TestFallbackPick(unittest.TestCase):
    def test_cam2_fisheye_calibration_loads_and_projects_consistently(self) -> None:
        calib = FisheyeCalibration.load()
        self.assertEqual(calib.image_size, (2048, 1536))
        # Tool pointing straight down (180 deg around X -> qx=1, qy=0, qz=0, qw=0) at z=0.45 m
        tcp_pose = [-0.19, 0.68, 0.45, 1.0, 0.0, 0.0, 0.0]
        hit_full = calib.pixel_to_plane_base(1024, 768, 2048, 1536, tcp_pose, plane_z_m=DEFAULT_TABLE_Z_M)
        hit_half = calib.pixel_to_plane_base(511.75, 383.75, 1024, 768, tcp_pose, plane_z_m=DEFAULT_TABLE_Z_M)
        self.assertIsNotNone(hit_full)
        self.assertIsNotNone(hit_half)
        self.assertAlmostEqual(hit_full[2], DEFAULT_TABLE_Z_M, places=6)
        # Full-res and half-res projections of the same physical point match to < 0.5 mm
        self.assertLess(float(np.linalg.norm(hit_full - hit_half)), 5e-4)
        self.assertTrue(calib.within_valid_radius(1024, 768, 2048, 1536))
        self.assertFalse(calib.within_valid_radius(10, 10, 2048, 1536))

    def test_detect_blocks_finds_blue_and_black_in_synthetic_bin(self) -> None:
        # Neutral grey bin background with one blue and one black block inside ROI
        img = np.full((480, 640, 3), (150, 150, 150), dtype=np.uint8)
        cv2.rectangle(img, (290, 210), (355, 255), (210, 95, 25), -1)  # blue block near center
        cv2.rectangle(img, (160, 150), (225, 195), (25, 25, 28), -1)   # black block
        dets = detect_blocks(img, calib=FisheyeCalibration.load())
        colors = [d.color for d in dets]
        self.assertIn("blue", colors)
        self.assertIn("black", colors)
        # Closest to ROI center should be blue
        self.assertEqual(dets[0].color, "blue")

    def test_workspace_box_protects_table(self) -> None:
        box = WorkspaceBox()
        self.assertTrue(box.contains([-0.20, 0.65, 0.15]))
        self.assertFalse(box.contains([-0.20, 0.65, 0.005]))  # below z_min (15 mm)

    def test_floor_and_gripper_config_fingertip_drop_clearance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "floor.json"
            gp = Path(td) / "gripper.json"
            fp.write_text(json.dumps({"bin_floor_z_m": 0.010, "table_z_m": 0.0035}), encoding="utf-8")
            gp.write_text(json.dumps({"empty_close_m": 0.0148, "open_width_m": 0.1384, "fingertip_rise_m": 0.023}),
                          encoding="utf-8")
            floor = FloorConfig.load(fp)
            grip = GripperCalibration.load(gp)
            runner = FallbackPolicyRunner(cell=None, floor=floor, gripper_calib=grip, dry_run_motions=True)
            # 0.010 floor + 0.023 tip drop + 0.004 clearance = 0.037 m
            self.assertAlmostEqual(runner.safe_grasp_z_m(), 0.037, places=6)

    def test_torn_row_detection_and_repair(self) -> None:
        # Smooth gradient image has zero torn rows
        y = np.linspace(40, 200, 160, dtype=np.uint8)[:, None]
        clean = np.repeat(np.repeat(y, 200, axis=1)[..., None], 3, axis=2)
        self.assertEqual(int(np.count_nonzero(detect_torn_rows(clean))), 0)

        # Inject a 10-row horizontal GigE packet-loss tear (rows 80..89)
        torn = clean.copy()
        torn[80:90:2] = 250
        torn[81:90:2] = 15
        mask = detect_torn_rows(torn)
        self.assertGreaterEqual(int(np.count_nonzero(mask)), 10)
        repaired, n_fixed = repair_torn_rows(torn)
        self.assertGreaterEqual(n_fixed, 10)
        # Repaired band should be close to original smooth gradient
        err = float(np.mean(np.abs(repaired[80:90].astype(np.float32) - clean[80:90].astype(np.float32))))
        self.assertLess(err, 8.0)


if __name__ == "__main__":
    unittest.main()
