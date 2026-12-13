"""Stub unit tests for pickrim_bench.py --detector fixes (M1, M2, L1-L6) and seg_masks.py.

Zero arm motion, zero live cell calls, zero real YOLO/FastSAM model weights.
"""
from __future__ import annotations

import io
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pickrim_bench as pb  # noqa: E402
import seg_masks  # noqa: E402

W, H = 640, 480
# Linear pixel <-> base-xy map: 1 px = 1 mm centered at (0.240, 0.590) -> image (320, 240)
CX_M, CY_M = 0.240, 0.590
PX_TO_M = 0.001
OVERHEAD_POSE = [0.24, 0.59, 0.30, 1.0, 0.0, 0.0, 0.0]
HOVER_POSE = [0.24, 0.59, 0.14, 1.0, 0.0, 0.0, 0.0]
SB = SimpleNamespace(x_min=0.12, x_max=0.36, y_min=0.42, y_max=0.76, wall_top_z_m=0.100)


def _xy_to_uv(x: float, y: float) -> tuple[int, int]:
    return int(round(W / 2 + (x - CX_M) / PX_TO_M)), int(round(H / 2 + (y - CY_M) / PX_TO_M))


class _StubCalib:
    tcp_T_camera = np.eye(4)

    def pixel_to_plane_base(self, u, v, w, h, tcp_pose, floor=None, z_offset_m=0.0, plane_z_m=None):
        x = CX_M + (float(u) - w / 2.0) * PX_TO_M
        y = CY_M + (float(v) - h / 2.0) * PX_TO_M
        z = plane_z_m if plane_z_m is not None else -0.016 + z_offset_m
        return np.array([x, y, z], dtype=float)


class _StubRunner:
    def __init__(self):
        self.floor = SimpleNamespace(source_bin=SB, z_at=lambda x, y: -0.016)
        self.calib = _StubCalib()
        self.h_c_m = 0.0012
        self.finger_pad_margin_m = 0.010
        self.inspect_height_m = 0.14
        self._target_xyz = None
        self._kit_drop_count = 0
        self._reject_drop_count = 0

    def grasp_width_mm_for_color(self, colour: str) -> float:
        return 40.9 if colour == "beige" else 46.5

    def preopen_actual_mm(self, colour: str) -> float:
        return self.grasp_width_mm_for_color(colour) + 20.0

    def safe_grasp_z_m(self, x: float, y: float, width_mm: float = 46.5) -> float:
        return 0.02

    def check_bin_wall_clearance(self, x, y, z, opening_mm=None, quat=None, color=None):
        ok = SB.x_min < x < SB.x_max and SB.y_min < y < SB.y_max
        return ok, "ok" if ok else "wall"

    def _effective_transit_z_m(self) -> float:
        return 0.25


class _StubCell:
    def __init__(self, tcp_pose=None):
        self.tcp_pose = list(tcp_pose or OVERHEAD_POSE)
        self.halted = None
        self.mode = "ready"

    def state(self):
        return {"mode": self.mode, "moving": False, "tcp_pose": list(self.tcp_pose), "position": [0.0] * 6}

    def stop_once(self):
        return "stopped"


def _encode_bgr(img: np.ndarray) -> bytes:
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 98])
    assert ok
    return enc.tobytes()


def _make_rect_mask(cx_m: float, cy_m: float, w_mm: int, h_mm: int) -> np.ndarray:
    u, v = _xy_to_uv(cx_m, cy_m)
    m = np.zeros((H, W), dtype=np.uint8)
    x0, x1 = max(0, u - w_mm // 2), min(W, u + (w_mm - w_mm // 2))
    y0, y1 = max(0, v - h_mm // 2), min(H, v + (h_mm - h_mm // 2))
    m[y0:y1, x0:x1] = 1
    return m


def _paint_block(img: np.ndarray, mask: np.ndarray, bgr: tuple[int, int, int]) -> None:
    img[mask > 0] = bgr


class TestPickrimBenchDetector(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._saved_det = dict(pb.DETECTOR)
        self._saved_stats = dict(pb.DET_STATS)
        self._saved_pb_stats = {k: v for k, v in pb.STATS.items() if k != "detector"}
        self._saved_vetoes = list(pb.DET_VETOES)
        self._saved_bin_pts = pb.BIN_POINTS.copy()
        self._saved_skipped = list(pb.SKIPPED)
        self._saved_deferred = list(pb.DEFERRED)
        self._saved_unsure = list(pb.UNSURE_AT)
        self._saved_grip_fails = list(pb.GRIP_FAILS)
        self._saved_nudge_fails = list(pb.NUDGE_FAILS)
        self._saved_use_fastsam = pb.USE_FASTSAM
        self._saved_grip = pb.GRIP
        self._saved_out = pb.OUT
        self._saved_fastsam_py = pb.FASTSAM_PY
        self._saved_fastsam_script = pb.FASTSAM_SCRIPT
        self._saved_in_bin = pb.IN_BIN_COUNT
        self._saved_cam1_left = pb.CAM1_LEFT
        self._saved_cam1_wall = pb.CAM1_WALL_M
        self._saved_seg_model = seg_masks.MODEL
        self._saved_seg_det = seg_masks.DETECTOR

        pb.DETECTOR.update(path=None, proc=None, names=None)
        for k in pb.DET_STATS:
            pb.DET_STATS[k] = 0
        for k in ("kit", "reject", "flip", "isolate", "nudge"):
            pb.STATS[k] = 0
        pb.STATS["detector"] = pb.DET_STATS
        pb.DET_VETOES.clear()
        pb._DET_CACHE.clear()
        pb._DET_AUDIT_SEEN.clear()
        pb._SEG_CACHE.clear()
        pb.BIN_POINTS = np.zeros((0, 2))
        pb.SKIPPED.clear()
        pb.DEFERRED.clear()
        pb.UNSURE_AT.clear()
        pb.GRIP_FAILS.clear()
        pb.NUDGE_FAILS.clear()
        pb.USE_FASTSAM = True
        pb.GRIP = "long"
        pb.OUT = Path(self._tmpdir.name)
        pb.CAM1_WALL_M = 0.0  # keep test geometry focused on detector behavior

        self.runner = _StubRunner()
        self.cell = _StubCell()

    def tearDown(self):
        pb.DETECTOR.clear()
        pb.DETECTOR.update(self._saved_det)
        pb.DET_STATS.clear()
        pb.DET_STATS.update(self._saved_stats)
        for k, v in self._saved_pb_stats.items():
            pb.STATS[k] = v
        pb.STATS["detector"] = pb.DET_STATS
        pb.DET_VETOES[:] = self._saved_vetoes
        pb._DET_CACHE.clear()
        pb._DET_AUDIT_SEEN.clear()
        pb._SEG_CACHE.clear()
        pb.BIN_POINTS = self._saved_bin_pts
        pb.SKIPPED[:] = self._saved_skipped
        pb.DEFERRED[:] = self._saved_deferred
        pb.UNSURE_AT[:] = self._saved_unsure
        pb.GRIP_FAILS[:] = self._saved_grip_fails
        pb.NUDGE_FAILS[:] = self._saved_nudge_fails
        pb.USE_FASTSAM = self._saved_use_fastsam
        pb.GRIP = self._saved_grip
        pb.OUT = self._saved_out
        pb.FASTSAM_PY = self._saved_fastsam_py
        pb.FASTSAM_SCRIPT = self._saved_fastsam_script
        pb.IN_BIN_COUNT = self._saved_in_bin
        pb.CAM1_LEFT = self._saved_cam1_left
        pb.CAM1_WALL_M = self._saved_cam1_wall
        seg_masks.MODEL = self._saved_seg_model
        seg_masks.DETECTOR = self._saved_seg_det
        self._tmpdir.cleanup()

    # ------------------------------------------------------------------
    # M1: Obstacle map completeness (detector ONLY adds obstacles)
    # ------------------------------------------------------------------
    def test_m1_missed_yolo_block_stays_in_bin_points_and_blocks_colliding_grip(self):
        """A touching cluster missed by YOLO must stay in BIN_POINTS via FastSAM and block a colliding short grip."""
        # Neutral grey bin floor (keeps colour masks zero outside painted blocks)
        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        # Target blue block: 60 x 46 mm at (0.240, 0.590), long axis along x.
        # Short grip closes along y with preopen 66.5 mm -> open fingertips at y = 0.590 +/- 0.036 m (0.554 & 0.626).
        target_mask = _make_rect_mask(0.240, 0.590, 60, 46)
        # Neighbour 2-block touching cluster (108 x 46 mm -> >90 mm long, so the old block-sized
        # fastsam_masks loop skipped it!) sitting right under the +y fingertip at y = 0.638.
        missed_cluster = _make_rect_mask(0.240, 0.638, 108, 46)
        _paint_block(img, target_mask, (200, 60, 25))    # blue
        _paint_block(img, missed_cluster, (200, 60, 25))  # blue cluster missed by YOLO
        jpeg = _encode_bgr(img)

        pb.DETECTOR["path"] = "fake_detector.pt"
        # YOLO detects ONLY target_mask and misses missed_cluster completely.
        det_out = (
            np.stack([target_mask], axis=0),
            np.array([0], dtype=np.int32),
            np.array([0.92], dtype=np.float32),
            np.array(["blue_open"]),
        )
        # FastSAM detects both target_mask and the 108 mm touching cluster.
        fastsam_out = np.stack([target_mask, missed_cluster], axis=0)

        with mock.patch.object(pb, "detector_blocks", return_value=det_out), \
             mock.patch.object(pb, "fastsam_masks", return_value=fastsam_out), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
            pts = pb.block_floor_points(jpeg, self.runner, OVERHEAD_POSE)

        # Missed cluster pixels around y = 0.620..0.655 MUST be present in BIN_POINTS.
        missed_pts = pts[(pts[:, 1] >= 0.618) & (pts[:, 1] <= 0.658)]
        self.assertGreater(len(missed_pts), 20, "YOLO-missed cluster vanished from BIN_POINTS (M1 regression)")

        # And a short grip across the target block MUST be blocked by the missed cluster obstacle!
        pb.BIN_POINTS = pts
        pb.GRIP = "short"
        vs, us = np.nonzero(target_mask)
        target_pts = pb._deproject(self.runner, us[::3], vs[::3], W, H, OVERHEAD_POSE)
        obstacles = pb.others_than(target_pts)
        # Short grip closing along y (theta = pi/2) places fingertips at y = 0.590 +/- 0.036 -> hits cluster at y=0.626
        self.assertFalse(
            pb.fingers_clear(0.240, 0.590, math.pi / 2, 66.5, obstacles),
            "colliding short grip was not blocked by YOLO-missed neighbour in BIN_POINTS",
        )
        part = {"c": np.array([0.240, 0.590]), "long": 60.0, "short": 46.5, "long_yaw": 0.0, "colour": "blue"}
        self.assertIsNone(
            pb.evaluate_part(self.runner, part, "blue", 0.0, 0.0, obstacles),
            "evaluate_part allowed a short grip onto a YOLO-missed neighbour",
        )

    def test_m1_detector_adds_obstacles_even_when_fastsam_misses_or_is_unavailable(self):
        """Detector masks still add obstacles on top of FastSAM or colour-threshold fallback."""
        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        m_sam = _make_rect_mask(0.200, 0.540, 60, 46)
        m_det_only = _make_rect_mask(0.290, 0.640, 60, 46)
        _paint_block(img, m_sam, (200, 60, 25))
        _paint_block(img, m_det_only, (25, 25, 30))  # black block missed by FastSAM
        jpeg = _encode_bgr(img)

        pb.DETECTOR["path"] = "fake_detector.pt"
        det_out = (
            np.stack([m_det_only], axis=0),
            np.array([2], dtype=np.int32),
            np.array([0.88], dtype=np.float32),
            np.array(["black_open"]),
        )
        # Case A: FastSAM misses m_det_only -> BIN_POINTS has BOTH m_sam and m_det_only
        with mock.patch.object(pb, "detector_blocks", return_value=det_out), \
             mock.patch.object(pb, "fastsam_masks", return_value=np.stack([m_sam], axis=0)), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
            pts = pb.block_floor_points(jpeg, self.runner, OVERHEAD_POSE)
        self.assertGreater(int(((np.abs(pts[:, 0] - 0.200) < 0.03) & (np.abs(pts[:, 1] - 0.540) < 0.03)).sum()), 10)
        self.assertGreater(int(((np.abs(pts[:, 0] - 0.290) < 0.03) & (np.abs(pts[:, 1] - 0.640) < 0.03)).sum()), 10)

        # Case B: FastSAM unavailable (None) -> colour thresholds STILL keep m_sam AND detector adds m_det_only
        pb._DET_CACHE.clear()
        pb._DET_AUDIT_SEEN.clear()
        with mock.patch.object(pb, "detector_blocks", return_value=det_out), \
             mock.patch.object(pb, "fastsam_masks", return_value=None), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
            pts2 = pb.block_floor_points(jpeg, self.runner, OVERHEAD_POSE)
        self.assertGreater(int(((np.abs(pts2[:, 0] - 0.200) < 0.03) & (np.abs(pts2[:, 1] - 0.540) < 0.03)).sum()), 10)
        self.assertGreater(int(((np.abs(pts2[:, 0] - 0.290) < 0.03) & (np.abs(pts2[:, 1] - 0.640) < 0.03)).sum()), 10)

    # ------------------------------------------------------------------
    # M2: Close-up disagreement veto memory + det_conf usage
    # ------------------------------------------------------------------
    def test_m2_closeup_veto_remembered_across_two_cycles_reaches_done(self):
        """A misclassified detector block vetoed up close is skipped on cycle 2 so the run reaches DONE cleanly."""
        pb.DETECTOR["path"] = "fake_detector.pt"
        # Cycle 1: two blocks -> bad_cand at (0.240, 0.590) with higher det_conf (0.93) so it's hovered first,
        # plus good_cand at (0.180, 0.520) (>90 mm away) with det_conf 0.80.
        # Cycle 2: good_cand is gone; bad_cand remains (shifted 6 mm -> still within 30 mm veto radius).
        bad_c1 = (0.240, 0.590)
        bad_c2 = (0.245, 0.593)
        good_c = (0.180, 0.520)

        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        m_bad1 = _make_rect_mask(*bad_c1, 60, 46)
        m_bad2 = _make_rect_mask(*bad_c2, 60, 46)
        m_good = _make_rect_mask(*good_c, 60, 46)
        _paint_block(img, m_bad1, (200, 60, 25))
        _paint_block(img, m_good, (200, 60, 25))
        jpeg = _encode_bgr(img)

        state = {"boxed": False}
        hovered = []

        def fake_colour_parts(ref_jpeg, runner, tcp_pose, colour, **kw):
            if colour != "blue":
                return []
            if not state["boxed"]:
                return [
                    {"colour": "blue", "mask": m_bad1, "c": np.array(bad_c1), "long": 60.0, "short": 46.5,
                     "long_yaw": 0.0, "single": True, "split": False, "sam": True, "face_det": "open",
                     "det_conf": 0.93, "from_det": True, "pts": np.array([bad_c1])},
                    {"colour": "blue", "mask": m_good, "c": np.array(good_c), "long": 60.0, "short": 46.5,
                     "long_yaw": 0.0, "single": True, "split": False, "sam": True, "face_det": "open",
                     "det_conf": 0.80, "from_det": True, "pts": np.array([good_c])},
                ]
            return [
                {"colour": "blue", "mask": m_bad2, "c": np.array(bad_c2), "long": 60.0, "short": 46.5,
                 "long_yaw": 0.0, "single": True, "split": False, "sam": True, "face_det": "open",
                 "det_conf": 0.93, "from_det": True, "pts": np.array([bad_c2])},
            ]

        def fake_hover(cell, runner, stop, xy, colour, dz=0.0):
            hovered.append((round(float(xy[0]), 3), round(float(xy[1]), 3), colour))
            runner._target_xyz = [float(xy[0]), float(xy[1]), -0.016]
            return 0.0

        def fake_block_at_hover(cell, runner, colour, hit, expect=None):
            if math.dist(hit[:2], bad_c1) < 0.02:
                raise RuntimeError(f"no {colour} block in the hover photo")
            return {"colour": colour, "mask": m_good, "c": np.array(good_c), "long": 60.0, "short": 46.5,
                    "long_yaw": 0.0, "single": True, "split": False, "pts": np.array([good_c]), "jpeg": jpeg}

        def fake_place(cell, runner, stop, route, colour, ref, empty_ref):
            state["boxed"] = True
            pb.STATS["kit"] += 1
            pb.clear_det_vetoes(runner._target_xyz[:2], radius_m=0.040)
            return True

        args = SimpleNamespace(colour="any", grip="long", nudges=0)
        buf = io.StringIO()
        with mock.patch.object(pb, "empty_reference", return_value=jpeg), \
             mock.patch.object(pb, "check_pose", return_value=([0.24, 0.59, 0.30], [1.0, 0.0, 0.0, 0.0])), \
             mock.patch.object(pb, "colour_parts", side_effect=fake_colour_parts), \
             mock.patch.object(pb, "annotate_survey"), \
             mock.patch.object(pb, "hover_over", side_effect=fake_hover), \
             mock.patch.object(pb, "block_at_hover", side_effect=fake_block_at_hover), \
             mock.patch.object(pb, "inspect_part", return_value={"color": "blue", "face": "open", "intact": True, "face_conf": 0.95}), \
             mock.patch.object(pb, "grasp_and_lift", return_value=([1, 0, 0, 0], 0.03, ("ref",))), \
             mock.patch.object(pb, "place_in_box", side_effect=fake_place), \
             redirect_stdout(buf):
            rc = pb.kit_until_empty(self.cell, self.runner, threading.Event(), args)

        out = buf.getvalue()
        self.assertEqual(rc, 0, f"expected clean DONE (rc=0), got rc={rc}\n{out}")
        self.assertIn("DONE: the bin is empty", out)
        # Bad block hovered ONCE on cycle 1, never re-hovered on cycle 2; good block hovered ONCE and kitted.
        self.assertEqual(hovered, [(0.24, 0.59, "blue"), (0.18, 0.52, "blue")])
        self.assertEqual(pb.STATS["kit"], 1)
        self.assertEqual(pb.DET_STATS["vetoes"], 1)
        # Survey logged det_conf and kit_until_empty logged detector stats
        self.assertIn("[det 0.93]", out)
        self.assertIn("[det 0.80]", out)
        self.assertIn("vetoes 1", out)

    def test_m2_real_block_at_hover_records_veto_and_single_vetoed_block_reaches_done(self):
        """Real block_at_hover ignores --detector (close-ups use FastSAM), records veto, and 1-block run reaches DONE."""
        pb.DETECTOR["path"] = "fake_detector.pt"
        # Hover image actually shows a BLACK block, while detector claimed BLUE
        hover_img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        m_blk = _make_rect_mask(0.240, 0.590, 60, 46)
        _paint_block(hover_img, m_blk, (25, 25, 30))  # black block!
        hover_jpeg = _encode_bgr(hover_img)

        hover_cell = _StubCell(tcp_pose=OVERHEAD_POSE)  # even with z=0.30, close-up MUST NOT call detector_blocks!
        hover_cell.image = lambda cam: hover_jpeg
        expect = {"c": np.array([0.240, 0.590]), "long": 60.0, "short": 46.5, "long_yaw": 0.0, "from_det": True}

        with mock.patch.object(pb, "detector_blocks", side_effect=AssertionError("detector called during close-up")), \
             mock.patch.object(pb, "fastsam_masks", return_value=np.stack([m_blk], axis=0)), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
            with self.assertRaises(RuntimeError) as ctx:
                pb.block_at_hover(hover_cell, self.runner, "blue", [0.240, 0.590, -0.016], expect=expect)
        self.assertIn("no blue block in the hover photo", str(ctx.exception))
        self.assertTrue(pb.is_det_vetoed((0.240, 0.590), "blue"))
        self.assertEqual(pb.DET_STATS["vetoes"], 1)

        # Now test a 1-block kit_until_empty run where the sole block is misclassified: 1 hover -> DONE (rc=0)
        pb.DET_VETOES.clear()
        pb.DET_STATS["vetoes"] = 0
        hovered = []
        ov_img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        _paint_block(ov_img, m_blk, (200, 60, 25))
        ov_jpeg = _encode_bgr(ov_img)
        sole_cand = {"colour": "blue", "mask": m_blk, "c": np.array([0.240, 0.590]), "long": 60.0, "short": 46.5,
                     "long_yaw": 0.0, "single": True, "split": False, "sam": True, "face_det": "open",
                     "det_conf": 0.85, "from_det": True, "pts": np.array([[0.240, 0.590]])}

        def fake_hover(cell, runner, stop, xy, colour, dz=0.0):
            hovered.append((round(float(xy[0]), 3), round(float(xy[1]), 3), colour))
            runner._target_xyz = [float(xy[0]), float(xy[1]), -0.016]
            return 0.0

        args = SimpleNamespace(colour="any", grip="long", nudges=0)
        with mock.patch.object(pb, "empty_reference", return_value=ov_jpeg), \
             mock.patch.object(pb, "check_pose", return_value=([0.24, 0.59, 0.30], [1.0, 0.0, 0.0, 0.0])), \
             mock.patch.object(pb, "colour_parts", side_effect=lambda *a, **k: [dict(sole_cand)] if a[3] == "blue" else []), \
             mock.patch.object(pb, "annotate_survey"), \
             mock.patch.object(pb, "hover_over", side_effect=fake_hover), \
             mock.patch.object(pb, "block_at_hover", side_effect=RuntimeError("no blue block in the hover photo")):
            rc = pb.kit_until_empty(self.cell, self.runner, threading.Event(), args)
        self.assertEqual(rc, 0)
        self.assertEqual(hovered, [(0.24, 0.59, "blue")])

    def test_m2_veto_cleared_when_block_moves_and_scoped_by_colour(self):
        pb.record_det_veto((0.240, 0.590), "blue", "mismatch")
        pb.record_det_veto((0.320, 0.700), "blue", "mismatch")
        self.assertTrue(pb.is_det_vetoed((0.250, 0.595), "blue"))   # 11 mm < 30 mm
        self.assertFalse(pb.is_det_vetoed((0.240, 0.590), "black"))  # different colour not vetoed
        self.assertFalse(pb.is_det_vetoed((0.280, 0.590), "blue"))   # 40 mm >= 30 mm
        # Moving block near (0.240, 0.590) clears that veto only, keeping the distant one
        pb.clear_det_vetoes((0.245, 0.592), radius_m=0.040)
        self.assertFalse(pb.is_det_vetoed((0.240, 0.590), "blue"))
        self.assertTrue(pb.is_det_vetoed((0.320, 0.700), "blue"))
        # Full clear
        pb.clear_det_vetoes()
        self.assertEqual(pb.DET_VETOES, [])

    def test_m2_det_conf_prioritizes_higher_conf_and_gates_low_conf_side_hint(self):
        """Higher det_conf breaks ties ahead of center distance; low det_conf does not override side_hint."""
        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        # Make two blue blocks with NO bright silver metal (closed face visually)
        m_center = _make_rect_mask(0.242, 0.589, 60, 46)  # dead center, lower det_conf
        m_side = _make_rect_mask(0.180, 0.520, 60, 46)    # further from center, higher det_conf
        _paint_block(img, m_center, (180, 50, 20))
        _paint_block(img, m_side, (180, 50, 20))
        jpeg = _encode_bgr(img)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Low det_conf (< DET_FACE_CONF_MIN) must NOT let face_det="open" override closed metal check
        low_part = {"colour": "blue", "mask": m_center, "face_det": "open", "det_conf": 0.42}
        high_part = {"colour": "blue", "mask": m_side, "face_det": "open", "det_conf": 0.88}
        self.assertEqual(pb.side_hint(hsv, low_part), "closed")
        self.assertEqual(pb.side_hint(hsv, high_part), "open")

        # Same rank (both high-conf open, isolated, angle=0): higher det_conf beats closer-to-center
        cands_in = [
            {"colour": "blue", "mask": m_center, "c": np.array([0.242, 0.589]), "long": 60.0, "short": 46.5,
             "long_yaw": 0.0, "single": True, "split": False, "sam": True, "face_det": "open",
             "det_conf": 0.62, "from_det": True, "pts": np.array([[0.242, 0.589]])},
            {"colour": "blue", "mask": m_side, "c": np.array([0.180, 0.520]), "long": 60.0, "short": 46.5,
             "long_yaw": 0.0, "single": True, "split": False, "sam": True, "face_det": "open",
             "det_conf": 0.94, "from_det": True, "pts": np.array([[0.180, 0.520]])},
        ]
        with mock.patch.object(pb, "check_pose", return_value=([0.24, 0.59, 0.30], [1.0, 0.0, 0.0, 0.0])), \
             mock.patch.object(pb, "colour_parts", side_effect=lambda *a, **k: cands_in if a[3] == "blue" else []), \
             mock.patch.object(pb, "annotate_survey"):
            ranked, _ = pb.survey2(self.cell, self.runner, "any", jpeg)
        self.assertEqual(len(ranked), 2)
        self.assertAlmostEqual(ranked[0]["det_conf"], 0.94)
        self.assertAlmostEqual(ranked[1]["det_conf"], 0.62)

    # ------------------------------------------------------------------
    # L1: Class-agnostic NMS (0.90 blue beats overlapping 0.42 black)
    # ------------------------------------------------------------------
    def test_l1_class_agnostic_nms_keeps_high_conf_blue_over_low_conf_black(self):
        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        # Half dark-blue, half dark-black pixels so BOTH blue and black pass L4 colour sanity,
        # isolating L1 class-agnostic NMS behavior cleanly.
        m_low = _make_rect_mask(0.240, 0.590, 60, 46)   # exact nominal size (err=0.0), conf=0.42 black
        m_high = _make_rect_mask(0.240, 0.590, 64, 50)  # slightly larger (err=7.5), conf=0.90 blue
        ys, xs = np.nonzero(m_high)
        mid_x = int(xs.mean())
        left = (m_high > 0) & (np.arange(W)[None, :] < mid_x)
        right = (m_high > 0) & (np.arange(W)[None, :] >= mid_x)
        img[left] = (170, 50, 20)  # blue (45% of mask -> blue passes, black sees fr['blue'] < 0.50!)
        img[right] = (25, 25, 30)  # black (55% of mask -> black passes!)
        # Shift mid_x slightly left so blue ~42% (<50% veto for black) and black ~58%
        split_x = int(xs.min() + 0.42 * (xs.max() - xs.min()))
        img[m_high > 0] = (25, 25, 30)
        img[(m_high > 0) & (np.arange(W)[None, :] < split_x)] = (170, 50, 20)
        jpeg = _encode_bgr(img)

        pb.DETECTOR["path"] = "fake_detector.pt"
        det_out = (
            np.stack([m_low, m_high], axis=0),
            np.array([2, 0], dtype=np.int32),
            np.array([0.42, 0.90], dtype=np.float32),
            np.array(["black_open", "blue_open"]),
        )
        with mock.patch.object(pb, "detector_blocks", return_value=det_out), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
            blocks = pb.sam_blocks(jpeg, self.runner, OVERHEAD_POSE, 200, 15000)

        self.assertEqual(len(blocks), 1, f"expected 1 block after class-agnostic NMS, got {len(blocks)}")
        self.assertEqual(blocks[0]["colour"], "blue")
        self.assertAlmostEqual(blocks[0]["det_conf"], 0.90, places=3)

    def test_l1_and_l2_seg_masks_passes_agnostic_nms_and_uses_model_names(self):
        """seg_masks.masks_for passes agnostic_nms=True and maps class IDs dynamically from model.names."""
        seen_kw = {}

        class _FakeTensor:
            def __init__(self, arr):
                self._arr = np.asarray(arr)

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

        class _FakeModel:
            names = {0: "beige_closed", 1: "blue_open", 7: "tray"}

            def __call__(self, img_path, **kw):
                seen_kw.update(kw)
                res = SimpleNamespace(
                    names=self.names,
                    masks=SimpleNamespace(data=_FakeTensor(np.ones((3, 16, 16), dtype=np.float32))),
                    boxes=SimpleNamespace(
                        cls=_FakeTensor([0, 1, 7]),
                        conf=_FakeTensor([0.85, 0.91, 0.55]),
                    ),
                )
                return [res]

        seg_masks.DETECTOR = "fake.pt"
        seg_masks.MODEL = _FakeModel()
        m, cls, conf, names = seg_masks.masks_for("dummy.jpg")
        self.assertTrue(seen_kw.get("agnostic_nms"), f"expected agnostic_nms=True, got {seen_kw}")
        self.assertEqual(m.shape, (3, 16, 16))
        self.assertEqual(cls.tolist(), [0, 1, 7])
        self.assertEqual(names.tolist(), ["beige_closed", "blue_open", "tray"])
        # Verify .npz round-trip without allow_pickle (both non-empty and empty)
        npz_path = Path(self._tmpdir.name) / "det.npz"
        np.savez_compressed(npz_path, masks=m, cls=cls, conf=conf, names=names)
        with np.load(npz_path) as d:
            self.assertEqual(d["names"].tolist(), ["beige_closed", "blue_open", "tray"])
        npz_empty = Path(self._tmpdir.name) / "empty.npz"
        np.savez_compressed(npz_empty, masks=np.zeros((0, 1, 1), np.uint8), cls=np.zeros(0, np.int32),
                            conf=np.zeros(0, np.float32), names=np.zeros(0, dtype=str))
        with np.load(npz_empty) as d:
            self.assertEqual(len(d["names"]), 0)

    # ------------------------------------------------------------------
    # L2: Dynamic class ID mapping via model.names + safe unknown IDs
    # ------------------------------------------------------------------
    def test_l2_reordered_model_names_and_unknown_class_ids_do_not_crash(self):
        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        m_beige = _make_rect_mask(0.190, 0.540, 41, 41)
        m_blue = _make_rect_mask(0.280, 0.640, 60, 46)
        m_unk1 = _make_rect_mask(0.240, 0.590, 60, 46)
        m_unk2 = _make_rect_mask(0.300, 0.520, 60, 46)
        _paint_block(img, m_beige, (140, 175, 205))  # beige
        _paint_block(img, m_blue, (200, 60, 25))     # blue
        _paint_block(img, m_unk1, (200, 60, 25))
        _paint_block(img, m_unk2, (200, 60, 25))
        jpeg = _encode_bgr(img)

        pb.DETECTOR["path"] = "fake_detector.pt"
        # Reordered names: ID 0 is beige_closed (not blue_open!), ID 1 is blue_open (not blue_closed!),
        # ID 6 is unknown label "tray", ID 99 is out-of-range empty name.
        det_out = (
            np.stack([m_beige, m_blue, m_unk1, m_unk2], axis=0),
            np.array([0, 1, 6, 99], dtype=np.int32),
            np.array([0.88, 0.91, 0.70, 0.65], dtype=np.float32),
            np.array(["beige_closed", "blue_open", "tray", ""]),
        )
        with mock.patch.object(pb, "detector_blocks", return_value=det_out), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
            blocks = pb.sam_blocks(jpeg, self.runner, OVERHEAD_POSE, 200, 15000)

        by_col = {b["colour"]: b for b in blocks}
        self.assertEqual(set(by_col.keys()), {"beige", "blue"})
        self.assertEqual(by_col["beige"]["face_det"], "closed")
        self.assertEqual(by_col["blue"]["face_det"], "open")
        self.assertEqual(pb.DET_STATS["unknown_cls"], 2)

        # Also test legacy 3-tuple with out-of-range class ID >= 6 -> never crashes!
        pb._DET_CACHE.clear()
        pb._DET_AUDIT_SEEN.clear()
        det_legacy = (
            np.stack([m_blue, m_unk1], axis=0),
            np.array([0, 6], dtype=np.int32),
            np.array([0.90, 0.80], dtype=np.float32),
        )
        with mock.patch.object(pb, "detector_blocks", return_value=det_legacy), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
            blocks2 = pb.sam_blocks(jpeg, self.runner, OVERHEAD_POSE, 200, 15000)
        self.assertEqual(len(blocks2), 1)
        self.assertEqual(blocks2[0]["colour"], "blue")

    # ------------------------------------------------------------------
    # L3: 0 detector hits falls back cleanly to FastSAM
    # ------------------------------------------------------------------
    def test_l3_zero_detector_hits_falls_back_to_fastsam(self):
        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        m_blue = _make_rect_mask(0.240, 0.590, 60, 46)
        _paint_block(img, m_blue, (200, 60, 25))
        jpeg = _encode_bgr(img)

        pb.DETECTOR["path"] = "fake_detector.pt"
        for empty_shape in ((0, 1, 1), (0, H, W)):
            pb._DET_CACHE.clear()
            pb._DET_AUDIT_SEEN.clear()
            pb.DET_STATS["empty_fallbacks"] = 0
            det_empty = (
                np.zeros(empty_shape, dtype=np.uint8),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=str),
            )
            fs_calls = []

            def fake_fastsam(j):
                fs_calls.append(True)
                return np.stack([m_blue], axis=0)

            with mock.patch.object(pb, "detector_blocks", return_value=det_empty), \
                 mock.patch.object(pb, "fastsam_masks", side_effect=fake_fastsam), \
                 mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
                blocks = pb.sam_blocks(jpeg, self.runner, OVERHEAD_POSE, 200, 15000)

            self.assertEqual(len(fs_calls), 1, f"FastSAM was skipped on empty detector shape {empty_shape}")
            self.assertIsNotNone(blocks)
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0]["colour"], "blue")
            self.assertFalse(blocks[0].get("from_det", False))
            self.assertEqual(pb.DET_STATS["empty_fallbacks"], 1)

    # ------------------------------------------------------------------
    # L4: Colour sanity check rejects grey floor, shadow, and pink fingertip phantoms
    # ------------------------------------------------------------------
    def test_l4_colour_sanity_rejects_grey_floor_shadow_and_pink_fingertip_phantoms(self):
        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)  # grey bin floor
        m_grey = _make_rect_mask(0.180, 0.500, 60, 46)
        m_shadow = _make_rect_mask(0.240, 0.500, 60, 46)
        m_pink = _make_rect_mask(0.300, 0.500, 60, 46)
        m_real = _make_rect_mask(0.240, 0.620, 60, 46)
        _paint_block(img, m_shadow, (85, 85, 85))    # floor shadow (medium grey, not black block)
        _paint_block(img, m_pink, (180, 70, 235))    # pink fingertip (H~157, S~179, V~235)
        _paint_block(img, m_real, (200, 60, 25))     # real blue block
        jpeg = _encode_bgr(img)

        pb.DETECTOR["path"] = "fake_detector.pt"
        det_out = (
            np.stack([m_grey, m_shadow, m_pink, m_real], axis=0),
            np.array([4, 3, 4, 0], dtype=np.int32),
            np.array([0.85, 0.80, 0.90, 0.88], dtype=np.float32),
            np.array(["beige_open", "black_closed", "beige_open", "blue_open"]),
        )
        with mock.patch.object(pb, "detector_blocks", return_value=det_out), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
            blocks = pb.sam_blocks(jpeg, self.runner, OVERHEAD_POSE, 200, 15000)

        self.assertEqual(len(blocks), 1, f"expected only real blue block, got {[(b['colour'], b['px']) for b in blocks]}")
        self.assertEqual(blocks[0]["colour"], "blue")
        self.assertEqual(pb.DET_STATS["phantoms"], 3)

    # ------------------------------------------------------------------
    # L5: Startup check + bounded timeout / graceful fallback
    # ------------------------------------------------------------------
    def test_l5_missing_model_path_fails_cleanly_and_falls_back(self):
        missing = os.path.join(self._tmpdir.name, "does_not_exist.pt")
        ok, why = pb.check_detector_ready(missing)
        self.assertFalse(ok)
        self.assertIn("not found", why)

        # seg_masks.model() also fails fast on missing model file (never tries hub download)
        seg_masks.DETECTOR = missing
        seg_masks.MODEL = None
        with self.assertRaises(FileNotFoundError):
            seg_masks.model()

        # detector_blocks disables itself cleanly without spawning a subprocess, and sam_blocks falls back to FastSAM
        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        m_blue = _make_rect_mask(0.240, 0.590, 60, 46)
        _paint_block(img, m_blue, (200, 60, 25))
        jpeg = _encode_bgr(img)

        pb.DETECTOR["path"] = missing
        pb.DETECTOR["proc"] = None
        with mock.patch("subprocess.Popen", side_effect=AssertionError("should not spawn Popen for missing model")), \
             mock.patch.object(pb, "fastsam_masks", return_value=np.stack([m_blue], axis=0)), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)):
            blocks = pb.sam_blocks(jpeg, self.runner, OVERHEAD_POSE, 200, 15000)

        self.assertIs(pb.DETECTOR["proc"], False)
        self.assertEqual(pb.DET_STATS["errors"], 1)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["colour"], "blue")

    def test_l5_hung_detector_times_out_and_cleans_up_without_hanging(self):
        fake_weights = Path(self._tmpdir.name) / "weights.pt"
        fake_weights.write_bytes(b"fake")
        pb.DETECTOR["path"] = str(fake_weights)
        pb.DETECTOR["proc"] = None
        pb.FASTSAM_PY = sys.executable
        pb.FASTSAM_SCRIPT = str(ROOT / "scripts" / "seg_masks.py")

        r_fd, w_fd = os.pipe()
        r_stream = os.fdopen(r_fd, "r")
        killed = {"terminated": False}

        class _HungProc:
            def __init__(self):
                self.stdout = r_stream
                self.stdin = io.StringIO()

            def terminate(self):
                killed["terminated"] = True

            def wait(self, timeout=None):
                return 0

            def kill(self):
                killed["terminated"] = True

        try:
            with mock.patch.object(pb, "DETECTOR_START_TIMEOUT_S", 0.05), \
                 mock.patch("subprocess.Popen", return_value=_HungProc()):
                t0 = time.monotonic()
                res = pb.detector_blocks(b"fakejpeg")
                dt = time.monotonic() - t0
        finally:
            r_stream.close()
            os.close(w_fd)

        self.assertIsNone(res)
        self.assertLess(dt, 1.0, f"detector startup hung for {dt:.2f} s instead of timing out quickly")
        self.assertTrue(killed["terminated"], "hung detector subprocess was not terminated")
        self.assertIs(pb.DETECTOR["proc"], False)
        self.assertEqual(pb.DET_STATS["errors"], 1)

    # ------------------------------------------------------------------
    # L6: Stats recording (no triple-counting) & --detector OFF invariant
    # ------------------------------------------------------------------
    def test_l6_stats_recorded_once_per_photo_and_detector_off_invariant(self):
        self.assertIs(pb.STATS["detector"], pb.DET_STATS)

        img = np.full((H, W, 3), (130, 128, 125), dtype=np.uint8)
        m_real = _make_rect_mask(0.240, 0.590, 60, 46)
        m_pink = _make_rect_mask(0.180, 0.520, 60, 46)
        m_unk = _make_rect_mask(0.300, 0.650, 60, 46)
        _paint_block(img, m_real, (200, 60, 25))
        _paint_block(img, m_pink, (180, 70, 235))
        _paint_block(img, m_unk, (200, 60, 25))
        jpeg = _encode_bgr(img)

        # Part A: --detector OFF invariant (detector_blocks never called, stats stay 0)
        with mock.patch.object(pb, "detector_blocks", side_effect=AssertionError("detector called while OFF")), \
             mock.patch.object(pb, "fastsam_masks", return_value=np.stack([m_real], axis=0)), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)), \
             mock.patch.object(pb, "check_pose", return_value=([0.24, 0.59, 0.30], [1.0, 0.0, 0.0, 0.0])), \
             mock.patch.object(pb, "annotate_survey"):
            pb.block_floor_points(jpeg, self.runner, OVERHEAD_POSE)
            ranked_off, _ = pb.survey2(self.cell, self.runner, "any", jpeg)
        self.assertEqual(len(ranked_off), 1)
        self.assertEqual(pb.DET_STATS["calls"], 0)
        self.assertEqual(pb.DET_STATS["detections"], 0)

        # Part B: --detector ON -> block_floor_points + survey2 (blue/black/beige) counts photo ONCE
        pb.DETECTOR["path"] = "fake_detector.pt"
        det_out = (
            np.stack([m_real, m_pink, m_unk], axis=0),
            np.array([0, 4, 9], dtype=np.int32),
            np.array([0.92, 0.85, 0.77], dtype=np.float32),
            np.array(["blue_open", "beige_open", "unknown_obj"]),
        )
        with mock.patch.object(pb, "detector_blocks", return_value=det_out), \
             mock.patch.object(pb, "fastsam_masks", return_value=np.stack([m_real], axis=0)), \
             mock.patch.object(pb, "gripper_free_mask", return_value=np.ones((H, W), dtype=np.uint8)), \
             mock.patch.object(pb, "check_pose", return_value=([0.24, 0.59, 0.30], [1.0, 0.0, 0.0, 0.0])), \
             mock.patch.object(pb, "annotate_survey"):
            pb.block_floor_points(jpeg, self.runner, OVERHEAD_POSE)
            pb.survey2(self.cell, self.runner, "any", jpeg)

        self.assertEqual(pb.DET_STATS["calls"], 1)
        self.assertEqual(pb.DET_STATS["detections"], 3)
        self.assertEqual(pb.DET_STATS["phantoms"], 1)
        self.assertEqual(pb.DET_STATS["unknown_cls"], 1)


if __name__ == "__main__":
    unittest.main()
