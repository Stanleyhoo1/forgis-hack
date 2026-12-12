"""cam1's policy crop (config/cameras.json, forgis/camera_view.py): the converter and the live runner must see the
same pixels, or the policy is served a different picture from the one it was trained on."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))  # mcap_episode: writes a real MCAP episode

from forgis.camera_view import View, apply_view, crop_box, ffmpeg_filter, load_views  # noqa: E402
from forgis.orchestrator import LiveCellPolicyRunner  # noqa: E402

HAVE_CONVERTER_DEPS = all(importlib.util.find_spec(m) for m in ("pandas", "PIL", "mcap")) and shutil.which("ffmpeg")


def scene(width: int = 640, height: int = 480) -> np.ndarray:
    """A frame with large, distinct blocks, so a wrong crop or a missing flip shows up as a big difference."""
    img = np.zeros((height, width, 3), np.uint8)
    for i, colour in enumerate([(200, 40, 40), (40, 200, 40), (40, 40, 200), (220, 220, 40)]):
        x, y = (i % 2) * width // 2, (i // 2) * height // 2
        img[y:y + height // 2, x:x + width // 2] = colour
    cv2.circle(img, (int(width * 0.45), int(height * 0.7)), height // 8, (255, 255, 255), -1)
    return img


class CameraViewTest(unittest.TestCase):
    def test_config_crops_cam1_on_the_upright_frame(self) -> None:
        views = load_views()
        self.assertIn("cam1", views)
        self.assertTrue(views["cam1"].needs_flip)
        self.assertNotIn("cam2", views)  # the wrist camera is never cropped

    def test_box_is_even_and_inside_every_frame_size(self) -> None:
        view = load_views()["cam1"]
        for w, h in ((640, 480), (1024, 768), (2048, 1536), (641, 479)):
            x, y, bw, bh = crop_box(view, w, h)
            self.assertTrue(all(v % 2 == 0 for v in (x, y, bw, bh)), (w, h))
            self.assertLessEqual(x + bw, w)
            self.assertLessEqual(y + bh, h)
        self.assertEqual(crop_box(view, 640, 480), (130, 222, 344, 258))

    def test_apply_view_keeps_the_size_and_the_crop(self) -> None:
        view, img = load_views()["cam1"], scene()
        out = apply_view(img, view)
        self.assertEqual(out.shape, img.shape)
        x, y, w, h = crop_box(view, 640, 480)
        expected = cv2.resize(img[y:y + h, x:x + w], (640, 480), interpolation=cv2.INTER_LINEAR)
        self.assertTrue(np.array_equal(out, expected))
        self.assertEqual(ffmpeg_filter(view, 640, 480), f"crop={w}:{h}:{x}:{y},scale=640:480:flags=bilinear")

    def test_bad_crop_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "cameras.json"
            bad.write_text('{"cam1": {"crop": [0.5, 0.2, 0.4, 1.0]}}')
            with self.assertRaises(ValueError):
                load_views(bad)
            self.assertEqual(load_views(Path(td) / "missing.json"), {})

    def test_live_runner_crops_cam1_only(self) -> None:
        runner = LiveCellPolicyRunner(cell=object(), cam_cells={}, fk_checker=lambda *a: (True, ""))
        img = scene()
        self.assertTrue(np.array_equal(runner._policy_image("cam1", img), apply_view(img, load_views()["cam1"])))
        self.assertIs(runner._policy_image("cam2", img), img)
        no_crop = LiveCellPolicyRunner(cell=object(), cam_cells={}, fk_checker=lambda *a: (True, ""), camera_views={})
        self.assertIs(no_crop._policy_image("cam1", img), img)


@unittest.skipUnless(HAVE_CONVERTER_DEPS, "needs pandas, Pillow, mcap and ffmpeg (the converter's environment)")
class ConverterMatchesLiveRunnerTest(unittest.TestCase):
    def test_same_pixels_in_training_and_at_inference(self) -> None:
        import mcap_to_lerobot as m

        view = load_views()["cam1"]
        raw = cv2.rotate(scene(), cv2.ROTATE_180)  # cam1 is mounted upside down: the cell records it turned
        ok, jpeg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.assertTrue(ok)
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "cam1.mp4"
            m.encode([jpeg.tobytes()] * 3, mp4, 15.0, flip=True, crop=ffmpeg_filter(view, 640, 480))
            png = Path(td) / "frame.png"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-frames:v", "1", str(png)],
                           check=True)
            trained_on = cv2.imread(str(png))
        decoded = cv2.imdecode(np.frombuffer(jpeg.tobytes(), np.uint8), cv2.IMREAD_COLOR)
        served = apply_view(cv2.rotate(decoded, cv2.ROTATE_180), view)  # what LiveCellPolicyRunner feeds GR00T
        self.assertEqual(trained_on.shape, served.shape)
        diff = np.abs(trained_on.astype(int) - served.astype(int)).mean()
        self.assertLess(diff, 6.0, f"mean difference {diff:.1f} grey levels")  # only h264 + 4:2:0 loss left
        unflipped = apply_view(decoded, view)  # a missing flip or another crop is far off
        self.assertGreater(np.abs(trained_on.astype(int) - unflipped.astype(int)).mean(), 30.0)

    def test_command_line_crops_as_pipeline_sh_runs_it(self) -> None:
        import json

        import mcap_to_lerobot as m
        from mcap_episode import write_episode

        view = load_views()["cam1"]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "in" / "ep_001"
            write_episode(folder, "pick the blue terminal block and place it in the kit tray")
            out = Path(td) / "ds"
            self.assertEqual(m.main([str(folder), "--out", str(out), "--flip", "cam1"]), 0)  # as pipeline.sh
            shape = json.loads((out / "meta/info.json").read_text())["features"]["observation.images.cam1"]["shape"]
            views = json.loads((out / "meta/camera_views.json").read_text())
            self.assertEqual(views["cam1"]["box_px"], list(crop_box(view, shape[1], shape[0])))
            self.assertTrue(views["cam1"]["flipped"])
            video = next((out / "videos").rglob("observation.images.cam1/*.mp4"))
            cap = cv2.VideoCapture(str(video))
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(list(frame.shape), shape)  # cropped, then scaled back to the recorded size
            self.assertEqual(m.main([str(folder), "--out", str(Path(td) / "noflip")]), 1)  # crop needs the flip
            self.assertEqual(m.main([str(folder), "--out", str(Path(td) / "full"), "--flip", "cam1", "--no-crop"]), 0)
            self.assertEqual(json.loads((Path(td) / "full/meta/camera_views.json").read_text()), {})

    def test_writer_refuses_a_crop_on_an_unflipped_camera(self) -> None:
        import mcap_to_lerobot as m

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                m.Writer(Path(td), None, set(), load_views())
            m.Writer(Path(td), None, {"cam1"}, load_views())  # flipped: fine
            m.Writer(Path(td), None, set(), {})  # no crop: fine


if __name__ == "__main__":
    unittest.main()
