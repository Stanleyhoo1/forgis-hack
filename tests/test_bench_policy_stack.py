"""Comprehensive offline tests for scripts/bench_policy_stack.py (Increment 4).

Exercises all 3 subcommands (health, replay-safety, latency-gate), real forgis.fk.check_batch()
unsafe vs safe trajectory detection, forgis.groot_client.GrootPolicy over local ZMQ + JPEG q90,
forgis.camera_view crop/resize, CosmosReason2Inspector against local OpenAI-compatible HTTP stub,
strict API token redaction, bad/NaN action handling, sequential vs parallel capture speedup, and
PASS/FAIL exit codes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import bench_policy_stack as bps  # noqa: E402
from forgis import fk  # noqa: E402

TABLE_Z = 0.0035


def _write_video(path: Path, frames_bgr: list[np.ndarray], fps: float = 15.0) -> str:
    """Write a real multi-frame video file (MP4 when OpenCV is installed, else multi-frame TIFF via Pillow)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2

        h, w = frames_bgr[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
        if writer.isOpened():
            try:
                for frame in frames_bgr:
                    writer.write(frame)
            finally:
                writer.release()
            return "mp4"
    except ImportError:
        pass

    from PIL import Image

    tiff_path = path.with_suffix(".tiff")
    pil_frames = [Image.fromarray(frame[..., ::-1]) for frame in frames_bgr]
    pil_frames[0].save(tiff_path, save_all=True, append_images=pil_frames[1:])
    return "tiff"


def _make_lerobot_dataset(root: Path, n_frames: int = 32, fps: float = 15.0) -> Path:
    """Create a real LeRobot v2 dataset matching scripts/mcap_to_lerobot.py's exact schema."""
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)

    # Smooth, slow, FK-safe trajectory around UR12e_2 HOME (~0.075 rad/s << 0.5 rad/s cap).
    base = bps.HOME_JOINTS_RAD.copy()
    states = np.zeros((n_frames, 7), dtype=np.float32)
    actions = np.zeros((n_frames, 7), dtype=np.float32)
    for t in range(n_frames):
        q = base.copy()
        q[5] += 0.005 * t  # slow wrist_3 rotation keeps TCP/arm well above table and inside workspace
        q_next = base.copy()
        q_next[5] += 0.005 * min(t + 1, n_frames - 1)
        g = 0.0 if t < n_frames // 2 else 1.0
        g_next = 0.0 if min(t + 1, n_frames - 1) < n_frames // 2 else 1.0
        states[t, :6] = q
        states[t, 6] = g
        actions[t, :6] = q_next
        actions[t, 6] = g_next

    task_text = "approach and inspect the blue terminal block"
    pq_path = root / "data/chunk-000/episode_000000.parquet"
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "observation.state": list(states),
        "action": list(actions),
        "timestamp": (np.arange(n_frames) / fps).astype(np.float32),
        "frame_index": np.arange(n_frames, dtype=np.int64),
        "episode_index": np.zeros(n_frames, dtype=np.int64),
        "index": np.arange(n_frames, dtype=np.int64),
        "task_index": np.zeros(n_frames, dtype=np.int64),
        "next.reward": np.zeros(n_frames, dtype=np.float32),
        "next.done": np.arange(n_frames) == n_frames - 1,
    })
    df.to_parquet(pq_path)

    frame_cam1 = bps.make_synthetic_bgr(160, 120, (170, 95, 45))
    frame_cam2 = bps.make_synthetic_bgr(160, 120, (140, 110, 60))
    ext = _write_video(root / "videos/chunk-000/observation.images.cam1/episode_000000.mp4", [frame_cam1] * n_frames, fps)
    _write_video(root / "videos/chunk-000/observation.images.cam2/episode_000000.mp4", [frame_cam2] * n_frames, fps)

    (meta / "info.json").write_text(
        json.dumps({
            "codebase_version": "v2.1",
            "robot_type": "ur12e",
            "total_episodes": 1,
            "total_frames": n_frames,
            "total_tasks": 1,
            "total_videos": 2,
            "total_chunks": 1,
            "chunks_size": 1000,
            "fps": fps,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": f"videos/chunk-{{episode_chunk:03d}}/{{video_key}}/episode_{{episode_index:06d}}.{ext}",
        }, indent=2),
        encoding="utf-8",
    )
    (meta / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "tasks": [task_text], "length": n_frames, "source": "ep_smoke_00"}) + "\n",
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task_text}) + "\n",
        encoding="utf-8",
    )
    return root


# ---------------------------------------------------------------------------
# 1. CLI help & JSON flag placement
# ---------------------------------------------------------------------------

def test_cli_help_exits_zero():
    for argv in (["--help"], ["health", "--help"], ["replay-safety", "--help"], ["latency-gate", "--help"]):
        with pytest.raises(SystemExit) as exc:
            bps.main(argv)
        assert exc.value.code == 0


# ---------------------------------------------------------------------------
# 2. health subcommand tests
# ---------------------------------------------------------------------------

def test_health_mock_groot_and_reason_pass_and_redact_tokens(tmp_path: Path, capsys):
    groot_secret = "SUPER_SECRET_GROOT_TOKEN_98765"
    reason_secret = "SUPER_SECRET_REASON_KEY_54321"
    json_path = tmp_path / "health_report.json"

    # Also verifies --json-out BEFORE subcommand works properly.
    rc = bps.main([
        "--json-out", str(json_path),
        "health",
        "--mock-groot",
        "--token", groot_secret,
        "--jpeg", "90",
        "--runs", "3",
        "--mock-reason",
        "--reason-api-key", reason_secret,
        "--reason-max-latency-s", "3.0",
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert json_path.is_file()

    raw_json = json_path.read_text(encoding="utf-8")
    # Strict secret redaction: secrets must NEVER appear in stdout, stderr, or JSON output.
    for blob in (captured.out, captured.err, raw_json):
        assert groot_secret not in blob
        assert reason_secret not in blob

    data = json.loads(raw_json)
    assert data["passed"] is True
    assert data["groot"]["ping_ok"] is True
    assert data["groot"]["auth_configured"] is True
    assert data["groot"]["jpeg_quality"] == 90
    assert data["groot"]["jpeg_frames_decoded"] == 6  # 3 runs * 2 cameras
    assert data["groot"]["action_shape"] == [16, 6]
    assert data["groot"]["finite_ok"] is True
    assert data["groot"]["shape_ok"] is True
    assert data["groot"]["passed"] is True

    assert data["cosmos_reason"]["models_ok"] is True
    assert data["cosmos_reason"]["auth_configured"] is True
    assert data["cosmos_reason"]["infer_ok"] is True
    assert data["cosmos_reason"]["latency_ok"] is True
    assert data["cosmos_reason"]["verdict"]["color"] == "blue"
    assert data["cosmos_reason"]["verdict"]["intact"] is True
    assert data["cosmos_reason"]["passed"] is True


def test_health_wrong_groot_token_fails_without_leaking_secret(tmp_path: Path, capsys):
    server_secret = "REAL_SERVER_TOKEN_XYZ"
    wrong_secret = "WRONG_CLIENT_TOKEN_ABC"
    json_path = tmp_path / "health_bad_auth.json"

    with bps.MockGrootServer(api_token=server_secret) as srv:
        rc = bps.main([
            "health",
            "--host", "127.0.0.1",
            "--port", str(srv.port),
            "--token", wrong_secret,
            "--json-out", str(json_path),
        ])

    captured = capsys.readouterr()
    raw_json = json_path.read_text(encoding="utf-8")
    assert rc == 1
    for blob in (captured.out, captured.err, raw_json):
        assert server_secret not in blob
        assert wrong_secret not in blob
    data = json.loads(raw_json)
    assert data["passed"] is False
    assert data["groot"]["ping_ok"] is False
    assert data["groot"]["errors"]


def test_health_wrong_reason_api_key_fails_without_leaking_secret(tmp_path: Path, capsys):
    server_key = "REAL_REASON_API_KEY_111"
    wrong_key = "WRONG_REASON_API_KEY_222"
    json_path = tmp_path / "reason_bad_auth.json"

    with bps.MockReasonServer(api_key=server_key) as rsrv:
        rc = bps.main([
            "health",
            "--skip-groot",
            "--reason-url", rsrv.base_url,
            "--reason-api-key", wrong_key,
            "--json-out", str(json_path),
        ])

    captured = capsys.readouterr()
    raw_json = json_path.read_text(encoding="utf-8")
    assert rc == 1
    for blob in (captured.out, captured.err, raw_json):
        assert server_key not in blob
        assert wrong_key not in blob
    data = json.loads(raw_json)
    assert data["passed"] is False
    assert data["cosmos_reason"]["models_ok"] is False
    assert data["cosmos_reason"]["errors"]


def test_health_nan_and_bad_shape_actions_fail(tmp_path: Path):
    nan_json = tmp_path / "health_nan.json"
    rc_nan = bps.main([
        "health", "--mock-groot", "--mock-groot-fault", "nan", "--runs", "2", "--json-out", str(nan_json)
    ])
    assert rc_nan == 1
    d_nan = json.loads(nan_json.read_text(encoding="utf-8"))
    assert d_nan["passed"] is False
    assert d_nan["groot"]["finite_ok"] is False
    assert any("non-finite" in e for e in d_nan["groot"]["errors"])

    shape_json = tmp_path / "health_shape.json"
    rc_shape = bps.main([
        "health", "--mock-groot", "--mock-groot-fault", "bad_shape", "--runs", "2", "--json-out", str(shape_json)
    ])
    assert rc_shape == 1
    d_shape = json.loads(shape_json.read_text(encoding="utf-8"))
    assert d_shape["passed"] is False
    assert d_shape["groot"]["shape_ok"] is False
    assert any("shape" in e for e in d_shape["groot"]["errors"])


def test_health_reason_latency_gate_and_bad_json_fail(tmp_path: Path):
    slow_json = tmp_path / "reason_slow.json"
    rc_slow = bps.main([
        "health",
        "--skip-groot",
        "--mock-reason",
        "--mock-reason-delay-ms", "120",
        "--reason-max-latency-s", "0.05",
        "--json-out", str(slow_json),
    ])
    assert rc_slow == 1
    d_slow = json.loads(slow_json.read_text(encoding="utf-8"))
    assert d_slow["passed"] is False
    assert d_slow["cosmos_reason"]["models_ok"] is True
    assert d_slow["cosmos_reason"]["infer_ok"] is True
    assert d_slow["cosmos_reason"]["latency_ok"] is False

    bad_json = tmp_path / "reason_bad_json.json"
    rc_bad = bps.main([
        "health",
        "--skip-groot",
        "--mock-reason",
        "--mock-reason-fault", "bad_json",
        "--json-out", str(bad_json),
    ])
    assert rc_bad == 1
    d_bad = json.loads(bad_json.read_text(encoding="utf-8"))
    assert d_bad["passed"] is False
    assert d_bad["cosmos_reason"]["infer_ok"] is False


# ---------------------------------------------------------------------------
# 3. replay-safety subcommand tests (real forgis.fk.check_batch)
# ---------------------------------------------------------------------------

def test_replay_safety_gt_safe_passes_fk_and_zero_error(tmp_path: Path):
    ds = _make_lerobot_dataset(tmp_path / "heldout", n_frames=32)
    out_json = tmp_path / "replay_safe.json"

    rc = bps.main([
        "replay-safety",
        str(ds),
        "--mock-policy", "gt",
        "--stride", "8",
        "--table-z", str(TABLE_Z),
        "--json-out", str(out_json),
    ])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["total_chunks"] == 4
    assert data["fk_safe_chunks"] == 4
    assert data["fk_pass_rate"] == 1.0
    assert data["open_loop_metrics"]["joint_mae_rad"] == 0.0
    assert data["open_loop_metrics"]["joint_mse_rad2"] == 0.0
    assert data["open_loop_metrics"]["gripper_mae"] == 0.0
    assert set(data["open_loop_metrics"]["per_joint_mae_rad"].keys()) == set(bps.JOINT_NAMES)


def test_replay_safety_live_zmq_groot_server_passes(tmp_path: Path):
    ds = _make_lerobot_dataset(tmp_path / "heldout_zmq", n_frames=20)
    out_json = tmp_path / "replay_zmq.json"
    secret = "REPLAY_ZMQ_SECRET_999"

    with bps.MockGrootServer(api_token=secret, delay_s=0.002) as srv:
        rc = bps.main([
            "replay-safety",
            str(ds),
            "--host", "127.0.0.1",
            "--port", str(srv.port),
            "--token", secret,
            "--jpeg", "90",
            "--stride", "10",
            "--table-z", str(TABLE_Z),
            "--json-out", str(out_json),
        ])
        assert srv.jpeg_frames_decoded > 0

    raw = out_json.read_text(encoding="utf-8")
    assert secret not in raw
    assert rc == 0
    data = json.loads(raw)
    assert data["passed"] is True
    assert data["fk_pass_rate"] == 1.0
    assert data["open_loop_metrics"]["joint_mae_rad"] is not None
    assert data["open_loop_metrics"]["gripper_mae"] is not None


@pytest.mark.parametrize(
    ("mock_mode", "expected_category"),
    [
        ("unsafe-floor", "floor_clearance"),
        ("unsafe-speed", "servo_speed_cap"),
        ("unsafe-workspace", "workspace_bounds"),
        ("nan", "shape_or_non_finite"),
    ],
)
def test_replay_safety_detects_real_fk_violations(tmp_path: Path, mock_mode: str, expected_category: str):
    ds = _make_lerobot_dataset(tmp_path / f"heldout_{mock_mode}", n_frames=20)
    out_json = tmp_path / f"replay_{mock_mode}.json"

    rc = bps.main([
        "replay-safety",
        str(ds),
        "--mock-policy", mock_mode,
        "--stride", "16",
        "--table-z", str(TABLE_Z),
        "--json-out", str(out_json),
    ])
    assert rc == 1
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["passed"] is False
    assert data["fk_pass_rate"] == 0.0
    assert data["fk_unsafe_chunks"] == data["total_chunks"]
    cats = data["violation_breakdown"]["unsafe_chunks_by_category"]
    assert expected_category in cats and cats[expected_category] > 0
    if mock_mode == "nan":
        assert data["non_finite_chunks"] > 0


def test_replay_safety_missing_floor_fails_closed(tmp_path: Path):
    ds = _make_lerobot_dataset(tmp_path / "heldout_nofloor", n_frames=16)
    out_json = tmp_path / "replay_nofloor.json"
    missing_floor = tmp_path / "nonexistent_floor.json"

    rc = bps.main([
        "replay-safety",
        str(ds),
        "--mock-policy", "gt",
        "--stride", "16",
        "--floor", str(missing_floor),
        "--json-out", str(out_json),
    ])
    assert rc == 1
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["passed"] is False
    assert data["fk_pass_rate"] == 0.0
    assert "config_or_fence_error" in data["violation_breakdown"]["unsafe_chunks_by_category"]


# ---------------------------------------------------------------------------
# 4. latency-gate subcommand tests
# ---------------------------------------------------------------------------

def test_latency_gate_sequential_vs_parallel_speedup_and_pass(tmp_path: Path, capsys):
    out_json = tmp_path / "latency_pass.json"
    secret = "LATENCY_GATE_TOKEN_777"

    rc = bps.main([
        "latency-gate",
        "--mock-cell",
        "--mock-cam-delay-ms", "60",
        "--mock-groot",
        "--mock-groot-delay-ms", "5",
        "--token", secret,
        "--runs", "5",
        "--warmup", "1",
        "--dry-servo",
        "--table-z", str(TABLE_Z),
        "--json-out", str(out_json),
    ])
    captured = capsys.readouterr()
    raw = out_json.read_text(encoding="utf-8")
    assert secret not in captured.out
    assert secret not in raw
    assert rc == 0

    data = json.loads(raw)
    assert data["passed"] is True
    assert "cam1" in data["camera_views_applied"]
    assert data["gates"]["target_pass"] is True
    assert data["gates"]["horizon_pass"] is True
    assert data["dry_servo"]["passed"] is True
    assert data["dry_servo"]["fk_ok"] is True
    assert data["dry_servo"]["servo_start_ok"] is True
    assert data["dry_servo"]["servo_stop_ok"] is True

    seq_cap = data["modes"]["sequential"]["stages"]["capture"]["p50_ms"]
    par_cap = data["modes"]["parallel"]["stages"]["capture"]["p50_ms"]
    assert seq_cap > par_cap
    assert data["speedup"]["capture_p50_x"] >= 1.35
    # Verify every stage breakdown is populated.
    for mode in ("sequential", "parallel"):
        for stage in ("capture", "preprocess", "jpeg_encode", "groot_rtt", "total"):
            assert data["modes"][mode]["stages"][stage]["n"] == 5


def test_latency_gate_fails_when_exceeding_target_and_horizon(tmp_path: Path):
    out_json = tmp_path / "latency_fail.json"
    rc = bps.main([
        "latency-gate",
        "--mode", "parallel",
        "--mock-cell",
        "--mock-cam-delay-ms", "50",
        "--mock-groot",
        "--mock-groot-delay-ms", "40",
        "--runs", "3",
        "--warmup", "0",
        "--target-s", "0.05",
        "--horizon-s", "0.08",
        "--json-out", str(out_json),
    ])
    assert rc == 1
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["passed"] is False
    assert data["gates"]["target_pass"] is False
    assert data["gates"]["horizon_pass"] is False


def test_latency_gate_nan_action_and_uncalibrated_dry_servo_fail(tmp_path: Path):
    nan_json = tmp_path / "latency_nan.json"
    rc_nan = bps.main([
        "latency-gate",
        "--mode", "parallel",
        "--mock-cell",
        "--mock-cam-delay-ms", "5",
        "--mock-groot",
        "--mock-groot-fault", "nan",
        "--runs", "2",
        "--warmup", "0",
        "--json-out", str(nan_json),
    ])
    assert rc_nan == 1
    d_nan = json.loads(nan_json.read_text(encoding="utf-8"))
    assert d_nan["passed"] is False
    assert any("non-finite" in e for e in d_nan["errors"])

    # --dry-servo with missing floor.json must refuse servo via forgis.fk and fail closed.
    dry_json = tmp_path / "latency_dry_refused.json"
    rc_dry = bps.main([
        "latency-gate",
        "--mode", "parallel",
        "--mock-cell",
        "--mock-cam-delay-ms", "5",
        "--mock-groot",
        "--runs", "2",
        "--warmup", "0",
        "--dry-servo",
        "--floor", str(tmp_path / "missing_floor.json"),
        "--json-out", str(dry_json),
    ])
    assert rc_dry == 1
    d_dry = json.loads(dry_json.read_text(encoding="utf-8"))
    assert d_dry["passed"] is False
    assert d_dry["dry_servo"]["fk_ok"] is False
    assert d_dry["dry_servo"]["sent"] is False


def test_dry_servo_enforces_servo_start_before_servo_and_stop_ordering():
    cell = bps.MockCell(cam_delay_s=0.0, servo_delay_s=0.0)
    # Calling servo() before servo_start() must raise (matching live UR12e cell_api behavior).
    with pytest.raises(RuntimeError, match="servo_start"):
        cell.servo([0.1], [cell.joints_rad.tolist()])

    floor = {"table_plane_abc": [0.0, 0.0, TABLE_Z], "table_z_m": TABLE_Z}
    res = bps._run_dry_servo_check(cell, floor=floor)
    assert res["passed"] is True
    assert res["fk_ok"] is True
    assert res["servo_start_ok"] is True
    assert res["sent"] is True
    assert res["servo_stop_ok"] is True
    assert cell.servo_events == ["servo_start", "servo", "servo_stop"]
    assert cell.state()["mode"] == "ready"


def test_latency_gate_forwards_live_gripper_width():
    # width = 0.035 m with open_m=0.140, closed_m=0.0 -> (0.140 - 0.035) / 0.140 = 0.75 (not 0.0!)
    cell = bps.MockCell(cam_delay_s=0.002, gripper_width_m=0.035)
    views = bps.load_views()
    with bps.MockGrootServer(delay_s=0.001) as srv:
        policy = bps.GrootPolicy(
            host="127.0.0.1",
            port=srv.port,
            timeout_ms=3000,
            open_m=0.140,
            closed_m=0.0,
            jpeg_quality=90,
        )
        try:
            res = bps._run_latency_mode(
                mode="parallel",
                control_cell=cell,
                cam_cells={"cam1": cell, "cam2": cell},
                policy=policy,
                views=views,
                policy_size=bps.DEFAULT_POLICY_SIZE,
                jpeg_quality=90,
                task=bps.DEFAULT_TASK,
                runs=2,
                warmup=0,
                expected_horizon=16,
                expected_dof=6,
            )
        finally:
            policy.close()
        assert res["errors"] == []
        assert srv.last_state_gripper is not None
        assert abs(srv.last_state_gripper - 0.75) < 1e-5


def test_latency_gate_live_cell_timeout_defaults_and_overrides():
    parser = bps.build_parser()
    defaults = parser.parse_args(["latency-gate"])
    assert defaults.cell_timeout_cam_s == 15.0
    assert defaults.cell_timeout_control_s == 2.0

    custom = parser.parse_args(["latency-gate", "--cell-timeout-cam-s", "20.5", "--cell-timeout-control-s", "3.5"])
    assert custom.cell_timeout_cam_s == 20.5
    assert custom.cell_timeout_control_s == 3.5

