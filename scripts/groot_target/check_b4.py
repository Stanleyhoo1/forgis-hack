#!/usr/bin/env python3
"""Check B4/real (build_b4.py) against B/real: for a few episodes, recompute the warp's frame selection, then (1) parquet rows ==
original rows at the selected frames (state, action), frame_index/timestamp/index consistent; (2) every B4 video frame
matches the original video's selected frame (mean abs diff, vs the neighbouring frames as a control).
Usage: check_b3.py [episodes...]   (GR00T venv python)"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/opt/dlami/nvme/tgt/B4")
from build_b4 import warp_indices, W, H  # noqa: E402

B, B3 = Path("/opt/dlami/nvme/tgt/B/real"), Path("/opt/dlami/nvme/tgt/B4/real")
rep = json.load(open("/opt/dlami/nvme/tgt/B4/build_report.json")); a = rep["args"]
info = json.load(open(B3 / "meta/info.json"))
eps3 = [json.loads(l) for l in open(B3 / "meta/episodes.jsonl")]

def frames(p):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(p), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.int16)

off = 0
offs = {}
for e in eps3:
    offs[e["episode_index"]] = off; off += e["length"]
assert off == info["total_frames"]
for ep in [int(x) for x in sys.argv[1:]] or [0, 17, 46]:
    f = f"data/chunk-000/episode_{ep:06d}.parquet"
    d0, d3 = pd.read_parquet(B / f), pd.read_parquet(B3 / f)
    s0, a0 = np.stack(d0["observation.state"].to_numpy()), np.stack(d0["action"].to_numpy())
    sel = warp_indices(s0[:, :6].astype(np.float64), a["K"], a["vcap"], a["idle"], a["keep_end"],
                       a0[:, :6].astype(np.float64), a["hard"])
    s3, a3 = np.stack(d3["observation.state"].to_numpy()), np.stack(d3["action"].to_numpy())
    assert len(sel) == len(d3) == eps3[ep]["length"], (len(sel), len(d3))
    assert np.array_equal(s3, s0[sel]) and np.array_equal(a3, a0[sel])
    assert (d3["frame_index"].to_numpy() == np.arange(len(d3))).all()
    assert np.allclose(d3["timestamp"].to_numpy(), np.arange(len(d3)) / 15, atol=1e-5)
    assert (d3["index"].to_numpy() == offs[ep] + np.arange(len(d3))).all()
    assert d3["next.done"].sum() == 1 and d3["next.done"].iloc[-1]
    vq0 = np.abs(np.diff(s0[:, :6].astype(np.float64), axis=0)).max(1) * 15
    hs = np.where(vq0 >= a["idle"])[0][-1] + 1  # first interval of the trailing still run (final hover hold)
    kept = np.sum(sel > hs)
    assert kept == len(d0) - 1 - hs and np.array_equal(sel[-kept:], np.arange(hs + 1, len(d0))), (kept, hs)
    print(f"ep {ep}: whole final hover hold kept: {kept} of {len(d0) - 1 - hs} still frames, consecutive at 15 fps")
    sp = np.abs(np.diff(np.concatenate([s3[:, :6], a3[:, :6]], 1), axis=0)).max(1) * 15
    for cam in ("observation.images.cam1", "observation.images.cam2"):
        v0 = frames(B / f"videos/chunk-000/{cam}/episode_{ep:06d}.mp4")
        v3 = frames(B3 / f"videos/chunk-000/{cam}/episode_{ep:06d}.mp4")
        assert len(v3) == len(sel)
        same = np.array([np.abs(v3[j] - v0[i]).mean() for j, i in enumerate(sel)])
        nb = np.array([np.abs(v3[j] - v0[min(i + 3, len(v0) - 1)]).mean() for j, i in enumerate(sel)])
        print(f"ep {ep} {cam[-4:]}: {len(v0)}->{len(v3)} frames; mean|diff| to selected frame {same.mean():.2f} "
              f"(max {same.max():.2f}), to selected+3 {nb.mean():.2f}")
    print(f"ep {ep}: parquet ok, rows {len(d0)}->{len(d3)}, max step speed (state|action) {sp.max():.3f} rad/s, "
          f"target {s3[0, 7:9]} constant {np.ptp(s3[:, 7:9], 0).max() == 0}")
print("CHECK_OK")
