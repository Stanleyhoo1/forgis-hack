#!/usr/bin/env python3
"""Build B4's datasets = B3's (build_b3.py) EXCEPT that each real episode's WHOLE final hover hold is kept: every
interval of the trailing still run (max-abs joint speed of the measured state < --idle, from the last moving interval
to the end) keeps its original 1/15 s duration, instead of only the last --keep-end frames (B3 kept ~7 of a median 58).
Everything else as B3 (same K/vcap/hard/idle/keep-end; B4/sim = B/sim symlinked). B3's docstring follows.

B3: B/real and B/heldout TIME-WARPED so the real teleop demos move like the sim demos, + B3/sim
(= B/sim: meta copied, data/ and videos/ symlinked read-only, as B2/sim).

Warp per episode (q = observation.state[:, :6], d_i = max-abs joint change between original frames i and i+1):
  - idle intervals (d_i * 15 < --idle rad/s) get zero duration (dropped), except inside the last --keep-end frames
    (the hover hold at the episode's end is kept at original timing so stopping at the hover is still learned);
  - moving intervals are sped up by f_i = clip(vcap / (d_i * 15), 1, K): K x faster, but never faster than --vcap rad/s
    per step (max over joints), never slowed down;
  - speeds are max(state, action) per interval; after resampling, original frames are put back wherever a step
    exceeds --hard rad/s (0.35 = 70 % of the live 0.5 rad/s fence);
  - the warped timeline is resampled at 15 fps by picking, for each new tick n/15, the original frame with the nearest
    warped time (no interpolation: rows and video frames are real recorded ones); the first and last frames are kept.
Rows are the original rows at the picked frames (observation.state incl. state.target, action, task_index unchanged;
action[t] stays the command recorded at that frame), with frame_index/timestamp/index/next.done rewritten;
episodes.jsonl lengths and info.json total_frames updated; stats.json/relative_stats.json deleted (train_tgt.sh's
stats.py recomputes them). Videos (cam1 + cam2): decoded to raw yuv420p, the picked frames re-encoded
libx264 yuv420p (preset veryfast crf 18 g 15, 15 fps, tv/bt470bg tags like the originals).

  build_b4.py analyze [--K 4 --vcap 0.25 --hard 0.35 --idle 0.003 --keep-end 8]   metrics only (no writes)
  build_b4.py build   [same]  [--jobs 16]                               writes /opt/dlami/nvme/tgt/B4/{real,heldout,sim}
Run with the GR00T venv python.
"""
import argparse, concurrent.futures as cf, json, os, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, "/opt/dlami/nvme/tgt/ovr")
from forgis import fk  # noqa: E402

TGT = Path("/opt/dlami/nvme/tgt")
SRC, DST = TGT / "B", TGT / "B4"
FPS = 15.0
W, H = 640, 480
FRAME_BYTES = W * H * 3 // 2


def warp_indices(q: np.ndarray, K: float, vcap: float, idle: float, keep_end: int, act: np.ndarray | None = None,
                 hard: float = 0.35, keep_hold: bool = True) -> np.ndarray:
    n = len(q)
    if n < 2:
        return np.arange(n)
    vq = np.abs(np.diff(q, axis=0)).max(1) * FPS  # rad/s per interval (measured joints)
    v = vq if act is None else np.maximum(vq, np.abs(np.diff(act, axis=0)).max(1) * FPS)  # and the commands
    f = np.clip(vcap / np.maximum(v, 1e-9), 1.0, K)
    dur = (1.0 / FPS) / f
    dur[vq < idle] = 0.0
    tail = max(0, n - 1 - keep_end)
    dur[tail:] = np.where(vq[tail:] < idle, 1.0 / FPS, dur[tail:])  # keep the final hover hold at real timing
    if keep_hold:  # B4: and the WHOLE trailing still run (the final hover hold), not only the last keep_end frames
        moving = np.where(vq >= idle)[0]
        hold = moving[-1] + 1 if len(moving) else 0
        dur[hold:] = 1.0 / FPS
    T = np.concatenate([[0.0], np.cumsum(dur)])
    ticks = np.arange(0.0, T[-1] + 1e-9, 1.0 / FPS)
    sel = np.searchsorted(T, ticks)  # first original frame at or after the tick
    sel = np.clip(sel, 0, n - 1)
    # nearest of (sel-1, sel)
    prev = np.clip(sel - 1, 0, n - 1)
    use_prev = np.abs(T[prev] - ticks) < np.abs(T[sel] - ticks)
    sel = np.where(use_prev, prev, sel)
    sel = np.unique(np.concatenate([[0], sel, [n - 1]]))
    # nearest-frame picking and dropped idle gaps can join frames further apart than the cap: put original frames back
    # between any consecutive pair whose state or command step exceeds `hard` rad/s, until none does (or no gap left)
    both = q if act is None else np.concatenate([q, act], axis=1)
    for _ in range(64):
        step = np.abs(np.diff(both[sel], axis=0)).max(1) * FPS
        bad = np.where((step > hard) & (np.diff(sel) > 1))[0]
        if not len(bad):
            break
        sel = np.unique(np.concatenate([sel, (sel[bad] + sel[bad + 1]) // 2]))
    return sel


def chunk_metrics(st: np.ndarray, ac: np.ndarray):
    q, tgt = st[:, :6], st[0, 7:9]
    xy = np.array([fk.fk(r)[:3, 3] for r in q])[:, :2]
    mv, frac = [], []
    for t in range(0, len(xy) - 16, 4):
        rem = np.linalg.norm(tgt - xy[t])
        if rem < 0.03:
            continue
        mv.append(np.linalg.norm(xy[t + 16] - xy[t]))
        frac.append((rem - np.linalg.norm(tgt - xy[t + 16])) / rem)
    sp = np.abs(np.diff(q, axis=0)).max(1) * FPS
    asp = np.abs(np.diff(ac[:, :6], axis=0)).max(1) * FPS
    jump = np.abs(ac[:, :6] - q).max(1)
    return mv, frac, sp, asp, jump


def load(ds: Path, ep: int, info: dict):
    p = ds / info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep)
    df = pd.read_parquet(p)
    return p, np.stack(df["observation.state"].to_numpy()), np.stack(df["action"].to_numpy())


def analyze(a, name="real"):
    ds = SRC / name
    info = json.load(open(ds / "meta/info.json"))
    out = {}
    for label, warp in (("orig", False), ("warped", True)):
        MV, FR, SP, ASP, J, N = [], [], [], [], [], 0
        for ep in range(info["total_episodes"]):
            _, st, ac = load(ds, ep, info)
            if warp:
                sel = warp_indices(st[:, :6], a.K, a.vcap, a.idle, a.keep_end, ac[:, :6], a.hard)
                st, ac = st[sel], ac[sel]
            N += len(st)
            mv, fr, sp, asp, j = chunk_metrics(st, ac)
            MV += mv; FR += fr; SP.append(sp); ASP.append(asp); J.append(j)
        MV, FR = np.array(MV), np.array(FR); m = MV > 0.005
        SP, ASP, J = np.concatenate(SP), np.concatenate(ASP), np.concatenate(J)
        out[label] = {
            "frames": N, "chunks": len(MV), "moving_frac": round(float(m.mean()), 3),
            "xy_mm_per_chunk_median_all": round(1000 * float(np.median(MV)), 1),
            "xy_mm_per_chunk_median_moving": round(1000 * float(np.median(MV[m])), 1),
            "frac_remaining_mean_all": round(float(FR.mean()), 3),
            "frac_remaining_median_moving": round(float(np.median(FR[m])), 3),
            "state_joint_speed_rad_s_p50_p90_p99_max": np.round(np.percentile(SP, [50, 90, 99, 100]), 3).tolist(),
            "action_step_speed_rad_s_p50_p90_p99_max": np.round(np.percentile(ASP, [50, 90, 99, 100]), 3).tolist(),
            "action_minus_state_rad_p99_max": np.round(np.percentile(J, [99, 100]), 4).tolist(),
        }
    return out


def ff_decode(path: Path) -> bytes:
    return subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p",
                           "-"], capture_output=True, check=True).stdout


def ff_encode(raw: bytes, path: Path) -> None:
    tmp = path.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}",
                    "-framerate", "15", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                    "-crf", "18", "-g", "15", "-color_range", "tv", "-colorspace", "bt470bg", str(tmp)],
                   input=raw, check=True)
    os.replace(tmp, path)


def nframes(path: Path) -> int:
    return int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                               "stream=nb_read_frames", "-of", "csv=p=0", str(path)], capture_output=True, text=True,
                              check=True).stdout.strip())


def video_job(src: Path, dst: Path, sel: np.ndarray, n_orig: int) -> dict:
    raw = ff_decode(src)
    if len(raw) != n_orig * FRAME_BYTES:
        raise SystemExit(f"{src}: {len(raw) / FRAME_BYTES} frames decoded, episodes.jsonl says {n_orig}")
    buf = memoryview(raw)
    out = b"".join(buf[i * FRAME_BYTES:(i + 1) * FRAME_BYTES] for i in sel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ff_encode(out, dst)
    n1 = nframes(dst)
    if n1 != len(sel):
        raise SystemExit(f"{dst}: {n1} frames, want {len(sel)}")
    return {"file": str(dst), "frames": n1}


def build_one(a, name: str, ex) -> dict:
    src, dst = SRC / name, DST / name
    dst.mkdir(parents=True)
    shutil.copytree(src / "meta", dst / "meta")
    for f in ("stats.json", "relative_stats.json"):
        (dst / "meta" / f).unlink(missing_ok=True)
    info = json.load(open(src / "meta/info.json"))
    eps = [json.loads(l) for l in open(src / "meta/episodes.jsonl") if l.strip()]
    vkeys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    gidx, jobs, rep = 0, [], []
    for e in eps:
        i = e["episode_index"]
        p = src / info["data_path"].format(episode_chunk=i // info["chunks_size"], episode_index=i)
        t = pq.read_table(p)
        st = np.stack(t.column("observation.state").to_pylist()).astype(np.float64)
        ac = np.stack(t.column("action").to_pylist()).astype(np.float64)
        n0 = t.num_rows
        assert n0 == e["length"], (p, n0, e["length"])
        sel = warp_indices(st[:, :6], a.K, a.vcap, a.idle, a.keep_end, ac[:, :6], a.hard)
        n = len(sel)
        t2 = t.take(pa.array(sel))
        repl = {"frame_index": pa.array(np.arange(n, dtype=np.int64)),
                "timestamp": pa.array((np.arange(n) / FPS).astype(np.float32)),
                "index": pa.array(np.arange(gidx, gidx + n, dtype=np.int64)),
                "next.done": pa.array(np.arange(n) == n - 1)}
        for k, v in repl.items():
            j = t2.schema.get_field_index(k)
            t2 = t2.set_column(j, t2.schema.field(j), v.cast(t2.schema.field(j).type))
        q = dst / p.relative_to(src)
        q.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t2, q)
        for k in vkeys:
            vp = info["video_path"].format(episode_chunk=i // info["chunks_size"], video_key=k, episode_index=i)
            jobs.append(ex.submit(video_job, src / vp, dst / vp, sel, n0))
        e["length"] = n
        rep.append({"episode_index": i, "orig": n0, "warped": n})
        gidx += n
    res = [j.result() for j in jobs]
    with open(dst / "meta/episodes.jsonl", "w") as fh:
        for e in eps:
            fh.write(json.dumps(e) + "\n")
    info["total_frames"] = gidx
    info["time_warp"] = {"what": "B4 (build_b4.py): as B3 but the WHOLE trailing still run (final hover hold) kept at "
                                 "original timing. B3: real episodes time-warped (build_b3.py): idle intervals dropped except the last "
                                 f"{a.keep_end} frames, moving intervals sped up x{a.K} capped at {a.vcap} rad/s "
                                 f"(max-abs joint, state and command), idle < {a.idle} rad/s; nearest-frame resampling at 15 fps; frames put "
                                 f"back where a step exceeded {a.hard} rad/s",
                         "src": str(src)}
    json.dump(info, open(dst / "meta/info.json", "w"), indent=4)
    return {"episodes": len(eps), "frames_orig": sum(r["orig"] for r in rep), "frames_warped": gidx,
            "videos": len(res), "per_episode": rep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["analyze", "build"])
    ap.add_argument("--K", type=float, default=4.0)
    ap.add_argument("--vcap", type=float, default=0.25)
    ap.add_argument("--idle", type=float, default=0.003)
    ap.add_argument("--keep-end", type=int, default=8)
    ap.add_argument("--hard", type=float, default=0.35)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    if a.mode == "analyze":
        print(json.dumps({"args": vars(a), "real": analyze(a)}, indent=1))
        return
    if DST.exists() and any((DST / d).exists() for d in ("real", "heldout", "sim")):
        sys.exit(f"{DST} already has datasets: move them away first")
    DST.mkdir(exist_ok=True)
    report = {"args": vars(a), "metrics_real": analyze(a), "datasets": {}}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for name in ("real", "heldout"):
            report["datasets"][name] = build_one(a, name, ex)
            print(name, {k: v for k, v in report["datasets"][name].items() if k != "per_episode"}, flush=True)
    sim = DST / "sim"
    sim.mkdir()
    shutil.copytree(SRC / "sim/meta", sim / "meta")
    for d in ("data", "videos"):
        (sim / d).symlink_to(SRC / "sim" / d)
    report["sim"] = "meta copied from B/sim; data/ and videos/ symlinked to B/sim (read-only)"
    json.dump(report, open(DST / "build_report.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
