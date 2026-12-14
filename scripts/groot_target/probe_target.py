#!/usr/bin/env python3
"""Offline probe of a target-conditioned stage-1 GR00T server on REAL frames (no sim, no robot): does the predicted
chunk move toward the target it is given?

For a few episodes of a relabelled real dataset (relabel_target.py) and, per episode, an EARLY frame (near home) and a
MID-approach frame (the TCP --mid-frac of the way from its start to its end point), the real observation (both
cameras as the dataset holds them, joints, gripper, the episode's prompt) is sent with state.target swept over a grid
across the bin (--xs x --ys, base frame, m; plus the episode's own hindsight target). For each answer, the 16-step chunk's
last joint row goes through forgis/fk.py's FK: pred_end (TCP x, y). Per frame:
  slope      least squares of pred_end (x, y) on target (x, y), with intercept: the 2x2 matrix B and the scalar
             s = sum((d - mean d) . (t - mean t)) / sum |t - mean t|^2 (how much of a target offset the chunk follows;
             1 = fully within one chunk, not expected; > 0 and well above the noise is what matters), R^2
  angle      median angle between the chunk's motion (pred_end - TCP now) and the target direction (target - TCP now),
             over targets >= --min-dist away; "centred": the same after taking out the mean motion over the grid (the
             target-dependent part of the motion vs the target offset from the grid's mean)
  noise      --repeats samples per target: the mean spread of pred_end for one target (GR00T's own sampling noise)
             and the slope a target-blind policy would get by chance (same data, targets shuffled)
--no-target sends the observation WITHOUT state.target (a model without the key, e.g. run 3b's server: its prediction
cannot depend on the target, so its slope is the no-conditioning baseline; the grid is still swept so the numbers
are comparable).

Run on the GPU box with the Isaac-GR00T venv (torchcodec, pandas, pyzmq, msgpack-numpy):
  ~/forgis-brev/Isaac-GR00T/.venv/bin/python probe_target.py --port 5561 --dataset /opt/dlami/nvme/tgt/A/heldout \
      --dataset /opt/dlami/nvme/tgt/A/dataset --episodes 0 --episodes 3,20,40 --repo /opt/dlami/nvme/tgt/ovr \
      --out /opt/dlami/nvme/tgt/probe/A_ckpt3000
(--dataset and --episodes pair up in order; GROOT_API_TOKEN from the environment.) Writes OUT/calls.jsonl and
OUT/summary.json and prints a table.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

LANGUAGE_KEY = "annotation.human.task_description"


def parse_list(text: str) -> list[float]:
    return [float(v) for v in text.split(",") if v.strip()]


def load_frames(dataset: Path, info: dict, ep: int, idx: list[int]) -> dict[str, np.ndarray]:
    """front (cam1) and wrist (cam2) RGB uint8 (N, H, W, 3) at frame indices idx, decoded as GR00T's loader does."""
    from gr00t.utils.video_utils import get_frames_by_indices

    out = {}
    chunk = ep // int(info.get("chunks_size", 1000))
    for key, cam in (("front", "observation.images.cam1"), ("wrist", "observation.images.cam2")):
        path = dataset / info["video_path"].format(episode_chunk=chunk, video_key=cam, episode_index=ep)
        f = get_frames_by_indices(str(path), list(idx))
        if f.shape[-1] != 3:  # NCHW
            f = np.transpose(f, (0, 2, 3, 1))
        out[key] = np.ascontiguousarray(f.astype(np.uint8))
    return out


def pick_frames(tcp_xyz: np.ndarray, early: int, mid_frac: float) -> dict[str, int]:
    """early: frame `early` (near home); mid: the first frame whose TCP is mid_frac of the way (straight-line, 3D)
    from the episode's first TCP to its last."""
    start, end = tcp_xyz[0], tcp_xyz[-1]
    total = float(np.linalg.norm(end - start))
    done = np.linalg.norm(tcp_xyz - start, axis=1) / max(total, 1e-9)
    mid = int(np.argmax(done >= mid_frac)) if np.any(done >= mid_frac) else len(tcp_xyz) // 2
    return {"early": min(early, len(tcp_xyz) - 1), "mid": mid}


def slope_fit(t: np.ndarray, p: np.ndarray) -> dict:
    """p (n, 2) ~ a + B t (n, 2): B, the scalar slope s and R^2."""
    tc, pc = t - t.mean(0), p - p.mean(0)
    X = np.hstack([np.ones((len(t), 1)), t])
    coef, *_ = np.linalg.lstsq(X, p, rcond=None)
    B = coef[1:].T  # 2x2: row = output axis
    resid = p - X @ coef
    ss_tot = float((pc ** 2).sum())
    r2 = 1 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    s = float((pc * tc).sum() / max((tc ** 2).sum(), 1e-12))
    return {"B": np.round(B, 3).tolist(), "s": round(s, 4), "r2": round(r2, 3)}


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (na * nb)))))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--repo", type=Path, default=Path("/opt/dlami/nvme/tgt/ovr"), help="forgis repo copy (fk, client)")
    p.add_argument("--dataset", type=Path, action="append", required=True, help="relabelled dataset (repeatable)")
    p.add_argument("--episodes", action="append", required=True,
                   help="comma-separated episode indices, one --episodes per --dataset")
    p.add_argument("--phases", default="early,mid")
    p.add_argument("--early-frame", type=int, default=0, help="the early frame's index (0: the recorded start)")
    p.add_argument("--mid-frac", type=float, default=0.5)
    p.add_argument("--xs", type=parse_list, default=parse_list("0.15,0.19,0.23,0.27,0.31"))
    p.add_argument("--ys", type=parse_list, default=parse_list("0.46,0.52,0.58,0.64,0.70"))
    p.add_argument("--repeats", type=int, default=2, help="samples per target (noise floor)")
    p.add_argument("--batch", type=int, default=13, help="observations per server call")
    p.add_argument("--min-dist", type=float, default=0.03, help="targets nearer the TCP than this skip the angle")
    p.add_argument("--no-target", action="store_true", help="send no state.target (a model without the key)")
    p.add_argument("--prompt", default=None, help="override every episode's prompt")
    p.add_argument("--timeout-ms", type=int, default=60000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if len(args.dataset) != len(args.episodes):
        p.error("one --episodes per --dataset")

    sys.path.insert(0, str(args.repo.resolve()))
    from forgis import fk
    from forgis.groot_client import GrootPolicy

    policy = GrootPolicy(args.host, args.port, timeout_ms=args.timeout_ms, api_token=os.environ.get("GROOT_API_TOKEN"))
    if not policy.ping():
        raise SystemExit(f"no GR00T server at {args.host}:{args.port}")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    grid = np.array([[x, y] for x in args.xs for y in args.ys], float)
    phases = [s for s in args.phases.split(",") if s]
    results, t_calls = [], []
    with open(args.out / "calls.jsonl", "w") as fh:
        for dataset, eps_text in zip(args.dataset, args.episodes):
            info = json.loads((dataset / "meta" / "info.json").read_text())
            meta = {json.loads(x)["episode_index"]: json.loads(x)
                    for x in (dataset / "meta" / "episodes.jsonl").read_text().splitlines() if x.strip()}
            for ep in [int(v) for v in eps_text.split(",") if v.strip()]:
                chunk = ep // int(info.get("chunks_size", 1000))
                df = pd.read_parquet(dataset / info["data_path"].format(episode_chunk=chunk, episode_index=ep))
                state = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
                tcp = np.array([fk.fk(q[:6])[:3, 3] for q in state])
                own = state[0, 7:9].copy() if state.shape[1] >= 9 else tcp[-1, :2].copy()
                frames_at = pick_frames(tcp, args.early_frame, args.mid_frac)
                task = args.prompt or (meta[ep].get("tasks") or ["approach and inspect the terminal block"])[0]
                idx = [frames_at[ph] for ph in phases]
                imgs = load_frames(dataset, info, ep, idx)
                for k, ph in enumerate(phases):
                    f = frames_at[ph]
                    q = state[f, :6].astype(np.float32)
                    g = np.float32(state[f, 6])
                    now = tcp[f]
                    targets = np.vstack([grid, own[None]])
                    plan = [(i, r) for i in range(len(targets)) for r in range(args.repeats)]
                    preds = np.zeros((len(targets), args.repeats, 2))
                    paths = {}
                    for b0 in range(0, len(plan), args.batch):
                        part = plan[b0:b0 + args.batch]
                        n = len(part)
                        obs = {"video": {key: np.repeat(imgs[key][k][None, None], n, axis=0) for key in imgs},
                               "state": {"single_arm": np.repeat(q[None, None], n, axis=0),
                                         "gripper": np.full((n, 1, 1), g, np.float32)},
                               "language": {LANGUAGE_KEY: [[task]] * n}}
                        if not args.no_target:
                            obs["state"]["target"] = np.array([targets[i] for i, _ in part], np.float32)[:, None, :]
                        t0 = time.perf_counter()
                        action, _info = policy.call("get_action", {"observation": obs, "options": None})
                        t_calls.append(time.perf_counter() - t0)
                        arm = np.asarray(action["single_arm"], float)  # (n, 16, 6)
                        for j, (i, r) in enumerate(part):
                            path = np.array([fk.fk(row)[:3, 3] for row in arm[j]])
                            preds[i, r] = path[-1, :2]
                            paths[(i, r)] = path
                            fh.write(json.dumps({"dataset": str(dataset), "episode": ep, "phase": ph, "frame": f,
                                                 "target": targets[i].round(4).tolist(), "repeat": r,
                                                 "own_target": i == len(targets) - 1,
                                                 "tcp_now": now.round(4).tolist(),
                                                 "pred_path_tcp": path.round(4).tolist(),
                                                 "pred_end_q": arm[j][-1].round(5).tolist()}) + "\n")
                    gp = preds[:-1].mean(1)          # grid targets, repeats averaged
                    fit = slope_fit(grid, gp)
                    allp = preds[:-1].reshape(-1, 2)  # every sample, its target repeated
                    allt = np.repeat(grid, args.repeats, axis=0)
                    fit_all = slope_fit(allt, allp)
                    shuffled = [slope_fit(allt[rng.permutation(len(allt))], allp)["s"] for _ in range(50)]
                    motion = gp - now[:2]
                    off = grid - now[:2]
                    far = np.linalg.norm(off, axis=1) >= args.min_dist
                    ang = [angle_deg(motion[i], off[i]) for i in np.flatnonzero(far)]
                    cm = motion - motion.mean(0)
                    co = grid - grid.mean(0)
                    angc = [angle_deg(cm[i], co[i]) for i in range(len(grid)) if np.linalg.norm(co[i]) > 1e-6]
                    spread = (float(np.mean([np.linalg.norm(preds[i] - preds[i].mean(0), axis=1).mean()
                                             for i in range(len(targets))])) if args.repeats > 1 else float("nan"))
                    own_pred = preds[-1].mean(0)
                    res = {"dataset": dataset.name, "episode": ep, "phase": ph, "frame": f, "task": task,
                           "tcp_now": now.round(4).tolist(), "own_target": own.round(4).tolist(),
                           "pred_end_own": own_pred.round(4).tolist(),
                           "own_dist_before_mm": round(1000 * float(np.linalg.norm(own - now[:2])), 1),
                           "own_dist_after_mm": round(1000 * float(np.linalg.norm(own - own_pred)), 1),
                           "mean_motion_mm": round(1000 * float(np.linalg.norm(motion, axis=1).mean()), 1),
                           "slope": fit, "slope_all_samples": fit_all,
                           "slope_shuffled_targets_p95": round(float(np.percentile(np.abs(shuffled), 95)), 4),
                           "angle_median_deg": round(float(np.nanmedian(ang)), 1) if ang else None,
                           "angle_lt45_frac": round(float(np.mean(np.array(ang) < 45)), 3) if ang else None,
                           "angle_centred_median_deg": round(float(np.nanmedian(angc)), 1) if angc else None,
                           "noise_spread_mm": round(1000 * spread, 1) if spread == spread else None,
                           "pred_end_range_mm": (1000 * (gp.max(0) - gp.min(0))).round(1).tolist()}
                    results.append(res)
                    print(f"{dataset.name} ep {ep:3d} {ph:5s} f{f:4d}: s {fit['s']:+.3f} (shuffled p95 "
                          f"{res['slope_shuffled_targets_p95']:.3f}) R2 {fit['r2']:.2f} B {fit['B']}; angle med "
                          f"{res['angle_median_deg']} deg (centred {res['angle_centred_median_deg']}); motion "
                          f"{res['mean_motion_mm']} mm; pred_end range {res['pred_end_range_mm']} mm; noise "
                          f"{res['noise_spread_mm']} mm; own target {res['own_dist_before_mm']} -> "
                          f"{res['own_dist_after_mm']} mm", flush=True)
    s_all = [r["slope"]["s"] for r in results]
    summary = {"server": f"{args.host}:{args.port}", "no_target": args.no_target, "grid_x": args.xs,
               "grid_y": args.ys, "repeats": args.repeats, "frames": len(results),
               "slope_s_mean": round(float(np.mean(s_all)), 4) if s_all else None,
               "slope_s_by_phase": {ph: round(float(np.mean([r["slope"]["s"] for r in results if r["phase"] == ph])), 4)
                                    for ph in phases if any(r["phase"] == ph for r in results)},
               "angle_centred_median_deg": round(float(np.nanmedian([r["angle_centred_median_deg"] for r in results
                                                                    if r["angle_centred_median_deg"] is not None])), 1)
               if results else None,
               "call_s_median": round(float(np.median(t_calls)), 3) if t_calls else None,
               "per_frame": results}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"summary: mean slope s {summary['slope_s_mean']} by phase {summary['slope_s_by_phase']}, centred angle "
          f"median {summary['angle_centred_median_deg']} deg over {len(results)} frames; median call "
          f"{summary['call_s_median']} s -> {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
