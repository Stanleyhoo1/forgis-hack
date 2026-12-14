#!/usr/bin/env python3
"""Hindsight-goal relabelling for the learned stage 1 (target-conditioned GR00T).

Copies a GR00T LeRobot v2 dataset (scripts/mcap_to_lerobot.py's real episodes or sim/twin/lerobot_writer.py's sim
ones; every stage-1 episode ENDS AT THE HOVER) to --dst and appends a 2-dim state key "target" to observation.state:
the TCP (x, y) in the robot base frame (m) at the episode's LAST frame, from forgis/fk.py's FK of that frame's joints
(TCP = the cell's, 0.240 m from the flange). Constant over the episode. The same definition for real and sim.

  observation.state: [6 joints (rad), gripper (0..1), target_x, target_y]   (was 7, now 9)
  meta/modality.json: state.target = {start 7, end 9}; actions unchanged (single_arm RELATIVE, gripper ABSOLUTE)
  meta/info.json:     observation.state shape [9], names + target_x, target_y; "target_relabel" records how
  meta/targets.jsonl: per episode: target, end TCP (x, y, z), tilt, cam2's image-centre ray hit at --block-top-z
                      ("cam2_xy"), and for sim (--sim-episodes) the asked-for block's centre and block - end TCP
  meta/stats.json, relative_stats.json: removed (recompute with Isaac-GR00T gr00t/data/stats.py and the target config)
Videos are copied (or hard-linked with --videos link, same filesystem only). The source is only read.

Usage (any python with numpy + pandas + pyarrow; the Isaac-GR00T venv has them):
  python relabel_target.py --src <dataset> --dst <new dataset> --repo <forgis repo copy (forgis/fk.py, config/)> \
      [--sim-episodes ~/sim_out/stage1_v5/episodes] [--block-top-z -0.011]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_NAMES = ["target_x", "target_y"]


def fisheye_centre_ray(cal: dict) -> np.ndarray:
    """Unit ray (camera frame) through the image centre ((W-1)/2, (H-1)/2) of cam2's OpenCV fisheye model."""
    K = np.asarray(cal["K"], float)
    D = np.asarray(cal["D"], float).reshape(-1)
    w, h = cal["image_size"]
    u, v = (w - 1) / 2.0, (h - 1) / 2.0
    xd, yd = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    td = math.hypot(xd, yd)
    if td < 1e-12:
        d = np.array([0.0, 0.0, 1.0])
    else:
        th = td
        for _ in range(50):  # Newton on theta_d = th (1 + k1 th^2 + k2 th^4 + k3 th^6 + k4 th^8)
            th2 = th * th
            f = th * (1 + D[0] * th2 + D[1] * th2 ** 2 + D[2] * th2 ** 3 + D[3] * th2 ** 4) - td
            df = 1 + 3 * D[0] * th2 + 5 * D[1] * th2 ** 2 + 7 * D[2] * th2 ** 3 + 9 * D[3] * th2 ** 4
            th -= f / df
        s = math.tan(th) / td
        d = np.array([xd * s, yd * s, 1.0])
    return d / np.linalg.norm(d)


class Kin:
    """forgis/fk.py's TCP FK plus cam2's image-centre ray (config/calibration/cam2.json, tcp_T_camera)."""

    def __init__(self, repo: Path):
        sys.path.insert(0, str(repo))
        from forgis import fk  # noqa: E402

        self.fk = fk.fk
        cal = json.loads((repo / "config" / "calibration" / "cam2.json").read_text())
        self.tcp_T_cam = np.asarray(cal["hand_eye"]["tcp_T_camera"], float)
        self.ray_cam = fisheye_centre_ray(cal)

    def tcp(self, q) -> np.ndarray:
        return self.fk(np.asarray(q, float)[:6])

    def cam2_hit(self, q, z: float) -> np.ndarray | None:
        """Where cam2's image-centre ray meets the plane z (base frame), or None if it doesn't point down at it."""
        T = self.tcp(q) @ self.tcp_T_cam
        o, d = T[:3, 3], T[:3, :3] @ self.ray_cam
        if abs(d[2]) < 1e-9:
            return None
        t = (z - o[2]) / d[2]
        return None if t <= 0 else o + t * d


def sim_block(sim_dir: Path, source: str, task: str) -> dict | None:
    """The asked-for block of a sim episode (its raw episode.json target_id + scene.json), by the dataset's source
    'sim:isaac/<mode>/seed<k>/episode_<n>'; checks seed and prompt."""
    m = re.match(r"sim:[^/]+/[^/]+/seed(\d+)/(episode_\d+)$", source or "")
    if not m:
        return None
    raw = sim_dir / m.group(2)
    ep = json.loads((raw / "episode.json").read_text())
    scene = json.loads((raw / "scene.json").read_text())
    if int(ep.get("seed", -1)) != int(m.group(1)):
        raise SystemExit(f"{raw}: seed {ep.get('seed')} but the dataset says {source}")
    if task and ep.get("prompt") and ep["prompt"] != task:
        raise SystemExit(f"{raw}: prompt {ep['prompt']!r} but the dataset's task is {task!r}")
    blk = next(b for b in scene["blocks"] if int(b["id"]) == int(ep["target_id"]))
    tm = ep.get("trajectory_meta") or {}
    return {"block_id": int(blk["id"]), "block_colour": blk["colour"], "block_xy": [float(blk["centre"][0]),
            float(blk["centre"][1])], "block_top_z": float(blk["top_z"]),
            "hover_tcp": [float(v) for v in tm.get("hover_tcp_pose", [])[:3]] or None,
            "n_blocks": len(scene["blocks"])}


def copy_tree_videos(src: Path, dst: Path, how: str) -> None:
    for path in sorted((src / "videos").rglob("*")):
        rel = path.relative_to(src)
        out = dst / rel
        if path.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if how == "link":
            os.link(path, out)
        elif how == "symlink":
            out.symlink_to(path.resolve())
        else:
            shutil.copy2(path, out)


def stats_line(name: str, a: np.ndarray) -> str:
    a = np.asarray(a, float)
    return (f"{name}: n {len(a)} mean {a.mean(0).round(4).tolist()} std {a.std(0).round(4).tolist()} "
            f"min {a.min(0).round(4).tolist()} max {a.max(0).round(4).tolist()}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True, help="forgis repo copy: forgis/fk.py, config/")
    p.add_argument("--sim-episodes", type=Path, default=None, help="raw sim episodes (episode_<n>/episode.json, "
                   "scene.json) the dataset was written from, for the asked-for blocks' centres")
    p.add_argument("--block-top-z", type=float, default=-0.011,
                   help="plane (base z, m) for cam2's image-centre ray hit (blocks' tops: bin floor -0.0165 + ~5 mm)")
    p.add_argument("--videos", choices=("copy", "link", "symlink"), default="copy")
    p.add_argument("--force", action="store_true", help="replace an existing --dst")
    args = p.parse_args(argv)

    src, dst = args.src.resolve(), args.dst.resolve()
    if dst.exists():
        if not args.force:
            raise SystemExit(f"{dst} exists (--force replaces it)")
        if dst == src or src in dst.parents or dst in src.parents:
            raise SystemExit("refusing: --dst overlaps --src")
        shutil.rmtree(dst)
    info = json.loads((src / "meta" / "info.json").read_text())
    modality = json.loads((src / "meta" / "modality.json").read_text())
    feat = info["features"]["observation.state"]
    if "target" in modality.get("state", {}) or feat["shape"] != [7]:
        raise SystemExit(f"{src}: observation.state is {feat['shape']} / has a target already: not a 7-dim source")
    episodes = [json.loads(x) for x in (src / "meta" / "episodes.jsonl").read_text().splitlines() if x.strip()]
    kin = Kin(args.repo.resolve())

    (dst / "meta").mkdir(parents=True)
    for f in (src / "meta").iterdir():
        if f.name in ("stats.json", "relative_stats.json", "info.json", "modality.json"):
            continue
        shutil.copy2(f, dst / "meta" / f.name)
    copy_tree_videos(src, dst, args.videos)

    rows = []
    for ep in episodes:
        idx = int(ep["episode_index"])
        chunk = idx // int(info.get("chunks_size", 1000))
        rel = info["data_path"].format(episode_chunk=chunk, episode_index=idx)
        df = pd.read_parquet(src / rel)
        state = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
        if state.shape[1] != 7:
            raise SystemExit(f"{rel}: state width {state.shape[1]}")
        T_end = kin.tcp(state[-1, :6])
        T_start = kin.tcp(state[0, :6])
        target = T_end[:2, 3].astype(np.float32)
        df["observation.state"] = [np.concatenate([s, target]).astype(np.float32)
                                   for s in df["observation.state"].to_numpy()]
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dst / rel, index=False)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(T_end[2, 2])))))
        hit = kin.cam2_hit(state[-1, :6], args.block_top_z)
        task = (ep.get("tasks") or [""])[0]
        row = {"episode_index": idx, "source": ep.get("source"), "task": task, "length": int(ep["length"]),
               "target_xy": [round(float(v), 5) for v in target],
               "end_tcp": [round(float(v), 5) for v in T_end[:3, 3]], "end_tilt_deg": round(tilt, 2),
               "start_tcp": [round(float(v), 5) for v in T_start[:3, 3]],
               "cam2_xy": [round(float(v), 5) for v in hit[:2]] if hit is not None else None,
               "cam2_minus_tcp": [round(float(hit[i] - T_end[i, 3]), 5) for i in range(2)] if hit is not None
               else None}
        if args.sim_episodes is not None:
            blk = sim_block(args.sim_episodes, ep.get("source"), task)
            if blk is not None:
                hit_b = kin.cam2_hit(state[-1, :6], blk["block_top_z"])
                row |= blk
                row["block_minus_tcp"] = [round(blk["block_xy"][i] - float(T_end[i, 3]), 5) for i in range(2)]
                row["cam2_minus_block"] = ([round(float(hit_b[i]) - blk["block_xy"][i], 5) for i in range(2)]
                                           if hit_b is not None else None)
                if blk["hover_tcp"]:
                    row["hover_tcp_err_mm"] = round(1000 * float(np.linalg.norm(np.array(blk["hover_tcp"]) -
                                                                                 T_end[:3, 3])), 2)
        rows.append(row)

    info["features"]["observation.state"] = {**feat, "shape": [9],
                                             "names": list(feat.get("names") or [f"s{i}" for i in range(7)])
                                             + TARGET_NAMES}
    info["target_relabel"] = {
        "what": "state.target = TCP (x, y) in the robot base frame (m) at the episode's last frame (the hover), FK "
                "of that frame's joints (forgis/fk.py, TCP 0.240 m from the flange); constant per episode",
        "src": str(src), "repo": str(args.repo), "sim_episodes": str(args.sim_episodes) if args.sim_episodes else None,
        "block_top_z": args.block_top_z}
    (dst / "meta" / "info.json").write_text(json.dumps(info, indent=4))
    modality["state"]["target"] = {"start": 7, "end": 9}
    (dst / "meta" / "modality.json").write_text(json.dumps(modality, indent=2))
    (dst / "meta" / "targets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    tg = np.array([r["target_xy"] for r in rows])
    z = np.array([r["end_tcp"][2] for r in rows])
    print(f"{dst}: {len(rows)} episodes relabelled")
    print(stats_line("target_xy", tg))
    print(stats_line("end_tcp_z", z[:, None]) + f"; tilt max {max(r['end_tilt_deg'] for r in rows):.1f} deg")
    c = np.array([r["cam2_minus_tcp"] for r in rows if r["cam2_minus_tcp"] is not None])
    if len(c):
        print(stats_line("cam2_hit - end_tcp", c))
    b = np.array([r["block_minus_tcp"] for r in rows if "block_minus_tcp" in r])
    if len(b):
        print(stats_line("block - end_tcp", b) + f"; |.| mean {np.linalg.norm(b, axis=1).mean():.4f}")
        cb = np.array([r["cam2_minus_block"] for r in rows if r.get("cam2_minus_block") is not None])
        if len(cb):
            print(stats_line("cam2_hit(block top) - block", cb))
        he = [r["hover_tcp_err_mm"] for r in rows if "hover_tcp_err_mm" in r]
        if he:
            print(f"|end TCP - generator's hover_tcp_pose|: median {np.median(he):.2f} mm, max {max(he):.2f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
