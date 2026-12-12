"""The Flora steps of scripts/pipeline.sh (PLAN.md 7.3 step 3), on a --no-split dataset from mcap_to_lerobot.py.

    python scripts/flora_steps.py jobs <whole dataset> <flora dir>        # rewarder_jobs.jsonl, captioner_jobs.jsonl
    python scripts/flora_steps.py filter <flora dir> <episodes> --min 3   # exclude.txt + agreement with our outcomes
    python scripts/flora_steps.py captions <flora dir> <final dataset>    # meta/flora_captions.jsonl
    python scripts/flora_steps.py status <status.json> key=value ...      # merge into pipeline_status.json

Outputs are cached in <flora dir>: rewards.jsonl and captions/<id>.json. Jobs are written only for episodes not yet
captioned, or not yet scored against their current rubric (a changed rubric rescores; the newest score counts). Captions are stored as an extra annotation file, never as the training prompt.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

FLORA_MAX_S = 120.0  # Flora's limit per video
# The Rewarder grades against a description of success, not necessarily the training prompt: it reads stage 1's
# "approach" as reaching the block, so hover demos scored 2/5. The GR00T prompt (tasks.jsonl) stays unchanged.
REWARDER_RUBRICS = [
    (re.compile(r"approach and inspect the (?P<colour>\w+) terminal block"),
     "move the gripper straight to hover about 10 cm above the {colour} terminal block, centre the wrist camera on it, "
     "and hold still; the gripper does not touch it"),
]


def episode_name(source: str) -> str:
    """The episode folder name in a dataset's "source" ("<folder>[a:b]")."""
    return source.split("[", 1)[0]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def videos(dataset: Path, index: int) -> dict[str, Path]:
    chunk = f"chunk-{index // 1000:03d}"
    return {cam.name.removeprefix("observation.images."): cam / f"episode_{index:06d}.mp4"
            for cam in sorted((dataset / "videos" / chunk).glob("observation.images.*"))}


def rubric(task: str) -> str:
    """What the Rewarder grades an episode against: its REWARDER_RUBRICS description, else the training prompt."""
    for pattern, text in REWARDER_RUBRICS:
        if match := pattern.fullmatch(task):
            return text.format(**match.groupdict())
    return task


def jobs(dataset: Path, flora: Path) -> tuple[int, int]:
    """Write the jobs for episodes Flora hasn't seen; returns (rewarder jobs, captioner jobs)."""
    info = json.loads((dataset / "meta" / "info.json").read_text())
    scored = {r["id"]: r.get("task") for r in read_jsonl(flora / "rewards.jsonl")}
    (flora / "captions").mkdir(parents=True, exist_ok=True)
    rewarder, captioner = [], []
    for ep in read_jsonl(dataset / "meta" / "episodes.jsonl"):
        name = episode_name(ep["source"])
        if ep["length"] / info["fps"] > FLORA_MAX_S:
            print(f"{name}: {ep['length'] / info['fps']:.0f} s is over Flora's {FLORA_MAX_S:.0f} s, not sent")
            continue
        cams = videos(dataset, ep["episode_index"])
        views = [str(cams[c].resolve()) for c in ("cam1", "cam2") if c in cams]
        task = rubric(ep["tasks"][0])
        if name not in scored or scored[name] not in (None, task):
            rewarder.append({"id": name, "task": task, "videos": views})
        if not (flora / "captions" / f"{name}.json").is_file() and views:
            captioner.append({"id": name, "video": views[0], "profile": "yam"})
    for file, rows in (("rewarder_jobs.jsonl", rewarder), ("captioner_jobs.jsonl", captioner)):
        (flora / file).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rewarder), len(captioner)


def outcome(episodes: Path, name: str) -> str | None:
    path = episodes / name / "episode.json"
    return str(json.loads(path.read_text()).get("outcome") or "").lower() or None if path.is_file() else None


def filter_rewards(flora: Path, episodes: Path, minimum: float) -> dict:
    """exclude.txt: episodes Flora scores below `minimum` (1 failure .. 5 success). Returns the agreement report."""
    rewards = {r["id"]: r for r in read_jsonl(flora / "rewards.jsonl")}
    drop, agree, compared = [], 0, 0
    for name, r in sorted(rewards.items()):
        score = r.get("expected_score", r.get("score"))
        passed = score is not None and score >= minimum
        if not passed:
            drop.append(name)
        ours = outcome(episodes, name)
        if ours in ("success", "failure"):
            compared += 1
            agree += passed == (ours == "success")
    (flora / "exclude.txt").write_text("".join(n + "\n" for n in drop))
    return {"flora_scored": len(rewards), "flora_dropped": len(drop),
            "flora_agreement": round(agree / compared, 3) if compared else None, "flora_compared": compared}


def captions(flora: Path, dataset: Path) -> int:
    """meta/flora_captions.jsonl: per dataset episode, the Captioner segments of its recording inside its span."""
    info = json.loads((dataset / "meta" / "info.json").read_text())
    rows = []
    for ep in read_jsonl(dataset / "meta" / "episodes.jsonl"):
        name = episode_name(ep["source"])
        path = flora / "captions" / f"{name}.json"
        if not path.is_file():
            continue
        segments = json.loads(path.read_text()).get("segments", [])
        rows.append({"episode_index": ep["episode_index"], "source": ep["source"], "segments": segments,
                     "fps": info["fps"]})
    (dataset / "meta" / "flora_captions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


def status(path: Path, pairs: list[str]) -> None:
    data = json.loads(path.read_text()) if path.is_file() else {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        try:
            data[key] = json.loads(value)
        except ValueError:
            data[key] = value
    data["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("jobs"); p.add_argument("dataset"); p.add_argument("flora")  # noqa: E702
    p = sub.add_parser("filter"); p.add_argument("flora"); p.add_argument("episodes")  # noqa: E702
    p.add_argument("--min", type=float, default=3.0)
    p = sub.add_parser("captions"); p.add_argument("flora"); p.add_argument("dataset")  # noqa: E702
    p = sub.add_parser("status"); p.add_argument("file"); p.add_argument("pairs", nargs="*")  # noqa: E702
    args = parser.parse_args(argv)
    if args.cmd == "jobs":
        r, c = jobs(Path(args.dataset), Path(args.flora))
        print(f"{r} rewarder jobs, {c} captioner jobs")
    elif args.cmd == "filter":
        print(json.dumps(filter_rewards(Path(args.flora), Path(args.episodes), args.min)))
    elif args.cmd == "captions":
        print(f"captions for {captions(Path(args.flora), Path(args.dataset))} episodes")
    else:
        status(Path(args.file), args.pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
