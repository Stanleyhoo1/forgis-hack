"""Cosmos Transfer 2.5 augmentation: scripts/pipeline.sh step 4 (PLAN.md 7.3) and its timing benchmark.

    scripts/transfer_hook.sh <work>        # pipeline.sh calls $TRANSFER_CMD <work>: <work>/dataset -> $TRANSFER_DATASET
    python scripts/transfer_hook.py run   --dataset <LeRobot dataset> --out <augmented dataset> [options]
    python scripts/transfer_hook.py bench --dataset <LeRobot dataset> --out <bench dir> --n 5 [options]
    python scripts/transfer_hook.py plan  --dataset <LeRobot dataset>              # windows and cost; no GPU, no Cosmos

On a dataset written by scripts/mcap_to_lerobot.py (cam1 there is already turned upright, so no flip here):
  1. Each episode is cut into windows of --chunk-frames (93: the distilled model's fixed length; the last window may
     be shorter, and Cosmos pads it). Windows are taken up to --max-chunks Cosmos generations (one generation = one
     window of one camera): already-cached windows first (free), then episodes whose task matches --priority, then
     round-robin over the episodes.
  2. For each window and each camera in --cameras, the window is cut out of the dataset's video, and a Cosmos spec is
     written: edge control computed by Cosmos from that clip (no control_path), a prompt from
     config/transfer/prompts.json that changes lighting, bench top and background but keeps the robot and blocks.
  3. Cosmos-Transfer2.5 inference runs once for all specs (one model load; --gpus N runs N processes, one per GPU).
     If a process dies, the sample it was on is marked failed and the rest run again; a sample that comes back
     without a video (guardrail block) or with the wrong frame count is failed. Failures never stop the batch.
  4. Every window that came back becomes a new episode of a LeRobot dataset with the source's layout: the window's
     rows of the source parquet (same observation.state, action, task_index), the transferred cameras replaced, the
     other cameras cut from the source, "synthetic": true in meta/episodes.jsonl, and meta/transfer.json. Generated
     clips are cached by window, camera (and its crop), prompt and settings, so a rerun only generates what is new;
     a cached clip is rescaled if the dataset is now written at another size. --max-chunks 0 rebuilds the output
     from the cache alone and needs no Cosmos install and no GPU (e.g. on the training box, against its own fresh
     <work>/dataset, with the cache copied from the Transfer box).

`run` exits 0 even when nothing could be generated (Transfer is optional; pipeline.sh must go on to training) unless
--strict; the output dataset folder then does not exist, so pipeline.sh does not add it. `bench` exits 1 when no
clip came back.

The Cosmos command line (all confirmed in github.com/nvidia-cosmos/cosmos-transfer2.5, docs/inference.md and
cosmos_transfer2/config.py at commit 2ff49d0):
    cd $COSMOS_DIR && COSMOS_EXPERIMENTAL_CHECKPOINTS=1 .venv/bin/python examples/inference.py \
        -i specs.jsonl -o out --model=edge/distilled [--disable-guardrails] [--offload-guardrail-models]
COSMOS_EXPERIMENTAL_CHECKPOINTS=1 is required for edge/distilled (the model is only registered with it; upstream's
own tests/docs_test/distilled_edge.sh sets it). TRANSFER_COSMOS_CMD replaces ".venv/bin/python examples/inference.py"
(tests use a stub).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "config" / "transfer" / "prompts.json"
CHUNK_FRAMES = 93  # Cosmos-Transfer2.5 generates 93-frame chunks; the distilled model only those (docs/inference.md)
MIN_FRAMES = 16  # shorter tail windows are dropped: GR00T's action horizon (config/groot/ur12e_config.py)
DEFAULT_PRIORITY = "beige|grey|gray"  # PLAN.md 9.1: rare beige blocks first
COSMOS_VRAM_GB = 65.4  # docs/inference.md, "Required GPU VRAM", Cosmos-Transfer2.5-2B
LICENCE_NOTE = ("NVIDIA Open Model License (2025-10-24) s2.1: disabling a safety guardrail without a substantially "
                "similar guardrail ends your rights under the licence. Decide that as a human, not by default.")


# ---------------------------------------------------------------------------------------------------- dataset


@dataclass
class Dataset:
    root: Path
    info: dict
    episodes: list[dict]
    cameras: list[str]  # "cam1", "cam2" (the part after observation.images.)
    views: dict = field(default_factory=dict)  # meta/camera_views.json (the converter's crops): cam -> crop, flipped

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    def chunk(self, index: int) -> int:
        return index // int(self.info.get("chunks_size", 1000))

    def video(self, index: int, cam: str) -> Path:
        return self.root / self.info["video_path"].format(
            episode_chunk=self.chunk(index), video_key=f"observation.images.{cam}", episode_index=index)

    def data(self, index: int) -> Path:
        return self.root / self.info["data_path"].format(episode_chunk=self.chunk(index), episode_index=index)

    def size(self, cam: str) -> tuple[int, int]:
        """(width, height) of a camera's videos."""
        shape = self.info["features"][f"observation.images.{cam}"]["shape"]
        return int(shape[1]), int(shape[0])


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def load_dataset(root: Path) -> Dataset:
    info = json.loads((root / "meta" / "info.json").read_text())
    cams = sorted(k.removeprefix("observation.images.") for k, v in info.get("features", {}).items()
                  if k.startswith("observation.images.") and v.get("dtype") == "video")
    views_file = root / "meta" / "camera_views.json"
    views = json.loads(views_file.read_text()) if views_file.is_file() else {}
    views = {cam: {"crop": v.get("crop"), "flipped": v.get("flipped")} for cam, v in views.items() if isinstance(v, dict)}
    return Dataset(root, info, read_jsonl(root / "meta" / "episodes.jsonl"), cams, views)


def resolve_dataset(path: Path) -> Path:
    """A dataset folder, or a pipeline.sh work folder holding one as dataset/."""
    if (path / "meta" / "info.json").is_file():
        return path
    if (path / "dataset" / "meta" / "info.json").is_file():
        return path / "dataset"
    raise SystemExit(f"{path}: no meta/info.json (neither a LeRobot dataset nor a pipeline.sh work dir)")


@dataclass(frozen=True)
class Window:
    episode: int  # episode_index in the source dataset
    source: str  # the source episode's "source" ("<folder>[a:b]"): stable across reconversions
    task: str
    start: int
    length: int

    @property
    def tag(self) -> str:
        return f"{self.source}@{self.start}+{self.length}"


def windows(ds: Dataset, chunk_frames: int = CHUNK_FRAMES, min_frames: int = MIN_FRAMES) -> list[Window]:
    out = []
    for ep in ds.episodes:
        n, src = int(ep["length"]), str(ep.get("source", f"episode_{ep['episode_index']:06d}"))
        task = (ep.get("tasks") or [""])[0]
        for start in range(0, n, chunk_frames):
            length = min(chunk_frames, n - start)
            if length >= min_frames:
                out.append(Window(int(ep["episode_index"]), src, task, start, length))
    return out


def chunks_per_clip(frames: int, chunk_frames: int = CHUNK_FRAMES, conditional: int = 1) -> int:
    """Cosmos's own chunk count for a clip (cosmos_transfer2/_src/transfer2/inference/inference_pipeline.py)."""
    if frames <= chunk_frames:
        return 1
    rest, step = frames - chunk_frames, chunk_frames - conditional
    return 1 + rest // step + (1 if rest % step else 0)


# ---------------------------------------------------------------------------------------------------- settings


@dataclass
class Settings:
    cameras: list[str] = field(default_factory=lambda: ["cam2"])
    model: str = "edge/distilled"
    control: str = "edge"
    num_steps: int | None = None  # 4 for the distilled model (docs/inference.md), else Cosmos's default (35)
    resolution: str = "720"
    control_weight: float = 1.0
    edge_threshold: str = "medium"  # EdgeConfig.preset_edge_threshold: very_low .. very_high
    guardrails: bool = True
    offload_guardrails: bool = False
    seed: int = 2025
    spec_extra: dict = field(default_factory=dict)  # merged into every spec, e.g. {"sigma_max": "80"} (untested)
    chunk_frames: int = CHUNK_FRAMES
    min_frames: int = MIN_FRAMES
    max_chunks: int | None = 50
    priority: str | None = DEFAULT_PRIORITY
    prompts: Path = PROMPTS
    gpus: int = 1
    timeout_s: float | None = None
    cosmos_dir: Path | None = None
    cosmos_cmd: list[str] | None = None  # replaces [".venv/bin/python", "examples/inference.py"]
    cosmos_args: list[str] = field(default_factory=list)  # appended, e.g. ["--compile-tokenizer", "MODERATE"]
    views: dict = field(default_factory=dict)  # the dataset's camera views (Dataset.views): part of the cache key

    @property
    def distilled(self) -> bool:
        return self.model.endswith("/distilled")

    def steps(self) -> int | None:
        return self.num_steps if self.num_steps is not None else (4 if self.distilled else None)

    def check(self, cosmos: bool = True) -> None:
        """Refuse bad settings; with cosmos, also a missing Cosmos install (not needed to rebuild from the cache)."""
        if self.distilled and self.control != "edge":
            raise SystemExit(f"--model {self.model}: only the edge control has a distilled checkpoint")
        if self.control not in ("edge", "vis", "depth", "seg"):
            raise SystemExit(f"--control {self.control}: one of edge, vis, depth, seg")
        if self.distilled and self.chunk_frames > CHUNK_FRAMES:
            raise SystemExit(f"--chunk-frames {self.chunk_frames}: the distilled model makes exactly {CHUNK_FRAMES} frames")
        if not cosmos:
            return
        if self.cosmos_cmd is None and (self.cosmos_dir is None or not (self.cosmos_dir / "examples" / "inference.py").is_file()):
            raise SystemExit(f"COSMOS_DIR={self.cosmos_dir}: no examples/inference.py there (run scripts/setup_transfer.sh, "
                             "or set COSMOS_DIR to the cosmos-transfer2.5 checkout)")

    def key_fields(self) -> dict:
        """What changes a generated clip (the cache key)."""
        return {"model": self.model, "control": self.control, "steps": self.steps(), "resolution": self.resolution,
                "weight": self.control_weight, "threshold": self.edge_threshold, "guardrails": self.guardrails,
                "extra": self.spec_extra}


def load_prompts(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not data.get("scenes") or not data.get("cameras"):
        raise SystemExit(f"{path}: needs 'cameras' and 'scenes'")
    return data


def digest(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def prompt_for(prompts: dict, cam: str, window: Window) -> tuple[str, str]:
    """(scene id, prompt) for a window; the scene depends on the window only, so its cameras agree."""
    scenes = prompts["scenes"]
    scene = scenes[int(digest("scene", window.source, window.start)[:8], 16) % len(scenes)]
    template = prompts["cameras"].get(cam) or prompts["cameras"].get("default") or "{scene}"
    return scene["id"], template.replace("{scene}", scene["text"])


@dataclass
class Job:
    window: Window
    cam: str
    scene: str
    prompt: str
    seed: int
    key: str

    @property
    def name(self) -> str:  # unique in a batch, readable in Cosmos's log
        return f"ep{self.window.episode:06d}_f{self.window.start:06d}_{self.cam}_{self.key[:10]}"


def make_job(window: Window, cam: str, prompts: dict, s: Settings) -> Job:
    scene, prompt = prompt_for(prompts, cam, window)
    seed = s.seed + int(digest("seed", window.source, window.start)[:6], 16) % 100000
    # the camera's crop is in the key (a new crop shows other pixels); its size is not: assemble() rescales
    key = digest(window.source, window.start, window.length, cam, prompt, seed, s.key_fields(), s.views.get(cam))
    return Job(window, cam, scene, prompt, seed, key)


def select(all_windows: list[Window], cameras: list[str], prompts: dict, s: Settings,
           cache: Path | None) -> tuple[list[Window], list[Job]]:
    """Windows to put in the output, and the jobs (uncached generations) to run for them, within s.max_chunks."""
    def cached(w: Window) -> bool:
        return cache is not None and all((cache / f"{make_job(w, c, prompts, s).key}.mp4").is_file() for c in cameras)

    pattern = re.compile(s.priority, re.I) if s.priority else None
    rank = {}
    for w in all_windows:  # round-robin: every episode's first window, then every second window, ...
        rank[w] = (0 if cached(w) else 1, 0 if pattern and pattern.search(w.task) else 1, w.start // s.chunk_frames,
                   w.episode)
    chosen, jobs = [], []
    for w in sorted(all_windows, key=rank.__getitem__):
        todo = [make_job(w, c, prompts, s) for c in cameras]
        todo = [j for j in todo if not (cache and (cache / f"{j.key}.mp4").is_file())]
        if todo and s.max_chunks is not None and len(jobs) + len(todo) > s.max_chunks:
            continue
        chosen.append(w)
        jobs += todo
    return chosen, jobs


# ---------------------------------------------------------------------------------------------------- video


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args], check=True)


ENCODE = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20", "-g", "15"]  # as the converter


def cut(src: Path, start: int, n: int, dst: Path, fps: float, size: tuple[int, int] | None = None,
        crf: str = "20") -> None:
    """Frames [start, start + n) of src as an mp4 at fps (frame-exact: trim by frame number, not by time)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"trim=start_frame={start}:end_frame={start + n},setpts=N/({fps:g}*TB)"
    if size:
        vf += f",scale={size[0]}:{size[1]}"
    enc = [a if a != "20" else crf for a in ENCODE]
    ffmpeg("-i", str(src), "-vf", vf, "-r", f"{fps:g}", "-frames:v", str(n), *enc, str(dst))


def frame_count(path: Path) -> int | None:
    """Decoded frames in a video, or None if it won't decode."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                              "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=120)
        return int(out.stdout.strip().split(",")[0]) if out.returncode == 0 and out.stdout.strip() else None
    except (ValueError, subprocess.SubprocessError, OSError):
        return None


def video_size(path: Path) -> tuple[int, int] | None:
    """(width, height) of a video, or None if ffprobe can't tell."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                              "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60)
        w, h = out.stdout.strip().split(",")[:2]
        return int(w), int(h)
    except (ValueError, subprocess.SubprocessError, OSError):
        return None


def normalise(src: Path, n: int, fps: float, size: tuple[int, int], dst: Path) -> bool:
    """A Cosmos output re-encoded like the dataset (size, fps, codec), exactly n frames; False if it isn't n frames."""
    if frame_count(src) != n:
        return False
    cut(src, 0, n, dst, fps, size)
    return frame_count(dst) == n


# ---------------------------------------------------------------------------------------------------- GPU memory


class GpuMonitor:
    """Polls nvidia-smi: baseline and peak memory.used per GPU (MiB). Silent without nvidia-smi."""

    QUERY = ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"]

    def __init__(self, period_s: float = 2.0):
        self.period_s, self.peak, self.gpus = period_s, {}, {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.baseline = self.sample()

    def sample(self) -> dict[int, int]:
        try:
            out = subprocess.run(self.QUERY, capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return {}
        used = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 4 and parts[0].isdigit():
                i = int(parts[0])
                used[i] = int(float(parts[2]))
                self.gpus[i] = {"name": parts[1], "total_mib": int(float(parts[3]))}
        return used

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            for i, mib in self.sample().items():
                self.peak[i] = max(self.peak.get(i, 0), mib)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=15)
        for i, mib in self.sample().items():
            self.peak[i] = max(self.peak.get(i, 0), mib)

    def report(self) -> dict:
        return {str(i): {**self.gpus.get(i, {}), "baseline_mib": self.baseline.get(i),
                         "peak_mib": self.peak.get(i), "peak_minus_baseline_mib":
                         (self.peak[i] - self.baseline.get(i, 0)) if i in self.peak else None}
                for i in sorted(set(self.gpus) | set(self.peak))}


# ---------------------------------------------------------------------------------------------------- Cosmos


SAMPLE_RE = re.compile(r"Processing sample (\S+)")
AVG_RE = re.compile(r"Average time per chunk: ([0-9.eE+-]+)")
BLOCKED_RE = re.compile(r"GUARDRAIL BLOCKED|Guardrail blocked", re.I)


def parse_log(text: str) -> tuple[list[str], dict[str, float], set[str]]:
    """Samples Cosmos started, in order, its "Average time per chunk" (s) for each one that got that far, and the
    samples a guardrail blocked."""
    started, times, blocked, current = [], {}, set(), None
    for line in text.splitlines():
        if m := SAMPLE_RE.search(line):
            current = m.group(1)
            started.append(current)
        elif (m := AVG_RE.search(line)) and current:
            times[current] = float(m.group(1))
        elif current and BLOCKED_RE.search(line):
            blocked.add(current)
    return started, times, blocked


def read_logs(log: Path, out: Path) -> tuple[list[str], dict[str, float], set[str]]:
    """parse_log over Cosmos's stdout and its own <out>/debug.log. Upstream's console filter (cosmos_oss/init.py,
    _console_filter) drops every message logged from a cosmos_transfer2._src.* module unless COSMOS_VERBOSE=1, so
    "Average time per chunk" (transfer2/inference/inference_pipeline.py) and the video guardrail's "GUARDRAIL BLOCKED"
    are only in debug.log; "Processing sample" (cosmos_transfer2/inference.py) is in both."""
    texts = [p.read_text(errors="replace") if p.is_file() else "" for p in (log, out / "debug.log")]
    begun, times, blocked = parse_log(texts[0])
    begun2, times2, blocked2 = parse_log(texts[1])
    return begun or begun2, times2 | times, blocked | blocked2


def cosmos_command(s: Settings, specs: Path, out: Path) -> tuple[list[str], Path]:
    base = s.cosmos_cmd or [str((s.cosmos_dir or Path("$COSMOS_DIR")) / ".venv" / "bin" / "python"),
                            "examples/inference.py"]
    cmd = [*base, "-i", str(specs), "-o", str(out), f"--model={s.model}"]
    if not s.guardrails:
        cmd.append("--disable-guardrails")
    elif s.offload_guardrails:
        cmd.append("--offload-guardrail-models")
    cmd += s.cosmos_args
    cwd = s.cosmos_dir if s.cosmos_dir and s.cosmos_dir.is_dir() else Path.cwd()
    return cmd, cwd


def gpu_slots(s: Settings) -> list[str]:
    """The devices the Cosmos processes use: CUDA_VISIBLE_DEVICES's entries if set, else 0 .. gpus-1."""
    visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    if visible:
        if len(visible) < s.gpus:
            raise SystemExit(f"--gpus {s.gpus} but CUDA_VISIBLE_DEVICES lists {len(visible)}")
        return visible[:s.gpus]
    return [str(i) for i in range(s.gpus)]


def gpu_busy(s: Settings) -> str | None:
    """Why the GPUs to be used can't take Cosmos (less than COSMOS_VRAM_GB free), or None (also without nvidia-smi)."""
    probe = GpuMonitor()
    need = COSMOS_VRAM_GB * 1024
    busy = []
    for slot in gpu_slots(s):
        g = probe.gpus.get(int(slot)) if slot.isdigit() else None
        if g and g.get("total_mib") and g["total_mib"] - probe.baseline.get(int(slot), 0) < need:
            busy.append(f"GPU {slot}: {probe.baseline.get(int(slot))} of {g['total_mib']} MiB already used")
    return (f"less than {COSMOS_VRAM_GB} GB free ({'; '.join(busy)}): is training or serving on this GPU?"
            if busy else None)


def cosmos_env(s: Settings, slot: str | None) -> dict:
    env = dict(os.environ)
    if s.distilled:
        env["COSMOS_EXPERIMENTAL_CHECKPOINTS"] = "1"
    if slot is not None:
        env["CUDA_VISIBLE_DEVICES"] = slot
    # upstream downloads checkpoints with `uvx hf download` (checkpoint_db.py): uv's usual install folder on PATH
    local = str(Path.home() / ".local" / "bin")
    if local not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{local}:{env.get('PATH', '')}"
    return env


def spec(job: Job, clip: Path, s: Settings) -> dict:
    control = {"control_weight": s.control_weight}
    if s.control == "edge":
        control["preset_edge_threshold"] = s.edge_threshold
    out = {"name": job.name, "prompt": job.prompt, "video_path": str(clip.resolve()), "seed": job.seed,
           "resolution": s.resolution, s.control: control}
    if s.steps() is not None:
        out["num_steps"] = s.steps()
    if not s.distilled:
        out["guidance"] = 3
    return out | s.spec_extra


@dataclass
class Result:
    job: Job
    state: str = "pending"  # ok | failed | timeout | pending
    error: str | None = None
    gen_s: float | None = None  # Cosmos's own "Average time per chunk"
    wall_s: float | None = None  # since the previous output of the same process (the first includes start-up)
    raw: Path | None = None  # Cosmos's mp4


def run_cosmos(jobs: list[Job], ds: Dataset, work: Path, s: Settings, dry_run: bool = False) -> dict:
    """Cut the clips, run Cosmos over all jobs (retrying the rest after a crash), normalise outputs into work/ready.

    Returns {"results": {name: Result}, "rounds": [...], "wall_s", "gpu": {...}, "commands": [...]}.
    """
    clips, ready = work / "clips", work / "ready"
    results = {j.name: Result(j) for j in jobs}
    for j in jobs:
        clip = clips / f"{j.name}.mp4"
        if not (clip.is_file() and frame_count(clip) == j.window.length):
            cut(ds.video(j.window.episode, j.cam), j.window.start, j.window.length, clip, ds.fps, crf="12")
    report = {"results": results, "rounds": [], "commands": [], "wall_s": 0.0, "gpu": {}}
    if not jobs:
        return report
    deadline = time.monotonic() + s.timeout_s if s.timeout_s else None
    slots = gpu_slots(s)
    t0 = time.monotonic()
    monitor = GpuMonitor()
    with monitor:
        attempt = barren = 0
        while True:
            pending = [r for r in results.values() if r.state == "pending"]
            if not pending:
                break
            attempt += 1
            shards = max(1, min(s.gpus, len(pending)))
            procs = []
            for i in range(shards):
                part = pending[i::shards]
                out = work / f"out_a{attempt}_g{i}"
                shutil.rmtree(out, ignore_errors=True)  # a stale output would look like a finished clip
                out.mkdir(parents=True)
                specs = work / f"specs_a{attempt}_g{i}.jsonl"
                specs.write_text("".join(json.dumps(spec(r.job, clips / f"{r.job.name}.mp4", s)) + "\n" for r in part))
                cmd, cwd = cosmos_command(s, specs, out)
                env = cosmos_env(s, slots[i] if s.gpus > 1 else None)
                report["commands"].append({"cwd": str(cwd), "cmd": shlex.join(cmd),
                                           "env": {k: env[k] for k in ("COSMOS_EXPERIMENTAL_CHECKPOINTS",
                                                                       "CUDA_VISIBLE_DEVICES") if k in env}})
                if dry_run:
                    continue
                log = work / f"cosmos_a{attempt}_g{i}.log"
                handle = open(log, "w")
                procs.append((subprocess.Popen(cmd, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                               start_new_session=True), handle, part, out, log, time.time()))
                print(f"transfer: attempt {attempt}, GPU slot {i}: {len(part)} clip(s), log {log}", flush=True)
            if dry_run:
                break
            try:
                timed_out = wait(procs, deadline, results)
            except BaseException:  # Ctrl-C / SIGTERM: never leave a 65 GB Cosmos process behind on the GPU
                kill_all(procs)
                raise
            progress, videos = harvest(procs, results, ds, ready, timed_out)
            report["rounds"].append({"attempt": attempt, "clips": len(pending), "progress": progress,
                                     "videos": videos, "exit_codes": [p.returncode for p, *_ in procs],
                                     "timed_out": timed_out})
            # a crash that recurs before any video (e.g. a kernel the GPU lacks) must not reload the model once per
            # clip for hours: one retry after a round without any video, then stop
            barren = barren + 1 if not videos else 0
            if timed_out or not progress or barren >= 2:
                why = ("Cosmos made no progress" if not progress
                       else "Cosmos crashed in 2 rounds in a row without writing any video")
                for r in results.values():
                    if r.state == "pending":
                        r.state, r.error = ("timeout", "time budget used up") if timed_out else (
                            "failed", f"{why} (see the cosmos_*.log); not retried")
                break
    report["wall_s"] = round(time.monotonic() - t0, 2)
    report["gpu"] = monitor.report()
    return report


def kill_all(procs: list) -> None:
    """Stop the Cosmos processes (their whole process groups): SIGTERM, then SIGKILL after 30 s."""
    for p, *_ in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                p.terminate()
    for p, *_ in procs:
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                p.kill()
            p.wait()


def wait(procs: list, deadline: float | None, results: dict) -> bool:
    """Wait for the processes, printing each finished clip; kill them all at the deadline. True if it was hit."""
    seen = set()
    total = sum(len(part) for _, _, part, *_ in procs)
    while any(p.poll() is None for p, *_ in procs):
        for _, _, part, out, *_ in procs:
            for r in part:
                if r.job.name not in seen and (out / f"{r.job.name}.mp4").is_file():
                    seen.add(r.job.name)
                    print(f"transfer: {len(seen)}/{total} clips back ({r.job.name})", flush=True)
        if deadline and time.monotonic() > deadline:
            kill_all(procs)
            return True
        time.sleep(1.0)
    return False


def harvest(procs: list, results: dict, ds: Dataset, ready: Path, timed_out: bool) -> tuple[int, int]:
    """Classify each job of a finished round; returns (how many jobs left "pending" (done or failed), how many
    videos Cosmos wrote)."""
    progress = videos = 0
    for proc, handle, part, out, log, started in procs:
        handle.close()
        begun, gen, blocked = read_logs(log, out)
        outputs = sorted((r for r in part if (out / f"{r.job.name}.mp4").is_file()),
                         key=lambda r: (out / f"{r.job.name}.mp4").stat().st_mtime)
        videos += len(outputs)
        previous = started
        for r in outputs:
            mtime = (out / f"{r.job.name}.mp4").stat().st_mtime
            r.wall_s, previous = round(mtime - previous, 2), mtime
        crashed = proc.returncode != 0 and not timed_out
        culprit = next((n for n in reversed(begun) if not (out / f"{n}.mp4").is_file()), None) if crashed else None
        for r in part:
            raw = out / f"{r.job.name}.mp4"
            r.gen_s = gen.get(r.job.name)
            if raw.is_file():
                w, h = ds.size(r.job.cam)
                dst = ready / f"{r.job.key}.mp4"
                dst.parent.mkdir(parents=True, exist_ok=True)
                r.raw = raw
                try:
                    good = normalise(raw, r.job.window.length, ds.fps, (w, h), dst)
                except (OSError, subprocess.CalledProcessError) as e:
                    good = False
                    print(f"transfer: {r.job.name}: re-encoding the output failed: {e}", file=sys.stderr)
                if good:
                    r.state = "ok"
                else:
                    r.state, r.error = "failed", f"output is not {r.job.window.length} decodable frames"
                progress += 1
            elif r.job.name in begun and not timed_out and (not crashed or r.job.name == culprit):
                # finished without a video (a guardrail block; Cosmos goes on with keep_going) or the one it died on
                r.state = "failed"
                r.error = (f"Cosmos exited {proc.returncode} on this clip (see {log.name})" if crashed
                           else f"guardrail blocked it (see {out.name}/debug.log)" if r.job.name in blocked
                           else f"no output video (see {log.name} and {out.name}/debug.log)")
                progress += 1
            elif not crashed and not timed_out:
                r.state, r.error = "failed", f"never started (see {log.name})"
                progress += 1
    return progress, videos


# ---------------------------------------------------------------------------------------------------- output dataset


def assemble(ds: Dataset, chosen: list[Window], cameras: list[str], prompts: dict, s: Settings, cache: Path,
             out: Path) -> dict:
    """Write the augmented dataset (only windows whose every transferred camera is in the cache) to out."""
    import numpy as np
    import pandas as pd

    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    episodes, frames, parquet = [], 0, {}
    for w in sorted(chosen, key=lambda w: (w.episode, w.start)):
        jobs = [make_job(w, c, prompts, s) for c in cameras]
        if not all((cache / f"{j.key}.mp4").is_file() for j in jobs):
            continue
        index = len(episodes)
        chunk = index // int(ds.info.get("chunks_size", 1000))
        if w.episode not in parquet:
            parquet = {w.episode: pd.read_parquet(ds.data(w.episode))}  # windows are sorted: one episode at a time
        rows = parquet[w.episode].iloc[w.start:w.start + w.length].copy().reset_index(drop=True)
        n = len(rows)
        if n != w.length:
            print(f"transfer: skipped {w.tag}: the parquet has {n} rows there, not {w.length}", file=sys.stderr)
            continue
        rows["frame_index"] = np.arange(n, dtype=np.int64)
        rows["episode_index"] = np.full(n, index, dtype=np.int64)
        rows["index"] = np.arange(frames, frames + n, dtype=np.int64)
        rows["timestamp"] = (np.arange(n) / ds.fps).astype(np.float32)
        if "next.done" in rows:
            rows["next.done"] = np.arange(n) == n - 1
        written = [tmp / ds.info["data_path"].format(episode_chunk=chunk, episode_index=index)]
        written += [tmp / ds.info["video_path"].format(episode_chunk=chunk, video_key=f"observation.images.{cam}",
                                                       episode_index=index) for cam in ds.cameras]
        try:
            written[0].parent.mkdir(parents=True, exist_ok=True)
            rows.to_parquet(written[0])
            for cam, dst in zip(ds.cameras, written[1:]):
                dst.parent.mkdir(parents=True, exist_ok=True)
                job = next((j for j in jobs if j.cam == cam), None)
                if job and video_size(cache / f"{job.key}.mp4") == ds.size(cam):
                    shutil.copyfile(cache / f"{job.key}.mp4", dst)
                elif job:  # cached for a dataset written at another size (e.g. the converter's 1024x768 -> 640x480)
                    cut(cache / f"{job.key}.mp4", 0, w.length, dst, ds.fps, ds.size(cam))
                else:
                    cut(ds.video(w.episode, cam), w.start, w.length, dst, ds.fps, ds.size(cam))
        except (OSError, subprocess.CalledProcessError, ValueError) as e:
            print(f"transfer: skipped {w.tag}: {type(e).__name__}: {e}", file=sys.stderr)
            for f in written:
                f.unlink(missing_ok=True)
            continue
        episodes.append({"episode_index": index, "tasks": [w.task], "length": n,
                         "source": f"{w.source}+transfer[{w.start}:{w.start + n}]", "synthetic": True,
                         "generator": f"cosmos-transfer2.5 {s.model} {s.control}", "transferred": cameras,
                         "scene": jobs[0].scene, "source_episode_index": w.episode})
        frames += n
    if not episodes:
        shutil.rmtree(tmp, ignore_errors=True)
        if out.exists():
            shutil.rmtree(out)  # pipeline.sh adds $TRANSFER_DATASET only if it exists: never leave a stale one
        return {"episodes": 0, "frames": 0}
    meta = tmp / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    count = len(episodes)
    info = dict(ds.info) | {"total_episodes": count, "total_frames": frames,
                            "total_videos": count * len(ds.cameras),
                            "total_chunks": (count - 1) // int(ds.info.get("chunks_size", 1000)) + 1,
                            "splits": {"train": f"0:{count}"}}
    (meta / "info.json").write_text(json.dumps(info, indent=2))
    (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    for name in ("tasks.jsonl", "modality.json", "camera_views.json"):  # not stats (pipeline.sh makes them per dataset)
        if (ds.root / "meta" / name).is_file():
            shutil.copyfile(ds.root / "meta" / name, meta / name)
    (meta / "transfer.json").write_text(json.dumps({
        "synthetic": True, "generator": "nvidia-cosmos/cosmos-transfer2.5", "source_dataset": str(ds.root),
        "settings": {k: v for k, v in s.key_fields().items()} | {"cameras": cameras, "chunk_frames": s.chunk_frames},
        "episodes": count, "frames": frames, "attribution": "Built on NVIDIA Cosmos",
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return {"episodes": count, "frames": frames}


def store(results: dict, ready: Path, cache: Path) -> None:
    """Move normalised outputs into the cache with a sidecar describing them."""
    cache.mkdir(parents=True, exist_ok=True)
    for r in results.values():
        if r.state == "ok" and (ready / f"{r.job.key}.mp4").is_file():
            shutil.move(str(ready / f"{r.job.key}.mp4"), cache / f"{r.job.key}.mp4")
            (cache / f"{r.job.key}.json").write_text(json.dumps({
                "source": r.job.window.source, "start": r.job.window.start, "length": r.job.window.length,
                "camera": r.job.cam, "scene": r.job.scene, "prompt": r.job.prompt, "seed": r.job.seed,
                "gen_s": r.gen_s, "wall_s": r.wall_s}, indent=2))


def summary(results: dict) -> dict:
    states = {}
    for r in results.values():
        states[r.state] = states.get(r.state, 0) + 1
    return {"jobs": len(results), **states,
            "failures": [{"clip": r.job.name, "window": r.job.window.tag, "camera": r.job.cam, "state": r.state,
                          "error": r.error} for r in results.values() if r.state not in ("ok",)][:50]}


# ---------------------------------------------------------------------------------------------------- commands


def settings_from(args) -> Settings:
    env = os.environ.get
    cosmos_cmd = args.cosmos_cmd or env("TRANSFER_COSMOS_CMD")
    cosmos_dir = args.cosmos_dir or env("COSMOS_DIR")
    max_chunks = args.max_chunks if args.max_chunks is not None else env("TRANSFER_MAX_CHUNKS", "50")
    extra = args.spec_extra or env("TRANSFER_SPEC_EXTRA") or "{}"
    guard = env("TRANSFER_GUARDRAILS", "1") != "0" if args.guardrails is None else args.guardrails
    s = Settings(
        cameras=[c for c in (args.cameras or env("TRANSFER_CAMERAS", "cam2")).replace(",", " ").split() if c],
        model=args.model or env("TRANSFER_MODEL", "edge/distilled"),
        control=args.control or env("TRANSFER_CONTROL", "edge"),
        num_steps=args.num_steps,
        resolution=args.resolution or env("TRANSFER_RESOLUTION", "720"),
        control_weight=args.control_weight,
        edge_threshold=args.edge_threshold,
        guardrails=guard,
        offload_guardrails=args.offload_guardrails or env("TRANSFER_OFFLOAD_GUARDRAILS", "0") == "1",
        seed=args.seed,
        spec_extra=json.loads(extra),
        chunk_frames=args.chunk_frames,
        min_frames=args.min_frames,
        max_chunks=None if str(max_chunks).lower() in ("all", "none", "") else int(max_chunks),
        priority=args.priority if args.priority is not None else env("TRANSFER_PRIORITY", DEFAULT_PRIORITY),
        prompts=Path(args.prompts or env("TRANSFER_PROMPTS", str(PROMPTS))),
        gpus=int(args.gpus or env("TRANSFER_GPUS", "1")),
        timeout_s=float(args.timeout_s or env("TRANSFER_TIMEOUT_S", "0")) or None,
        cosmos_dir=Path(cosmos_dir).expanduser() if cosmos_dir else None,
        cosmos_cmd=shlex.split(cosmos_cmd) if cosmos_cmd else None,
        cosmos_args=shlex.split(args.cosmos_args or env("TRANSFER_COSMOS_ARGS") or ""),
    )
    if not s.guardrails:
        print(f"transfer: WARNING guardrails disabled. {LICENCE_NOTE}", file=sys.stderr)
    return s


def check_cameras(ds: Dataset, cameras: list[str]) -> None:
    missing = [c for c in cameras if c not in ds.cameras]
    if missing:
        raise SystemExit(f"cameras {missing} are not in {ds.root} (it has {ds.cameras})")


def note_status(status: Path | None, data: dict) -> None:
    if status is None:
        return
    sys.path.insert(0, str(ROOT / "scripts"))
    from flora_steps import status as merge

    merge(status, [f"transfer={json.dumps(data)}"])


def run_paths(args) -> tuple[Path, Path, Path, Path, Path | None]:
    """(dataset, out, cache, scratch, pipeline_status.json or None) for `run`; refuses an out that would delete the
    dataset or the work dir (the out folder is replaced)."""
    work = Path(args.work).resolve() if args.work else None
    if not (args.dataset or work):
        raise SystemExit("--work or --dataset is required")
    ds_path = resolve_dataset(Path(args.dataset).resolve() if args.dataset else work)
    out_arg = args.out or os.environ.get("TRANSFER_DATASET") or (str(work / "transfer") if work else None)
    if not out_arg:
        raise SystemExit("--out (or TRANSFER_DATASET) is required without --work")
    out = Path(out_arg).resolve()
    for keep in filter(None, (ds_path, work)):  # the out folder is deleted and rewritten
        if out == keep or out in keep.parents:
            raise SystemExit(f"output {out} would delete {keep}; point TRANSFER_DATASET/--out elsewhere")
    if ds_path in out.parents:
        raise SystemExit(f"output {out} is inside the dataset {ds_path}; point TRANSFER_DATASET/--out elsewhere")
    if out.is_dir() and any(out.iterdir()) and not (out / "meta" / "transfer.json").is_file():
        raise SystemExit(f"output {out} exists and is not a Transfer output (no meta/transfer.json); not replacing it")
    if work and not os.environ.get("TRANSFER_DATASET") and not args.out:
        print(f"transfer: WARNING TRANSFER_DATASET is unset: pipeline.sh will not train on {out}; "
              f"export TRANSFER_DATASET={out}", file=sys.stderr)
    base = work or out.parent
    cache = Path(args.cache).resolve() if args.cache else base / "transfer_cache"
    scratch = base / "transfer_run" / time.strftime("%Y%m%d-%H%M%S")
    return ds_path, out, cache, scratch, (work / "pipeline_status.json" if work else None)


def cmd_run(args) -> int:
    """pipeline.sh step 4. Anything that goes wrong is reported (stderr, pipeline_status.json "transfer") and, unless
    --strict, returns 0, so training goes on without Transfer."""
    status = None
    try:
        s = settings_from(args)
        ds_path, out, cache, scratch, status = run_paths(args)
        return run(args, s, ds_path, out, cache, scratch, status)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        if isinstance(e, SystemExit) and e.code in (0, None):
            raise
        message = str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
        print(f"transfer: FAILED, training goes on without Transfer: {message}", file=sys.stderr)
        try:
            note_status(status, {"state": "failed", "error": message})
        except Exception:  # noqa: BLE001
            pass
        return 1 if args.strict else 0


def run(args, s: Settings, ds_path: Path, out: Path, cache: Path, scratch: Path, status: Path | None) -> int:
    ds = load_dataset(ds_path)
    check_cameras(ds, s.cameras)
    s.views = ds.views
    prompts = load_prompts(s.prompts)
    chosen, jobs = select(windows(ds, s.chunk_frames, s.min_frames), s.cameras, prompts, s, cache)
    if not args.dry_run:
        s.check(cosmos=bool(jobs))  # TRANSFER_MAX_CHUNKS=0 rebuilds from the cache: no Cosmos needed on this box
    print(f"transfer: {len(ds.episodes)} episodes -> {len(chosen)} windows, {len(jobs)} new Cosmos clips "
          f"(cameras {','.join(s.cameras)}, max {s.max_chunks}, cache {cache})", flush=True)
    if jobs and not args.dry_run and not args.force and (why := gpu_busy(s)):
        print(f"transfer: generating nothing new, {why} (--force to run anyway)", file=sys.stderr)
        jobs = []
    report = run_cosmos(jobs, ds, scratch, s, dry_run=args.dry_run)
    if args.dry_run:
        for c in report["commands"]:
            print(f"transfer: dry run: (cd {c['cwd']} && {' '.join(f'{k}={v}' for k, v in c['env'].items())} {c['cmd']})")
        print(f"transfer: dry run: specs and clips in {scratch}")
        return 0
    store(report["results"], scratch / "ready", cache)
    written = assemble(ds, chosen, s.cameras, prompts, s, cache, out)
    failures = summary(report["results"])["failures"]
    result = {"state": "done", "out": str(out) if written["episodes"] else None, **written,
              **{k: v for k, v in summary(report["results"]).items() if k != "failures"},
              "first_error": failures[0]["error"] if failures else None,
              "wall_s": report["wall_s"], "log_dir": str(scratch)}
    scratch.mkdir(parents=True, exist_ok=True)  # with no new clip (all cached, GPU busy) nothing else made it
    (scratch / "report.json").write_text(json.dumps({**result, **summary(report["results"]),
                                                     "commands": report["commands"], "gpu": report["gpu"],
                                                     "rounds": report["rounds"]}, indent=2))
    note_status(status, result)
    print(f"transfer: {written['episodes']} synthetic episodes ({written['frames']} frames) in "
          f"{out if written['episodes'] else '(none written)'}; {result.get('ok', 0)} new clips ok, "
          f"{result.get('failed', 0)} failed, {result.get('timeout', 0)} timed out; report {scratch / 'report.json'}")
    if not written["episodes"] and args.strict:
        return 1
    return 0


def pick_bench(all_windows: list[Window], n: int, s: Settings) -> list[Window]:
    """n full-length windows from different episodes, --priority tasks first, then spread over the dataset."""
    full = [w for w in all_windows if w.length == s.chunk_frames] or all_windows
    pattern = re.compile(s.priority, re.I) if s.priority else None
    firsts = {}
    for w in full:
        firsts.setdefault(w.episode, w)
    pool = list(firsts.values())
    top = [w for w in pool if pattern and pattern.search(w.task)]
    rest = [w for w in pool if w not in top]
    step = max(1, len(rest) // max(1, n))
    picks = (top + rest[::step] + rest)[:n * 3]
    seen, out = set(), []
    for w in picks:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out[:n]


def decision(b: dict, window_h: float, target: int, plan_episodes: int | None = None) -> str:
    """The 22:00 paragraph: what this speed buys overnight, and the plan's rule. plan_episodes: dataset episodes
    expected at the cutoff (each recorded cycle is 2 dataset episodes after the stage split)."""
    per, start = b["s_per_chunk"], b["startup_s"] or 0.0
    gpus, total = b["gpus"], b["dataset"]["generations_all"]
    per_episode = total / max(1, b["dataset"]["episodes"])  # chunks per dataset episode, all chosen cameras
    if not per:
        return ("No clip came back, so there is no timing: Transfer stays 'explored' unless the failure "
                "(see failures and the cosmos_*.log) is fixed and the bench rerun before 22:00.")
    here_h = (start + math.ceil(total / gpus) * per) / 3600  # every window of the benched dataset
    fit = max(0, int((window_h * 3600 - start) // per)) * gpus
    target_h = (start + math.ceil(target / gpus) * per) / 3600
    frames = b["dataset"]["frames"] or 1
    share = min(1.0, fit * b["chunk_frames"] / (frames * max(1, len(b["cameras"]))))
    night_total, night_h, planned = total, here_h, ""
    if plan_episodes:  # the verdict is about the cutoff dataset, not the (smaller) benched one
        night_total = math.ceil(plan_episodes * per_episode)
        night_h = (start + math.ceil(night_total / gpus) * per) / 3600
        planned = f" For {plan_episodes} episodes at the cutoff (~{night_total} chunks) that is {night_h:.1f} h."
    verdict = ("GO: Transfer every window" if night_h <= window_h else
               f"GO with TRANSFER_MAX_CHUNKS={min(fit, night_total)}" if fit >= target else
               "NO-GO for training: keep the bench clips as an 'explored' artefact")
    return (f"At {per:.1f} s per {b['chunk_frames']}-frame chunk (start-up {start:.0f} s, {gpus} GPU"
            f"{'s' if gpus > 1 else ''}, model {b['model']}, guardrails {'on' if b['guardrails'] else 'off'}), "
            f"all {total} {'+'.join(b['cameras'])} chunks of this dataset's {b['dataset']['episodes']} episodes would "
            f"take {here_h:.1f} h ({per_episode:.1f} chunks per episode).{planned} {target} chunks take "
            f"{target_h:.2f} h; a {window_h:g} h window fits {fit} chunks (~{fit / per_episode:.0f} whole episodes, "
            f"~{share:.0%} of the frames of the chosen cameras in this dataset). Rule (PLAN.md 7.3/9.1): GO if at "
            f"least {target} chunks fit before 03:30 on a GPU that is not training or serving, AND the previews keep "
            f"every block's shape and colour. Verdict on timing alone: {verdict}.")


def cmd_bench(args) -> int:
    s = settings_from(args)
    s.max_chunks = None
    ds = load_dataset(resolve_dataset(Path(args.dataset).resolve()))
    check_cameras(ds, s.cameras)
    s.views = ds.views
    if not args.dry_run:
        s.check()
    prompts = load_prompts(s.prompts)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    every = windows(ds, s.chunk_frames, s.min_frames)
    picks = pick_bench(every, args.n, s)
    if not picks:
        raise SystemExit(f"{ds.root}: no window of at least {s.min_frames} frames")
    jobs = [make_job(w, c, prompts, s) for w in picks for c in s.cameras]
    if not args.dry_run and not args.force and (why := gpu_busy(s)):
        raise SystemExit(f"transfer bench: {why} --force to run anyway")
    print(f"transfer bench: {len(picks)} window(s) x {len(s.cameras)} camera(s) = {len(jobs)} clip(s) of "
          f"<= {s.chunk_frames} frames at {ds.fps:g} fps; out {out}", flush=True)
    work = out / "work"
    report = run_cosmos(jobs, ds, work, s, dry_run=args.dry_run)
    if args.dry_run:
        for c in report["commands"]:
            print(f"transfer bench: dry run: (cd {c['cwd']} && {' '.join(f'{k}={v}' for k, v in c['env'].items())} {c['cmd']})")
        return 0
    results = list(report["results"].values())
    ok = [r for r in results if r.state == "ok"]
    gens = [r.gen_s for r in ok if r.gen_s is not None]
    first_out = {}  # per Cosmos process (output folder), its first output: that one's wall_s includes the model load
    for r in results:
        if r.raw is not None and r.wall_s is not None:
            d = r.raw.parent
            if d not in first_out or r.raw.stat().st_mtime < first_out[d].raw.stat().st_mtime:
                first_out[d] = r
    firsts = {id(r) for r in first_out.values()}
    steady = [r.wall_s for r in ok if r.wall_s is not None and id(r) not in firsts]
    clip_chunks = {r.job.name: chunks_per_clip(r.job.window.length, s.chunk_frames) for r in results}
    if steady:
        per, how = statistics.median(steady), "median wall time between outputs (2nd clip on: load excluded)"
    elif gens:
        per, how = statistics.median(gens), "Cosmos's own 'Average time per chunk' (generation only; use --n >= 2)"
    elif ok:
        per, how = report["wall_s"] / len(ok), "total wall / clips (includes start-up; pessimistic)"
    else:
        per, how = None, "no clip came back"
    if per is not None:
        per = per / max(1, statistics.median(clip_chunks[r.job.name] for r in ok))
    first = [r.wall_s for r in first_out.values()]
    startup = max(0.0, statistics.median(first) - (per or 0)) if first else None
    gens_all = len(every) * len(s.cameras)
    b = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(),
        "model": s.model, "control": s.control, "num_steps": s.steps(), "resolution": s.resolution,
        "guardrails": s.guardrails, "gpus": s.gpus, "cameras": s.cameras, "chunk_frames": s.chunk_frames,
        "fps": ds.fps, "clips_requested": len(jobs), "clips_ok": len(ok),
        "wall_s": report["wall_s"], "startup_s": round(startup, 1) if startup is not None else None,
        "s_per_chunk": round(per, 2) if per else None, "s_per_chunk_method": how,
        "per_clip": [{"clip": r.job.name, "window": r.job.window.tag, "frames": r.job.window.length,
                      "chunks": clip_chunks[r.job.name], "state": r.state, "gen_s": r.gen_s, "wall_s": r.wall_s,
                      "error": r.error} for r in results],
        "gpu": report["gpu"],
        "gpu_mem_peak_mib": max((g.get("peak_mib") or 0 for g in report["gpu"].values()), default=None) or None,
        "dataset": {"path": str(ds.root), "episodes": len(ds.episodes), "frames": sum(int(e["length"]) for e in ds.episodes),
                    "windows": len(every), "generations_all": gens_all},
        "rounds": report["rounds"], "commands": report["commands"],
    }
    b["plan_episodes"] = args.plan_episodes
    b["decision"] = decision(b, args.window_h, args.target, args.plan_episodes)
    store(report["results"], work / "ready", out / "cache")
    written = assemble(ds, picks, s.cameras, prompts, s, out / "cache", out / "dataset")
    b["dataset_written"] = written | {"path": str(out / "dataset") if written["episodes"] else None}
    previews = out / "preview"
    for r in ok:
        try:
            src = work / "clips" / f"{r.job.name}.mp4"
            previews.mkdir(exist_ok=True)
            ffmpeg("-i", str(src), "-i", str(out / "cache" / f"{r.job.key}.mp4"), "-filter_complex",
                   "[0:v][1:v]hstack=inputs=2", *ENCODE, str(previews / f"{r.job.name}_input_vs_transfer.mp4"))
        except (subprocess.CalledProcessError, OSError) as e:
            print(f"transfer bench: preview of {r.job.name} failed: {e}", file=sys.stderr)
    (out / "bench.json").write_text(json.dumps(b, indent=2))
    (out / "decision.txt").write_text(b["decision"] + "\n")
    print(f"transfer bench: {len(ok)}/{len(jobs)} clips ok, wall {report['wall_s']:.0f} s, "
          f"{b['s_per_chunk']} s per chunk ({how}), GPU peak {b['gpu_mem_peak_mib']} MiB")
    print(f"transfer bench: wrote {out / 'bench.json'}, previews in {previews}")
    print(b["decision"])
    return 0 if ok else 1


def cmd_plan(args) -> int:
    s = settings_from(args)
    ds = load_dataset(resolve_dataset(Path(args.dataset).resolve()))
    check_cameras(ds, s.cameras)
    s.views = ds.views
    every = windows(ds, s.chunk_frames, s.min_frames)
    prompts = load_prompts(s.prompts)
    chosen, jobs = select(every, s.cameras, prompts, s, Path(args.cache) if args.cache else None)
    per = args.s_per_chunk
    print(json.dumps({"episodes": len(ds.episodes), "fps": ds.fps, "windows": len(every),
                      "generations_all": len(every) * len(s.cameras), "chosen_windows": len(chosen),
                      "new_generations": len(jobs), "hours_all_at_s_per_chunk": round(len(every) * len(s.cameras) * per / 3600, 2),
                      "hours_chosen_at_s_per_chunk": round(len(jobs) * per / 3600, 2), "s_per_chunk": per}, indent=2))
    return 0


def interrupted(signum, frame):
    """SIGTERM (kill, `timeout`) unwinds like Ctrl-C, so the Cosmos processes are stopped too (see kill_all)."""
    raise KeyboardInterrupt(signal.Signals(signum).name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cameras", help="cameras to transfer, e.g. cam2 or cam1,cam2 (env TRANSFER_CAMERAS; default cam2)")
    common.add_argument("--model", help="Cosmos --model (env TRANSFER_MODEL; default edge/distilled; base: edge)")
    common.add_argument("--control", help="edge (default), vis, depth or seg (only edge has a distilled model)")
    common.add_argument("--num-steps", type=int, help="diffusion steps (default 4 distilled, else Cosmos's 35)")
    common.add_argument("--resolution", help="Cosmos resolution (default 720; output is resized back to the dataset's)")
    common.add_argument("--control-weight", type=float, default=1.0)
    common.add_argument("--edge-threshold", default="medium", choices=["very_low", "low", "medium", "high", "very_high"])
    common.add_argument("--guardrails", dest="guardrails", action="store_true", default=None,
                        help="Cosmos guardrails on (default; env TRANSFER_GUARDRAILS=0 turns them off)")
    common.add_argument("--no-guardrails", dest="guardrails", action="store_false",
                        help=f"pass --disable-guardrails to Cosmos. {LICENCE_NOTE}")
    common.add_argument("--offload-guardrails", action="store_true", help="--offload-guardrail-models (saves GPU memory)")
    common.add_argument("--seed", type=int, default=2025)
    common.add_argument("--spec-extra", help="JSON merged into every Cosmos spec (env TRANSFER_SPEC_EXTRA)")
    common.add_argument("--chunk-frames", type=int, default=CHUNK_FRAMES)
    common.add_argument("--min-frames", type=int, default=MIN_FRAMES)
    common.add_argument("--max-chunks", help="Cosmos generations to run, or 'all' (env TRANSFER_MAX_CHUNKS; default 50)")
    common.add_argument("--priority", help=f"regex on the task text picked first (default {DEFAULT_PRIORITY!r}; '' for none)")
    common.add_argument("--prompts", help=f"prompt file (default {PROMPTS.relative_to(ROOT)})")
    common.add_argument("--gpus", type=int, help="GPUs to use, one Cosmos process each (env TRANSFER_GPUS; default 1)")
    common.add_argument("--timeout-s", type=float, help="stop Cosmos after this long, keep what came back (env TRANSFER_TIMEOUT_S)")
    common.add_argument("--cosmos-dir", help="cosmos-transfer2.5 checkout with its .venv (env COSMOS_DIR)")
    common.add_argument("--cosmos-cmd", help="instead of '.venv/bin/python examples/inference.py' (env TRANSFER_COSMOS_CMD)")
    common.add_argument("--cosmos-args", help="more examples/inference.py options, e.g. '--compile-tokenizer MODERATE' "
                        "(env TRANSFER_COSMOS_ARGS)")
    common.add_argument("--cache", help="generated clip cache (default <work or out parent>/transfer_cache)")
    common.add_argument("--dry-run", action="store_true", help="cut clips and write specs, print the Cosmos command, run nothing")

    p = sub.add_parser("run", parents=[common], help="augment a dataset (pipeline.sh step 4)")
    p.add_argument("--work", help="pipeline.sh work dir: reads <work>/dataset, writes $TRANSFER_DATASET or <work>/transfer")
    p.add_argument("--dataset", help="the LeRobot dataset to augment")
    p.add_argument("--out", help="the augmented dataset folder (replaced)")
    p.add_argument("--strict", action="store_true", help="exit 1 when nothing was generated (default: 0, warn)")
    p.add_argument("--force", action="store_true", help="run even if the GPU has less than 65.4 GB free")
    p = sub.add_parser("bench", parents=[common], help="time N clips and write bench.json + the 22:00 decision")
    p.add_argument("--dataset", required=True, help="a LeRobot dataset or a pipeline.sh work dir")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1, help="windows to time (each one 93-frame chunk per camera)")
    p.add_argument("--window-h", type=float, default=3.0,
                   help="hours Transfer can run overnight (default 3: cutoff dataset ready ~00:00, copied back by 03:15)")
    p.add_argument("--target", type=int, default=50, help="chunks the plan wants (PLAN.md 9.1: ~50)")
    p.add_argument("--plan-episodes", type=int, help="dataset episodes expected at the 23:15 cutoff (2 per cycle: "
                   "150 cycles -> 300) to project the full run")
    p.add_argument("--force", action="store_true", help="run even if the GPU looks busy")
    p = sub.add_parser("plan", parents=[common], help="count windows and cost without running anything")
    p.add_argument("--dataset", required=True)
    p.add_argument("--s-per-chunk", type=float, default=78.5, help="for the estimate (docs: 78.5 s, RTX PRO 6000, distilled)")
    args = parser.parse_args(argv)
    try:
        return {"run": cmd_run, "bench": cmd_bench, "plan": cmd_plan}[args.cmd](args)
    except KeyboardInterrupt as e:
        print(f"transfer: interrupted ({e or 'Ctrl-C'}); Cosmos stopped, nothing written", file=sys.stderr)
        return 130


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    sys.exit(main())
