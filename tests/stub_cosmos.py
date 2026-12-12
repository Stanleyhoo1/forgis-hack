"""A stand-in for cosmos-transfer2.5's examples/inference.py (no GPU): TRANSFER_COSMOS_CMD="python tests/stub_cosmos.py".

Takes the same arguments the hook passes (-i specs.jsonl -o out --model=... [--disable-guardrails]
[--offload-guardrail-models]), checks each spec like upstream's pydantic model would (name, prompt, video_path,
exactly one control), and per sample logs upstream's lines where upstream's console filter puts them: "[i/n]
Processing sample NAME" on stdout and in <out>/debug.log; "Average time per chunk: X" and the video guardrail's
"GUARDRAIL BLOCKED" only in <out>/debug.log (cosmos_oss/init.py hides cosmos_transfer2._src.* messages from the
console). Writes <out>/<name>.mp4 (the clip with colours inverted, same frames), .json and .txt.

Env: STUB_FAIL=a,b    samples whose name contains a or b get no video (as a guardrail block with keep_going)
     STUB_CRASH=a     the process exits 1 while on the sample whose name contains a
     STUB_SHORT=a     samples whose name contains a come back one frame short
     STUB_SLEEP=0.2   seconds per sample;  STUB_LOAD_S=0.1  seconds of "model load"
     STUB_CALLS=path  one JSON line per call (argv and sample names) is appended there
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def names(var):
    return [n for n in os.environ.get(var, "").split(",") if n]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", nargs="+", required=True)
    parser.add_argument("-o", required=True)
    parser.add_argument("--model", default="edge")
    parser.add_argument("--disable-guardrails", action="store_true")
    parser.add_argument("--offload-guardrail-models", action="store_true")
    args = parser.parse_args()
    samples = [json.loads(line) for path in args.i for line in Path(path).read_text().splitlines() if line.strip()]
    for s in samples:
        controls = [k for k in ("edge", "vis", "depth", "seg") if k in s]
        if not s.get("name") or not s.get("prompt") or not Path(s["video_path"]).is_file() or len(controls) != 1:
            print(f"Error validating parameters: {s}", file=sys.stderr)
            return 1
        if args.model.endswith("/distilled") and os.environ.get("COSMOS_EXPERIMENTAL_CHECKPOINTS") != "1":
            print("model edge/distilled is not a valid choice (COSMOS_EXPERIMENTAL_CHECKPOINTS unset)", file=sys.stderr)
            return 2
    if os.environ.get("STUB_CALLS"):
        with open(os.environ["STUB_CALLS"], "a") as f:
            f.write(json.dumps({"argv": sys.argv[1:], "names": [s["name"] for s in samples],
                                "cuda": os.environ.get("CUDA_VISIBLE_DEVICES"), "pid": os.getpid()}) + "\n")
    out = Path(args.o)
    out.mkdir(parents=True, exist_ok=True)
    debug = open(out / "debug.log", "w", buffering=1)

    def log(message, console=True):  # upstream: console (stdout) and <out>/debug.log, or debug.log only
        debug.write(f"[12-12 21:00:00|INFO|stub:1:main] {message}\n")
        if console:
            print(f"[12-12 21:00:00|INFO|inference.py:1:generate] {message}", flush=True)

    time.sleep(float(os.environ.get("STUB_LOAD_S", "0")))
    log(f"Generating {len(samples)} samples: {[s['name'] for s in samples]}")
    for i, s in enumerate(samples):
        name = s["name"]
        log(f"[{i + 1}/{len(samples)}] Processing sample {name}")
        if any(c in name for c in names("STUB_CRASH")):
            print("CUDA error: an illegal memory access was encountered", flush=True)
            return 1
        time.sleep(float(os.environ.get("STUB_SLEEP", "0")))
        log("Generating chunk 1/1", console=False)
        log(f"Average time per chunk: {float(os.environ.get('STUB_SLEEP', '0')) + 0.01:.3f}", console=False)
        if any(c in name for c in names("STUB_FAIL")):
            log("GUARDRAIL BLOCKED: Video blocked by VideoContentSafetyFilter", console=False)
            continue
        vf = "negate"
        if any(c in name for c in names("STUB_SHORT")):
            vf += ",trim=start_frame=1"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", s["video_path"], "-vf", vf,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out / f"{name}.mp4")], check=True)
        (out / f"{name}.json").write_text(json.dumps(s))
        (out / f"{name}.txt").write_text(s["prompt"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
