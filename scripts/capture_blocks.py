"""Labelled still images of terminal blocks from the wrist camera, for the inspector and the visibility test. Moves
nothing: put the arm where you want it first (e.g. python scripts/go_home.py --pose inspect), then place blocks.

    python scripts/capture_blocks.py                      # cam2, into data/blocks/
    python scripts/capture_blocks.py --camera cam1 --out data/blocks_cam1

At each prompt type a label and press Enter to save one image, Enter alone reuses the last label, q quits.
Label as  <colour>_<good|defect>_<id>_<face>[_<what>], e.g.  blue_good_03_open  or  black_defect_02_closed_crack.
Each image is saved as the cell sends it (JPEG, no re-encoding) as <time>_<label>.jpg, and one line per image goes to
labels.jsonl beside it (file, label, camera, size, joints, tool pose). data/ is gitignored.

PLAN.md: 1024x768 everywhere (the size the cell serves after its first recording, until a camera restart), so the
inspector sees what it will see at run time. The script warns when an image isn't the --expect size; a throwaway
record_start + record_stop(keep=False) switches a freshly started cell to it.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forgis.anomaly import parse_capture_label  # noqa: E402
from forgis.cell import ROOT, CellError, connect  # noqa: E402

FRAME_HEADERS = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}  # a JPEG's start-of-frame markers


def sanitize_label(raw: str) -> str:
    """Normalize a typed capture label into a safe filename/JSONL label token."""
    return re.sub(r"[^a-z0-9_-]+", "_", raw.lower()).strip("_-")


def save_capture(
    out: Path,
    *,
    label: str,
    camera: str,
    jpeg: bytes,
    state: dict,
    stamp: str | None = None,
) -> tuple[Path, dict]:
    """Write one raw JPEG and append its metadata record to labels.jsonl."""
    out.mkdir(parents=True, exist_ok=True)
    size = jpeg_size(jpeg)
    ts = stamp or datetime.now().strftime("%H%M%S_%f")[:-3]
    path = out / f"{ts}_{label}.jpg"
    path.write_bytes(jpeg)
    record = {
        "file": path.name,
        "label": label,
        "camera": camera,
        "size": list(size) if size is not None else None,
        "time": datetime.now().isoformat(timespec="seconds"),
        "joints_deg": [round(math.degrees(v), 2) for v in state["position"]],
        "tcp_pose": [round(v, 4) for v in state["tcp_pose"]],
    }
    index = out / "labels.jsonl"
    with index.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return path, record


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a JPEG's frame header; None when it has none."""
    at = 2
    while at + 9 <= len(data) and data[at] == 0xFF:
        if data[at + 1] in FRAME_HEADERS:
            return int.from_bytes(data[at + 7: at + 9], "big"), int.from_bytes(data[at + 5: at + 7], "big")
        at += 2 + int.from_bytes(data[at + 2: at + 4], "big")
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", default="cam2", help="cam2 is the wrist camera (default), cam1 the fixed one")
    ap.add_argument("--out", default=str(ROOT / "data" / "blocks"), help="folder for the images and labels.jsonl")
    ap.add_argument("--expect", default="1024x768", help="the image size to expect, WxH (PLAN.md: 1024x768)")
    args = ap.parse_args(argv)
    expect = tuple(int(v) for v in args.expect.lower().split("x"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = out / "labels.jsonl"
    cell = connect(timeout_s=15.0)
    print(f"saving {args.camera} images to {out}  (Enter = last label, q = quit)")
    last, count = "", 0
    while True:
        try:
            typed = input(f"label{f' [{last}]' if last else ''}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if typed.lower() == "q":
            break
        label = sanitize_label(typed or last)
        if not label:
            print("  type a label first")
            continue
        parsed = parse_capture_label(label)
        try:
            jpeg = cell.image(args.camera)
            state = cell.state()
        except CellError as e:
            print(f"  the cell: {e}")
            continue
        path, record = save_capture(out, label=label, camera=args.camera, jpeg=jpeg, state=state)
        size = tuple(record["size"]) if record["size"] else None
        count += 1
        dims = f"{size[0]}x{size[1]}" if size else "size unknown"
        warn = f"  (WARNING: expected {expect[0]}x{expect[1]})" if size and size != expect else ""
        if parsed is None:
            warn += "  (NOTE: non-standard label; eval scripts skip unless <colour>_<good|defect>_<id>_<face>)"
        print(f"  saved {path.name}  {dims}  {len(jpeg) // 1024} kB{warn}")
        last = label
    print(f"{count} image(s) saved; labels in {index}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
