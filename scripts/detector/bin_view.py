"""Overhead 'bin view': every block in one cam2 photo from the check pose, labelled colour + side up (+ the close-up
verdict if this run's kit_run.log already inspected it there). Offline: uses a saved empty_ref_*.jpg.

    FLIP_WT=.../wt_pick python bin_view.py [photo.jpg] [--log kit_run.log]   -> frames_mock/bin_view_<photo>.jpg
"""
import sys, os, re, math, io, contextlib, argparse

ap = argparse.ArgumentParser()
ap.add_argument("photo", nargs="?")
ap.add_argument("--log", default="/tmp/claude-1000/s/023399088655/scratchpad/kit_run.log")
a = ap.parse_args()
sys.argv = ["x"]
exec(open("/tmp/claude-1000/s/023399088655/scratchpad/flip_test.py").read().split("def main")[0])
import cv2

F = "/tmp/claude-1000/s/023399088655/scratchpad/frames/"
photo = a.photo or F + sorted(f for f in os.listdir(F) if f.startswith("empty_ref_"))[-1]
runner = FallbackPolicyRunner(cell=None, dry_run_motions=True)
runner.finger_pad_margin_m = 0.010
runner._orig_wall_check = runner.check_bin_wall_clearance
runner.check_bin_wall_clearance = lambda *x, **k: height_aware_clearance(runner, *x, **k)
pose, qv = check_pose()


class C:
    def state(self):
        return {"tcp_pose": [*pose, *qv], "position": [0, 0, 0, 0, 0, math.radians(-35)]}


jpeg = open(photo, "rb").read()
globals()["BIN_POINTS"] = block_floor_points(jpeg, runner, [*pose, *qv])
with contextlib.redirect_stdout(io.StringIO()):
    ranked, parts = survey2(C(), runner, "any", jpeg)
sb = runner.floor.source_bin
parts = [p for p in parts if sb.x_min - 0.01 < p["c"][0] < sb.x_max + 0.01 and sb.y_min - 0.01 < p["c"][1] < sb.y_max + 0.01]

# close-up verdicts from the log (last one per spot)
seen = []
if os.path.exists(a.log):
    tgt = None
    for l in open(a.log):
        m = re.search(r"target: (\w+) block at \(([\d.]+), ([\d.]+)\)", l)
        if m:
            tgt = (float(m.group(2)), float(m.group(3)))
        m = re.search(r"INSPECTION: \w+ \([\d.]+\), (open|closed) side up \(([\d.]+)\).*-> (\w+)", l)
        if m and tgt:
            seen.append((tgt, m.group(1), m.group(3)))

img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
FACE_COL = {"open": (0, 200, 0), "closed": (0, 140, 255), "?": (200, 200, 200)}
rows = []
for p in parts:
    face = p.get("hint") or side_hint(hsv, p)  # the survey only calls it for pickable blocks
    if p["colour"] == "beige":  # beige plastic is pale: count only bluish-white metal (the open side's clamps)
        cn = cv2.findContours(p["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        fill = np.zeros_like(p["mask"]); cv2.drawContours(fill, cn, -1, 1, cv2.FILLED)
        ins = cv2.erode(fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        H, S, V = (hsv[..., i].astype(int) for i in range(3))
        fr = float((ins & (H > 85) & (H < 135) & (S >= 12) & (V > 120)).sum()) / max(1, int(ins.sum()))  # bluish metal only
        face = "open" if fr >= 0.015 else ("closed" if fr <= 0.008 else "?")
    if not p.get("single"):
        face = "?"
    pick = "pickable" if p.get("why") == "" else {"merged": "not one block", "outside": "outside"}.get(
        p.get("why"), f"blocked ({p.get('by') or 'walls'})")
    verdict = next((v for (xy, f, v) in reversed(seen) if math.dist(xy, p["c"]) < 0.02), None)
    cnts = cv2.findContours(p["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(img, cnts, -1, FACE_COL[face], 3 if p.get("why") == "" else 2)
    ys, xs = np.nonzero(p["mask"])
    u, v = int(xs.mean()), int(ys.min()) - 6
    label = f"{p['colour']} {face.upper() if face != '?' else '?'}" + (f" [{verdict}]" if verdict else "")
    for t, dy in ((label, 0), (pick, 14)):
        cv2.putText(img, t, (max(0, u - 45), max(12, v + dy - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(img, t, (max(0, u - 45), max(12, v + dy - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    rows.append((p["colour"], face, pick, verdict, p["c"]))
cv2.putText(img, "green = open side up, orange = closed, grey = can't tell | [verdict] = close-up result this run",
            (8, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
out = f"/tmp/claude-1000/s/023399088655/scratchpad/frames_mock/bin_view_{os.path.basename(photo)}"
cv2.imwrite(out, img)
print(out)
for c, f, pk, v, xy in sorted(rows, key=lambda r: (r[0], r[1])):
    print(f"  {c:5s} {f:6s} ({xy[0]:.3f}, {xy[1]:.3f})  {pk}" + (f"  close-up: {v}" if v else ""))
