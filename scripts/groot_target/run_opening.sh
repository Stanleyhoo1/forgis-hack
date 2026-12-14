#!/usr/bin/env bash
# The whole GR00T B3 demo opening in one go, from Yubo's laptop (as rehearsed 13 Dec 15:36 and 16:42):
#   1) go_home --pose source_above   2) read-only cam2 survey picks the most central block (>= 7 cm from the walls)
#   3) GR00T B3 flies there and hovers (goes home first)   4) lift straight up and go home
# One confirmation at the start (someone at the e-stop). Ctrl-C at any time stops it; the arm then stays where it is
# (lift it with: $PY scripts/go_home.py). Needs the B3 tunnel on localhost:5581 and the Jetson frame server.
set -u
cd "$(dirname "$0")/../.."
PY="${FORGIS_PY:-env -u PYTHONPATH /home/yubow/forgis-hack/venv/bin/python}"  # override with FORGIS_PY
FRAMES=http://192.168.252.41:5570
trap 'echo; echo "!! interrupted: the arm stays where it is. Lift + home: $PY scripts/go_home.py"; exit 130' INT

timeout 5 bash -c 'echo > /dev/tcp/127.0.0.1/5581' 2>/dev/null || { echo "!! GR00T B3 not reachable on localhost:5581 (tunnel down): skip the GR00T segment"; exit 2; }
read -r -p "GR00T opening: the arm will move (source_above, home, GR00T hover, home). Someone at the e-stop? Type 'go': " ans
[ "$ans" = "go" ] || { echo "not moving"; exit 1; }
t0=$(date +%s)

echo "== 1/4 over the bin"
$PY scripts/go_home.py --pose source_above || { echo "!! go_home refused: stopping"; exit 1; }

echo "== 2/4 survey (read-only)"
out=$($PY scripts/groot_target/pick_target.py 2>&1); echo "$out" | grep -E "OK|TARGET|skip"
line=$(echo "$out" | grep -E "^TARGET: ")
if [ -z "$line" ]; then echo "!! no block far enough from the walls: SKIP the GR00T segment, tell the judges, go to Stanley's button"; exit 3; fi
colour=$(echo "$line" | sed -E 's/^TARGET: ([a-z]+) at.*/\1/')
xy=$(echo "$line" | sed -E 's/.*\(([-0-9.]+), ([-0-9.]+)\).*/\1,\2/')
echo "   target: $colour at $xy"

echo "== 3/4 GR00T B3 approach + hover"
$PY scripts/try_learned_stage1.py --colour "$colour" --groot-port 5581 --frame-server "$FRAMES" --target "$xy" \
    --target-offset=0.0003,-0.0215 --slow 1.5 --steps 12 --timeout 10 --yes < /dev/null 2>&1 \
  | grep --line-buffered -v -i token | grep --line-buffered -E "moved to home|^chunk [0-9]+:|fence|wall|refus|result:|TCP ends|E-STOP|rror" \
  | sed -u -E 's/ -> \[4\].*-> \[12\]/ -> [12]/'
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then  # STOP latch, E-STOP, fence refusal, bad output, Ctrl-C...: never move again on our own
  echo "!! GR00T did not end normally (exit $rc): NOT moving further. Check the arm, then lift + home: $PY scripts/go_home.py"
  exit 4
fi

echo "== 4/4 lift straight up and home"
$PY scripts/go_home.py || { echo "!! go_home refused: check the arm (mode ready?)"; exit 1; }
echo "== GR00T DONE in $(( $(date +%s) - t0 )) s. Stanley: press 'Candidate run (bench-final)' now."
