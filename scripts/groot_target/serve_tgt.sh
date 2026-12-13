#!/usr/bin/env bash
# Serve a target-conditioned checkpoint: scripts/groot_server.py (the ovr copy, JPEG-aware) with the target modality
# config, setsid nohup so it survives ssh. Usage: serve_tgt.sh <checkpoint dir> <port> [log file]
# Writes <log>.pid. Refuses the team's live ports (gpu-a 5556 5559 5560, gpu-f 5556; 5555 is the local proxy) and any
# port already listening. Stop it with: kill $(cat <log>.pid)  (only that pid).
set -u
CKPT=$(realpath -m "${1:?checkpoint dir}")
PORT=${2:?port}
TGT=/opt/dlami/nvme/tgt
LOG=${3:-$TGT/logs/server_$PORT.log}
CONFIG=$TGT/ovr/config/groot/ur12e_target_config.py
[ -f "$CKPT/config.json" ] || { echo "no checkpoint at $CKPT"; exit 1; }
case "$(hostname)" in
  brev-ibylta4ni7) PROTECTED="5555 5556 5559 5560" ;;   # gpu-a
  *) PROTECTED="5555 5556" ;;                           # gpu-f
esac
for p in $PROTECTED; do [ "$PORT" = "$p" ] && { echo "refusing: port $PORT is a live server's"; exit 1; }; done
ss -ltn | grep -q ":$PORT " && { echo "port $PORT already in use"; exit 1; }
source ~/forgis-brev/brev_env.sh
set -a; source ~/.config/forgis/secrets.env; set +a
unset VIRTUAL_ENV
[ -n "${GROOT_API_TOKEN:-}" ] || echo "warning: GROOT_API_TOKEN unset, the server accepts anyone who reaches the port"
cd ~/forgis-brev/Isaac-GR00T
setsid nohup uv run python $TGT/ovr/scripts/groot_server.py --model-path "$CKPT" \
  --embodiment-tag NEW_EMBODIMENT --modality-config-path "$CONFIG" --port "$PORT" > "$LOG" 2>&1 < /dev/null &
echo $! > "$LOG.pid"
echo "started pid $(cat "$LOG.pid") on port $PORT with $CKPT; waiting for it to listen"
for i in $(seq 1 60); do
  sleep 5
  kill -0 "$(cat "$LOG.pid")" 2>/dev/null || { echo "server exited, see $LOG"; exit 1; }
  ss -ltn | grep -q ":$PORT " && { echo "listening on $PORT after $((i * 5)) s"; exit 0; }
done
echo "not listening after 300 s; still running, see $LOG"; exit 1
