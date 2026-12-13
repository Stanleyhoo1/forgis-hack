#!/bin/bash
# The cell monitor (web app) for the demo, from a checkout of origin/main (~/forgis-bench/monitor, has STOP_LATCH):
# it runs in the SAME WSL as run_kit.sh, so its STOP button writes ~/.forgis/stop_latch, which the bench honours (#53).
# Read-only by default (STOP is always there); browse to http://127.0.0.1:8090 on this laptop.
cd "$HOME/forgis-bench/monitor"
exec /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python scripts/cell_monitor.py "$@"
