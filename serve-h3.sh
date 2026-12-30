#!/bin/bash
# Run ComfyUI for MiniMax H3 on 127.0.0.1:8188. Needs a free GPU: refuses while a pgx.gpu model container is up.
# Stops ComfyUI if MemAvailable stays below FLOOR_GB (pgx-memguard only covers containers).
set -uo pipefail
cd "$(dirname "$0")"
FLOOR_GB=${FLOOR_GB:-15}; NEED_GB=${NEED_GB:-85}
avail() { awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
ids=$(sg docker -c 'docker ps -q --filter label=pgx.gpu=true') || { echo "cannot query docker"; exit 1; }
[ -z "$ids" ] || { echo "a GPU model container is running; stop it first"; exit 1; }
[ "$(avail)" -ge "$NEED_GB" ] || { echo "only $(avail) GiB available, want $NEED_GB"; exit 1; }
# Triton compiles a helper needing Python.h; headers are unpacked locally (no python3-dev installed)
export CPATH="$PWD/pyheaders/usr/include/python3.12:$PWD/pyheaders/usr/include"
venv/bin/python ComfyUI/main.py --listen 127.0.0.1 --port 8188 --extra-model-paths-config extra_model_paths.yaml --output-directory "$PWD/output" "$@" &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID; exit' INT TERM
low=0; min=999
while kill -0 $PID 2>/dev/null; do
  a=$(avail); [ "$a" -lt "$min" ] && { min=$a; echo "$min" > logs/min-avail-gib; }
  if [ "$a" -lt "$FLOOR_GB" ]; then low=$((low+1)); else low=0; fi
  if [ $low -ge 4 ]; then echo "WATCHDOG: MemAvailable ${a} GiB, stopping ComfyUI"; kill -9 $PID; fi
  sleep 0.25
done
wait $PID
