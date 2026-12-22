#!/usr/bin/env bash
# One-off run of a depth tool (HKM26.1 D0) inside the hackeye-rnd image.
#
#   learned/depth/run.sh <tool.py> [args ...]     e.g.  learned/depth/run.sh build_labels.py frames --rec Chest-left-iphone-0014
#   learned/depth/run.sh --shell                  an interactive bash in the same container
#   DEPTH_GPU=0 learned/depth/run.sh ...          no GPU (everything except YOLO masks is CPU)
#
# Mounts: HackEye RnD -> /rnd (ro), common -> /common (ro), this directory -> /work (ro), ~/media/hackeye -> /media (ro),
# ~/media/hackeye-models/learned/depth -> /depth (rw), ~/models -> /base-models (ro), models/ -> /hackeye-models (ro).
# D2: SANPO -> /sanpo (ro). D3: Vistas -> /vistas (ro). DEPTH_NAME names the container (detached runs: nohup learned/depth/run.sh train_teacher.py train --arm B &).
# DEPTH_PIP installs extra pip packages inside the container for this run only (nothing goes into the image).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
DEPTH_DIR="$LEARNED_HOST/depth"
mkdir -p "$DEPTH_DIR"
run=(python "/work/${1:-}")
if [ "${1:-}" = "--shell" ]; then run=(bash); shift; else shift; fi
if [ -n "${DEPTH_PIP:-}" ]; then
  run=(bash -c 'pip install --quiet --target /tmp/pip-extra $DEPTH_PIP && PYTHONPATH=/tmp/pip-extra:$PYTHONPATH exec "$@"' _ "${run[@]}")
fi
gpu=(--gpus all)
[ "${DEPTH_GPU:-1}" = "0" ] && gpu=()
name=()
[ -n "${DEPTH_NAME:-}" ] && name=(--name "$DEPTH_NAME")
exec docker run "${LEARNED_COMMON[@]}" "${gpu[@]}" "${name[@]}" --ipc=host -w /work \
  -e WANDB_MODE=disabled -e BENCH_CPU="${BENCH_CPU:-0}" -e SANPO_THREADS="${SANPO_THREADS:-4}" -e YOLO_CONFIG_DIR=/tmp/ultralytics -e DEPTH_PIP="${DEPTH_PIP:-}" \
  -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" \
  -v "$HERE":/work:ro \
  -v "$MEDIA":/media:ro \
  -v "$DEPTH_DIR":/depth \
  -v "$HOME/models":/base-models:ro \
  -v "$HOME/media/hackeye-models/datasets/sanpo":/sanpo:ro \
  -v "$HOME/media/hackeye-models/datasets/vistas-raw":/vistas:ro \
  -v "$HM_REPO/models":/hackeye-models:ro \
  "$LEARNED_IMAGE" \
  "${run[@]}" "$@"
