#!/usr/bin/env bash
# One-off container for the tracking tools (v26.4.6), inside the hackeye-rnd image.
#
#   learned/tracking/run.sh <tool.py> [args ...]            CPU (kinds.py, dataset.py, replay.py, ...)
#   learned/tracking/run.sh --gpu <tool.py> [args ...]      GPU (train.py); check nvidia-smi first, the GPU is shared
#   learned/tracking/run.sh --shell                         an interactive bash
#
# Mounts (host -> container): HackEye RnD -> /rnd (ro), common -> /common (ro), HackEye debug -> /debug (ro, the Lab runs), learned/
# tracking -> /work (ro), this repo's models/ -> /hackeye-models (rw, used only by an explicit --release), ~/media/hackeye/reference
# -> /media/reference (ro), ~/media/hackeye-models/learned/birdseye -> /birdseye (ro, runs.tsv), ~/media/hackeye-models/learned/
# tracking -> /tracking (rw: kinds-v1, obs-v1, labels-v1, ds-v1, runs/<name>). The container is removed on exit.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
TRACKING_DIR="${HACKEYE_TRACKING_HOST_DIR:-$LEARNED_HOST/tracking}"
mkdir -p "$TRACKING_DIR"
gpu=()
if [ "${1:-}" = "--gpu" ]; then gpu=(--gpus all --ipc=host); shift; fi
if [ "${1:-}" = "--shell" ]; then run=(bash); shift; else run=(python "/work/${1:-}"); shift; fi
exec docker run "${LEARNED_COMMON[@]}" "${gpu[@]}" -w /work \
  -e WANDB_MODE=disabled -e HACKEYE_REFERENCE_DIR=/media/reference -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" \
  -v "$HACKEYE_REPO/debug":/debug:ro \
  -v "$HERE":/work:ro \
  -v "$HM_REPO/models":/hackeye-models \
  -v "$MEDIA/reference":/media/reference:ro \
  -v "$LEARNED_HOST/birdseye":/birdseye:ro \
  -v "$TRACKING_DIR":/tracking \
  "$LEARNED_IMAGE" \
  "${run[@]}" "$@"
