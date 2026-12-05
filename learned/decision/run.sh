#!/usr/bin/env bash
# One-off container for the decision tools (v26.4.8), inside the hackeye-rnd image.
#
#   learned/decision/run.sh <tool.py> [args ...]            CPU (fold_eval.py, tests, ...)
#   learned/decision/run.sh --gpu <tool.py> [args ...]      GPU (train.py); check nvidia-smi first, the GPU is shared
#   learned/decision/run.sh --shell                         an interactive bash
#
# Mounts (host -> container): HackEye RnD -> /rnd (ro), common -> /common (ro), HackEye debug -> /debug (ro, the Lab runs), learned/
# decision -> /work (ro), learned/tracking -> /learned/tracking (ro; extract_rows imports track_eval from it), this repo's models/ ->
# /hackeye-models (rw, used only by an explicit --release), ~/media/hackeye/reference -> /reference (ro),
# ~/media/hackeye-models/learned/decision -> /decision (rw: runs.tsv, rows-v1, runs/<name>). The container is removed on exit.
# collision_score (the rule scorer) is HackEye's: /rnd/tools/collision_score.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
DIR="$LEARNED_HOST/decision"
mkdir -p "$DIR"
gpu=()
if [ "${1:-}" = "--gpu" ]; then gpu=(--gpus all --ipc=host); shift; fi
if [ "${1:-}" = "--shell" ]; then run=(bash); shift; else run=(python "/work/${1:-}"); shift; fi
exec docker run "${LEARNED_COMMON[@]}" "${gpu[@]}" -w /work \
  -e WANDB_MODE=disabled -e HACKEYE_REFERENCE_DIR=/reference -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work:/learned/tracking \
  "${LEARNED_RND[@]}" \
  -v "$HACKEYE_REPO/debug":/debug:ro \
  -v "$HERE":/work:ro \
  -v "$HERE/../tracking":/learned/tracking:ro \
  -v "$HM_REPO/models":/hackeye-models \
  -v "$MEDIA/reference":/reference:ro \
  -v "$DIR":/decision \
  "$LEARNED_IMAGE" \
  "${run[@]}" "$@"
