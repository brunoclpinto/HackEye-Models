#!/usr/bin/env bash
# One-off CPU container for the position (learned walking speed / steps) tools (v26.4.4), inside the hackeye-rnd image.
#
#   learned/position/run.sh build_steps_dataset.py [args ...]    the steps dataset -> /position/steps_dataset.npz
#   learned/position/run.sh train_steps.py [--lam 10] [--no-write]   ridge fit + leave-one-recording-out report -> --out (the release json)
#   learned/position/run.sh pose_eval.py [--model FILE] [--only Head-center-0001 ...]
#   learned/position/run.sh --shell
#
# Mounts (host -> container): HackEye RnD -> /rnd (ro), common -> /common (ro), HackEye debug -> /debug (ro: lab/sensors, lab/recordings),
# the reference library -> /media/reference (ro), learned/position -> /work (ro), this repo's models/ -> /hackeye-models (rw, used only by an explicit --release)
# (train_steps.py writes /position/Steps.json by default),
# ~/media/hackeye-models/learned/position -> /position (rw: steps_dataset.npz, steps_loro.json, pose_eval output).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
DIR="$LEARNED_HOST/position"
mkdir -p "$DIR"
if [ "${1:-}" = "--shell" ]; then run=(bash); shift; else run=(python "/work/${1:-}"); shift; fi
exec docker run "${LEARNED_COMMON[@]}" -w /work -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" \
  -v "$HACKEYE_REPO/debug":/debug:ro \
  -v "$HERE":/work:ro \
  -v "$MEDIA/reference":/media/reference:ro \
  -v "$HM_REPO/models":/hackeye-models \
  -v "$DIR":/position \
  "$LEARNED_IMAGE" \
  "${run[@]}" "$@"
