#!/usr/bin/env bash
# v26.4.6 S1: score a causal world-track run (obs-v1) against labels-v1 on CPU in a one-off container.
#
#   learned/tracking/eval.sh [track_eval.py args ...]        e.g.  --split test val --json /tracking/baseline-rule.json
#
# Mounts: HackEye RnD -> /rnd (ro), learned/tracking -> /work (ro), ~/media/hackeye-models/learned/tracking -> /tracking (rw, so --json can write there).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
OUT="${HACKEYE_TRACKING_HOST_DIR:-$LEARNED_HOST/tracking}"
mkdir -p "$OUT"
exec docker run "${LEARNED_COMMON[@]}" -w /work -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" -v "$HERE":/work:ro -v "$OUT":/tracking \
  "$LEARNED_IMAGE" python /work/track_eval.py "$@"
