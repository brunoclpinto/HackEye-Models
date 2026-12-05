#!/usr/bin/env bash
# v26.4.6 S1: build the offline track labels ~/media/hackeye-models/learned/tracking/labels-v1 from obs-v1 and the reference library
# on CPU in a one-off container.
#
#   learned/tracking/labels.sh [build_labels.py args ...]      e.g.  --rec Chest-center-0004 --force
#
# Mounts: HackEye RnD -> /rnd (ro), common -> /common (ro), learned/tracking -> /work (ro), the reference library -> /media/reference (ro),
# ~/media/hackeye-models/learned/tracking -> /tracking (rw).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
OUT="${HACKEYE_TRACKING_HOST_DIR:-$LEARNED_HOST/tracking}"
mkdir -p "$OUT"
exec docker run "${LEARNED_COMMON[@]}" -w /work -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" -v "$HERE":/work:ro -v "$MEDIA/reference":/media/reference:ro -v "$OUT":/tracking \
  "$LEARNED_IMAGE" python /work/build_labels.py "$@"
