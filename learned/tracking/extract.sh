#!/usr/bin/env bash
# v26.4.6 S1: extract the tracking observations of the Lab runs listed in birdseye/runs.tsv into ~/media/hackeye-models/learned/tracking/obs-v1
# on CPU in a one-off container (the Lab container sees /media read-only).
#
#   learned/tracking/extract.sh [extract_obs.py args ...]      e.g.  --rec Chest-center-0004 --force
#
# Mounts: HackEye RnD -> /rnd (ro), common -> /common (ro), HackEye debug -> /debug (ro, the Lab runs), learned/tracking -> /work (ro),
# ~/media/hackeye-models/learned/birdseye -> /birdseye (ro, runs.tsv), ~/media/hackeye-models/learned/tracking -> /tracking (rw).
# Nothing is left behind (--rm).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
OUT="${HACKEYE_TRACKING_HOST_DIR:-$LEARNED_HOST/tracking}"
mkdir -p "$OUT"
exec docker run "${LEARNED_COMMON[@]}" -w /work -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" -v "$HACKEYE_REPO/debug":/debug:ro -v "$HERE":/work:ro \
  -v "$LEARNED_HOST/birdseye":/birdseye:ro -v "$OUT":/tracking \
  "$LEARNED_IMAGE" python /work/extract_obs.py "$@"
