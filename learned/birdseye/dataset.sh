#!/usr/bin/env bash
# v26.4.5 S1: build / extend the bird's-eye dataset ds-v1 on CPU in a one-off container.
#
#   learned/birdseye/dataset.sh [build_dataset.py args ...]      e.g.  --rec Chest-center-0004 --force
#
# Mounts: HackEye RnD -> /rnd (ro), common -> /common (ro), HackEye debug -> /debug (ro, the Lab runs), the reference library
# -> /media/reference (ro), learned/birdseye -> /work (ro), ~/media/hackeye-models/learned/birdseye -> /birdseye (rw; runs.tsv in,
# ds-v1/ out). Nothing is left behind (--rm).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
OUT="$LEARNED_HOST/birdseye"
mkdir -p "$OUT"
exec docker run "${LEARNED_COMMON[@]}" -w /work -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" -v "$HACKEYE_REPO/debug":/debug:ro -v "$HERE":/work:ro \
  -v "$MEDIA/reference":/media/reference:ro -v "$OUT":/birdseye \
  "$LEARNED_IMAGE" python /work/build_dataset.py "$@"
