#!/usr/bin/env bash
# v26.4.8 S1: decision rows (and the obs / labels they need) from the S0 Lab runs, CPU, one-off containers.
#
#   learned/decision/extract_rows.sh prep                 obs-v2 (tracking/extract.sh) + labels-v2 (tracking/labels.sh) into ~/media/hackeye-models/learned/decision
#   learned/decision/extract_rows.sh lab [args ...]       rows-v1/lab/<rec>.npz of every finished run in decision/runs.tsv   (extract_rows.py lab --rec ...)
#   learned/decision/extract_rows.sh reviews [args ...]   rows-v1/reviews.npz: the review fixtures replayed under `rule`
#   learned/decision/extract_rows.sh all                  prep + lab + reviews
#
# Mounts: HackEye RnD -> /rnd (ro), common -> /common (ro), HackEye debug -> /debug (ro, the Lab runs), the reference library ->
# /reference (ro), learned/decision -> /work (ro), learned/tracking -> /learned/tracking (ro), ~/media/hackeye-models/learned/decision
# -> /decision (rw). Nothing is left behind (--rm).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
DEC="$LEARNED_HOST/decision"
REF="${HACKEYE_REFERENCE_HOST_DIR:-$MEDIA/reference}"
mkdir -p "$DEC"
mode="${1:-all}"
[ $# -gt 0 ] && shift
py() {
  docker run "${LEARNED_COMMON[@]}" -w /work -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work:/learned/tracking \
    "${LEARNED_RND[@]}" -v "$HACKEYE_REPO/debug":/debug:ro -v "$HERE":/work:ro -v "$HERE/../tracking":/learned/tracking:ro \
    -v "$REF":/reference:ro -v "$DEC":/decision \
    "$LEARNED_IMAGE" python /work/extract_rows.py "$@"
}
prep() {
  HACKEYE_TRACKING_HOST_DIR="$DEC" "$HERE/../tracking/extract.sh" --out /tracking/obs-v2 --runs-tsv /tracking/runs.tsv "$@"
  HACKEYE_TRACKING_HOST_DIR="$DEC" "$HERE/../tracking/labels.sh" --obs /tracking/obs-v2 --out /tracking/labels-v2 "$@"
}
case "$mode" in
  prep) prep "$@" ;;
  lab) py lab "$@" ;;
  reviews) py reviews "$@" ;;
  all) prep; py lab; py reviews ;;
  *) echo "usage: $0 prep|lab|reviews|all [args]" >&2; exit 2 ;;
esac
