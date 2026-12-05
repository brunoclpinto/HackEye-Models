#!/usr/bin/env bash
# One-off GPU run of a student tool inside the hackeye-rnd image (v26.4.2).
#
#   learned/student/run.sh <tool.py> [args ...]      e.g.  learned/student/run.sh build_dataset.py --out /student/ds1
#   learned/student/run.sh --shell                   an interactive bash in the same container
#
# Mounts (host -> container): HackEye RnD -> /rnd (ro), HackEye common -> /common (ro), this repo's learned/student -> /work (ro;
# tools run as `python /work/<tool>.py`), ~/media/hackeye -> /media (ro; the reference library is /media/reference),
# ~/media/hackeye-models/learned/student -> /student (rw), this repo's taxonomies -> /taxonomies (ro), ~/media/hackeye-models/datasets
# -> /datasets (ro), ~/models -> /base-models (ro), this repo's models/ -> /hackeye-models (ro: the teacher Yolo26m-sem-...).
# STUDENT_PIP installs extra pip packages inside the container for this run only (e.g. STUDENT_PIP=coremltools); nothing is
# installed into the image. See learned/common.sh for HACKEYE_REPO / HACKEYE_LEARNED_HOST_DIR / HACKEYE_MEDIA_HOST_DIR / IMAGE.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
STUDENT_DIR="$LEARNED_HOST/student"
mkdir -p "$STUDENT_DIR"
run=(python "/work/${1:-}")
if [ "${1:-}" = "--shell" ]; then run=(bash); shift; else shift; fi
if [ -n "${STUDENT_PIP:-}" ]; then
  run=(bash -c 'pip install --quiet --target /tmp/pip-extra $STUDENT_PIP && PYTHONPATH=/tmp/pip-extra:$PYTHONPATH exec "$@"' _ "${run[@]}")
fi
exec docker run "${LEARNED_COMMON[@]}" --gpus all --ipc=host -w /work \
  -e WANDB_MODE=disabled -e YOLO_CONFIG_DIR=/tmp/ultralytics -e STUDENT_PIP="${STUDENT_PIP:-}" \
  -e HACKEYE_REFERENCE_DIR=/media/reference -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" \
  -v "$HERE":/work:ro \
  -v "$MEDIA":/media:ro \
  -v "$STUDENT_DIR":/student \
  -v "$HM_REPO/taxonomies":/taxonomies:ro \
  -v "$HOME/media/hackeye-models/datasets":/datasets:ro \
  -v "$HOME/models":/base-models:ro \
  -v "$HM_REPO/models":/hackeye-models:ro \
  "$LEARNED_IMAGE" \
  "${run[@]}" "$@"
