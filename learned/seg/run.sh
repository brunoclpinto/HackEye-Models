#!/usr/bin/env bash
# One-off run of a seg tool (HKA26.2) inside the hackeye-rnd image; same mounts as learned/depth/run.sh plus models/ read-write at /out.
#
#   SEG_PIP=coremltools learned/seg/run.sh export_seg_coreml.py [args ...]
#   SEG_GPU=0 learned/seg/run.sh ...      no GPU
#   learned/seg/run.sh --shell
#
# Mounts: HackEye RnD -> /rnd (ro), common -> /common (ro), this directory -> /work (ro), ~/media/hackeye -> /media (ro),
# models/ -> /hackeye-models (ro) and /out (rw, the export target). SEG_PIP installs extra pip packages for this run only (--target in /tmp).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
run=(python "/work/${1:-}")
if [ "${1:-}" = "--shell" ]; then run=(bash); shift; else shift; fi
if [ -n "${SEG_PIP:-}" ]; then
  run=(bash -c 'pip install --quiet --target /tmp/pip-extra $SEG_PIP 2>/dev/null; PYTHONPATH=/tmp/pip-extra:$PYTHONPATH exec "$@"' _ "${run[@]}")
fi
gpu=(--gpus all)
[ "${SEG_GPU:-1}" = "0" ] && gpu=()
exec docker run "${LEARNED_COMMON[@]}" "${gpu[@]}" --ipc=host -w /work \
  -e WANDB_MODE=disabled -e YOLO_CONFIG_DIR=/tmp/ultralytics -e SEG_PIP="${SEG_PIP:-}" \
  -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" \
  -v "$HERE":/work:ro \
  -v "$MEDIA":/media:ro \
  -v "$HM_REPO/models":/hackeye-models:ro \
  -v "$HM_REPO/models":/out \
  -v "${SEG_SCRATCH:-/tmp}":/scratch \
  "$LEARNED_IMAGE" \
  "${run[@]}" "$@"
