#!/usr/bin/env bash
# One-off GPU run of a bird's-eye tool inside the hackeye-rnd image (v26.4.5).
#
#   learned/birdseye/run.sh <tool.py> [args ...]   e.g.  learned/birdseye/run.sh train.py --data /birdseye/ds-v1 --name b1
#   learned/birdseye/run.sh --shell                an interactive bash in the same container
#
# Mounts (host -> container): HackEye RnD -> /rnd (ro), HackEye common -> /common (ro), learned/birdseye -> /work (ro; tools run
# as `python /work/<tool>.py`), ~/media/hackeye -> /media (ro; reference library = /media/reference), ~/media/hackeye-models/learned/
# birdseye -> /birdseye (rw: ds-v1, runs/<name>), this repo's models/ -> /hackeye-models (ro; a release is copied there by hand,
# renamed BirdsEye-HackEye<version it ships in>-736.pt). The model net itself is the HackEye engine module engine.birdseye.net.
# The container is removed on exit. Do not start it while a Lab analysis batch is using the GPU.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
DIR="$LEARNED_HOST/birdseye"
mkdir -p "$DIR"
run=(python "/work/${1:-}")
if [ "${1:-}" = "--shell" ]; then run=(bash); shift; else shift; fi
exec docker run "${LEARNED_COMMON[@]}" --gpus all --ipc=host -w /work \
  -e WANDB_MODE=disabled -e HACKEYE_REFERENCE_DIR=/media/reference -e PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/work \
  "${LEARNED_RND[@]}" \
  -v "$HERE":/work:ro \
  -v "$MEDIA":/media:ro \
  -v "$HM_REPO/models":/hackeye-models:ro \
  -v "$DIR":/birdseye \
  "$LEARNED_IMAGE" \
  "${run[@]}" "$@"
