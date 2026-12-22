#!/usr/bin/env bash
# Run the learned-model tests (CPU) in the hackeye-rnd image, one pytest process per model (the tools share module names such as
# train.py / evaluate.py, so they must not be collected together).
#
#   learned/test.sh                  all models
#   learned/test.sh decision tracking   only these
#   learned/test.sh -- -k fold -x    extra pytest args after `--` apply to every model
#
# Mounts: HackEye RnD -> /rnd (ro; engine + the HackEye test helpers under /rnd/tests), common -> /common (ro), this repo's learned/ ->
# /learned (ro), models/ -> /hackeye-models (ro), ~/models -> /base-models (ro; the depth tests that compare with DA3-SMALL). Needs a HackEye checkout whose engine has engine.birdseye.net and engine.decision.tuning.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"
models=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do models+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
[ ${#models[@]} -eq 0 ] && models=(student birdseye decision position tracking depth)
cmd='rc=0; for m in "$@"; do echo "=== learned/$m"; cd /learned/$m; PYTHONPATH=/rnd/src:/rnd:/rnd/tools:/learned/$m:/learned/tracking python -m pytest tests -q -p no:cacheprovider -p no:randomly --rootdir=/learned/$m $PYTEST_ARGS || rc=1; done; exit $rc'
exec docker run "${LEARNED_COMMON[@]}" -w /tmp -e PYTEST_ARGS="$*" \
  "${LEARNED_RND[@]}" -v "$HERE":/learned:ro -v "$HM_REPO/models":/hackeye-models:ro -v "$HOME/models":/base-models:ro \
  "$LEARNED_IMAGE" bash -c "$cmd" _ "${models[@]}"
