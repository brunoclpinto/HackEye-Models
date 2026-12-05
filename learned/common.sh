# Shared by every learned/<model>/*.sh (sourced, not executed). Resolves the repos and the host data directories.
#
#   HACKEYE_REPO              HackEye checkout (default ~/repos/HackEye): RnD -> /rnd (ro), common -> /common (ro), debug -> /debug (ro)
#   HACKEYE_LEARNED_HOST_DIR  training data root (default ~/media/hackeye-models/learned); <model>/ -> /<model> in the container
#   HACKEYE_MEDIA_HOST_DIR    HackEye media (default ~/media/hackeye): the reference library (reference/) and the recordings
#   IMAGE                     docker image (default hackeye-rnd)
# The container paths are the same as in the HackEye-Models docs: /rnd /common /work /hackeye-models /student /birdseye /tracking /decision /position.
HM_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HACKEYE_REPO="${HACKEYE_REPO:-$HOME/repos/HackEye}"
LEARNED_HOST="${HACKEYE_LEARNED_HOST_DIR:-$HOME/media/hackeye-models/learned}"
MEDIA="${HACKEYE_MEDIA_HOST_DIR:-$HOME/media/hackeye}"
LEARNED_IMAGE="${IMAGE:-hackeye-rnd}"
[ -d "$HACKEYE_REPO/RnD/src/engine" ] || { echo "HACKEYE_REPO=$HACKEYE_REPO is not a HackEye checkout (no RnD/src/engine)" >&2; exit 1; }
# user + env every container gets; the RnD tree is read-only, so no bytecode is written into it
LEARNED_COMMON=(--rm --user "$(id -u):$(id -g)" --entrypoint "" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e HACKEYE_RND=/rnd)
LEARNED_RND=(-v "$HACKEYE_REPO/RnD":/rnd:ro -v "$HACKEYE_REPO/common":/common:ro)
