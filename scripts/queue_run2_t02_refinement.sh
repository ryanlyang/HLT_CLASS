#!/bin/bash
set -euo pipefail
[[ $# -ge 5 && $# -le 6 ]] || { echo 'Expected COMMIT PHASE RUN HOME_GIB SCRATCH_GIB [MINI_ROOT]' >&2; exit 2; }
COMMIT="$1"
PHASE="$2"
RUN="$3"
HOME_GIB="$4"
SCRATCH_GIB="$5"
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
BASE=/oscar/home/rlyang/hlt_classification
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
source "$PROJECT_DIR/sbatch/run2_campaign_environment.sh"
ARGS=(register --commit "$COMMIT" --phase "$PHASE" --run "$RUN" --parent "$BASE/checkpoints/run2_t02_4e435357_r1/full")
if [[ "$PHASE" == full ]]; then
    [[ $# -eq 6 ]] || { echo 'Full phase requires MINI_ROOT' >&2; exit 2; }
    ARGS+=(--miniature "$6")
fi
"$RUNTIME/bin/python" -I -u -B "$PROJECT_DIR/scripts/run2_t02_refinement.py" "${ARGS[@]}"
ROOT="$BASE/checkpoints/run2_t02_high_weights_${COMMIT:0:8}_${RUN}/$PHASE"
"$RUNTIME/bin/python" -I -u -B "$PROJECT_DIR/scripts/run2_t02_refinement.py" dry-run \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB"
printf 'Review saved. ROOT=%s\nUse its REVIEW hash and the phase authorization from the runbook to submit.\n' "$ROOT"
