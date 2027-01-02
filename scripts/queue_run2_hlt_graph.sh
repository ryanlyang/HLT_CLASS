#!/bin/bash
set -euo pipefail
[[ $# -eq 5 ]] || { echo 'Expected COMMIT PHASE RUN HOME_GIB SCRATCH_GIB' >&2; exit 2; }
COMMIT="$1"
PHASE="$2"
RUN="$3"
HOME_GIB="$4"
SCRATCH_GIB="$5"
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
BASE=/oscar/home/rlyang/hlt_classification
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
source "$PROJECT_DIR/sbatch/run2_campaign_environment.sh"
CAMPAIGN="$BASE/checkpoints/run2_hlt_graph_${COMMIT:0:8}_${RUN}"
ARGS=(register --commit "$COMMIT" --phase "$PHASE" --run "$RUN" --parent "$BASE/checkpoints/run2_extrafeatures_bb942c63_r1/full")
if [[ "$PHASE" == full ]]; then
    ARGS+=(--benchmark "$CAMPAIGN/benchmark" --miniature "$CAMPAIGN/mini")
fi
"$RUNTIME/bin/python" -I -u -B "$PROJECT_DIR/scripts/run2_hlt_graph.py" "${ARGS[@]}"
"$RUNTIME/bin/python" -I -u -B "$PROJECT_DIR/scripts/run2_hlt_graph.py" dry-run \
    --root "$CAMPAIGN/$PHASE" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB"
printf 'Review saved. ROOT=%s/%s\nNo jobs submitted; use the exact REVIEW hash and phase token with submit.\n' "$CAMPAIGN" "$PHASE"
