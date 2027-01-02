#!/bin/bash
set -euo pipefail
[[ $# -eq 4 ]] || { echo 'Expected COMMIT RUN HOME_GIB SCRATCH_GIB' >&2; exit 2; }
COMMIT="$1"
RUN="$2"
HOME_GIB="$3"
SCRATCH_GIB="$4"
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
BASE=/oscar/home/rlyang/hlt_classification
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
source "$PROJECT_DIR/sbatch/run2_campaign_environment.sh"
"$RUNTIME/bin/python" -I -u -B "$PROJECT_DIR/scripts/run2_t02_fine.py" register --commit "$COMMIT" --run "$RUN"
ROOT="$BASE/checkpoints/run2_t02_fine_weights_${COMMIT:0:8}_${RUN}/full"
"$RUNTIME/bin/python" -I -u -B "$PROJECT_DIR/scripts/run2_t02_fine.py" dry-run \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB"
printf 'Review saved for full W25/W35/W45. ROOT=%s\nNo jobs submitted yet; use the exact REVIEW hash with submit.\n' "$ROOT"
