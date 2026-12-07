#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 4 && $# -le 5 ]] || { echo 'Expected PUSHED_COMMIT FREE_HOME_GIB PARENT_SPEC CONCAT_JOB [--retry]'; exit 2; }
COMMIT="$1"; QUOTA="$2"; PARENT="$3"; JOB="$4"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$PARENT" == /* && "$JOB" =~ ^[1-9][0-9]*$ ]]
RETRY="${5:-normal}"
[[ "$RETRY" == normal || "$RETRY" == --retry ]]
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
BASE=/oscar/home/rlyang/hlt_classification
ROOT="$BASE/checkpoints/luka_sixclass_ema_early_oscar_${COMMIT:0:8}_r1"
ENV_DIR="$BASE/environments/new_balanced_oscar_v1"
exec bash "$PROJECT_DIR/scripts/launch_luka_sixclass_ema_early_oscar.sh" \
    detach "$PROJECT_DIR" "$PARENT" "$ROOT" "$COMMIT" "$QUOTA" "$ENV_DIR" "$JOB" "$RETRY" \
    --authorize AUTHORIZE_SIXCLASS_EMA_EARLY_RECOVERY_V1
