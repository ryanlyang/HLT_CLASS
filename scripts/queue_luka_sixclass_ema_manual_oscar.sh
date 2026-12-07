#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 3 && $# -le 4 ]] || { echo 'Expected PUSHED_COMMIT FREE_HOME_GIB PARENT_SPEC [--retry]'; exit 2; }
COMMIT="$1"; QUOTA="$2"; PARENT="$3"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$PARENT" == /* ]]
RETRY="${4:-normal}"
[[ "$RETRY" == normal || "$RETRY" == --retry ]]
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
BASE=/oscar/home/rlyang/hlt_classification
ROOT="$BASE/checkpoints/luka_sixclass_ema_manual_oscar_${COMMIT:0:8}_r1"
ENV_DIR="$BASE/environments/new_balanced_oscar_v1"
exec bash "$PROJECT_DIR/scripts/launch_luka_sixclass_ema_manual_oscar.sh" \
    detach "$PROJECT_DIR" "$PARENT" "$ROOT" "$COMMIT" "$QUOTA" "$ENV_DIR" "$RETRY" \
    --authorize AUTHORIZE_SIXCLASS_EMA_MANUAL_UPGRADE_V1
