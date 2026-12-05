#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 2 ]] || { echo 'Expected PUSHED_COMMIT FREE_HOME_GIB'; exit 2; }
COMMIT="$1"; QUOTA="$2"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$QUOTA" -ge 24 ]]
BASE=/oscar/home/rlyang/hlt_classification
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
DATASET=/oscar/scratch/rlyang/datasets/luka_qcdrun2com_higgs2p_sb_v1
ENV_DIR="${BASE}/environments/new_balanced_oscar_v1"
ROOT="${BASE}/checkpoints/luka_sixclass_ema_ladder_oscar_${COMMIT:0:8}_r1"
exec bash "$PROJECT_DIR/scripts/launch_luka_sixclass_ema_ladder_oscar.sh" detach \
    "$PROJECT_DIR" "$DATASET" "$ROOT" "$COMMIT" "$QUOTA" "$ENV_DIR" \
    --authorize AUTHORIZE_SIXCLASS_EMA_LADDER_OSCAR_V1
