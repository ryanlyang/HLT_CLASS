#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 1 ]]
: "${PROJECT_DIR:?absolute source required}"
: "${ENV_DIR:?persistent runtime required}"
CLI="$PROJECT_DIR/scripts/luka_d20_emb0_hydra.py"
"$ENV_DIR/bin/python" -I -u -B "$CLI" queue --spec "$1"
"$ENV_DIR/bin/python" -I -u -B "$CLI" queue --spec "$1" \
    --execute --authorize AUTHORIZE_D20_EMB0_THREE_SEED_SINGLE_JOB_V1
