#!/bin/bash
set -euo pipefail
[[ $# -eq 5 ]] || { echo 'Expected PROJECT RECOVERY_ROOT RUNTIME TASK ATTEMPT' >&2; exit 2; }
PROJECT_DIR="$1"
ROOT="$2"
RUNTIME="$3"
TASK="$4"
ATTEMPT="$5"
source "${PROJECT_DIR}/sbatch/run2_campaign_environment.sh"
exec "${RUNTIME}/bin/python" -I -u -B "${PROJECT_DIR}/scripts/run2_t02_recovery.py" worker "${ROOT}" "${TASK}" "${ATTEMPT}"
