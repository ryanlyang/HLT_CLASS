#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 5 && "$1" == /* && "$2" == /* && "$3" == /* && "$5" =~ ^[1-9][0-9]*$ ]]
export PROJECT_DIR="$1"
ROOT="$2"
RUNTIME="$3"
source "${PROJECT_DIR}/sbatch/run2_campaign_environment.sh"
exec "${RUNTIME}/bin/python" -I -u -B "${PROJECT_DIR}/scripts/run2_campaign.py" worker "${ROOT}" "$4" "$5"
