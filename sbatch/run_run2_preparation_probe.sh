#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 4 && "$1" == /* && "$2" == /* && "$3" == /* && "$4" =~ ^[1-9][0-9]*$ ]]
export PROJECT_DIR="$1"
ROOT="$2"
RUNTIME="$3"
source "${PROJECT_DIR}/sbatch/run2_campaign_environment.sh"
exec "${RUNTIME}/bin/python" -I -u -B "${PROJECT_DIR}/scripts/probe_run2_preparation.py" worker "$ROOT" "$4"
