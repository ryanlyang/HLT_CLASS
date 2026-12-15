#!/usr/bin/env bash
set -euo pipefail
[[ $# == 5 && "$1" == /* && "$2" == /* ]]
export PROJECT_DIR="$1"
source "$PROJECT_DIR/sbatch/run3_hydra_environment.sh"
exec "$PY" -I -B -u "$PROJECT_DIR/scripts/run3_hydra.py" worker "$2" "$3" "$4" "$5"
