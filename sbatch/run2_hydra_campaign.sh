#!/usr/bin/env bash
# Slurm may spool this file. Resolve the runtime from the pinned absolute checkout.
set -euo pipefail
[[ $# == 6 ]]
export PROJECT_DIR="$1"
shift
[[ "$PROJECT_DIR" == /cs/home/rlyang/hlt_u100_pairs/* ]]
[[ "$1" == execute || "$1" == wake ]]
[[ "$2" =~ ^[a-f0-9]{64}$ && "$3" =~ ^[a-f0-9]{40}$ ]]
[[ "$4" =~ ^[a-zA-Z0-9_]+$ && "$5" =~ ^[1-9][0-9]*$ ]]
source "$PROJECT_DIR/sbatch/run3_hydra_environment.sh"
export CONDA_PREFIX="${BASE_PY%/bin}"
exec "$PY" -I -B -u "$PROJECT_DIR/scripts/run2_hydra_campaign.py" "$@"
