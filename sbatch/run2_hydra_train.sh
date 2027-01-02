#!/usr/bin/env bash
# One allocation, no scheduler calls. The project path is independent of Slurm's spool.
set -euo pipefail
export PROJECT_DIR="$1"
shift
[[ "$PROJECT_DIR" == /cs/home/rlyang/hlt_u100_pairs/* ]]
[[ "$2" =~ ^[a-f0-9]{64}$ ]]
case "$1" in
    qualify) [[ $# == 3 && "$PROJECT_DIR" == "/cs/home/rlyang/hlt_u100_pairs/run2_hydra_3m_v1/worker_code/$2" ]] ;;
    fit) [[ $# == 5 && "$3" =~ ^[a-f0-9]{64}$ && "$5" =~ ^[a-f0-9]{40}$ ]] ;;
    *) exit 2 ;;
esac
source "$PROJECT_DIR/sbatch/run3_hydra_environment.sh"
export CONDA_PREFIX="${BASE_PY%/bin}"
exec "$PY" -I -B -u "$PROJECT_DIR/scripts/train_run2_hydra.py" "$@"
