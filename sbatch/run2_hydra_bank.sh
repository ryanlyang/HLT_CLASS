#!/usr/bin/env bash
# One frozen teacher. Never submit another job from this worker.
set -euo pipefail
[[ $# == 4 && "$2" =~ ^[a-f0-9]{64}$ ]]
export PROJECT_DIR="$1/bank_code/$2"
[[ "$1" == /cs/home/rlyang/hlt_u100_pairs/run2_hydra_3m_v1 ]]
[[ -n "${SLURM_JOB_ID:-}" && "${SLURM_CPUS_PER_TASK:-}" == 8 ]]
source "${PROJECT_DIR}/sbatch/run3_hydra_environment.sh"
export CONDA_PREFIX="${BASE_PY%/bin}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"
exec "$PY" -I -B -u "${PROJECT_DIR}/scripts/export_run2_hydra_bank.py" export "$@"
