#!/bin/bash
set -euo pipefail
ROOT="$1"
PROJECT_DIR="$2"
PYTHON="$3"
TASK="$4"
ATTEMPT="$5"
LIBRARY_DIR="$6"
test "$TASK" = release
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_P2P_DISABLE=1
export LD_LIBRARY_PATH="${LIBRARY_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?missing allocated CPU count}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
exec "$PYTHON" -I -u -B "${PROJECT_DIR}/scripts/luka_target_diversity_600k_hydra.py" worker-release --root "$ROOT" --attempt "$ATTEMPT"
