#!/bin/bash
set -euo pipefail
ROOT="$1"
PROJECT_DIR="$2"
PYTHON="$3"
TASK="$4"
LIBRARY_DIR="$5"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_P2P_DISABLE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="${LIBRARY_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?missing allocated CPU count}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
if [ "$TASK" = mechanics ]; then
    exec "$PYTHON" -I -u -B "${PROJECT_DIR}/scripts/luka_target_diversity_600k_hydra.py" qualify-mechanics --root "$ROOT" --task "${6:-all}"
fi
if [ "$TASK" = campaign ]; then
    DATASET="$6"
    ORIGINAL_POPULATION="$7"
    WORKING_ROOT="$8"
    RAM_GIB="$9"
    exec "$PYTHON" -I -u -B "${PROJECT_DIR}/scripts/luka_target_diversity_600k_hydra.py" qualify-campaign --root "$ROOT" --dataset "$DATASET" --original-population "$ORIGINAL_POPULATION" --working-root "$WORKING_ROOT" --prepare-with-ram-gib "$RAM_GIB"
fi
if [ "$TASK" = all ]; then
    exec "$PYTHON" -I -u -B "${PROJECT_DIR}/scripts/luka_target_diversity_600k_hydra.py" qualify-all --root "$ROOT"
fi
exec "$PYTHON" -I -u -B "${PROJECT_DIR}/scripts/luka_target_diversity_600k_hydra.py" qualify --root "$ROOT" --task "$TASK"
