#!/usr/bin/env bash
# CPU-only analysis of saved validation predictions; no inference or training.
set -euo pipefail
[[ $# -eq 5 ]]
PROJECT_DIR="$1" COMMIT="$2" CHECKPOINTS="$3" OUTPUT="$4" RUNTIME="$5"
[[ "$PROJECT_DIR" == /* && "$OUTPUT" == /* && "$CHECKPOINTS" == /* && "$RUNTIME" == /* ]]
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
[[ "$(git -C "$PROJECT_DIR" rev-parse HEAD)" == "$COMMIT" ]]
git -C "$PROJECT_DIR" merge-base --is-ancestor "$COMMIT" origin/main
[[ -z "$(git -C "$PROJECT_DIR" status --porcelain --untracked-files=all)" ]]
[[ "${SLURM_CLUSTER_NAME:-}" == slurmctld && "${SLURM_CPUS_PER_TASK:-}" == 4 ]]
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
export CONDA_PREFIX="$RUNTIME" PYTHONPATH="$PROJECT_DIR/src" LD_LIBRARY_PATH="$RUNTIME/lib"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$RUNTIME/bin/python" -u -B -s "$PROJECT_DIR/scripts/evaluate_luka_fullstat_ensemble_sweep.py" \
    --checkpoints "$CHECKPOINTS" --output "$OUTPUT" --workers 4
