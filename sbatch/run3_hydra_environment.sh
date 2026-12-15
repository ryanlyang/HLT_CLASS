#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT_DIR:?absolute project path required}"
[[ "$PROJECT_DIR" == /* && "$PROJECT_DIR" == "$(realpath -- "$PROJECT_DIR")" ]]
unset PYTHONHOME PYTHONPATH LD_PRELOAD LD_LIBRARY_PATH CONDA_PREFIX TORCH_CUDNN_V8_API_DISABLED
export PY=/cs/home/rlyang/hlt_u100_pairs/environment_pair_hydra_v1/venv/bin/python
test -x "$PY"
BASE_PY="$(sed -n 's/^home = //p' "$(dirname "$(dirname "$PY")")/pyvenv.cfg")"
[[ "$BASE_PY" == /cs/home/rlyang/hlt_u100_pairs/environment_pair_hydra_v1/*/bin ]]
export LD_LIBRARY_PATH="${BASE_PY%/bin}/lib"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NCCL_P2P_DISABLE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
umask 077
ulimit -c 0
cd -- "$PROJECT_DIR"
