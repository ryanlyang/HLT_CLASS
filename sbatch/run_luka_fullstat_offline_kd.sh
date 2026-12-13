#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 4 && "$1" == /* && "$2" == /* && "$3" == /* ]]
export PROJECT_DIR="$1"
ROOT="$2" RUNTIME="$3" TASK="$4"
case "${TASK}" in direct_test|preflight|aux_1101|aux_1102|main_1101|main_1102|test) ;; *) exit 1 ;; esac
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
export CONDA_PREFIX="${RUNTIME}"
export PATH="${RUNTIME}/bin:/usr/bin:/bin:${PATH}"
export LD_LIBRARY_PATH="${RUNTIME}/lib"
export PYTHONPATH="${PROJECT_DIR}/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
BACKEND="$("${RUNTIME}/bin/python" -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["cudnn_v8_disabled"])' "${ROOT}/campaign_spec.json")"
if [[ "${BACKEND}" == unset ]]; then
    unset TORCH_CUDNN_V8_API_DISABLED
else
    export TORCH_CUDNN_V8_API_DISABLED="${BACKEND}"
fi
exec "${RUNTIME}/bin/python" -u -B -s "${PROJECT_DIR}/scripts/luka_fullstat_offline_kd.py" worker --root "${ROOT}" --task "${TASK}"
