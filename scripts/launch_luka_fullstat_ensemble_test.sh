#!/usr/bin/env bash
# Detached, bounded, once-only preparation and submission. This is not training.
set -euo pipefail
[[ ( $# -eq 7 || $# -eq 9 ) && "$6" == --authorize && "$7" == AUTHORIZE_FULLSTAT_ENSEMBLE_FINAL_TEST_V1 ]]
COMMIT="$1" ROOT="$2" SIX_SPEC="$3" RUNTIME="$4" QUOTA="$5"
RAW_CONTAINER=""
if [[ $# -eq 9 ]]; then
    [[ "$8" == --raw-container && "$9" == /* && -d "$9/raw" ]]
    RAW_CONTAINER="$9"
fi
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ "${COMMIT}" =~ ^[0-9a-f]{40}$ && "${ROOT}" == /* && "${SIX_SPEC}" == /* && "${RUNTIME}" == /* ]]
[[ "${QUOTA}" =~ ^[0-9]+$ && "${QUOTA}" -ge 8 ]]
[[ ! -e "${ROOT}" && ! -L "${ROOT}" && ! -e "${ROOT}.launch" && ! -L "${ROOT}.launch" ]]
[[ "$(git -C "${PROJECT}" rev-parse HEAD)" == "${COMMIT}" ]]
git -C "${PROJECT}" merge-base --is-ancestor "${COMMIT}" origin/main
[[ -z "$(git -C "${PROJECT}" status --porcelain --untracked-files=all)" ]]
LAUNCH="${ROOT}.launch"
mkdir -- "${LAUNCH}"
nohup bash -s -- "${PROJECT}" "${COMMIT}" "${ROOT}" "${SIX_SPEC}" "${RUNTIME}" "${QUOTA}" "${RAW_CONTAINER}" >"${LAUNCH}/launcher.log" 2>&1 <<'DETACHED' &
set -euo pipefail
trap 'code=$?; echo "LAUNCHER_EXIT=${code}"' EXIT
PROJECT="$1" COMMIT="$2" ROOT="$3" SIX_SPEC="$4" RUNTIME="$5" QUOTA="$6"
RAW_ARGS=()
if [[ -n "$7" ]]; then RAW_ARGS=(--raw-container "$7"); fi
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
export PYTHONPATH="${PROJECT}/src" LD_LIBRARY_PATH="${RUNTIME}/lib" CONDA_PREFIX="${RUNTIME}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY="${RUNTIME}/bin/python"
"${PY}" -u -B -s "${PROJECT}/scripts/luka_fullstat_ensemble_test.py" prepare \
    --root "${ROOT}" --six-spec "${SIX_SPEC}" --project "${PROJECT}" --commit "${COMMIT}" \
    --runtime "${RUNTIME}" --quota-gib "${QUOTA}" --authorize AUTHORIZE_FULLSTAT_ENSEMBLE_FINAL_TEST_V1 "${RAW_ARGS[@]}"
"${PY}" -u -B -s "${PROJECT}/scripts/luka_fullstat_ensemble_test.py" submit \
    --root "${ROOT}" --authorize AUTHORIZE_FULLSTAT_ENSEMBLE_FINAL_TEST_V1
DETACHED
PID=$!
printf 'DETACHED: evaluator launcher PID %s\nLog: %s/launcher.log\nYou may disconnect now; do not launch again.\n' "${PID}" "${LAUNCH}"
tail -n 60 -f "${LAUNCH}/launcher.log"
