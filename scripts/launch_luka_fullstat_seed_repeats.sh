#!/usr/bin/env bash
# One detached registration/submission; four student fits and one CPU setup.
set -euo pipefail
[[ $# -eq 10 && "$9" == --authorize && "${10}" == AUTHORIZE_FULLSTAT_SEED_REPEATS_V1 ]]
COMMIT="$1" ROOT="$2" WORK="$3" RAW="$4" ARCHIVE="$5" RUNTIME="$6" HOME_GIB="$7" SCRATCH_GIB="$8"
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ "${COMMIT}" =~ ^[0-9a-f]{40}$ && "${HOME_GIB}" =~ ^[0-9]+$ && "${HOME_GIB}" -ge 4 && "${SCRATCH_GIB}" =~ ^[0-9]+$ ]]
for P in "${ROOT}" "${WORK}" "${RAW}" "${ARCHIVE}" "${RUNTIME}"; do [[ "${P}" == /* ]]; done
for P in "${ROOT}" "${ROOT}.launch" "${WORK}"; do [[ ! -e "${P}" && ! -L "${P}" ]]; done
[[ -d "${RAW}/raw" && -d "${ARCHIVE}" && -x "${RUNTIME}/bin/python" ]]
[[ "$(git -C "${PROJECT}" rev-parse HEAD)" == "${COMMIT}" ]]
git -C "${PROJECT}" merge-base --is-ancestor "${COMMIT}" origin/main
[[ -z "$(git -C "${PROJECT}" status --porcelain --untracked-files=all)" ]]
mkdir -- "${ROOT}.launch"
# Publish the log synchronously: the parent may reach tail before the
# background shell has opened its redirection.
: > "${ROOT}.launch/launcher.log"
nohup bash -s -- "${PROJECT}" "${COMMIT}" "${ROOT}" "${WORK}" "${RAW}" "${ARCHIVE}" "${RUNTIME}" "${HOME_GIB}" "${SCRATCH_GIB}" >"${ROOT}.launch/launcher.log" 2>&1 <<'DETACHED' &
set -euo pipefail
trap 'code=$?; echo "LAUNCHER_EXIT=${code}"' EXIT
PROJECT="$1" COMMIT="$2" ROOT="$3" WORK="$4" RAW="$5" ARCHIVE="$6" RUNTIME="$7" HOME_GIB="$8" SCRATCH_GIB="$9"
BASE="$(dirname -- "${ROOT}")"
SIX="${BASE}/luka_fullstat_six_teacher_memory_2fb09f38_r1/campaign_spec.json"
MULTI="${BASE}/luka_fullstat_multi3_contrastive_a7249f49_r1/campaign_spec.json"
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
export PYTHONPATH="${PROJECT}/src" LD_LIBRARY_PATH="${RUNTIME}/lib" CONDA_PREFIX="${RUNTIME}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY="${RUNTIME}/bin/python"
"${PY}" -u -B -s "${PROJECT}/scripts/luka_fullstat_seed_repeats.py" prepare \
    --root "${ROOT}" --work-root "${WORK}" --six-spec "${SIX}" --multi-spec "${MULTI}" \
    --project "${PROJECT}" --commit "${COMMIT}" --runtime "${RUNTIME}" --raw-container "${RAW}" \
    --archive "${ARCHIVE}" --home-gib "${HOME_GIB}" --scratch-gib "${SCRATCH_GIB}" \
    --authorize AUTHORIZE_FULLSTAT_SEED_REPEATS_V1
"${PY}" -u -B -s "${PROJECT}/scripts/luka_fullstat_seed_repeats.py" submit --root "${ROOT}" \
    --authorize AUTHORIZE_FULLSTAT_SEED_REPEATS_V1
DETACHED
PID=$!
printf 'DETACHED: four-student launcher PID %s\nLog: %s.launch/launcher.log\nYou may disconnect now. Do not launch again.\n' "${PID}" "${ROOT}"
tail -n 60 -F "${ROOT}.launch/launcher.log"
