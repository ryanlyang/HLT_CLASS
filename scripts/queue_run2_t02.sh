#!/bin/bash
# Register and print a concrete scheduler dry review; submission is a second command.
set -euo pipefail
[[ $# -ge 6 && $# -le 8 ]] || {
    echo 'Usage: bash queue_run2_t02.sh COMMIT benchmark|mini|full rN PARENT HOME_GIB SCRATCH_GIB [BENCHMARK_ROOT MINIATURE_ROOT]' >&2
    exit 2
}
COMMIT="$1"; PHASE="$2"; RUN="$3"; PARENT="$4"; HOME_GIB="$5"; SCRATCH_GIB="$6"
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
RUNTIME=/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1
source "${PROJECT_DIR}/sbatch/run2_campaign_environment.sh"
ARGS=(--commit "${COMMIT}" --phase "${PHASE}" --run "${RUN}" --parent "${PARENT}")
if [[ "${PHASE}" == full ]]; then
    [[ $# -eq 8 ]] || { echo 'Full requires benchmark and miniature roots' >&2; exit 2; }
    ARGS+=(--benchmark "$7" --miniature "$8")
fi
"${RUNTIME}/bin/python" -I -u -B "${PROJECT_DIR}/scripts/run2_t02.py" register "${ARGS[@]}"
ROOT="/oscar/home/rlyang/hlt_classification/checkpoints/run2_t02_${COMMIT:0:8}_${RUN}/${PHASE}"
"${RUNTIME}/bin/python" -I -u -B "${PROJECT_DIR}/scripts/run2_t02.py" dry-run --root "${ROOT}" --home-gib "${HOME_GIB}" --scratch-gib "${SCRATCH_GIB}"
printf 'Review saved. ROOT=%s\nUse the REVIEW hash with the submit command in docs/RUN2_T02_OSCAR_RUNBOOK.md.\n' "${ROOT}"
