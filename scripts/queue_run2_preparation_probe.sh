#!/usr/bin/env bash
# CPU benchmark only; execution requires the exact reviewed PLAN digest.
set -euo pipefail
[[ $# -ge 4 && "$1" =~ ^[0-9a-f]{40}$ ]] || {
    echo 'Usage: COMMIT r1 HOME_GIB SCRATCH_GIB [--workers 4|8] [--attempt N] [--execute PLAN_SHA256]' >&2
    exit 2
}
export PROJECT_DIR="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
test "$(git -C "${PROJECT_DIR}" rev-parse HEAD)" = "$1"
test -z "$(git -C "${PROJECT_DIR}" status --porcelain --untracked-files=all)"
RUNTIME=/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1
source "${PROJECT_DIR}/sbatch/run2_campaign_environment.sh"
exec "${RUNTIME}/bin/python" -I -u -B "${PROJECT_DIR}/scripts/probe_run2_preparation.py" queue "$@"
