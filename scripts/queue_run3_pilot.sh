#!/usr/bin/env bash
# Without --execute this only reviews resources, verifies inputs and calls sbatch --test-only.
set -euo pipefail
[[ $# -ge 5 && "$1" =~ ^[0-9a-f]{40}$ ]] || {
    echo 'Usage: COMMIT mini|pilot r1 HOME_GIB SCRATCH_GIB [--class-balanced] [--attempt N] [--execute PLAN_SHA256]' >&2
    exit 2
}
export PROJECT_DIR="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
test "$(git -C "$PROJECT_DIR" rev-parse HEAD)" = "$1"
test -z "$(git -C "$PROJECT_DIR" status --porcelain --untracked-files=all)"
RUNTIME=/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1
source "${PROJECT_DIR}/sbatch/run3_pilot_environment.sh"
exec "${RUNTIME}/bin/python" -I -u -B "${PROJECT_DIR}/scripts/run3_pilot.py" queue "$@"
