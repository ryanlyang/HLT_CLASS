#!/usr/bin/env bash
# Exact-source review; submission needs the printed PLAN hash.
set -euo pipefail
[[ $# -ge 5 && "$1" =~ ^[0-9a-f]{40}$ && "$2" == /* ]]
export PROJECT_DIR="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
test "$(git -C "$PROJECT_DIR" rev-parse HEAD)" = "$1"
test -z "$(git -C "$PROJECT_DIR" status --porcelain --untracked-files=all)"
RUNTIME=/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1
source "$PROJECT_DIR/sbatch/run2_campaign_environment.sh"
exec "$RUNTIME/bin/python" -I -u -B "$PROJECT_DIR/scripts/recover_run2_full.py" queue "$@"
