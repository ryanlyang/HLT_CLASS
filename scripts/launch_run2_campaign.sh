#!/usr/bin/env bash
# Explicit operator launch wrapper; full training additionally requires Oscar qualification.
set -euo pipefail
[[ $# -ge 5 && "$1" =~ ^[0-9a-f]{40}$ && "$2" =~ ^(mini|full|recover)$ ]] || {
    echo 'Usage: COMMIT mini|full|recover r1 HOME_GIB SCRATCH_GIB [--attempt N] [--reuse-prepared OLD_MINI_ROOT] [--preparation-report REPORT] [--recovery-root ROOT] [--execute PLAN_SHA256]' >&2
    exit 2
}
COMMIT="$1"
BASE=/oscar/home/rlyang/hlt_classification
REPO="${BASE}/source/HLT_Classification"
PROJECT="${BASE}/source/HLT_Classification_run2_${COMMIT:0:8}"
git -C "${REPO}" fetch origin main
git -C "${REPO}" merge-base --is-ancestor "${COMMIT}" origin/main
if [[ ! -e "${PROJECT}" ]]; then
    git -C "${REPO}" worktree add --detach "${PROJECT}" "${COMMIT}"
fi
test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${COMMIT}"
test -z "$(git -C "${PROJECT}" status --porcelain --untracked-files=all)"
exec bash "${PROJECT}/scripts/queue_run2_campaign.sh" "$@"
