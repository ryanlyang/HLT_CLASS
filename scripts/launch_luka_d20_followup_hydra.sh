#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 2 ]]
COMMIT="$1"; AVAILABLE="$2"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$AVAILABLE" =~ ^[0-9]+$ ]]
BASE=/cs/home/rlyang/hlt_u100_pairs
REPO="$BASE/code_65952ed3"
ATTEMPT="${D20_FOLLOWUP_ATTEMPT:-1}"
[[ "$ATTEMPT" =~ ^[1-9][0-9]*$ ]]
ROOT="$BASE/runs/d20_followup600k_${COMMIT:0:8}_r$ATTEMPT"
PROJECT="$BASE/code_d20_followup600k_${COMMIT:0:8}"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ ! -L "$PROJECT" && "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
git -C "$PROJECT" diff-index --quiet HEAD --
[[ ! -e "$ROOT" && ! -L "$ROOT" && ! -e "$ROOT.launch" && ! -L "$ROOT.launch" ]]
mkdir "$ROOT.launch"
nohup bash -s -- "$PROJECT" "$ROOT" "$COMMIT" "$AVAILABLE" >"$ROOT.launch/launcher.log" 2>&1 </dev/null <<'WORK' &
set -euo pipefail
export PROJECT_DIR="$1"; ROOT="$2"; COMMIT="$3"; AVAILABLE="$4"
trap 'code=$?; printf "LAUNCHER_EXIT=%s\n" "$code"' EXIT
export ENV_DIR=/cs/home/rlyang/hlt_u100_pairs/environment_pair_hydra_v1/venv
source "$PROJECT_DIR/sbatch/luka_d20_followup_hydra_common.sh"
CLI="$PROJECT_DIR/scripts/luka_d20_followup_hydra.py"
"$ENV_DIR/bin/python" -I -u -B "$CLI" create --root "$ROOT" --commit "$COMMIT" --available-gib "$AVAILABLE"
"$ENV_DIR/bin/python" -I -u -B "$CLI" queue --spec "$ROOT/campaign_spec.json"
"$ENV_DIR/bin/python" -I -u -B "$CLI" queue --spec "$ROOT/campaign_spec.json" \
    --execute --authorize AUTHORIZE_D20_600K_STRENGTH_TIMING_SOLUTIONS_V1
WORK
printf 'DETACHED 600k follow-up launcher PID %s\nLog: %s.launch/launcher.log\n' "$!" "$ROOT"
printf 'Technical acceptance precedes 26 whole fits and two evaluation jobs. Existing jobs are preserved. Run once.\n'
exec tail -n 60 -f "$ROOT.launch/launcher.log"
