#!/usr/bin/env bash
# Run in a clean committed Oscar worktree. No existing job is cancelled.
set -euo pipefail
[[ $# -eq 4 && "$3" == --authorize && "$4" == AUTHORIZE_FULLSTAT_DIRECT_TEST_THEN_OFFLINE_KD_V2 ]]
COMMIT="$1" HOME_GIB="$2" AUTH="$4"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$HOME_GIB" =~ ^[0-9]+$ && "$HOME_GIB" -ge 4 ]]
BASE=/oscar/home/rlyang/hlt_classification
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$BASE/checkpoints/luka_fullstat_offline_kd_${COMMIT:0:8}_r1"
PARENT="$BASE/checkpoints/luka_fullstat_seed_repeats_86022c5d_r1"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
[[ -f "$PARENT/campaign_spec.json" && -x "$RUNTIME/bin/python" ]] || {
    echo "Missing original seed campaign or registered Python. Check $PARENT and $RUNTIME." >&2
    exit 1
}
[[ ! -e "$ROOT" && ! -L "$ROOT" && ! -e "$ROOT.launch" && ! -L "$ROOT.launch" ]] || {
    echo "Found an existing launch at $ROOT. Inspect its status before retrying." >&2
    exit 1
}
[[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
git -C "$PROJECT" merge-base --is-ancestor "$COMMIT" origin/main
[[ -z "$(git -C "$PROJECT" status --porcelain --untracked-files=all)" ]]
umask 077
mkdir -- "$ROOT.launch"
: > "$ROOT.launch/launcher.log"
nohup bash -s -- "$PROJECT" "$COMMIT" "$ROOT" "$PARENT" "$RUNTIME" "$HOME_GIB" "$AUTH" >"$ROOT.launch/launcher.log" 2>&1 <<'DETACHED' &
set -euo pipefail
trap 'code=$?; echo "LAUNCHER_EXIT=${code}"' EXIT
PROJECT="$1" COMMIT="$2" ROOT="$3" PARENT="$4" RUNTIME="$5" HOME_GIB="$6" AUTH="$7"
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
export PYTHONPATH="$PROJECT/src" LD_LIBRARY_PATH="$RUNTIME/lib" CONDA_PREFIX="$RUNTIME"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CLI=("$RUNTIME/bin/python" -B -u -s "$PROJECT/scripts/luka_fullstat_offline_kd.py")
"${CLI[@]}" prepare --root "$ROOT" --parent-root "$PARENT" --project "$PROJECT" --commit "$COMMIT" \
    --runtime "$RUNTIME" --home-gib "$HOME_GIB" --authorize "$AUTH"
"${CLI[@]}" submit --root "$ROOT" --authorize "$AUTH"
DETACHED
PID=$!
printf 'Detached KD launcher PID %s\nRoot %s\nLog %s.launch/launcher.log\nYou may disconnect now. Do not relaunch.\n' "$PID" "$ROOT" "$ROOT"
tail --pid="$PID" -n 60 -F "$ROOT.launch/launcher.log"
wait "$PID"
