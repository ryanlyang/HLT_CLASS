#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 ]]
COMMIT="$1"; ROOT="$2"; shift 2
PREVIOUS=()
if [[ "${1:-}" == --previous-repair-spec ]]; then
    [[ $# -ge 2 && "$2" == /* ]]
    PREVIOUS=(--previous-repair-spec "$2"); shift 2
fi
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
[[ $# -gt 0 ]] || set -- M0HLT_s20_p03 U100_s20_p03 OFFLINE_s21_p03 M0HLT_s22_p01 U100_s22_p03
BASE=/cs/home/rlyang/hlt_u100_pairs
REPO="$BASE/code_65952ed3"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="$BASE/code_d20_input_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
[[ ! -e "$ROOT" && ! -L "$ROOT" && ! -e "$ROOT.launch" && ! -L "$ROOT.launch" ]]
mkdir "$ROOT.launch"
nohup bash -s -- "$PROJECT" "$ROOT" "$COMMIT" "${PREVIOUS[@]}" "$@" >"$ROOT.launch/launcher.log" 2>&1 </dev/null <<'WORK' &
set -euo pipefail
REPAIR_PROJECT="$1"; ROOT="$2"; COMMIT="$3"; shift 3
PREVIOUS=()
if [[ "${1:-}" == --previous-repair-spec ]]; then PREVIOUS=("$1" "$2"); shift 2; fi
trap 'code=$?; printf "LAUNCHER_EXIT=%s\n" "$code"' EXIT
export PROJECT_DIR=/cs/home/rlyang/hlt_u100_pairs/code_d20_full_5af66449
export ENV_DIR=/cs/home/rlyang/hlt_u100_pairs/environment_pair_hydra_v1/venv
source "$PROJECT_DIR/sbatch/luka_d20_full_hydra_common.sh"
CLI="$REPAIR_PROJECT/scripts/recover_luka_d20_inputs.py"
"$ENV_DIR/bin/python" -I -u -B "$CLI" create --commit "$COMMIT" --root "$ROOT" "${PREVIOUS[@]}" --tasks "$@"
"$ENV_DIR/bin/python" -I -u -B "$CLI" queue --repair-spec "$ROOT/repair_spec.json"
"$ENV_DIR/bin/python" -I -u -B "$CLI" queue --repair-spec "$ROOT/repair_spec.json" \
    --execute --authorize AUTHORIZE_D20_TARGETED_INPUT_RECOVERY_V4
WORK
printf 'DETACHED targeted D20 input recovery PID %s\nLog: %s.launch/launcher.log\n' "$!" "$ROOT"
printf 'Running science jobs are preserved. CPU reader parity precedes targeted replacements. Run once.\n'
if [[ ${#PREVIOUS[@]} -gt 0 ]]; then
    printf 'Reusing the authenticated completed reader probe; only CPU release is queued.\n'
    printf 'Release log: tail -n 60 -f "%s"/release-*.out\n' "$ROOT"
else
    printf 'After CPU probe starts: tail -n 60 -f "%s"/probe-*.out\n' "$ROOT"
    printf 'D20_INPUT_PROBE PASSED is required before science release.\n'
fi
printf 'LAUNCHER_EXIT=0 means bootstrap submitted. Science release completes only with released.json.\n'
exec tail -n 60 -f "$ROOT.launch/launcher.log"
