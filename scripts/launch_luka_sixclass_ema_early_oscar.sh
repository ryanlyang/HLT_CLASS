#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 11 ]] || { echo 'Expected MODE PROJECT PARENT_SPEC ROOT COMMIT FREE_GIB ENV CONCAT_JOB RETRY --authorize TOKEN'; exit 2; }
MODE="$1"; shift
PROJECT_DIR="$1"; PARENT="$2"; ROOT="$3"; COMMIT="$4"; QUOTA="$5"; ENV_DIR="$6"; JOB="$7"; RETRY="$8"
[[ "$9" == --authorize && "${10}" == AUTHORIZE_SIXCLASS_EMA_EARLY_RECOVERY_V1 ]]
[[ "$PROJECT_DIR" == /* && "$PARENT" == /* && "$ROOT" == /* && "$ENV_DIR" == /* ]]
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$JOB" =~ ^[1-9][0-9]*$ ]]
[[ "$RETRY" == normal || "$RETRY" == --retry ]]
test "$(git -C "$PROJECT_DIR" rev-parse HEAD)" = "$COMMIT"
test -f "$PARENT"
test -x "$ENV_DIR/bin/python"
if [[ "$MODE" == detach ]]; then
    LAUNCH="$(mktemp -d "${ROOT}.launch.XXXXXX")"
    nohup bash "$PROJECT_DIR/scripts/launch_luka_sixclass_ema_early_oscar.sh" run "$@" \
        >"$LAUNCH/launcher.log" 2>&1 </dev/null &
    printf '%s\n' "$!" > "$LAUNCH/pid.txt"
    printf 'DETACHED early-finalization recovery\nStudy: %s\nLog: %s/launcher.log\nKeep this log; do not launch twice.\n' "$ROOT" "$LAUNCH"
    exec tail -n 60 -f "$LAUNCH/launcher.log"
fi
[[ "$MODE" == run ]]
trap 'code=$?; printf "LAUNCHER_EXIT=%s\n" "$code"' EXIT
export PROJECT_DIR ENV_DIR
source "$PROJECT_DIR/sbatch/luka_sixclass_ema_ladder_oscar_common.sh"
CLI="$PROJECT_DIR/scripts/luka_sixclass_ema_early_oscar.py"
if [[ ! -e "$ROOT" && ! -L "$ROOT" ]]; then
    [[ "$RETRY" == normal && "$QUOTA" -ge 16 ]]
    "$ENV_DIR/bin/python" -u -B -s "$CLI" register --parent "$PARENT" --root "$ROOT" \
        --commit "$COMMIT" --concat-job "$JOB" --available-gib "$QUOTA"
else
    "$ENV_DIR/bin/python" -I -B - "$ROOT/campaign_spec.json" "$PARENT" "$COMMIT" "$JOB" <<'PY'
import json,sys
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_bytes())
if (s['parent_spec']['path'] != sys.argv[2] or s['commit'] != sys.argv[3]
        or s['cut']['job_id'] != sys.argv[4]):
    raise SystemExit('STOP: existing recovery identity differs')
PY
fi
OPTIONS=()
if [[ "$RETRY" == --retry ]]; then OPTIONS+=(--retry); fi
"$ENV_DIR/bin/python" -u -B -s "$CLI" queue --spec "$ROOT/campaign_spec.json" \
    --execute --authorize AUTHORIZE_SIXCLASS_EMA_EARLY_RECOVERY_V1 \
    --available-gib "$QUOTA" "${OPTIONS[@]}"
