#!/usr/bin/env bash
# One detached, finite, reviewed release action. No daemon, polling or automatic retry.
set -euo pipefail
[[ "$#" -ge 3 && "$1" == /* && "$2" == /* ]]
export PROJECT_DIR="$1"
LAUNCH="$2"
shift 2
case "$1" in qualify|submit|recover|advance) ;; *) exit 64 ;; esac
source "$PROJECT_DIR/sbatch/run3_hydra_environment.sh"
mkdir -- "$LAUNCH"
: > "$LAUNCH/launcher.log"
nohup bash -c '
    set -eu
    dst=$1
    shift
    mkdir "$dst/process_claim"
    exit_code=0
    "$PY" -I -B -u "$PROJECT_DIR/scripts/run3_hydra.py" "$@" || exit_code=$?
    printf "LAUNCHER_EXIT=%d\n" "$exit_code"
    printf "%d\n" "$exit_code" > "$dst/terminal.tmp"
    mv -n -- "$dst/terminal.tmp" "$dst/terminal"
    exit "$exit_code"
' bash "$LAUNCH" "$@" </dev/null >>"$LAUNCH/launcher.log" 2>&1 &
printf 'Launcher PID %d. Inspect %s/launcher.log and campaign status before any later action.\n' "$!" "$LAUNCH"
