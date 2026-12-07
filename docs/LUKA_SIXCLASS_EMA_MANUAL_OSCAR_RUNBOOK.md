# Manual finish controls for the already-queued EMA recovery

The snapshot on 2026-12-07 has CONCAT finalizer **10233735** and students
**10233736 / 10233737 / 10233738** pending under early-recovery commit
`ac354a14189541c9eaa6d368e3a064444c57c8a4`.
This upgrade preserves that finalizer and replaces only the three still-pending,
unstarted students. It checks current scheduler state before changing jobs.
If an old student has started, it refuses to cancel it. Do not manually cancel
any of these jobs before running the upgrade.

The new students train for up to 20 epochs, using the same B256, LR1e-4,
uncapped balanced draws, EMA teachers and objectives. No automatic patience is
enabled. A manual request finishes at the **next half-epoch validation boundary**,
exports the independently selected best RAW and EMA results, and exits with
success so the next student can run. It does not immediately release the GPU:
selected validation and teacher export still have to finish.

## Commit and push locally

```powershell
git add src/hlt_classification/luka_sixclass_ema_manual_oscar `
  scripts/luka_sixclass_ema_manual_oscar.py `
  scripts/queue_luka_sixclass_ema_manual_oscar.sh `
  scripts/launch_luka_sixclass_ema_manual_oscar.sh `
  sbatch/run_luka_sixclass_ema_manual_oscar.sh `
  tests/test_luka_sixclass_ema_manual_oscar.py `
  docs/plans/LUKA_SIXCLASS_EMA_MANUAL_OSCAR_PLAN.md `
  docs/contracts/LUKA_SIXCLASS_EMA_MANUAL_OSCAR.md `
  docs/LUKA_SIXCLASS_EMA_MANUAL_OSCAR_RUNBOOK.md `
  docs/LUKA_SIXCLASS_EMA_MANUAL_OSCAR_VALIDATION.md
git diff --cached --stat
git commit -m "Add manual finish controls to EMA ladder students"
git push origin main
git rev-parse HEAD
```

Review shared README/HANDOFF/LEGACY_SOURCE_MAP edits separately before staging
them, since they may contain unrelated work. The scoped commit above contains
the required implementation and acceptance files.

## Upgrade on Oscar

This reserves 16 GiB additional HOME quota, reusing the existing runtime,
dataset, population, anchors and CONCAT output. Keep both ancestor source and
result directories. No persistent resident-input cache is introduced.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_ema_ladder_oscar_82b10fb0"
PARENT="$BASE/checkpoints/luka_sixclass_ema_early_oscar_ac354a14_r1/campaign_spec.json"
checkquota
read -r -p 'Pushed 40-character manual-controls commit: ' COMMIT </dev/tty
read -r -p 'Free HOME GiB, rounded down (minimum 16): ' QUOTA </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$QUOTA" -ge 16 ]]
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="$BASE/source/HLT_Classification_ema_manual_oscar_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$COMMIT"
bash "$PROJECT/scripts/queue_luka_sixclass_ema_manual_oscar.sh" \
    "$COMMIT" "$QUOTA" "$PARENT"
BASH
```

The detached launcher authenticates source/runtime/payloads and reviews all
three replacement requests before holding/cancelling the old pending students.
Expect three `SUBMITTED` lines and `LAUNCHER_EXIT=0`. The first new job remains
dependent on 10233735 while that finalizer is pending/running. Ctrl-C stops the
log view, not the detached launcher. Save the printed new root and job IDs.

## View progress or request finish

Initialize these variables in each new Oscar terminal with the **new manual
controls commit**, not the earlier CONCAT recovery commit:

```bash
export BASE=/oscar/home/rlyang/hlt_classification
read -r -p 'Manual-controls commit: ' COMMIT
export PROJECT_DIR="$BASE/source/HLT_Classification_ema_manual_oscar_${COMMIT:0:8}"
export ENV_DIR="$BASE/environments/new_balanced_oscar_v1"
SPEC="$BASE/checkpoints/luka_sixclass_ema_manual_oscar_${COMMIT:0:8}_r1/campaign_spec.json"
source "$PROJECT_DIR/sbatch/luka_sixclass_ema_ladder_oscar_common.sh"
CLI="$PROJECT_DIR/scripts/luka_sixclass_ema_manual_oscar.py"
```

Read saved validation progress for a student whose teachers are published:

```bash
"$ENV_DIR/bin/python" -u -B -s "$CLI" progress --spec "$SPEC" --stage UE100
```

When that student is running and you decide it has trained enough:

```bash
"$ENV_DIR/bin/python" -u -B -s "$CLI" finish --spec "$SPEC" --stage UE100 \
    --reason 'Finish after the next validation; reviewed saved RAW and EMA trends'
```

Replace `UE100` with `DE050` or `DE000` for the later students. Optionally add
`--job EXACT_NEW_JOB_ID` as an extra identity check. The command requires the
accepted running job and its fit binding. It writes only the authenticated
control request; **do not use `scancel` to request a successful early finish**.
An identical repeated request is safe. Requests cannot be withdrawn or moved
to another boundary. Requests after finalization are refused; previously
accepted requests remain readable/idempotent.

```bash
"$ENV_DIR/bin/python" -u -B -s "$CLI" status --spec "$SPEC" --stage UE100
"$ENV_DIR/bin/python" -u -B -s "$CLI" results --spec "$SPEC"
```

`status` reports the request, committed checks, durable finish point and
publication state. `results` prints completed RAW and EMA selections,
recoveries, R50/R30 and actual trained durations using matching readout anchors.
Progress/status/results do not infer or submit jobs. Only `finish` writes a
control file. Future jobs release on successful predecessor completion, so an
export failure still blocks descendants until repaired.

## Recovery

For a launcher interruption, repeat the same queue command with the same root
and commit; accepted live replacements are reused. Never delete an ambiguous
submission journal. For an actual failed replacement, wait for all accepted
replacement jobs to become terminal, inspect the failure, refresh quota, then
add `--retry` as the fourth queue-wrapper argument. Completed rows are reused;
unfinished training resumes at its committed check. If a finish point was
already reached, the retry exports that same selected history with no extra
scientific updates. Failed attempt payloads are preserved and consume quota.

If a student starts during upgrade preflight, the upgrade refuses to cancel it.
Inspect the saved journal: some other old pending students may already be held.
Do not bypass the guard with a new campaign root.

See [plan](plans/LUKA_SIXCLASS_EMA_MANUAL_OSCAR_PLAN.md),
[contracts](contracts/LUKA_SIXCLASS_EMA_MANUAL_OSCAR.md), and
[validation](LUKA_SIXCLASS_EMA_MANUAL_OSCAR_VALIDATION.md).
