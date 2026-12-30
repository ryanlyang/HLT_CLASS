# Run2 T02 high weights: 30 / 40 / 75 / 100 / 125 / 150 / 200

Authority: [version-2 plan](plans/RUN2_T02_HIGH_WEIGHT_OSCAR_PLAN.md) and
[contract](contracts/RUN2_T02_WEIGHT_REFINEMENT_V2.md).
This replaces the pending version-1 full sweep. W15, W25 and W35 are
excluded. The old completed miniature/source11b794c stays unchanged and
cannot qualify weights above50. No teacher or bulk preparation is repeated.

Full fits retain 20 epochs, B128, equal-class sampling, original seed/LR,
all DE000 losses, graph ramp and independent native RAW/EMA AUC selection.
Only the peak graph coefficient varies. Final test remains sealed.

## Commit and push on Windows

Stage this campaign's files only; inspect existing staged changes first.
Shared HANDOFF/source-map files may contain other pending work: stage this
change's sections separately if desired, rather than all their hunks.

```powershell
git diff --cached --stat
git add -- src/hlt_classification/run2_t02_refinement scripts/run2_t02_refinement.py scripts/queue_run2_t02_refinement.sh tests/test_run2_t02_refinement.py tests/test_run2_t02_high_weights.py docs/plans/RUN2_T02_HIGH_WEIGHT_OSCAR_PLAN.md docs/contracts/RUN2_T02_WEIGHT_REFINEMENT_V2.md docs/RUN2_T02_HIGH_WEIGHT_OSCAR_RUNBOOK.md docs/RUN2_T02_WEIGHT_REFINEMENT_OSCAR_RUNBOOK.md docs/plans/RUN2_T02_WEIGHT_REFINEMENT_OSCAR_PLAN.md docs/contracts/RUN2_T02_WEIGHT_REFINEMENT.md
if ($LASTEXITCODE -ne 0) { throw "Staging failed" }
git diff --cached --check
if ($LASTEXITCODE -ne 0) { throw "Whitespace check failed" }
git commit -m "Add Run2 T02 high-weight sweep and operator controls"
if ($LASTEXITCODE -ne 0) { throw "Commit failed" }
git push origin HEAD:main
if ($LASTEXITCODE -ne 0) { throw "Push failed" }
git rev-parse HEAD
```

## Queue the new technical miniature on Oscar

The first job checks the actual objective at weight200, B128 and full
charged90/neutral60 caps on an L40S. The subsequent production mini fits
run three epochs each, reaching the full ramped coefficient. W30 has an
independent-job epoch-one restart. Version-1 two-epoch results cannot
satisfy this qualification. Poor accuracy/rejection never cancels a run.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_run2_t02_4e435357"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
read -r -p 'New pushed 40-character high-weight commit: ' COMMIT < /dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_t02_high_weights_${COMMIT:0:8}"
ROOT="$BASE/checkpoints/run2_t02_high_weights_${COMMIT:0:8}_r1/mini"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
[[ -z "$(git -C "$PROJECT" status --porcelain --untracked-files=all)" ]]
source "$PROJECT/sbatch/run2_campaign_environment.sh"
checkquota
read -r -p 'Available unreserved HOME GiB: ' HOME_GIB < /dev/tty
bash "$PROJECT/scripts/queue_run2_t02_refinement.sh" "$COMMIT" mini r1 "$HOME_GIB" 1
REVIEW="$("$RUNTIME/bin/python" -I -B -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["content_hash"])' \
    "$ROOT/submit_1/review.json")"
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib 1 \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_T02_REFINEMENT_MINI_V2
squeue --me -o '%.12i %.30j %.12T %.10M %R'
BASH
```

After QUEUED IDs are saved, Slurm owns the jobs and you may disconnect.
Do not launch again. Mini tasks have prefix `r2t02h_`: capacity, W30_stop,
W30/W40/W75/W100/W125/W150/W200, report. There are no training-quality
acceptance thresholds. Inspect its results.txt/miniature.json and accounting.

## Queue all seven full fits after the new miniature passes

Use the same commit as this successful version-2 mini. Registration checks
every execution/completion binding, actual W200 capacity, all seven FITs,
W30 restart, target maps and RAW/EMA exports. Resource projections use
20/3 times the measured three-epoch training/validation timings and margins;
each whole fit requests26..48h,192000MiB,oneL40S. If a technical bound fails,
no full jobs are submitted. Do not override it without reviewing evidence.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
read -r -p 'Same pushed high-weight commit: ' COMMIT < /dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_t02_high_weights_${COMMIT:0:8}"
ROOT="$BASE/checkpoints/run2_t02_high_weights_${COMMIT:0:8}_r1/full"
MINI="$BASE/checkpoints/run2_t02_high_weights_${COMMIT:0:8}_r1/mini"
source "$PROJECT/sbatch/run2_campaign_environment.sh"
checkquota
read -r -p 'Available unreserved HOME GiB: ' HOME_GIB < /dev/tty
bash "$PROJECT/scripts/queue_run2_t02_refinement.sh" "$COMMIT" full r1 "$HOME_GIB" 1 "$MINI"
REVIEW="$("$RUNTIME/bin/python" -I -B -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["content_hash"])' \
    "$ROOT/submit_1/review.json")"
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib 1 \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_T02_REFINEMENT_FULL_V2
squeue --me -o '%.12i %.30j %.12T %.10M %R'
BASH
```

Exactly W30 -> W40 -> W75 -> W100 -> W125 -> W150 -> W200 -> report are
queued, one job per whole full fit. Each starts fresh; dependencies serialize
resource use. gpu3003/gpu3105 are excluded. Original lower-weight results,
W50, target banks and source worktrees are preserved. HOME budget covers all
seven fits; scratch needs only1GiB additional headroom for metadata.

## Inspect progress and completed results

Set PROJECT/ROOT/RUNTIME as above for the full root. These read saved
metadata only; they do not run inference or access test particles.

```bash
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" progress --root "$ROOT"
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" progress --root "$ROOT" --task W100
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" progress --root "$ROOT" --task W100 --metric R30
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" status --root "$ROOT"
```

Progress shows best saved AUC-selected RAW/EMA checkpoints so far, or each
epoch for a selected task, versus completed W50 with matching anchors.
Partial fits are provisional, not duration-matched comparisons with W50.
Status prints actual scheduler states. The completed CPU report writes
results.txt/results.json with all seven rows, all original available weights,
accuracy/AUC, R50/R30, recoveries, passing counts and saved thresholds.

## Stop a chosen weight and subsequent higher weights

For example, preview stopping W125/W150/W200 and their final report:

```bash
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" stop --root "$ROOT" --from-weight 125
```

If that exact scope is wanted, apply it:

```bash
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" stop --root "$ROOT" --from-weight 125 --apply
```

This validates exact campaign-bound IDs, records an operator request, and
sends scancel only for live selected/larger/report jobs. Earlier weights
and completed outputs remain. No metric-triggered cancellation exists.
Cancellation is asynchronous; inspect status afterward. Progress remains
usable and labels the stop request. An interrupted fit's epoch checkpoints
and metrics remain available but do not become a completed FIT.

For an infrastructure failure, inspect the exact log first. Unchanged-source
attempt2 dry review/submission requires every previous bound job terminal;
it authenticates completed fits and resumes incomplete ones. This would
also resume intentionally stopped fits, so use it only when that is wanted.
Ambiguous/partial submissions require reconciliation, never blind resubmission.
