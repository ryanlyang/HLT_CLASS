# Equal-class Run 3 Scouting campaign on Oscar

The [follow-up plan](plans/RUN3_SCOUTING_CLASS_BALANCED_PLAN.md) specifies five
fresh fits with the original jets, 15 epochs, B128 and the original losses.
Each epoch has 600,000 draws, exactly 100,000 per class, sampled with
replacement. The existing 44-file dataset upload is reused.

This run uses --class-balanced on both review and submission commands.
Its roots begin with run3_scouting_balanced and jobs begin with r3scb_.
The previous run at run3_scouting_066eeed4_r1 remains the historical reference.
All five new fits train fresh and recovery uses their new M0HLT/OFFLINE.

## Publish the follow-up source from Windows

Run from the repository root on main. Review the path-limited staged diff.
Existing edits in other areas do not belong to this follow-up.

```powershell
$balancedFiles = @(
    'src/hlt_classification/run3_pilot/sampling.py',
    'src/hlt_classification/run3_pilot/training.py',
    'src/hlt_classification/run3_pilot/oscar.py',
    'scripts/run3_pilot.py', 'scripts/queue_run3_pilot.sh',
    'tests/test_run3_class_balanced.py', 'tests/test_run3_campaign.py',
    'docs/plans/RUN3_SCOUTING_CLASS_BALANCED_PLAN.md',
    'docs/RUN3_SCOUTING_CLASS_BALANCED_OSCAR.md'
)
git add -- $balancedFiles
git diff --cached --stat -- $balancedFiles
git diff --cached --check -- $balancedFiles
```

After reviewing the changes, publish those paths.

```powershell
git commit --only -m "Add equal-class sampling to the Run 3 Scouting pilot" -- $balancedFiles
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git push origin main
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
git rev-parse HEAD
```

## Prepare an Oscar worktree and review the miniature

Run in your Oscar Bash login session. Keep the same commit and run identifier
for both phases. This creates a separate checkout of the pushed source.

```bash
open_run3_balanced() {
    BASE=/oscar/home/rlyang/hlt_classification
    REPO="$BASE/source/HLT_Classification_balanced_ff22b20f"
    read -r -p 'Pushed 40-character balanced commit? ' COMMIT
    [[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || return 1
    RUN=r1
    PROJECT="$BASE/source/HLT_Classification_run3_balanced_${COMMIT:0:8}"
    STUDY="$BASE/checkpoints/run3_scouting_balanced_${COMMIT:0:8}_$RUN"
    git -C "$REPO" fetch origin main || return 1
    git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main || return 1
    if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
        git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT" || return 1
    fi
    [[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]] || return 1
    checkquota
}
open_run3_balanced
```

The miniature needs at least 1 GiB additional HOME quota and 2 GiB additional
scratch quota. The full pilot needs a further 6 GiB and 55 GiB respectively.
Read available quotas from checkquota and allow for other jobs.

```bash
read -r -p 'Available HOME GiB? ' HOME_GIB
read -r -p 'Available scratch GiB? ' SCRATCH_GIB
PHASE=mini
bash "$PROJECT/scripts/queue_run3_pilot.sh" "$COMMIT" "$PHASE" "$RUN" "$HOME_GIB" "$SCRATCH_GIB" --class-balanced
```

The command validates the dataset and runs sbatch --test-only. It writes a
frozen specification and prints a 64-character Plan hash. Review the listed
jobs and resources. Submit that plan with the following command.

```bash
read -r -p 'Reviewed balanced plan SHA-256? ' PLAN
bash "$PROJECT/scripts/queue_run3_pilot.sh" "$COMMIT" "$PHASE" "$RUN" "$HOME_GIB" "$SCRATCH_GIB" --class-balanced --execute "$PLAN"
```

Keep the session open until the submission ledger confirms both accepted
job IDs. Then disconnecting is safe. Do not launch the same attempt again.
The miniature prepares 8,192 unique TRAIN and 1,024 validation pairs, trains
all five models for one balanced epoch of 12,288 exposures at B128, and
checks teacher handoffs, native replay, targets, metrics and resources.

## Queue the full campaign after the miniature passes

```bash
squeue --me -o '%.18i %.35j %.12T %.12M %R'
cat "$STUDY/mini/submit_1/ledger.json"
tail -n 35 "$STUDY"/mini/miniature-*.out
cat "$STUDY/mini/qualification.json"
```

The full phase validates completion, source, runtime and the balanced
miniature's qualification. The earlier natural miniature has a different
spec, profile and root. Training runtime projections use 600,000/12,288
draws. Preparation and teacher exports use the unique-population ratio.
The existing 30% time margin plus 20 minutes and GPU memory checks apply.

Refresh quotas and review the full phase.

```bash
checkquota
read -r -p 'Available HOME GiB? ' HOME_GIB
read -r -p 'Available scratch GiB? ' SCRATCH_GIB
PHASE=pilot
bash "$PROJECT/scripts/queue_run3_pilot.sh" "$COMMIT" "$PHASE" "$RUN" "$HOME_GIB" "$SCRATCH_GIB" --class-balanced
```

Use the submission block above with the newly printed full-phase plan hash.
The six jobs follow the same dependency graph as the original campaign.

| Job | Dependencies | GPU | Wall limit |
|---|---|---|---|
| prepare | none | none | 24 h |
| M0HLT | prepare | one L40S | 12 h |
| OFFLINE | prepare | one L40S | 12 h |
| CONCAT | prepare | one L40S | 24 h |
| DE050 | M0HLT, OFFLINE, CONCAT | one L40S | 12 h |
| DE000 | DE050 | one L40S | 12 h |

Each job requests six CPUs and 64,000 MiB. The miniature GPU job requests
four hours. These are limits. Consult its qualification for time projections.

## Inspect progress and results

```bash
squeue --me -o '%.18i %.35j %.12T %.12M %R'
cat "$STUDY/pilot/submit_1/ledger.json"
grep -h -E 'class exposures|validation AUC' "$STUDY"/pilot/*-*.out
cat "$STUDY/pilot/results.txt"
```

Every epoch log prints six equal draw counts. Its epoch JSON records actual
unique-jet counts and the identity-order digest. Read AUC, accuracy, R50,
R30 and recovery from the selected checkpoints in results.txt. All metrics
use the same original validation set with its original class mixture.

For a failed job, inspect its exact ID and log. A complete prior ledger
must have only terminal jobs before --attempt 2 is allowed. Include that
argument on both review and submission and use its new plan hash. Published
fits are authenticated and reused. Other fits resume at a committed epoch
boundary. Partial submission without a ledger requires scheduler
reconciliation. Preserve existing claims and artifacts.
