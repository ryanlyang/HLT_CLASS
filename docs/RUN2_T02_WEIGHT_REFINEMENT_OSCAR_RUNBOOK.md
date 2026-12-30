# Run2 T02 refinement: W15 / W25 / W30 / W35 / W40

Historical version-1 procedure, pinned at source11b794c. Its miniature
completed; the pending full scope was replaced by the user. Use the
[version-2 high-weight runbook](RUN2_T02_HIGH_WEIGHT_OSCAR_RUNBOOK.md) for
30/40/75/100/125/150/200. Do not submit this superseded full sweep.

This separate campaign reuses the original full teacher, full-TRAIN target
bank and prepared HLT inputs. It leaves the original W50/recovery chain and
its source checkout unchanged. Final-test inference remains sealed. Each
full fit has the original 20 epochs, B128, seed, equal-class exposures,
optimizer, CE/embedding/KD/contrastive losses, three-epoch graph ramp and
independent RAW/EMA reporting. Only the peak T02 embedding weight changes.

Authority: [scientific plan](plans/RUN2_T02_WEIGHT_REFINEMENT_OSCAR_PLAN.md)
and [artifact contract](contracts/RUN2_T02_WEIGHT_REFINEMENT.md).
The new local implementation requires a genuine new Oscar miniature before
full registration. There is no teacher training or bulk preparation step.

## Commit and push on Windows

Review `git status --short --untracked-files=all` first. This checkout may
have unrelated work. Stage only the refinement and its documentation:

```powershell
git add -- src/hlt_classification/run2_t02_refinement scripts/run2_t02_refinement.py scripts/queue_run2_t02_refinement.sh sbatch/run_run2_t02_refinement.sh tests/test_run2_t02_refinement.py docs/plans/RUN2_T02_WEIGHT_REFINEMENT_OSCAR_PLAN.md docs/contracts/RUN2_T02_WEIGHT_REFINEMENT.md docs/RUN2_T02_WEIGHT_REFINEMENT_OSCAR_RUNBOOK.md
git add -p -- docs/HANDOFF.md docs/LEGACY_SOURCE_MAP.md
git diff --cached --stat
git diff --cached --check
git commit -m "Add frozen-teacher Run2 T02 weight refinement"
if ($LASTEXITCODE -ne 0) { throw "Commit failed" }
git push origin HEAD:main
if ($LASTEXITCODE -ne 0) { throw "Push failed" }
git rev-parse HEAD
```

For interactive staging, include only this refinement's HANDOFF/source-map
sections; leave other campaigns' pending documentation edits unstaged.
Use the exact printed 40-character commit below. Never update the checkout
used by an already queued job.

## Register and dry-review the technical miniature on Oscar

Run this in your existing Oscar session. Enter available **unreserved** HOME
and scratch GiB after accounting for the existing sweep. The printed budget
uses actual original checkpoint sizes. No bulk cache is copied.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_run2_t02_4e435357"
read -r -p 'Pushed 40-character refinement commit: ' COMMIT < /dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_t02_refinement_${COMMIT:0:8}"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
[[ -z "$(git -C "$PROJECT" status --porcelain --untracked-files=all)" ]]
read -r -p 'Unreserved HOME GiB: ' HOME_GIB < /dev/tty
read -r -p 'Unreserved scratch GiB: ' SCRATCH_GIB < /dev/tty
bash "$PROJECT/scripts/queue_run2_t02_refinement.sh" "$COMMIT" mini r1 "$HOME_GIB" "$SCRATCH_GIB"
BASH
```

Registration authenticates the original pinned source, qualification,
teacher/bank/W1 completion receipts and prepared inputs. It reads checksums
but performs no inference. The last lines show `ROOT`, `RESOURCE_BUDGET` and
`REVIEW`. This block only registers and makes Slurm scheduling estimates.

## Submit the reviewed miniature

Use the new commit's checkout and root printed above. Fill in the exact
64-character REVIEW hash. The miniature queues W15_stop, W15, W25, W30,
W35, W40, then a CPU report. W15 resumes in another process/job, exercising
optimizer, sampler, trim and EMA restart. It checks all five weights and
both stripped-native readouts on original TRAIN/validation subsets. It
retains full-TRAIN teacher target scaling; no miniature teacher is trained.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
read -r -p 'Same pushed refinement commit: ' COMMIT < /dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_t02_refinement_${COMMIT:0:8}"
ROOT="$BASE/checkpoints/run2_t02_refinement_${COMMIT:0:8}_r1/mini"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
source "$PROJECT/sbatch/run2_campaign_environment.sh"
read -r -p 'Mini REVIEW hash: ' REVIEW < /dev/tty
read -r -p 'Unreserved HOME GiB: ' HOME_GIB < /dev/tty
read -r -p 'Unreserved scratch GiB: ' SCRATCH_GIB < /dev/tty
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_T02_REFINEMENT_MINI_V1
BASH
```

When submission prints the ledger/job IDs, Slurm owns these jobs and you
may disconnect. Do not submit the same attempt again. Inspect
`$ROOT/results.txt`, `$ROOT/miniature.json` and the exact job logs after the
report job succeeds. Miniature metrics are technical evidence, not full
validation recovery results.

## Register and dry-review the five full fits

Keep the **same commit** as the successful miniature. Full registration
requires its real L40S execution, all five completed fits and the separate
W15 restart. Resource estimates use the measured miniature, with margins,
and inherited full-bank capacity evidence. Each full student requests at
least 26 and at most 48 hours, as measured, one L40S and 192000 MiB host RAM.
The expected walltime is not a queue or completion-time guarantee.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
read -r -p 'Same pushed refinement commit: ' COMMIT < /dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_t02_refinement_${COMMIT:0:8}"
MINI="$BASE/checkpoints/run2_t02_refinement_${COMMIT:0:8}_r1/mini"
read -r -p 'Unreserved HOME GiB: ' HOME_GIB < /dev/tty
read -r -p 'Unreserved scratch GiB: ' SCRATCH_GIB < /dev/tty
bash "$PROJECT/scripts/queue_run2_t02_refinement.sh" "$COMMIT" full r1 "$HOME_GIB" "$SCRATCH_GIB" "$MINI"
BASH
```

Submit the reviewed full root using the miniature submission block with
`ROOT` ending in `/full`, the **full** REVIEW hash, and authorization
`AUTHORIZE_RUN2_T02_REFINEMENT_FULL_V1`. This queues exactly five whole-model
fits W15 -> W25 -> W30 -> W35 -> W40, then a CPU report. They start fresh
from the original seed; dependencies serialize resource use and do not
warm-start from another weight. There is no dependency on the earlier W50.
Both gpu3003 and gpu3105 are excluded.

Results are in the new full root's `results.txt` / `results.json`. Tables
include matching RAW/EMA anchors, original DE000 and available original
graph weights, each retained at its own AUC-selected checkpoint. Every new
weight is included. Historical rows still unpublished are explicitly
pending; their jobs are never canceled or changed. These are exploratory,
single-seed validation comparisons, not a new final-test result.

## Status and retry

```bash
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_refinement.py" status --root "$ROOT"
squeue --me -o '%.12i %.30j %.12T %.10M %R'
cat "$ROOT/results.txt"
```

If a job fails, inspect its exact log before retrying. With source and
recipe unchanged, `dry-run --attempt 2` and `submit --attempt 2` permit a
new journal only after every bound job in the prior attempt is terminal.
Completed new fits are authenticated and reused; unfinished fits resume
their last published epoch. A partial/ambiguous submission fails closed
for reconciliation; never blindly launch another run or delete journals.
If scientific code changes, use a new pushed commit and miniature.
