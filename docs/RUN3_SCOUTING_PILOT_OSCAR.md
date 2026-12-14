# Run 3 Scouting pilot on Oscar

Use the [scientific plan](plans/RUN3_SCOUTING_PILOT.md) for the six labels,
five networks, loss weights and checkpoint selection. This is a development
run. No final-test access, existing campaign edits or new dataset upload
are involved. The Windows upload already verified the original 44 files.
The scripts require an Oscar login, the pinned checkout and the existing
`new_balanced_oscar_v1` environment.

## 1. Publish just the pilot source

From the Windows repository root, review the paths before committing.
These paths include the earlier preparation and staging scripts. Keep the
large artifacts, reference YAML files and unrelated edits out of this commit.

```powershell
$pilotFiles = @(
    'src/hlt_classification/run3_pilot',
    'scripts/prepare_run3_pilot.py', 'scripts/stage_run3_pilot.py',
    'scripts/run3_pilot.py', 'scripts/queue_run3_pilot.sh',
    'sbatch/run3_pilot_environment.sh', 'sbatch/run_run3_pilot.sh',
    'tests/test_run3_pilot.py', 'tests/test_run3_campaign.py',
    'docs/plans/RUN3_SCOUTING_PILOT.md', 'docs/RUN3_SCOUTING_PILOT_OSCAR.md'
)
git add -- $pilotFiles
git diff --cached --stat -- $pilotFiles
git diff --cached --check -- $pilotFiles
```

After reviewing the staged pilot changes, publish from main.

```powershell
git commit --only -m "Train the five-fit Run 3 Scouting pilot on Oscar" -- $pilotFiles
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git push origin main
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
git rev-parse HEAD
```

## 2. Open a clean Oscar checkout and review the miniature

Use a fresh `r1` for a new commit. Keep the same run identifier for both
phases. The usual Oscar repository is the existing balanced-ladder checkout.
The commands below create a separate detached worktree. Run the function
in the Oscar Bash login shell. It leaves the login shell open on errors.

```bash
open_run3_pilot() {
    BASE=/oscar/home/rlyang/hlt_classification
    REPO="$BASE/source/HLT_Classification_balanced_ff22b20f"
    read -r -p 'Pushed 40-character pilot commit? ' COMMIT
    [[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || return 1
    RUN=r1
    PROJECT="$BASE/source/HLT_Classification_run3_${COMMIT:0:8}"
    STUDY="$BASE/checkpoints/run3_scouting_${COMMIT:0:8}_$RUN"
    git -C "$REPO" fetch origin main || return 1
    git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main || return 1
    if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
        git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT" || return 1
    fi
    [[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]] || return 1
    checkquota
}
open_run3_pilot
```

If you reconnect, repeat the function above with the same commit. Do not
repeat an accepted submission. Check the job IDs first.

The minimum additional free space for the miniature is 1 GiB in HOME and
2 GiB on scratch. The full pilot needs a further 6 GiB in HOME and 55 GiB
on scratch. Round available quota down and allow for other running jobs.
The quota inputs are the free amounts you verified, in whole GiB.

```bash
read -r -p 'Available HOME GiB? ' HOME_GIB
read -r -p 'Available scratch GiB? ' SCRATCH_GIB
PHASE=mini
bash "$PROJECT/scripts/queue_run3_pilot.sh" "$COMMIT" "$PHASE" "$RUN" "$HOME_GIB" "$SCRATCH_GIB"
```

This runs `sbatch --test-only` for each job and writes the frozen spec and
dry plan. It does not submit. Review the task list, parent jobs, paths and
resources. Only after the dry run succeeds, submit that phase with its
printed 64-character plan hash.

```bash
read -r -p 'Reviewed plan SHA-256? ' PLAN
bash "$PROJECT/scripts/queue_run3_pilot.sh" "$COMMIT" "$PHASE" "$RUN" "$HOME_GIB" "$SCRATCH_GIB" --execute "$PLAN"
```

Keep the session open until the submission ledger is confirmed. The
miniature has a CPU preparation job and one dependent L40S job. It exercises
all five fits in sequence with B128, 8,192 training and 1,024 validation
pairs. This tests all four views and the full negative sampler. The
miniature produces its own artifacts and never supplies trained weights to
the full pilot.

## 3. Check acceptance and review the full pilot

```bash
squeue --me -o '%.18i %.35j %.12T %.12M %R'
cat "$STUDY/mini/submit_1/ledger.json"
tail -n 30 "$STUDY"/mini/miniature-*.out
cat "$STUDY/mini/qualification.json"
```

Wait for the qualification record and Slurm accounting to show completion.
The release checks the mini spec, source, environment, epoch selection,
checkpoints, targets, saved validation outputs and measurements. The time
estimate scales the train, validation and teacher export durations separately.
The requested limit must cover a 30% margin plus 20 minutes. The peak GPU
reservation must stay below 94% of device memory. Miniature quality never
decides whether training proceeds.

Run the following in the same shell to review the full phase. This is a
second dry run with a new plan hash.

```bash
checkquota
read -r -p 'Available HOME GiB? ' HOME_GIB
read -r -p 'Available scratch GiB? ' SCRATCH_GIB
PHASE=pilot
bash "$PROJECT/scripts/queue_run3_pilot.sh" "$COMMIT" "$PHASE" "$RUN" "$HOME_GIB" "$SCRATCH_GIB"
```

If the review passes and the full pilot is authorized, run the
`--execute` block from step 2 with the new plan hash and `PHASE=pilot`.

| Job | Must succeed first | Hardware | Wall limit |
|---|---|---|---|
| prepare | none | CPU | 24 h |
| M0HLT | prepare | L40S | 12 h |
| OFFLINE | prepare | L40S | 12 h |
| CONCAT | prepare | L40S | 24 h |
| DE050 | M0HLT, OFFLINE, CONCAT | L40S | 12 h |
| DE000 | DE050 | L40S | 12 h |

The miniature GPU job requests 4 h. Each job uses 6 CPUs and 64,000 MiB.
Jobs with satisfied dependencies can run concurrently if the account permits.
The table gives limits, not elapsed-time forecasts.

## 4. Read results and handle interruptions

```bash
squeue --me -o '%.18i %.35j %.12T %.12M %R'
cat "$STUDY/pilot/submit_1/ledger.json"
grep -h 'validation AUC' "$STUDY"/pilot/*-*.out
cat "$STUDY/pilot/results.txt"
```

The CPU worker builds four immutable, identity-matched FP32 caches on
scratch. DE000 and M0HLT share the Scouting cache. Each GPU worker reads
one view into memory, shuffles across source files and writes one immutable
checkpoint and JSON record per epoch. `selected.pt` is the native network
with trimming state. The auxiliary heads only appear in restart checkpoints.
Each teacher exports one `train_targets.npz` with TRAIN identities, labels,
standardized embeddings, normalization constants and raw logits. Every fit
writes `validation.npz` and `training_report.json`. The final worker writes
`results.txt` and `results.json` after checking paired validation rows.
Only pilot results count as development estimates.

Each phase uses its own `submit_N` directory. A completed submission is
single-use. If a job fails, inspect its exact ID and log. For a complete
ledger with all previous jobs terminal, append `--attempt 2` to the dry
command and the corresponding execution command. Use that attempt's plan
hash. Published fits are reused after verification. Incomplete fits restart
at the last committed epoch boundary. Order, dropout and negative sampling
streams are seeded per epoch. Model, optimizer and trimmer counters are
restored. A partial submission journal without a ledger requires manual
reconciliation with Slurm before any further submission. Never delete a
claim to force a retry. A changed source commit needs a fresh miniature.
