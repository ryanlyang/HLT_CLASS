# Run 2 whole-model recovery after the GPU ECC failure

Job 10651108 failed on gpu3105 with an uncorrectable CUDA ECC error at model
placement, before it trained epoch16. The original completed M0HLT/OFFLINE fits,
CONCAT epochs1-15, population and source worktree remain scientific inputs.
Three replacement L40S jobs finish CONCAT and then run DE050 and DE000, one
whole fit per job. Each requests6CPUs,192000MiB,48hours and excludes gpu3105.
All epoch checkpoints and RAW/EMA results remain enabled. No training code,
sampler, learning-rate schedule, teacher or original campaign SPEC is modified.

The new execution journal authenticates the original successful qualification
using its old checkout, proves unchanged scientific source, checks all21old jobs
are terminal and validates their ledger and the recorded ECC failure. Before
expensive cache loading, each worker performs a small CUDA allocation and
synchronization. A hardware error can still fail a replacement allocation; the
early probe is a fast check, not a guarantee of future device health.

## Commit and push locally

Review only these new paths and the specified plan/contract documentation.
HANDOFF/LEGACY_SOURCE_MAP/README may contain unrelated edits; stage their desired
hunks separately. Do not use `git add .` or alter the old Oscar worktree.

```powershell
git add -- src/hlt_classification/run2_campaign/whole_recovery.py
git add -- scripts/recover_run2_full.py scripts/queue_run2_whole_recovery.sh
git add -- sbatch/run_run2_whole_recovery.sh tests/test_run2_whole_recovery.py
git add -- docs/RUN2_WHOLE_FIT_RECOVERY_OSCAR_RUNBOOK.md
git add -- docs/plans/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md docs/contracts/RUN2_EXTRA_FEATURES_CAMPAIGN.md
git diff --cached --check
git diff --cached --stat
git commit -m "Resume Run2 ECC interruption with one job per remaining model"
git push origin main
git rev-parse HEAD
```

## Review on Oscar

Check actual unreserved HOME and scratch quota headroom first. The dry run
computes the remaining checkpoint and teacher-bank headroom and refuses an
insufficient number; it reuses the existing preparation rather than allocating
another full cache. Keep both original and new clean worktrees and all caches.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
read -r -p 'Pushed 40-character recovery commit: ' COMMIT < /dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
checkquota
read -r -p 'Unreserved HOME GiB: ' HOME_GIB < /dev/tty
read -r -p 'Available scratch GiB: ' SCRATCH_GIB < /dev/tty
REPO="$BASE/source/HLT_Classification"
PROJECT="$BASE/source/HLT_Classification_run2_whole_${COMMIT:0:8}"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
PARENT="$BASE/checkpoints/run2_extrafeatures_bb942c63_r1/full"
bash "$PROJECT/scripts/queue_run2_whole_recovery.sh" \
    "$COMMIT" "$PARENT" r1 "$HOME_GIB" "$SCRATCH_GIB"
printf '\nReview the three requests above. No jobs have been submitted.\n'
BASH
```

The authentication can take time because it checks existing payload hashes;
it does not prepare particles or retrain completed fits. If all checks pass,
it prints three accepted test-only requests and a PLAN hash. Supply that exact
hash to execute the already registered recovery. The following block again
prompts for the commit and quota numbers because the prior Bash block exits.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
read -r -p 'Same pushed recovery commit: ' COMMIT < /dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
read -r -p 'Unreserved HOME GiB: ' HOME_GIB < /dev/tty
read -r -p 'Available scratch GiB: ' SCRATCH_GIB < /dev/tty
read -r -p 'Exact reviewed PLAN hash: ' PLAN < /dev/tty
[[ "$PLAN" =~ ^[0-9a-f]{64}$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_whole_${COMMIT:0:8}"
PARENT="$BASE/checkpoints/run2_extrafeatures_bb942c63_r1/full"
bash "$PROJECT/scripts/queue_run2_whole_recovery.sh" \
    "$COMMIT" "$PARENT" r1 "$HOME_GIB" "$SCRATCH_GIB" --execute "$PLAN"
BASH
```

After three QUEUED lines, Slurm owns the jobs. Disconnecting is safe.
New logs and scheduler receipts live under
`$BASE/checkpoints/run2_whole_recovery_<new-commit-prefix>_r1/`.
Scientific epoch reports, final models and results continue to be published in
the original `run2_extrafeatures_bb942c63_r1/full/` directory with its original
parents. The new execution receipt binds those artifacts to the replacement
job IDs and unchanged training source. Check both RAW and EMA result files.

If a replacement job fails, do not blindly submit another attempt. Inspect its
exact log and ledger first. The same command supports `--attempt 2` after all
three prior jobs are terminal, then requires its own reviewed PLAN. Missing or
ambiguous submission receipts fail closed. No pending jobs are cancelled by
this recovery and no final-test inference is authorized.
