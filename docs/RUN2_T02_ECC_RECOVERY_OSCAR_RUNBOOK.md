# Recover Run 2 T02 after gpu3003 ECC

Job 11389546 failed in the initial CUDA allocation/add/synchronize health
check on gpu3003. It did not enter W5 training. Completed preparation,
T02 (11389543), its frozen bank (11389544) and W1 (11389545) are preserved.
The remaining sequence is W5, W10, W20, W50, report. It excludes both
gpu3003 and the previously excluded gpu3105.

The [execution contract](contracts/RUN2_T02_ECC_RECOVERY.md) defines the
source-equivalence certificate and immutable continuation journals. The
original campaign, qualification, tree cache and bank stay unchanged.
Only remaining scientific outputs are written in the original full root.
New Slurm requests/logs/receipts go into a separate recovery root. The
original scientific code is imported unchanged and all old Python/shell
fingerprints must match before it can run. No new miniature or teacher fit
is substituted for the already completed full science.

## Publish the recovery files on Windows

Review the staged files; preserve unrelated work:

```powershell
git add -- src/hlt_classification/run2_t02/recovery.py scripts/run2_t02_recovery.py sbatch/run_run2_t02_recovery.sh tests/test_run2_t02_recovery.py docs/contracts/RUN2_T02_ECC_RECOVERY.md docs/RUN2_T02_ECC_RECOVERY_OSCAR_RUNBOOK.md docs/plans/RUN2_T02_GRAPH_TEACHER_OSCAR_PLAN.md
git diff --cached --check
git diff --cached --stat
git commit -m "Add source-matched Run2 T02 ECC continuation"
git push origin main
git rev-parse HEAD
```

## Authenticate, dry-review and queue on Oscar

All original jobs must already be terminal. This tool does not cancel jobs.
It authenticates the original complete ledger, failed W5 log, preserved FITs,
bank, tree cache and completion receipts. Initial recovery refuses existing
W5/W10/W20/W50 epochs. The failure occurred before any W5 started marker.

Run the following on Oscar. Registration displays the remaining HOME budget
from actual full W1 checkpoint size. It needs only 1 GiB unreserved scratch
headroom because it reuses the original caches without copying them.
Use actual **unreserved quota**, not filesystem-wide free space.

```bash
bash <<'BASH'
set -euo pipefail
read -r -p 'Pushed recovery commit: ' COMMIT </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || exit 1
BASE=/oscar/home/rlyang/hlt_classification
ORIGINAL_PROJECT="$BASE/source/HLT_Classification_run2_t02_4e435357"
PROJECT="$BASE/source/HLT_Classification_run2_t02_recovery_${COMMIT:0:8}"
PARENT="$BASE/checkpoints/run2_t02_4e435357_r1/full"
ROOT="$BASE/checkpoints/run2_t02_ecc_recovery_${COMMIT:0:8}_r1"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
git -C "$ORIGINAL_PROJECT" fetch origin main
git -C "$ORIGINAL_PROJECT" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$ORIGINAL_PROJECT" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
[[ -z "$(git -C "$PROJECT" status --porcelain --untracked-files=all)" ]]
source "$PROJECT/sbatch/run2_campaign_environment.sh"
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_recovery.py" register \
    --commit "$COMMIT" --parent "$PARENT"
checkquota
read -r -p 'Unreserved HOME GiB (see printed requirement): ' HOME_GIB </dev/tty
read -r -p 'Unreserved scratch GiB (minimum 1): ' SCRATCH_GIB </dev/tty
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_recovery.py" dry-run \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB"
REVIEW=$("$RUNTIME/bin/python" -I -B -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["content_hash"])' \
    "$ROOT/submit_1/review.json")
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_recovery.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_T02_ECC_RECOVERY_V1
echo 'Remaining four weights and report submitted.'
squeue --me -o '%.12i %.30j %.12T %.10M %R'
BASH
```

Keep the terminal open until the final submission message. Parent/cache
authentication can take several minutes. Nothing is submitted if a source,
payload, job, progress or resource check fails. Duplicate attempt submission
is refused. If a request was sent without a confirmed receipt, reconcile
that exact request instead of rerunning it.

## Monitor and later recovery

Logs are `W5-JOBID.out` etc under the new recovery ROOT. The existing
scientific epoch/results paths remain under the original full campaign.

```bash
"$RUNTIME/bin/python" -I -B "$PROJECT/scripts/run2_t02_recovery.py" status --root "$ROOT"
```

For a later infrastructure failure, inspect exact IDs/logs and wait until all
previously journalled jobs are terminal. Use `dry-run --attempt 2`, inspect
the new review, then `submit --attempt 2 --review HASH` with the same token.
Completed fits are validated and reused; incomplete committed epochs use
the existing exact optimizer/trimmer/EMA restart. No payload is deleted or
overwritten automatically. The final report combines original W1 with the
four recovered weights and the same historical RAW/EMA anchors. No final
test access or new weight search is introduced.
