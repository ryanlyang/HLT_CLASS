# Run2 T02 full W25 / W35 / W45

The [active plan](plans/RUN2_T02_FINE_WEIGHT_OSCAR_PLAN.md) retains W100
11694027 and W150 11694029, cancels only W125 11694028 and W200 11694030,
and trains three fresh 20-epoch students. No teacher/cache preparation or
new test access. The [v1 contract](contracts/RUN2_T02_FINE_WEIGHTS.md)
records qualification reuse and the separate execution namespace.

## Amend the current queue first

The prepared workstation helper is
`artifacts/run2_t02_fine_pivot.sh`. Copy its text in PowerShell, then paste
it into the existing Oscar terminal:

```powershell
Get-Content -Raw artifacts/run2_t02_fine_pivot.sh | Set-Clipboard
```

It authenticates the exact old source and five active job identities,
holds W150 and the obsolete report, reconnects W150 to W100, then cancels
exactly the two requested IDs and releases W150. W100 is untouched. The
obsolete all-seven report remains held; the new CPU report replaces it.
The dependency is changed before cancellation because Slurm can cancel
jobs with unsatisfiable dependencies when `--kill-on-invalid-dep=yes` was
used. See [Slurm dependency options](https://slurm.schedmd.com/sbatch.html)
and [hold/update/release](https://slurm.schedmd.com/scontrol.html).

Expect `COMPLETE: canceled only W125/W200` and an immutable receipt at:

```text
/oscar/home/rlyang/hlt_classification/checkpoints/run2_t02_high_weights_e3a0d70f_r1/full/control/fine_weight_pivot_v1/complete.json
```

If it stops after claiming an amendment, inspect that directory's action
journal. Do not retry partial changes blindly. The old SPEC and ledgers
stay immutable; the amendment journals the scheduler changes separately.

## Publish the new source

In the workstation repository, stage only this change's files:

```powershell
git add -- src/hlt_classification/run2_t02_fine scripts/run2_t02_fine.py scripts/queue_run2_t02_fine.sh sbatch/run_run2_t02_fine.sh src/hlt_classification/operations/run2_t02_fine_pivot.py tests/test_run2_t02_fine.py tests/test_run2_t02_fine_pivot.py docs/plans/RUN2_T02_FINE_WEIGHT_OSCAR_PLAN.md docs/contracts/RUN2_T02_FINE_WEIGHTS.md docs/RUN2_T02_FINE_WEIGHT_OSCAR_RUNBOOK.md
git diff --cached --check
git diff --cached --stat
git commit -m "Add frozen Run2 T02 W25 W35 W45 refinement"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git push origin HEAD:main
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
git rev-parse HEAD
```

The shared HANDOFF/source-map files have unrelated work in this workspace;
use `git add -p` to include only this step's entries if desired. Do not
stage or discard other changes. Leave the old e3a0d70f checkout untouched.

## Register, dry review, and submit

After the queue amendment completes and the source is pushed, paste this
in Oscar. Enter the new commit and currently unreserved quota. Registration
prints the exact durable-storage budget and fails if it cannot authenticate
the genuine earlier GPU qualification, frozen banks, runtime, membership or
byte-identical numerical implementation. The existing W200/full-cap and
three-epoch/restart/replay miniature evidence is reused; no new miniature
is claimed.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_run2_t02_4e435357"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
read -r -p 'Pushed 40-character fine-weight commit: ' COMMIT </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
read -r -p 'Unreserved HOME GiB: ' HOME_GIB </dev/tty
read -r -p 'Unreserved scratch GiB (minimum 1): ' SCRATCH_GIB </dev/tty
[[ "$HOME_GIB" =~ ^[0-9]+$ && "$SCRATCH_GIB" =~ ^[0-9]+$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_t02_fine_${COMMIT:0:8}"
ROOT="$BASE/checkpoints/run2_t02_fine_weights_${COMMIT:0:8}_r1/full"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
[[ -z "$(git -C "$PROJECT" status --porcelain --untracked-files=all)" ]]
bash "$PROJECT/scripts/queue_run2_t02_fine.sh" "$COMMIT" r1 "$HOME_GIB" "$SCRATCH_GIB"
source "$PROJECT/sbatch/run2_campaign_environment.sh"
REVIEW=$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["content_hash"])' "$ROOT/submit_1/review.json")
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_fine.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_T02_FINE_FULL_V1
printf 'Full W25/W35/W45 queued. Results: %s/results.txt\n' "$ROOT"
squeue --me -o '%.12i %.30j %.12T %.10M %R'
BASH
```

If the canonical Git checkout has a different path, change only `REPO`.
`queue_run2_t02_fine.sh` registers and reviews; the explicit `submit` in
the block performs submission. Never rerun a partially submitted attempt
without reconciling its exact request/job receipts.

W25 waits for W100 to finish if active when registered. W35 follows W25;
W45 follows W35. The report also waits for W150 if active at registration.
Each new fit is one whole allocation, with conservative measured 26–48h
requests, L40S, 192000M host memory, and the two previously faulty nodes
excluded. No old fit is restarted. Quota inputs must account for other
already queued work.

## Read results

Use the new root printed above:

```bash
cat "$ROOT/results.txt"
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02_fine.py" status --root "$ROOT"
```

The report compares paired natural-validation RAW and EMA anchors,
original graph weights, retained W30/W40/W75/W100/W150, and new W25/W35/W45.
It recomputes metrics from authenticated predictions and includes R50/R30
and their linear recoveries. Retained technical failures are explicit;
all three new outcomes are required regardless of performance. This is
single-seed development validation, with no new confidence intervals or
test evaluation.
