# Queue one DE000 using new EMA and old RAW teachers

This replaces the three pending manual-control students with **one DE000**.
It preserves CONCAT finalizer 10233735. The supplied snapshot has UE100 10235559,
DE050 10235560 and DE000 10235561 pending. The launcher rechecks this against
the immutable parent journal and live scheduler; any started student is refused.
Do not cancel these jobs yourself.

Targets: new EMA OFFLINE/CONCAT, old uncapped RAW UE100/DE050 (both epoch 7).
The user confirmed both historical banks' arrays and checkpoints present on
Oscar; that existence check is not a checksum verification. The launcher
authenticates the full target payloads and row joins before replacing jobs.
Keep both teacher campaigns, their ancestor metadata and pinned source trees.

DE000 uses B256, LR 1e-4, 2,488,148 balanced draws/full epoch, at most 20 epochs,
RAW/EMA checks twice per epoch and manual finish. It is initialized fresh.
Its main head uses CE only. Recovery uses the new M0HLT/OFFLINE of the same
readout. Reserve **6 GiB additional free HOME**; no teacher-bank copies or
persistent particle cache are created.

## Commit and push from local PowerShell

```powershell
git add src/hlt_classification/luka_sixclass_mixed_ema_oscar `
  scripts/luka_sixclass_mixed_ema_oscar.py `
  scripts/queue_luka_sixclass_mixed_ema_oscar.sh `
  scripts/launch_luka_sixclass_mixed_ema_oscar.sh `
  sbatch/run_luka_sixclass_mixed_ema_oscar.sh `
  tests/test_luka_sixclass_mixed_ema_oscar.py `
  docs/plans/LUKA_SIXCLASS_MIXED_EMA_OSCAR_PLAN.md `
  docs/contracts/LUKA_SIXCLASS_MIXED_EMA_OSCAR.md `
  docs/LUKA_SIXCLASS_MIXED_EMA_OSCAR_RUNBOOK.md `
  docs/LUKA_SIXCLASS_MIXED_EMA_OSCAR_VALIDATION.md
git diff --cached --stat
git commit -m "Run DE000 with new EMA and frozen uncapped RAW teachers"
git push origin main
git rev-parse HEAD
```

Review shared README/HANDOFF/LEGACY_SOURCE_MAP changes separately; they may
contain unrelated work. The scoped files above include the required runbook,
scientific policy, exact donor inventory and tests.

## Run on Oscar

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_ema_ladder_oscar_82b10fb0"
PARENT="$BASE/checkpoints/luka_sixclass_ema_manual_oscar_a033d715_r1/campaign_spec.json"
checkquota
read -r -p 'Pushed 40-character mixed-teacher commit: ' COMMIT </dev/tty
read -r -p 'Free HOME GiB, rounded down (minimum 6): ' QUOTA </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$QUOTA" -ge 6 ]]
test -f "$PARENT"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="$BASE/source/HLT_Classification_mixed_ema_oscar_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$COMMIT"
bash "$PROJECT/scripts/queue_luka_sixclass_mixed_ema_oscar.sh" \
    "$COMMIT" "$QUOTA" "$PARENT"
BASH
```

The detached launcher verifies frozen teachers, source/runtime, row identities
and storage, reviews one Slurm request, then holds/cancels only the old pending
students. Expect **one `SUBMITTED train_DE000`** and `LAUNCHER_EXIT=0`.
CONCAT 10233735 continues. The new job depends on its successful completion,
or reuses its authenticated publication if already complete. A failed finalizer
is not bypassed. Ctrl-C stops the log view, not the detached launcher.

DE000 needs its own RAM input preparation at startup. Manual finishing later
in this allocation reuses those resident inputs. No new UE100/DE050 fits or
teacher exports are scheduled.

## Progress, finish and results

Initialize these variables in a new Oscar shell using the new mixed commit:

```bash
export BASE=/oscar/home/rlyang/hlt_classification
read -r -p 'Mixed-teacher commit: ' COMMIT
export PROJECT_DIR="$BASE/source/HLT_Classification_mixed_ema_oscar_${COMMIT:0:8}"
export ENV_DIR="$BASE/environments/new_balanced_oscar_v1"
SPEC="$BASE/checkpoints/luka_sixclass_mixed_ema_oscar_${COMMIT:0:8}_r1/campaign_spec.json"
source "$PROJECT_DIR/sbatch/luka_sixclass_ema_ladder_oscar_common.sh"
CLI="$PROJECT_DIR/scripts/luka_sixclass_mixed_ema_oscar.py"
```

Saved progress and final results, without inference or job changes:

```bash
"$ENV_DIR/bin/python" -u -B -s "$CLI" progress --spec "$SPEC" --stage DE000
"$ENV_DIR/bin/python" -u -B -s "$CLI" results --spec "$SPEC"
```

Request successful completion at the next half-epoch boundary while DE000 runs:

```bash
"$ENV_DIR/bin/python" -u -B -s "$CLI" finish --spec "$SPEC" --stage DE000 \
    --reason 'Reviewed RAW/EMA validation and requested completion'
"$ENV_DIR/bin/python" -u -B -s "$CLI" status --spec "$SPEC" --stage DE000
```

This writes one immutable request, not a scheduler cancellation. It waits for
the next committed check, selects both readouts over the saved history, runs
selected validation and publishes successfully. There is no outgoing DE000
bank. The request cannot be withdrawn or moved. No automatic patience applies.

For a launcher interruption, repeat the original queue command with the same
commit/root. An ambiguous submission stops rather than creating a duplicate.
For a confirmed failed new worker, add `--retry` as the fourth queue-wrapper
argument. Existing committed state resumes exactly; a durable endpoint retries
publication without scientific updates. Never use a new root to bypass an
ambiguous journal or an existing parent claim.

Implementation and evidence:
[plan](plans/LUKA_SIXCLASS_MIXED_EMA_OSCAR_PLAN.md),
[contracts](contracts/LUKA_SIXCLASS_MIXED_EMA_OSCAR.md),
[validation](LUKA_SIXCLASS_MIXED_EMA_OSCAR_VALIDATION.md).
