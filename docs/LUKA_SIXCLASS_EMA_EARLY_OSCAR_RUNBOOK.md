# Stop CONCAT early and continue the EMA ladder on Oscar

This is the manual recovery requested on2026-12-07 for parent commit
`82b10fb026c913523469447cd812e7376414a66d`.
It keeps completed OFFLINE/M0HLT and freezes the committed CONCAT history at
registration. It exports the independently selected raw/EMA checkpoints and
uses selected EMA targets for fresh UE100 -> DE050 -> DE000 fits.

The launcher **will hold/cancel the original pending descendants and cancel
the original running CONCAT**, after verifying their exact identities, checking
the saved weights and reviewing all replacement requests. Do not manually
scancel first. If CONCAT has already completed, or any descendant has started,
this particular recovery refuses to proceed and preserves those results.

There are four new jobs: `finalize_CONCAT`, `train_UE100`, `train_DE050`,
`train_DE000`. The finalizer does zero scientific training updates. It still
needs to construct resident inputs, recompute selected validation predictions
and export the EMA bank; that can take hours. Each student keeps the full
20-epoch B256/LR1e-4 schedule. This does not install automatic early stopping.

## Commit locally

Review and commit only this recovery's files; other dirty campaigns are unrelated:

```powershell
git add src/hlt_classification/luka_sixclass_ema_early_oscar `
  scripts/luka_sixclass_ema_early_oscar.py `
  scripts/queue_luka_sixclass_ema_early_oscar.sh `
  scripts/launch_luka_sixclass_ema_early_oscar.sh `
  sbatch/run_luka_sixclass_ema_early_oscar.sh `
  tests/test_luka_sixclass_ema_early_oscar.py `
  docs/plans/LUKA_SIXCLASS_EMA_EARLY_OSCAR_PLAN.md `
  docs/contracts/LUKA_SIXCLASS_EMA_EARLY_OSCAR.md `
  docs/LUKA_SIXCLASS_EMA_EARLY_OSCAR_RUNBOOK.md `
  docs/LUKA_SIXCLASS_EMA_EARLY_OSCAR_VALIDATION.md
git diff --cached --stat
git commit -m "Finalize saved CONCAT early and continue EMA ladder"
git push origin main
git rev-parse HEAD
```

README/HANDOFF/LEGACY_SOURCE_MAP additions can be staged separately after
reviewing their other existing edits. The donor catalog authenticates the
original scientific modules against their pinned source bytes.

## Launch on Oscar

Use current free HOME quota rounded down. This recovery reserves16 GiB of
additional outputs; it reuses the existing persistent environment, scratch
dataset, scalar membership, anchor banks and parent check states.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_ema_ladder_oscar_82b10fb0"
PARENT="$BASE/checkpoints/luka_sixclass_ema_ladder_oscar_82b10fb0_r1/campaign_spec.json"
checkquota
read -r -p 'Pushed 40-character early-finalization commit: ' COMMIT </dev/tty
read -r -p 'Currently free HOME GiB, rounded down (minimum16): ' QUOTA </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$QUOTA" -ge 16 ]]
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="$BASE/source/HLT_Classification_ema_early_oscar_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$COMMIT"
bash "$PROJECT/scripts/queue_luka_sixclass_ema_early_oscar.sh" \
    "$COMMIT" "$QUOTA" "$PARENT" 10142059
BASH
```

Registration and subsequent checks authenticate10142059 against the original
submission journal. The three pending IDs are read from that same journal,
not matched by a name pattern. A detached launcher prints its log location;
Ctrl-C stops only the tail. Wait for `LAUNCHER_EXIT=0` and four `SUBMITTED`
messages. Keep the original source/results directory available throughout.

The frozen cut includes every committed check found at registration. For
example16 committed checks means8 full epochs retained, with independently
selected raw/EMA checkpoints potentially earlier than8. If the old job commits
another check during authentication, it remains preserved but excluded from
the locked cut. A partial minibatch is not a recoverable validation check.

## Saved results and progress

Run this block with the same pushed recovery commit:

```bash
export BASE=/oscar/home/rlyang/hlt_classification
read -r -p 'Recovery commit: ' COMMIT
export PROJECT_DIR="$BASE/source/HLT_Classification_ema_early_oscar_${COMMIT:0:8}"
export ENV_DIR="$BASE/environments/new_balanced_oscar_v1"
SPEC="$BASE/checkpoints/luka_sixclass_ema_early_oscar_${COMMIT:0:8}_r1/campaign_spec.json"
source "$PROJECT_DIR/sbatch/luka_sixclass_ema_ladder_oscar_common.sh"
"$ENV_DIR/bin/python" -u -B -s "$PROJECT_DIR/scripts/luka_sixclass_ema_early_oscar.py" results --spec "$SPEC"
"$ENV_DIR/bin/python" -u -B -s "$PROJECT_DIR/scripts/luka_sixclass_ema_early_oscar.py" progress --spec "$SPEC" --stage UE100
```

Results show completed models, actual selected epochs, raw/EMA recovery and
R50/R30 in-range, outside-range and full validation. Progress uses committed
metadata only. These commands do not submit jobs or perform inference.

## Interrupted launch or failed replacement job

Re-run the same queue command with the same commit/root after a launcher
interruption. It authenticates existing cancellation receipts and reuses
already accepted pending/running replacements. An ambiguous sbatch intent
without a receipt requires inspecting its exact command and scheduler state;
never remove the journal or launch with a new root to bypass that check.

After a replacement job fails, wait until all accepted replacements are
terminal, inspect the failure, refresh free quota, then pass `--retry` as the
fifth queue-script argument. Completed results remain reused; full student
training resumes from its last committed check; CONCAT reuses its locked cut.
Failed attempts consume storage and are not automatically removed.

If the parent completes or a child starts during the operation, inspect the
printed stop journal and scheduler state before continuing. Pending descendants
may already be held; no running child is cancelled automatically. This recovery
does not silently switch to a different scientific parent.

See the [plan](plans/LUKA_SIXCLASS_EMA_EARLY_OSCAR_PLAN.md),
[contracts](contracts/LUKA_SIXCLASS_EMA_EARLY_OSCAR.md) and
[validation evidence](LUKA_SIXCLASS_EMA_EARLY_OSCAR_VALIDATION.md).
