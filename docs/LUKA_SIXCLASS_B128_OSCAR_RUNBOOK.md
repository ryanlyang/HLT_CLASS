# One DE000 batch-128 experiment on Oscar

This trains one fresh DE000 on the current new-data, six-class, 200–2600 GeV
population. It reuses the completed B256 teachers and anchors, keeps LR 1e-4
and 20 epochs, and changes only TRAIN batch grouping to 128. Evaluation stays
at batch 256. No additional teacher training or standalone preflight is queued.

Keep the entire completed `luka_sixclass_wide_long_b94cb3d2_r1` lineage,
including its earlier baseline/recovery roots, source worktrees and teacher
banks. The launcher reads them in place. Do not delete them to free space.
Allow at least 4 whole GiB free HOME for the new fit, with the existing runtime.

## Commit on Windows

The working tree contains unrelated work. Stage these owned paths, then review
the documentation hunks interactively instead of using `git add .`:

```powershell
git add -- src/hlt_classification/luka_sixclass_b128_oscar scripts/luka_sixclass_b128_oscar.py scripts/launch_luka_sixclass_b128_oscar.sh sbatch/run_luka_sixclass_b128_oscar.sh sbatch/luka_sixclass_b128_oscar_common.sh tests/test_luka_sixclass_b128_oscar.py docs/plans/LUKA_SIXCLASS_B128_OSCAR_PLAN.md docs/contracts/LUKA_SIXCLASS_B128_OSCAR.md docs/LUKA_SIXCLASS_B128_OSCAR_RUNBOOK.md docs/LUKA_SIXCLASS_B128_OSCAR_VALIDATION.md
git add -p -- README.md docs/HANDOFF.md docs/LEGACY_SOURCE_MAP.md
git diff --cached --stat
git diff --cached --check
git commit -m "Add controlled Oscar DE000 batch-128 experiment"
git push origin main
git rev-parse HEAD
```

Review any already-staged unrelated changes before committing. The launcher
requires the exact pushed 40-character commit. No automatic commit or push is
performed by the implementation.

## Queue from the Oscar login terminal

This registers the experiment and submits exactly one `luka6b128_train_DE000`
job. Authentication can take several minutes because original payloads are
checked. The launcher detaches; Ctrl-C stops only the displayed tail.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="${BASE}/source/HLT_Classification_sixclass_wide_b256_oscar_d534fcfe"
DATASET=/oscar/scratch/rlyang/datasets/luka_qcdrun2com_higgs2p_sb_v1
ENV_DIR="${BASE}/environments/new_balanced_oscar_v1"
checkquota
read -r -p 'Pushed 40-character B128 commit: ' COMMIT </dev/tty
read -r -p 'Current free HOME GiB (minimum 4): ' QUOTA </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$QUOTA" -ge 4 ]]
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="${BASE}/source/HLT_Classification_sixclass_b128_oscar_${COMMIT:0:8}"
ROOT="${BASE}/checkpoints/luka_sixclass_b128_oscar_${COMMIT:0:8}_r1"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
bash "$PROJECT/scripts/launch_luka_sixclass_b128_oscar.sh" \
    detach "$PROJECT" "$DATASET" "$ROOT" "$COMMIT" "$QUOTA" "$ENV_DIR" \
    --authorize AUTHORIZE_SIXCLASS_B128_OSCAR_V1
BASH
```

`REPO` must name the existing Oscar Git checkout; if yours has a different
path, use that existing checkout. Do not initialize a replacement repository.
Successful submission prints `SUBMITTED train_DE000: <job>` and `LAUNCHER_EXIT=0`.

```bash
squeue --me -o '%.18i %.45j %.2t %.10M %R'
```

## Fast progress and selected results

Paste the same commit, then use `progress` while running or `results` after
completion. These read saved metadata and do not queue an evaluation job:

```bash
bash <<'BASH'
set -euo pipefail
read -r -p 'B128 campaign commit: ' COMMIT </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
BASE=/oscar/home/rlyang/hlt_classification
export PROJECT_DIR="${BASE}/source/HLT_Classification_sixclass_b128_oscar_${COMMIT:0:8}"
export ENV_DIR="${BASE}/environments/new_balanced_oscar_v1"
ROOT="${BASE}/checkpoints/luka_sixclass_b128_oscar_${COMMIT:0:8}_r1"
source "$PROJECT_DIR/sbatch/luka_sixclass_b128_oscar_common.sh"
"$ENV_DIR/bin/python" -u -B -s "$PROJECT_DIR/scripts/luka_sixclass_b128_oscar.py" \
    progress --spec "$ROOT/campaign_spec.json"
BASH
```

Replace `progress` with `results` for selected-epoch accuracy, macro AUC,
R50/R30 and recoveries, for in-range, full and outside validation. Both B128
and B256 use the identical frozen anchors. Selected epochs can differ between
the two fits; they are not reselected for Hbb or for outside validation.

## If interrupted

Preserve the existing root and submission journal. Check exact job accounting.
If the prior job is terminal and the result is unpublished, repeat the queue
block using the same commit/root and `resume-detach` instead of `detach`, with
current free quota. Complete epoch model/optimizer/RNG states are resumed.
An ambiguous sbatch response must be reconciled by exact job ID before retry.
No parent job is canceled and no existing result is overwritten.
