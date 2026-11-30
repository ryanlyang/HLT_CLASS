# Half-draw DE000 with normal and EMA results on Oscar

One fresh B256 DE000,1,244,074 balanced draws per epoch,20 epochs and peakLR1e-4.
All2,488,148 eligible TRAIN jets remain available. Epoch-based LR and contrastive
ramp advance sooner per processed jet. EMA decay0.999 tracks native weights and
floating buffers after each optimizer step; both normal and EMA select their
own best in-range macro-AUC epoch. See the [plan](plans/LUKA_SIXCLASS_HALFDRAW_OSCAR_PLAN.md).
The batch256 revision uses v2 artifacts/authorization,4,860 updates per epoch
and a final batch of170 jets. Start a fresh root; old B128-draft states cannot
be resumed with this revised recipe.

Preserve the completed wide-B256 lineage, all original teacher banks and the
completed full-draw B128 job9771555/spec/source/result. Registration discovers
that B128 spec from its unique saved job log and fully authenticates it. If
multiple matching logs exist, use the register CLI's explicit `--reference-spec`
with the canonical original path; do not delete historical logs to bypass it.

Use the existing persistent HOME runtime. Allow at least5 whole GiB free HOME
for new normal/EMA outputs. There is no persistent particle cache, teacher
retraining or standalone preflight job. Real acceptance remains inside the
single science allocation. The prepared source is locally validated; full Oscar
acceptance is measured on the actual allocation.

## Commit on Windows

The working tree contains unrelated work. Stage these owned paths, then review
the documentation hunks interactively instead of using `git add .`:

```powershell
git add -- src/hlt_classification/luka_sixclass_halfdraw_oscar scripts/luka_sixclass_halfdraw_oscar.py scripts/launch_luka_sixclass_halfdraw_oscar.sh sbatch/run_luka_sixclass_halfdraw_oscar.sh sbatch/luka_sixclass_halfdraw_oscar_common.sh tests/test_luka_sixclass_halfdraw_oscar.py docs/plans/LUKA_SIXCLASS_HALFDRAW_OSCAR_PLAN.md docs/contracts/LUKA_SIXCLASS_HALFDRAW_OSCAR.md docs/LUKA_SIXCLASS_HALFDRAW_OSCAR_RUNBOOK.md docs/LUKA_SIXCLASS_HALFDRAW_OSCAR_VALIDATION.md
git add -p -- README.md docs/HANDOFF.md docs/LEGACY_SOURCE_MAP.md
git diff --cached --stat
git diff --cached --check
git commit -m "Add Oscar half-draw DE000 with normal and EMA readouts"
git push origin main
git rev-parse HEAD
```

Review any already-staged unrelated changes before committing. The launcher
requires the exact pushed 40-character commit. No automatic commit or push is
performed by the implementation.

## Queue from the Oscar login terminal

This registers the experiment and submits exactly one `luka6hd_train_DE000`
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
read -r -p 'Pushed 40-character half-draw commit: ' COMMIT </dev/tty
read -r -p 'Current free HOME GiB (minimum 5): ' QUOTA </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$QUOTA" -ge 5 ]]
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="${BASE}/source/HLT_Classification_sixclass_halfdraw_oscar_${COMMIT:0:8}"
ROOT="${BASE}/checkpoints/luka_sixclass_halfdraw_oscar_${COMMIT:0:8}_r1"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
bash "$PROJECT/scripts/launch_luka_sixclass_halfdraw_oscar.sh" \
    detach "$PROJECT" "$DATASET" "$ROOT" "$COMMIT" "$QUOTA" "$ENV_DIR" \
    --authorize AUTHORIZE_SIXCLASS_HALFDRAW_OSCAR_V2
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
read -r -p 'half-draw campaign commit: ' COMMIT </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
BASE=/oscar/home/rlyang/hlt_classification
export PROJECT_DIR="${BASE}/source/HLT_Classification_sixclass_halfdraw_oscar_${COMMIT:0:8}"
export ENV_DIR="${BASE}/environments/new_balanced_oscar_v1"
ROOT="${BASE}/checkpoints/luka_sixclass_halfdraw_oscar_${COMMIT:0:8}_r1"
source "$PROJECT_DIR/sbatch/luka_sixclass_halfdraw_oscar_common.sh"
"$ENV_DIR/bin/python" -u -B -s "$PROJECT_DIR/scripts/luka_sixclass_halfdraw_oscar.py" \
    progress --spec "$ROOT/campaign_spec.json"
BASH
```

Replace `progress` with `results` for selected-epoch accuracy, macro AUC,
R50/R30 and recoveries in-range, pooled full validation and outside validation.
The tables include historical B256, full-draw B128 and the new half-draw B256
normal and EMA models. B256 is the primary same-batch reference for progress,
matched-draw diagnostics and recovery comparisons. Normal and EMA independently
select in-range macro-AUC epochs.
All rows use the same frozen non-EMA M0HLT/OFFLINE anchors. EMA-matched anchor
recovery is unavailable until separate EMA controls exist.

`progress` reports normal/full-draw comparisons, normal versus EMA each epoch,
and matched cumulative draw counts. Equal-numbered epochs have different
exposure; matched-draw comparisons still have different LR/ramp schedules.

## If interrupted

Preserve the existing root and submission journal. Check exact job accounting.
If the prior job is terminal and the result is unpublished, repeat the queue
block using the same commit/root and `resume-detach` instead of `detach`, with
current free quota. Complete epoch model/optimizer/RNG states are resumed.
An ambiguous sbatch response must be reconciled by exact job ID before retry.
No parent job is canceled and no existing result is overwritten.
