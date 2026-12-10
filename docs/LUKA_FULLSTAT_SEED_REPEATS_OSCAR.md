# Queue the two original ensemble components with two new seeds

This campaign runs Six-teacher and Multi3 + contrastive at seeds 1101 and 1102:
four fresh HLT students, each with the original natural 3M TRAIN / 500k
validation split and 20 epochs. Teachers and targets stay frozen. Six-teacher
keeps subclass 0.5 and contrastive 0.3; Multi3 keeps contrastive 0.3 without
subclasses. The two same-seed pairs also produce fixed 50/50 ensembles in the
read-only results command. No final-test inference is included.

See the [scientific plan](plans/LUKA_FULLSTAT_SEED_REPEATS_PLAN.md) and
[contract](contracts/LUKA_FULLSTAT_SEED_REPEATS.md).

## Commit only this campaign

The workspace contains unrelated work. From the local repository, stage these
paths explicitly, review the staged diff, commit and push the resulting commit:

```powershell
git add -- src/hlt_classification/luka_fullstat_seed_repeats scripts/luka_fullstat_seed_repeats.py scripts/launch_luka_fullstat_seed_repeats.sh sbatch/run_luka_fullstat_seed_repeats.sh tests/test_luka_fullstat_seed_repeats.py docs/plans/LUKA_FULLSTAT_SEED_REPEATS_PLAN.md docs/contracts/LUKA_FULLSTAT_SEED_REPEATS.md docs/LUKA_FULLSTAT_SEED_REPEATS_OSCAR.md
git diff --cached --stat
git diff --cached
git commit -m "Add four frozen-teacher FullStat student seed repeats"
git push origin HEAD:main
git rev-parse HEAD
```

HANDOFF and LEGACY_SOURCE_MAP also have campaign entries. Stage only those
new hunks with `git add -p` if the files contain other uncommitted work.
Do not include unrelated already-staged changes without reviewing them.

## Repair the registration failure at commit 28177031

The first launch at `28177031245cfc7c61a1ee51fc44364f59856736` stopped
while reading CONCAT's historical schema-2 campaign spec with a schema-1
reader. This was before the new campaign spec was published and before any
submission. The repair uses the original validators for CONCAT's v2 owner
and recovered FUSION's v1 owner in registration and bank loading, retaining
the checksum and parent checks. The launcher also creates its log before
starting the background process, eliminating the initial `tail` race.

Local verification: 44 seed-repeat and historical multiview-recovery tests
passed with installed Weaver 0.5.3, including real multiview bank loading and
CPU/CUDA miniature recovery workers. Both shell scripts pass `bash -n`.
No remote execution or new preflight job was performed for this repair.

Commit and push the repair paths explicitly:

```powershell
git add -- src/hlt_classification/luka_fullstat_seed_repeats/contracts.py src/hlt_classification/luka_fullstat_seed_repeats/banks.py src/hlt_classification/luka_fullstat_seed_repeats/registration.py scripts/launch_luka_fullstat_seed_repeats.sh tests/test_luka_fullstat_seed_repeats.py docs/contracts/LUKA_FULLSTAT_SEED_REPEATS.md docs/LUKA_FULLSTAT_SEED_REPEATS_OSCAR.md
git diff --cached --stat
git diff --cached
git commit -m "Fix historical teacher schemas and seed-repeat launch log"
git push origin HEAD:main
git rev-parse HEAD
```

Use that **new commit** in the detached command below. Its new commit-derived
paths leave the failed launch log intact. Do not delete the old `.launch`
directory or try to resume this pre-registration failure. The posted scratch
quota was 152.25 GiB used out of 512 GiB, leaving about 359.75 GiB before other
reservations; an allowance of 400 GiB therefore exceeds the available space.
Enter only space available to this campaign, after reservations for other jobs.

## One detached command on Oscar

The existing restored dataset and target archive are used directly and
authenticated. Registration may take several minutes to hash the banks.
Use the persistent HOME runtime, not the damaged old scratch environment.
The original test-evaluation jobs and other campaigns are left alone.

Check free quota before entering the allowances. HOME needs at least 4 GiB
**beyond the space reserved for other jobs**, including the original ensemble
test evaluation. Scratch must cover the computed HLT-cache bound plus 48 GiB;
the registration prints the required amount and refuses an insufficient
allowance. Do not enter the filesystem's total free space as your quota.

```bash
bash <<'BASH'
set -euo pipefail
checkquota
read -r -p 'Pushed 40-character seed-repeat commit: ' COMMIT </dev/tty
read -r -p 'Unreserved HOME GiB (minimum 4): ' HOME_GIB </dev/tty
read -r -p 'Available scratch GiB for this campaign: ' SCRATCH_GIB </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
BASE=/oscar/home/rlyang/hlt_classification
SCRATCH=/oscar/scratch/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_balanced_ff22b20f"
PROJECT="$BASE/source/HLT_Classification_seed_repeats_${COMMIT:0:8}"
ROOT="$BASE/checkpoints/luka_fullstat_seed_repeats_${COMMIT:0:8}_r1"
WORK="$SCRATCH/caches/luka_fullstat_seed_repeats_${COMMIT:0:8}_r1"
RAW="$SCRATCH/datasets/luka_fullsim_fullstat_20261015_restore_v1"
ARCHIVE="$SCRATCH/target-cache-archive.mRmnPZ"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
bash "$PROJECT/scripts/launch_luka_fullstat_seed_repeats.sh" \
    "$COMMIT" "$ROOT" "$WORK" "$RAW" "$ARCHIVE" "$RUNTIME" "$HOME_GIB" "$SCRATCH_GIB" \
    --authorize AUTHORIZE_FULLSTAT_SEED_REPEATS_V1
BASH
```

After `DETACHED`, you can disconnect. The foreground tail only displays
progress; Ctrl+C stops that view. `LAUNCHER_EXIT=0` and the five submitted IDs
confirm registration and queueing. The jobs run:

```
prepare -> six_1101 -> multi3_1101 -> six_1102 -> multi3_1102
```

Preparation requests 6 CPUs / 64,000 MiB / 24 hours in `batch`; each fit
requests one L40S / 6 CPUs / 192,000 MiB / 48 hours in `gpu`. Timing, memory,
Weaver parity and rebuilt-input checks run inside each science allocation.
They are discarded before fresh initialization. There is no separate preflight.

## Inspect progress and completed results

Set `PROJECT` and `ROOT` to the paths printed above, then:

```bash
RUNTIME=/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1
env -u PYTHONHOME -u LD_PRELOAD PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="$PROJECT/src" LD_LIBRARY_PATH="$RUNTIME/lib" \
    "$RUNTIME/bin/python" -u -B -s "$PROJECT/scripts/luka_fullstat_seed_repeats.py" \
    progress --root "$ROOT"
```

Replace `progress` with `results` for selected validation metrics, R50/R30,
recoveries and fixed ensembles. Results are JSON and include which fits are
still pending. Neither command opens final-test particles or runs inference.
Progress authenticates saved epoch states, so it is not a lightweight live tail.

## Resume after a technical failure

Do not rerun the detached launch command or delete submission claims. Inspect
the exact job IDs, logs and `submissions/NNNN` records first. After all bound
jobs are terminal, the same pushed source can resume the same campaign with:

```bash
env -u PYTHONHOME -u LD_PRELOAD PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="$PROJECT/src" LD_LIBRARY_PATH="$RUNTIME/lib" \
    "$RUNTIME/bin/python" -u -B -s "$PROJECT/scripts/luka_fullstat_seed_repeats.py" \
    resume --root "$ROOT" --authorize AUTHORIZE_FULLSTAT_SEED_REPEATS_V1
```

This command skips authenticated completed tasks and continues incomplete
fits from their last saved full epoch, including optimizer and RNG state.
It refuses pending/running jobs and ambiguous partial submission journals.
The resume command itself is foreground; keep that connection until it returns.
A changed implementation needs a new reviewed recovery workflow, not a forced
edit to this campaign's locked source.

Selected native models, reports and validation predictions stay in HOME.
All full epoch/optimizer states and restored input banks stay under `WORK` on
scratch. Archive the `states` directory with checksums before scratch retention
can remove it if future continuation or complete state replay is needed.
Validation seed spread is conditional on these fixed teachers; evaluating the
new pairs on final test later needs its own frozen evaluation locks.
