# Run 2 T02 graph teacher on Oscar

Scientific authority: [plan](plans/RUN2_T02_GRAPH_TEACHER_OSCAR_PLAN.md).
Artifact semantics: [contract](contracts/RUN2_T02_GRAPH_TEACHER.md).
This campaign reads the completed Run 2 parents; it never writes into them.
Final test remains sealed. The runbook first queues technical work. Full
science cannot register until that work completes and resource checks pass.

## What runs

One new T02 teacher, one unique-TRAIN standardized RAW E128 bank, then five
fresh HLT-only DE000 fits at graph loss weights 1, 5, 10, 20, 50. Each full
fit is one job, with epoch checkpoints for recovery. Students are serialized
to limit per-user GPU/memory pressure. The graph bank is reused for every
weight. Base OFFLINE/CONCAT/DE050 banks and the original HLT cache are reused.
No old checkpoint initializes a student. RAW and EMA are independently
AUC-selected, with matching anchor readouts. All weights are reported.

Ordinary PF graph inputs exclude lost tracks and SVs; they complement the
richer existing Offline teacher inputs. DE000 deployment still uses only
the existing native HLT charged/neutral 19/7 features. The graph projection,
embedding heads, auxiliary logit heads and contrastive query are absent from
the exported native checkpoint.

## Commit the implementation locally

Review these paths and stage them explicitly. Preserve unrelated work in
the repository; use `git add -p` for the added source-map/handoff sections.

```powershell
git add -- src/hlt_classification/run2_t02 scripts/run2_t02.py scripts/queue_run2_t02.sh sbatch/run_run2_t02.sh tests/test_run2_t02.py tests/test_run2_t02_parents.py docs/plans/RUN2_T02_GRAPH_TEACHER_OSCAR_PLAN.md docs/contracts/RUN2_T02_GRAPH_TEACHER.md docs/RUN2_T02_OSCAR_RUNBOOK.md
git add -p -- docs/HANDOFF.md docs/LEGACY_SOURCE_MAP.md
git diff --cached --check
git diff --cached --stat
git commit -m "Add independent Run2 T02 graph teacher and DE000 weight campaign"
git push origin main
git rev-parse HEAD
```

Use the pushed forty-character commit below. Oscar creates a detached clean
worktree; do not run a scientific worker from the dirty local development
checkout. All three phases must use the same exact commit and runtime.

## Oscar checkout and technical dry review

Run on an Oscar login node, after checking `checkquota`. HOME_GIB and
SCRATCH_GIB mean **unreserved available quota**, not filesystem free space.
The technical floors are 6 GiB HOME, 12 GiB scratch for the CPU benchmark,
and 16 GiB scratch for the miniature. Full needs are calculated from evidence
and may be substantially larger. Existing data/cache storage is additional.

```bash
read -r -p 'Pushed 40-character commit: ' COMMIT
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || exit 1
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification"
PROJECT="$BASE/source/HLT_Classification_run2_t02_${COMMIT:0:8}"
PARENT="$BASE/checkpoints/run2_extrafeatures_bb942c63_r1/full"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]] || exit 1
read -r -p 'Unreserved HOME GiB: ' HOME_GIB
read -r -p 'Unreserved scratch GiB: ' SCRATCH_GIB
bash "$PROJECT/scripts/queue_run2_t02.sh" "$COMMIT" benchmark r1 "$PARENT" "$HOME_GIB" "$SCRATCH_GIB"
```

The helper authenticates all old parent histories and their original and
whole-recovery submission journals. It checks the runtime and frozen
membership, creates a new immutable SPEC and executes `sbatch --test-only`
for every concrete request. It prints a REVIEW hash. No job is submitted.
The first parent authentication can take several minutes because it verifies
large historical payloads. Later workers recheck sealed metadata and hash
each payload they actually consume; they do not reread every unused old
optimizer checkpoint.

If the actual canonical repository on your account is elsewhere, set REPO to
that existing checkout; no raw paths should be invented or symlinked. Raw
data and the completed HLT cache are located from the authenticated parent.
Missing or purged parents stop registration; this workflow does not silently
rebuild them or choose different teachers.

The first registration at `2a42c4812db9356b3bfb5c0044b1e09e67f45c19`
stopped before SPEC publication or submission because the new reader
incorrectly expected a dictionary in the historical FIT `job` field. The
original workers saved a job-ID string. The repaired reader preserves all
historical artifacts and validates attempts in their submission journals.
Commit/push the reader repair and use its new commit in a fresh detached
worktree. Do not edit the old worktree or manually rewrite old reports.

## Submit the CPU benchmark

Inspect the dry review, then supply its exact hash:

```bash
ROOT="$BASE/checkpoints/run2_t02_${COMMIT:0:8}_r1/benchmark"
source "$PROJECT/sbatch/run2_campaign_environment.sh"
read -r -p 'Reviewed REVIEW hash: ' REVIEW
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_T02_TECHNICAL_V1
```

This submits one 12-CPU/64,000-MiB/48-hour source job per registered ROOT
file, then a CPU benchmark report. Workers use at most eight processes.
They select dense TRAIN/validation windows near the beginning/middle/end
and the largest ordinary PF multiplicity in each source. No test particles
reach the application. Reported source times use measured aggregate wall
rate; no assumed eightfold linear speedup. Full-source projections include
1.5 construction and 1.3 scheduling factors plus 20 minutes. RSS and bounded
full-block workspace gate source host memory. Benchmark shards are in a
separate phase cache and never become training release artifacts.

```bash
"$RUNTIME/bin/python" -I -B "$PROJECT/scripts/run2_t02.py" status --root "$ROOT"
cat "$ROOT/benchmark.json"
```

## Submit the real miniature

Use the same source and repeat dry review/submission for `mini`:

```bash
bash "$PROJECT/scripts/queue_run2_t02.sh" "$COMMIT" mini r1 "$PARENT" "$HOME_GIB" "$SCRATCH_GIB"
ROOT="$BASE/checkpoints/run2_t02_${COMMIT:0:8}_r1/mini"
read -r -p 'Reviewed miniature REVIEW hash: ' REVIEW
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_T02_TECHNICAL_V1
```

It uses frozen TRAIN 1,024/class and validation 128/class, original mini
12,288 equal-class exposures/epoch, batch 128, two epochs, unchanged broad,
same-class and semi-hard negative configuration. Base frozen targets retain
their full-TRAIN scale; they are not refit to the subset. The miniature is
technical evidence, not a small scientific result to rank against full fits.

After preparation/sealing, a synthetic full-cap GPU capacity probe exercises
128 jets with 149 internal tree nodes and native 90/60 HLT tokens. It changes
no training state. Genuine production workers then stop T02 after epoch one
and resume it in another job, export its frozen bank, stop/resume W1 in
separate jobs, complete all five weights, and replay standalone RAW/EMA
exports exactly. `miniature.json`, `capacity.json`, FITs, loss/gradient
diagnostics and `results.json` form the qualification evidence. No scientific
quality threshold can stop an otherwise valid fit.

## Qualification and full dry review

After the benchmark and miniature finish successfully:

```bash
BENCH="$BASE/checkpoints/run2_t02_${COMMIT:0:8}_r1/benchmark"
MINI="$BASE/checkpoints/run2_t02_${COMMIT:0:8}_r1/mini"
bash "$PROJECT/scripts/queue_run2_t02.sh" "$COMMIT" full r1 "$PARENT" \
    "$HOME_GIB" "$SCRATCH_GIB" "$BENCH" "$MINI"
```

This validates matching exact sources, runtime and parents; complete genuine
Oscar jobs; both independent epoch restarts; all six FITs and bank hashes;
RAW/EMA selection/replay; full-cap L40S memory; and measured source CPU
memory/times. Whole-fit GPU durations derive from measured training,
checkpointing, both validation readouts and export replay, with headroom.
Teacher bank export is projected separately from measured unique-TRAIN
export. Requests above 96 hours, source projections above 48 hours, unsafe
host/GPU memory or insufficient quota fail qualification. Slurm's own dry
review must also accept every allocation, including the requested walltime.
Passing a local CPU test never substitutes for these gates.

The helper prints required new HOME/scratch GiB, the concrete source-CPU
graph, one teacher GPU job, one bank GPU job, five serialized whole-fit GPU
jobs, and a CPU report. Each preparation source is independently resumable;
its normalized output is consolidated once and shared. Full students reuse
the old canonical HLT values without reconstructing any midpoint views.

## Full launch — explicit final step

Only after reviewing the qualified full plan and its quota requirements:

```bash
ROOT="$BASE/checkpoints/run2_t02_${COMMIT:0:8}_r1/full"
read -r -p 'Reviewed FULL REVIEW hash: ' REVIEW
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_T02_FULL_SCIENCE_V1
```

Use `status` for exact IDs and logs `TASK-JOBID.out` under ROOT.
Every source, epoch, checkpoint, prediction, bank and scheduler request has
an immutable hash and parent binding. gpu3105 is excluded after the reported
ECC failure. Results: `$ROOT/results.txt` and `results.json`; per-epoch
`TASK/epoch_XX.json` includes RAW/EMA recovery against matching historical
anchors, sampling, timing and applied loss coefficients. Selected validation
predictions and native weights remain available for subsequent analysis.

## Recovery

Do not relaunch a live or ambiguous attempt. Read `submit_N/ledger.json` and
`status`; inspect the exact failing log. Cancel only the exact still-pending
dependent IDs from that ledger if needed. A new attempt requires every
previously journalled job to be terminal and all complete ledgers to agree.

```bash
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02.py" dry-run \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" --attempt 2
# Review its new hash before executing:
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_t02.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" --attempt 2 \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_T02_FULL_SCIENCE_V1
```

For technical phases use the technical authorization token instead. Complete
shards, cache, frozen bank and fits are validated and reused; incomplete fits
resume the latest contiguous committed epoch with optimizer, BN, trimmer
counters and EMA state. No existing file is overwritten. An orphan payload
without its committed metadata or a submission request without a confirmed
job requires reconciliation; the software refuses to guess. Save the exact
log and request journal before repairing an infrastructure problem.

If code must change, commit it and start a new source-bound campaign phase;
the previous qualification does not authorize a modified worker. Existing
scientific artifacts remain read-only. There is no automatic continuation
across changed source or modified objectives.

## Local development entry points

`run2_t02/data.py` owns PF-only leaves, C/A shards, moment reduction,
normalization and exact joins to old HLT caches. `models.py` owns isolated
initialization and removable projection. `banks.py` owns frozen export and
standardization. `training.py` owns objectives, epoch restart, diagnostics
and stripped exports. `parents.py` authenticates old evidence; `oscar.py`
owns source/runtime/Slurm gates and resource qualification. The CLI and
Slurm scripts contain no scientific model logic.

Local tests use installed Weaver 0.5.3. A real TRAIN-only adapter probe can
run with the two development ROOT files plus frozen membership metadata:

```powershell
python -B scripts/run2_t02.py local-probe --metadata artifacts/run2_campaign_real_probe --raw artifacts/datasets/run2_extrafeatures_20261214_dev_v1/raw --output artifacts/run2_t02_real_probe_v1.json
python -B -m pytest -q tests/test_run2_t02.py
```

The probe validates source hashes and frozen TRAIN roles, compares capped PF
four-vectors to the native adapter before lost-track merging, and compares
all C/A nodes/edges exactly. Its record explicitly denies production
qualification. Local CPU tests and the probe access no final-test particles
and submit no jobs.
