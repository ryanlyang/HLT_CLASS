# Run2 dense CPU preparation benchmark

Miniature10644348 at source1c5b3dd5873dd6752b3093a8729966195c504db2
completed all five fits, RAW/EMA selections, exports and result tables. It
stopped afterward at the24-hour full CPU-preparation projection gate. Its cache
and all fitted models remain valid evidence; this workflow preserves them.

The original sparse preparation measured1,175.04summed builder seconds for
6,912ordinary jets. Scaling that average to5,507,526ordinary jets at four
workers predicts97.71hours before output I/O,127.35hours with scheduling margin.
The miniature selects sparse rows across the source and often invokes the
builder with only a few jets. Full preparation already batches up to128jets;
its per-jet cost needs a direct measurement before choosing a resource change.

## Completed four-worker measurement and next comparison

Oscar job10645941 completed in15m36s. Its console report covered all30sources
and101,897ordinary jets, with median builder batch128 and89.7%of sampled rows
in full128-jet batches. It projects18.89hours of preparation,24.89hours with
scheduling margin. That is below the old sparse estimate but still above the
existing24-hour allocation. These are extrapolations, not full preparation time.

The next comparison uses the same frozen window plan with **eight workers,
12reserved CPUs and64000MiB RAM**, selected by `--workers 8`. It measures actual
concurrency effects; it does not divide the old four-worker timings by two and
claim a measured speedup. The original four-worker configuration stays available
as the default. Full preparation and its qualification gate are unchanged until
the new measurement is reviewed.

## What the benchmark does

The new `preparation_probe.py` calls the existing, unchanged production
`data._source_task` and `_block`. It selects up to two deterministic1024-raw-row
windows per populated class in each of the30source files, preferring windows
with at least256ordinary jets. All ordinary TRAIN/validation rows inside each
selected window are included. Classes/roles are taken from authenticated frozen
membership; there is no pT cut, class resampling, new split, model inference or
fit. Final-test logical particle rows remain excluded before native builders.
Raw whole-file hashes may read physical bytes, as in ordinary preparation.

The probe records actual128-sized/tail builder batches, class/source coverage,
native packed payloads and per-shard builder times. Its estimate uses the worst
observed shard rate within each source, weighted by that source's full ordinary
row count. Packed bytes are extrapolated by source/class. It preserves the
original fixed-cost floor,1.5x builder margin, registered worker count,50MiB/s raw/output
I/O allowances and1.3x scheduling margin plus1200seconds. Results also flag
whether the selected workload actually has representative full-sized batches.
Per-source and final reports record CPU model, node, declared CPU allocation,
process affinity and the monotonic per-worker wall clock, including on retries
that retain measurements from an earlier node.

This is technical timing evidence, **not a full qualification or training
release**. A projected over-budget result is still reported successfully for
review. The original resource gate is not changed. Review the measured workload,
CPU timing, GPU/RAM/storage estimates and execution plan before full registration.

The registrar authenticates the original miniature's source/runtime, completed
RAW/EMA FIT payloads/results, independent restart and terminal bound Slurm jobs.
It requires the production preparation, training, EMA, reporting and original
execution implementations to be unchanged. New probe artifacts are separate
from every existing model/cache. They use versioned `PREP_PROBE_*` envelopes
under the Run2 campaign prefix with explicit parent hashes and atomic publication.

## Publish the scaling changes

In local PowerShell:

```powershell
git add -- src/hlt_classification/run2_campaign/preparation_probe.py src/hlt_classification/run2_campaign/preparation_probe_oscar.py
git add -- scripts/probe_run2_preparation.py scripts/queue_run2_preparation_probe.sh sbatch/run_run2_preparation_probe.sh
git add -- tests/test_run2_preparation_probe.py tests/test_run2_preparation_probe_oscar.py
git add -- docs/RUN2_PREPARATION_PROBE_OSCAR_RUNBOOK.md docs/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_RUNBOOK.md docs/plans/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md docs/contracts/RUN2_EXTRA_FEATURES_CAMPAIGN.md
git diff --cached --stat
git diff --cached --check
git commit -m "Benchmark eight-worker Run2 preparation with bound CPU resources"
git push origin main
git rev-parse HEAD
```

Inspect existing staged work first. README/HANDOFF/LEGACY_SOURCE_MAP can contain
unrelated edits; stage their relevant hunks separately when documenting the
release. Do not use a broad `git add .`.

## Review and queue on Oscar

With `--workers 8`, one CPU job requests12CPUs,64000MiB,four hours on batch,
using eight workers and the registered `new_balanced_oscar_v1` runtime.
The default `--workers 4` requests six CPUs and32000MiB. Neither requests a GPU. Allow
at least1GiB unreserved HOME; scratch is bounded from the exact registered
sample count and worst capped packed sizes, with atomic-publication headroom.
Supply actual available quota headroom, not filesystem-wide free disk.

```bash
COMMIT=PASTE_NEW_PUSHED_PROBE_COMMIT
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification"
PROJECT="$BASE/source/HLT_Classification_run2_${COMMIT:0:8}"
checkquota
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
HOME_GIB=YOUR_UNRESERVED_HOME_GIB
SCRATCH_GIB=YOUR_AVAILABLE_SCRATCH_GIB
bash "$PROJECT/scripts/queue_run2_preparation_probe.sh" \
    "$COMMIT" r1 "$HOME_GIB" "$SCRATCH_GIB" --workers 8
```

Review the printed CPU request and repeat with its exact PLAN hash:

```bash
bash "$PROJECT/scripts/queue_run2_preparation_probe.sh" \
    "$COMMIT" r1 "$HOME_GIB" "$SCRATCH_GIB" --workers 8 \
    --execute PASTE_REVIEWED_PLAN_HASH
```

After `QUEUED` appears, Slurm owns the job and disconnecting is safe. Watch:

```bash
ROOT="$BASE/reports/run2_preparation_probe_${COMMIT:0:8}_r1"
tail -n 60 -F "$ROOT"/probe_a1-*.out
cat "$ROOT/results.txt"
```

`probe_spec.json` freezes the source/class window plan, original miniature
binding and quota bound. `sources/*.json` holds immutable timing/payload evidence;
`report.json`/`results.txt` give the new estimate and workload description. Packed
probe artifacts live under scratch `caches/run2_preparation_probe_<commit8>_r1`.
No training POPULATION or QUALIFICATION artifact is published.

If interrupted, inspect the exact log and `submit_1/job.json`. Review a terminal
retry with `--attempt 2`, then execute its new PLAN. Completed source reports
and packed shards are authenticated and reused with their original builder
timings. Running jobs, ambiguous submission journals, corrupt artifacts and
changed source/plans refuse a blind retry. Do not edit the old miniature or
delete its cache; its fitted models are not rerun by this workflow.

Include `--workers 8` on review, execute and retry commands for that profile.
Worker count is part of the immutable SPEC; changing it within an existing run
is rejected. To compare both counts at the same commit, use separate run IDs.
The published355633f5four-worker study remains under its original source/root.
