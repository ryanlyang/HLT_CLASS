# Run 2 extra-feature five-model Oscar runbook

For the completed1c5b3dd5 miniature and successful eight-worker benchmark10648440,
use the [dense execution recovery runbook](RUN2_DENSE_EXECUTION_RECOVERY_OSCAR_RUNBOOK.md).
It preserves the completed fits and requires a short new GPU replay/qualification
before full release. The original miniature workflow below remains available for
fresh independent qualification; do not rerun the old failed job blindly.

The [scientific plan](plans/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md) and
[contracts](contracts/RUN2_EXTRA_FEATURES_CAMPAIGN.md) define this campaign.
It uses the completed frozen membership:4,507,526 unique TRAIN jets,1M natural
validation and2M sealed test. Each epoch has4,507,392 balanced replacement draws,
751,232 per class, with full128-example batches. The134-exposure rounding does
not remove any candidate TRAIN jet. All fits start fresh at seed12345,20epochs,
B128,peakLR3e-4.

Fit order is M0HLT -> OFFLINE -> CONCAT -> DE050 -> DE000. The first three are
CE-only controls/teachers. DE050 predicts OFFLINE/CONCAT/M0HLT embeddings/logits;
DE000 predicts OFFLINE/CONCAT/DE050 and adds Offline contrastive matching0.3.
Each teacher embedding has weight10/3, each auxiliary logit head1/3 at T2.
CE remains1 on the native prediction head. Additional field reconstruction and
subclasses are absent. All deployable DE000 inputs are HLT-only.

All five models also save a separate EMA readout at decay0.999. It updates
after each optimizer step and is evaluated every epoch alongside RAW. Training,
RAW selection and teacher targets keep their original behavior. Best EMA
selection is independent, and EMA recovery uses matching EMA HLT/Offline anchors.

## Source publication

Use a dedicated commit containing the implementation and its dependencies.
This repository may also contain unrelated work: never `git add .`, reset or
clean it to prepare this release. Review the exact paths before staging.

```powershell
git add -- src/hlt_classification/run2_campaign src/hlt_classification/run2_inputs
git add -- scripts/run2_campaign.py scripts/probe_run2_campaign.py
git add -- scripts/queue_run2_campaign.sh scripts/launch_run2_campaign.sh
git add -- sbatch/run_run2_campaign.sh sbatch/run2_campaign_environment.sh
git add -- tests/test_run2_campaign_views.py tests/test_run2_campaign_data.py
git add -- tests/test_run2_campaign_training.py tests/test_run2_campaign_oscar.py
git add -- tests/test_run2_campaign_prepared_reuse.py tests/test_run2_campaign_ema.py
git add -- tests/test_run2_inputs.py tests/test_run2_membership.py
git add -- tests/test_run2_full_audit.py tests/test_run2_extra_features.py
git add -- scripts/audit_run2_dataset.py scripts/audit_run2_extra_features_inputs.py
git add -- scripts/stage_run2_dataset_audit.py scripts/inspect_run2_extra_features.py
git add -- scripts/freeze_run2_membership.py scripts/stage_run2_membership.py
git add -- src/hlt_classification/operations/run2_extra_features.py
git add -- docs/plans/RUN2_EXTRA_FEATURES_ADAPTATION_PLAN.md docs/plans/RUN2_SIXCLASS_MEMBERSHIP_PLAN.md
git add -- docs/contracts/RUN2_EXTRA_FEATURES_INPUTS.md docs/contracts/RUN2_SIXCLASS_MEMBERSHIP.md
git add -- docs/RUN2_*.md
git add -- docs/plans/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md
git add -- docs/contracts/RUN2_EXTRA_FEATURES_CAMPAIGN.md
git add -- docs/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_RUNBOOK.md
git diff --cached --stat
git diff --cached --check
```

The original input/membership audit files are dependencies, although they were
created before this campaign; the explicit list includes their tooling/tests.
The older audit regression suite also needs its frozen local reference artifacts,
as documented in those tests. The new four-file campaign suite uses synthetic
ROOTs and installed Weaver and does not need the original large dataset.
README/HANDOFF/LEGACY_SOURCE_MAP may contain
unrelated changes; review their hunks separately before staging documentation.

After review, commit and push to origin/main with the usual project process.
Use the exact40-character pushed commit below. The launcher creates a separate
detached clean worktree on Oscar and preserves the canonical checkout and old
studies. Source guards require the clean worktree, pushed ancestry and all
required campaign files; a dirty local checkout cannot run a production worker.

## Queue the genuine miniature first

On Oscar, substitute the pushed commit and actual unreserved quota headroom.
`HOME_GIB`/`SCRATCH_GIB` refer to your user quota allowance, not filesystem-wide
free disk. Check `checkquota` before choosing them. Miniature needs at least2GiB
HOME and4GiB scratch beyond existing source data. The full requirement will be
measured from the miniature; no fixed guessed full scratch allowance is used.

```bash
COMMIT=PASTE_THE_PUSHED_40_CHARACTER_COMMIT
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification"
PROJECT="$BASE/source/HLT_Classification_run2_${COMMIT:0:8}"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
HOME_GIB=YOUR_UNRESERVED_HOME_GIB
SCRATCH_GIB=YOUR_AVAILABLE_SCRATCH_GIB
bash "$PROJECT/scripts/queue_run2_campaign.sh" \
    "$COMMIT" mini r1 "$HOME_GIB" "$SCRATCH_GIB"
```

This authenticates membership and source, registers the miniature, runs
`sbatch --test-only` for its two jobs and prints an immutable PLAN hash. It
does not submit. Review the printed requests, then use that exact hash:

```bash
bash "$PROJECT/scripts/queue_run2_campaign.sh" \
    "$COMMIT" mini r1 "$HOME_GIB" "$SCRATCH_GIB" \
    --execute PASTE_THE_REVIEWED_PLAN_HASH
```

Slurm owns the two jobs after submission; disconnecting is safe. Logs and
ledgers are in
`$BASE/checkpoints/run2_extrafeatures_${COMMIT:0:8}_r1/mini`.
Preparation is CPU-only (6CPUs,32000MiB,24h;four bounded worker processes).
The miniature requests one L40S,6CPUs,64000MiB,8h. It selects1024TRAIN and128
validation identities per class across the entire frozen source. Every class
has the full required distinct contrastive negative pool. It runs two epochs
at12288balanced exposures per epoch with the full architecture and losses.

A separate Python/CUDA process commits M0HLT epoch1 and exits. The main worker
resumes its optimizer/trimmer state, completes all five fits, replays each
selected standalone native model and verifies target/prediction joins. It then
projects full5-epoch chunk timing, host/GPU memory and storage, including the
large full-size teacher banks. Quality metrics never gate acceptance. Missing
or inconsistent technical evidence stops full registration.

Inspect completion and the resource proof:

```bash
MINI="$BASE/checkpoints/run2_extrafeatures_${COMMIT:0:8}_r1/mini"
cat "$MINI/results.txt"
cat "$MINI/results_ema.txt"
cat "$MINI/qualification.json"
squeue --me -o '%.18i %.35j %.2t %.10M %R'
```

## Queue full training after qualification

Update the quota numbers using the miniature's `required_home_gib` and
`required_scratch_gib`; full HOME minimum is8GiB and its measured requirement
includes the extra EMA states and predictions. The scratch estimate includes
25% packed-cache margin, all four teacher banks and10GiB publication headroom.
Scientific registration reauthenticates the completed mini job/source/runtime,
not only the existence of qualification.json.

```bash
bash "$PROJECT/scripts/queue_run2_campaign.sh" \
    "$COMMIT" full r1 "$HOME_GIB" "$SCRATCH_GIB"
```

Review its PLAN, then repeat with `--execute <PLAN_HASH>`. Full registration is
blocked until the genuine matching miniature passes. The full DAG is one CPU
preparation job followed by20serialized GPU jobs:five models with four5-epoch
chunks each. GPU chunks request one L40S,6CPUs,192000MiB and24h. Only the final
chunk selects/exports the model; all chunks share one20-epoch schedule.
The actual full packed footprint is checked again before each fit.

Packed input views and outgoing TRAIN banks live under scratch
`$SCRATCH/caches/run2_extrafeatures_${COMMIT:0:8}_r1/full` (here the scratch base
is `/oscar/scratch/rlyang/hlt_classification`, not a quota number). Model states,
epoch metadata, selected predictions and reports remain in HOME. Keep those
scratch caches/banks while the campaign or any continuation still depends on
them. No input source or historical checkpoint is deleted or overwritten.

## Results and recovery

```bash
ROOT="$BASE/checkpoints/run2_extrafeatures_${COMMIT:0:8}_r1/full"
cat "$ROOT/results.txt"
cat "$ROOT/results_ema.txt"
E="$BASE/environments/new_balanced_oscar_v1"
PYTHONNOUSERSITE=1 LD_LIBRARY_PATH="$E/lib" "$E/bin/python" -I -B \
    "$PROJECT/scripts/run2_campaign.py" results "$ROOT" --epochs --readout both
```

The fast command reads saved epoch metadata only and requires no GPU. After
all fits finish, results include accuracy,AUC,CE,Brier,ECE,per-class accuracy/AUC,
R50/R30 and matched-anchor recovery. Validation is the same1M natural jets for
all models. It is development validation, not a final-test result. Test inference
remains sealed and event independence remains unverified.

Use `--readout raw` or `--readout ema` to display one track. Omitting it displays
both. Each model directory contains the independent best `selected_ema.pt` and
`validation_ema.npz`; every `epoch_XX.pt` includes that epoch's full EMA state
and update count for exact continuation. EMA epoch metrics are in the nested
hashed `ema` record in each epoch JSON, and the best EMA selection is recorded
in `training_report.json` under `ema`. `results_ema.json` and `results_ema.txt`
give the separate matched-anchor comparison, including R50/R30.

EMA weight updates use batched tensor operations and no second backward pass.
The second validation pass and extra checkpoint storage add real cost; those
costs, both standalone replays and peak memory are measured in the genuine
miniature before full registration. No EMA teacher-bank export is added.

## Restart a failed execution

### Completed fits followed by CPU preparation budget failure

Miniature10644348 at1c5b3dd5 finished all five RAW/EMA fits and both result
tables, then stopped in resource projection at
`Review measured full CPU preparation time before release`. Its sparse estimate
is127.35hours with margin. Do not rerun the fits or bypass the guard. Use the
separate [dense CPU preparation benchmark](RUN2_PREPARATION_PROBE_OSCAR_RUNBOOK.md)
to measure normal production batch sizes and review the actual execution budget.
It preserves the fitted models and does not grant full qualification.

### First miniature: open-file-limit recovery

Job10643143 completed CPU preparation, but miniature10643144 hit
`OSError: [Errno 24] Too many open files` before its first epoch. The loader
repair closes NPY files as it reads them. Use a new pushed repair commit and
the following cache-preserving recovery; the old checkout must stay unchanged.
Do not retry40445352 or edit that source tree in place.

Publish these exact repair paths after reviewing the diff:

```powershell
git add -- src/hlt_classification/run2_campaign/data.py src/hlt_classification/run2_campaign/oscar.py src/hlt_classification/run2_campaign/prepared_reuse.py
git add -- src/hlt_classification/run2_campaign/ema.py src/hlt_classification/run2_campaign/training.py src/hlt_classification/run2_campaign/reporting.py src/hlt_classification/run2_campaign/probe.py
git add -- scripts/run2_campaign.py scripts/queue_run2_campaign.sh scripts/launch_run2_campaign.sh
git add -- tests/test_run2_campaign_data.py tests/test_run2_campaign_prepared_reuse.py
git add -- tests/test_run2_campaign_training.py tests/test_run2_campaign_ema.py
git add -- docs/contracts/RUN2_EXTRA_FEATURES_CAMPAIGN.md docs/plans/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md docs/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_RUNBOOK.md
git diff --cached --stat
git diff --cached --check
git commit -m "Repair Run2 cache loading and save independent native EMA results"
git push origin main
git rev-parse HEAD
```

README/HANDOFF/LEGACY_SOURCE_MAP may contain unrelated edits: review and stage
only their relevant documentation hunks separately. Inspect any pre-existing
staged work before committing.

On Oscar, set `COMMIT` to that new40-character pushed commit and quota numbers
to actual available allowance (minimum2GiB HOME/4GiB scratch for the miniature):

```bash
COMMIT=PASTE_NEW_PUSHED_REPAIR_COMMIT
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification"
OLD="$BASE/checkpoints/run2_extrafeatures_40445352_r1/mini"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="$BASE/source/HLT_Classification_run2_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
HOME_GIB=YOUR_AVAILABLE_HOME_GIB
SCRATCH_GIB=YOUR_AVAILABLE_SCRATCH_GIB
bash "$PROJECT/scripts/queue_run2_campaign.sh" \
    "$COMMIT" mini r1 "$HOME_GIB" "$SCRATCH_GIB" --reuse-prepared "$OLD"
```

Review the requests and printed PLAN digest, then:

```bash
bash "$PROJECT/scripts/queue_run2_campaign.sh" \
    "$COMMIT" mini r1 "$HOME_GIB" "$SCRATCH_GIB" --reuse-prepared "$OLD" \
    --execute PASTE_REVIEWED_PLAN_HASH
```

This queues a CPU cache-authentication/link job followed by the genuine GPU
miniature. It does not repeat the16-minute ROOT preparation or reuse any model
fit. Old cache and source paths must remain available. All scientific settings
and full-training gates stay in place; the new miniature includes the requested
EMA observations for all five fits. Once the new miniature qualifies, use
the normal full review/execute commands for the **new** commit without
`--reuse-prepared`.

### Same-source retries

Keep the original source, root and recipe unchanged. Inspect the exact task's
log and `submit_<N>/ledger.json`, plus Slurm accounting. If dependent jobs remain
pending, cancel only their exact registered IDs. A new attempt refuses to run
while any older registered job is still pending/running. Never cancel by broad
name or delete/recreate a study to get around its journal.

Repeat the same phase command with `--attempt 2` to review recovery. Completed
cache shards, five-epoch boundaries and model exports are authenticated and
omitted. An interrupted chunk resumes at its last committed epoch. Review the
new PLAN and execute with its new digest. Ambiguous `sbatch` submission without
a complete ledger requires exact-job reconciliation, not blind relaunch.

## Local technical checks

The development machine has the original two authenticated ROOT payloads.
`scripts/probe_run2_campaign.py --fetch` makes one read-only Oscar connection to
download their frozen row-membership metadata. `--device cuda` then uses only
those real TRAIN rows for forward/gradient checks, with no optimizer updates.
It checks all five models and exact direct-versus-packed native logits.
This is local mechanics evidence; it does not grant Oscar qualification.

Focused tests use the actual installed-Weaver reference configured in the
repository test environment:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m pytest -q -p no:cacheprovider `
  tests/test_run2_campaign_views.py tests/test_run2_campaign_data.py `
  tests/test_run2_campaign_training.py tests/test_run2_campaign_oscar.py
```

Input/membership regression tests are separately recorded in the validation
handoff. Full publication and genuine site qualification are execution steps;
do not describe local success as completed Oscar training.
