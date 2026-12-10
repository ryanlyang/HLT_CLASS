# Original six-teacher + Multi3/contrastive final test

This evaluates the original naturally sampled eleven-class ensemble on the
registered **1,500,000 final-test jets**. The earlier 38.86% AUC recovery was on
500,000 validation jets. No final-test result is available from this implementation
until the Oscar jobs finish.

The fixed comparison is M0HLT epoch 14, OFFLINE epoch 14, Multi3+C epoch 17,
six-teacher epoch 17, and their 50/50 logit ensemble. No retraining is needed.
See the [plan](plans/LUKA_FULLSTAT_ENSEMBLE_TEST_PLAN.md) and
[contract](contracts/LUKA_FULLSTAT_ENSEMBLE_TEST.md).

## Commit locally

The current worktree contains unrelated work. Stage these task files only; review
the staged diff before committing. Use `git add -p` to include only this task's
new entry in shared `docs/HANDOFF.md` and `docs/LEGACY_SOURCE_MAP.md` if desired.
Do not use `git add .`.

```powershell
git add -- src/hlt_classification/luka_fullstat_ensemble_test scripts/luka_fullstat_ensemble_test.py scripts/launch_luka_fullstat_ensemble_test.sh sbatch/run_luka_fullstat_ensemble_test.sh tests/test_luka_fullstat_ensemble_test.py docs/plans/LUKA_FULLSTAT_ENSEMBLE_TEST_PLAN.md docs/contracts/LUKA_FULLSTAT_ENSEMBLE_TEST.md docs/LUKA_FULLSTAT_ENSEMBLE_TEST_RUNBOOK.md
git diff --cached --stat
git commit -m "Bind ensemble evaluation to authenticated restored FullStat raw files"
git push origin main
git rev-parse HEAD
```

## Launch on Oscar

The existing persistent environment defaults to
`/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1`.
Its name does not change this evaluation's original dataset or model weights.
It must contain the original Weaver sources and working dependencies. Set
`LUKA_OSCAR_ENV` before this block to use another provisioned environment.
Avoid the old partially purged scratch runtime. The launcher does not modify
environments or datasets.

The following block needs the pushed 40-character commit and at least 8 GiB of
available HOME space after accounting for other jobs. It creates a new detached
source checkout and output directory. It reads the exact historical references
from the completed six-teacher specification. The preserved HOME admission
records authenticate preparation even if the old scratch cache manifest has
been purged. A present manifest must still pass validation; neither missing
training caches nor their targets are rebuilt.

The original 16 ROOT files have now been restored to scratch. The block below
passes that container explicitly. Registration rechecks every file's original
size and SHA256 before locking the new location. Historical specifications and
the failed launch logs stay intact. No old HOME dataset path needs recreating.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="${BASE}/source/HLT_Classification_balanced_ff22b20f"
SIX="${BASE}/checkpoints/luka_fullstat_six_teacher_memory_2fb09f38_r1/campaign_spec.json"
RUNTIME="${LUKA_OSCAR_ENV:-${BASE}/environments/new_balanced_oscar_v1}"
RAW=/oscar/scratch/rlyang/hlt_classification/datasets/luka_fullsim_fullstat_20261015_restore_v1
test -d "${RAW}/raw"
checkquota
read -r -p 'Pushed 40-character ensemble-test commit: ' COMMIT </dev/tty
read -r -p 'Available HOME GiB (minimum 8): ' QUOTA </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ ]]
(( QUOTA >= 8 ))
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="${BASE}/source/HLT_Classification_ensemble_test_${COMMIT:0:8}"
ROOT="${BASE}/checkpoints/luka_fullstat_ensemble_test_${COMMIT:0:8}_r1"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
bash "$PROJECT/scripts/launch_luka_fullstat_ensemble_test.sh" \
    "$COMMIT" "$ROOT" "$SIX" "$RUNTIME" "$QUOTA" \
    --authorize AUTHORIZE_FULLSTAT_ENSEMBLE_FINAL_TEST_V1 --raw-container "$RAW"
BASH
```

After **DETACHED** and the log path appear, you may disconnect. Ctrl-C closes
only the displayed tail. Submission is confirmed by two `SUBMITTED` messages
and `LAUNCHER_EXIT=0`; DETACHED alone does not mean the jobs were accepted.

The first job (`lukafset_infer`) authenticates raw bytes and reproduces saved
validation predictions before any test particle decoding. It exports four native
models and the ensemble in resumable chunks. The second (`lukafset_report`) waits
with `afterok`, requests no GPU, and calculates uncertainties. Resource requests
are 48 and 24 hour ceilings respectively, not runtime estimates. There is no
separate preflight job.

```bash
squeue --me -o '%.18i %.45j %.2t %.10M %R'
```

## Read results

Set `COMMIT8` to your launch commit's first eight characters:

```bash
COMMIT8=REPLACE_WITH_YOUR_COMMIT8
ROOT=/oscar/home/rlyang/hlt_classification/checkpoints/luka_fullstat_ensemble_test_${COMMIT8}_r1
tail -n 60 -f "${ROOT}.launch/launcher.log"
```

For the final tables, once the dependent reporting job has completed:

```bash
cat "${ROOT}/results.txt"
```

Download `results.csv` and `report.json` for analysis. They contain global AUC,
accuracy, cross entropy, R50/R30, the component models, HLT and OFFLINE anchors,
linear recovery, signal/QCD/passing counts, and uncertainty estimates. Rejection
tables also cover 200--3000 GeV in seven 400 GeV bins. Both signal and QCD are
restricted to each offline-pT bin and each model's threshold is recomputed there.

Rejection and recovery use 2,000 paired bootstrap draws with 68% and 95% intervals;
global AUC/accuracy use paired influence-function intervals. The report explicitly
compares X_cc recovery in 1800--2200 against 1400--1800 and 2200--2600. No ratio is
clipped to 0--100%. A tiny/uncertain anchor gap can make recovery unresolved even
when the individual rejections are measured. Zero QCD passing is censored.

These estimate finite **jet-sample** uncertainty for fixed models, conditional
on observed class/bin counts. Event independence and prior-trial disjointness
were not verified by the old data contract. There is no matched repeated-seed
estimate; the two different student strategies are not two seeds of one method.

The requested two new seeds per student are a separate training campaign. The
restored raw data removes one prerequisite, but the archived embedding banks
still need checksum verification and the missing HLT TRAIN/validation cache
needs reconstruction. Those caches are unnecessary for this final-test evaluator.
Keep the restored raw files and archived targets until both workflows finish.

## If a job fails

For the first `8f714096_r1` launch, the observed error was a missing scratch
`cache_manifest.json` during preparation, before locks or jobs were created.
The second `4db55e4a_r1` launch reached the preserved HOME gate ledger, then
failed because the reader incorrectly expected schema version 1. Historical
gate and model-owner ledgers use `HCWDL_SUBMISSION_LEDGER/v2`, schema version 2.
Both readers now use the original ledger validator, retaining hash, exact-job
and campaign checks. Neither failure reached test particles or job submission.

The patches add checked use of preserved HOME admission records and the correct
historical ledger validator. Commit and push
the patched package, tests, plan, contract and this runbook using the local block
above, then use the normal Oscar launch block with the **new commit hash**.
Keep the old `.launch` directory and log. Do not use `resume` for this failure:
there is no registered evaluation or submitted job to resume. Before launching
the new commit, confirm that both failed attempts still have no evaluation root:

```bash
bash <<'BASH'
set -euo pipefail
for OLD in 8f714096 4db55e4a; do
    FAILED=/oscar/home/rlyang/hlt_classification/checkpoints/luka_fullstat_ensemble_test_${OLD}_r1
    [[ ! -e "$FAILED" && ! -L "$FAILED" ]] || {
        echo "STOP: the old attempt has evaluation records: $FAILED"
        exit 1
    }
done
BASH
```

The following instructions apply to failures **after** successful registration
and submission.

Keep its log, locks and all shards. Do not launch a fresh evaluation or remove
claims to get around an error. A pure reporting failure can reuse the entire
prediction export. An interrupted inference can reuse completed authenticated
shards under the same locks. An ambiguous submission (intent with no complete
ledger) requires inspecting scheduler accounting before any action.

After inspecting the failure and confirming **all** previously submitted IDs
are terminal, use explicit resume. A dependent job still pending after a failed
inference must first be cancelled by its exact ID from this evaluation's ledger.
Resume does not alter models, protocol or resources and refuses an already
published final report.

```bash
PROJECT=/oscar/home/rlyang/hlt_classification/source/HLT_Classification_ensemble_test_${COMMIT8}
RUNTIME="$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime"])' "$ROOT/execution_lock.json")"
unset PYTHONHOME LD_PRELOAD
export CONDA_PREFIX="$RUNTIME" LD_LIBRARY_PATH="$RUNTIME/lib" PYTHONPATH="$PROJECT/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
nohup "$RUNTIME/bin/python" -u -B -s "$PROJECT/scripts/luka_fullstat_ensemble_test.py" resume \
    --root "$ROOT" --authorize AUTHORIZE_FULLSTAT_ENSEMBLE_FINAL_TEST_V1 \
    >"${ROOT}.launch/resume.log" 2>&1 </dev/null &
tail -n 60 -f "${ROOT}.launch/resume.log"
```

## Code and local checks

`contracts.py` freezes semantics. `registration.py` authenticates historical
artifacts without opening discarded TRAIN banks; `preparation.py` verifies the
preserved admission graph and optional scratch metadata. `inference.py` implements the
separate gated test reader and validation-only parity check. `statistics.py`
implements paired intervals; `reporting.py` publishes deterministic resumable
tables. `submission.py` owns the two-job journal and retry checks. The CLI and
shell scripts are orchestration only.

Focused tests include real synthetic ROOT endpoints, role access denial before
I/O, installed-Weaver native prediction parity, checkpoint/receipt authentication,
literal bootstrap resampling with ties, AUC finite-difference influences,
censoring and nonpositive gaps, paired covariance, immutable report restart and
exact scheduler dependencies. Missing-cache tests cover the preserved-record
route, corruption and mismatched population rejection, no ROOT reads or cache
recreation, and worker reauthentication. Historical ledgers use the production
v2 builder in both admission and all four model-registration fixtures; checks
reject wrong contracts/schemas, hashes, IDs, jobs/commands, campaign bindings and
recovery lineage. Local test data are synthetic, not research test jets.
The focused installed-Weaver 0.5.3 suite passed 44 tests after the ledger repair.
Real Oscar acceptance is still an execution step.
