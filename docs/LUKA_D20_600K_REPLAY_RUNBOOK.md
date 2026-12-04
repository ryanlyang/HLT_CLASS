# Controlled600k D20 replay on Hydra

Two original student seeds10/11, each with its own frozen U100 EMA05 bank.
No new teachers, crossed banks, full-wide split, or third initialization seed.
All26 scientific fits are fresh from the original canonical starts. Each uses
one whole20-epoch four-GTX1080Ti job, with no five-epoch segmentation.

| Comparison | Fits across both seeds |
| --- | ---: |
| Original D20 encoder ON/OFF, prepared decoder retained | 4 |
| Exact repeats of those ON/OFF executions, same RNG seeds | 4 |
| Embedding0, encoder ON/OFF | 4 |
| Embedding2.5, encoder ON/OFF | 4 |
| Lower LR1e-4, encoder ON/OFF | 4 |
| Earlier encoder reconstruction, delay0/cosine ramp3 | 2 |
| Stronger encoder reconstruction, max1.0 and decoder still.3 | 2 |
| Within-class/pT TRAIN-target derangement | 2 |

The original recipe is600k TRAIN/150k natural validation,600–2600GeV,120-cell
balanced replacement draws, B128 including final64,20epochs, peak3e-4 and
floor1.5e-5. Only the explicitly labelled LR1 block scales LR by one third.
These exact-replay settings are an explicit exception to the later general
lower-LR preference. ON/OFF changes only reconstruction gradients into the
encoder; OFF still trains and optimizes its decoder. No checkpoint warm start.

RAW is this study's primary comparison. RAW_BN/EMA05/EMA10 remain independent
streams with the original TRAIN-only calibration. Historical EMA05 remains
the old study's primary. All inference is HLT-only; final test remains sealed.

Commit and push only the isolated patch in local PowerShell:

```powershell
& {
    Set-Location 'C:\Users\22rya\ComputerScience\CERN\HLT_Classification'
    function Invoke-ReplayGit {
        & git @args
        if ($LASTEXITCODE -ne 0) { throw "git failed: $args" }
    }
    git diff --cached --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Preserve and review existing staged work first' }
    Invoke-ReplayGit apply --cached --check --whitespace=error tmp/d20_600k_replay_queue.patch
    Invoke-ReplayGit apply --cached --whitespace=error tmp/d20_600k_replay_queue.patch
    Invoke-ReplayGit diff --cached --stat
    Invoke-ReplayGit commit -m 'Add controlled two-seed26-fit600k D20 replay study'
    Invoke-ReplayGit push origin main
}
```

Run once in an authenticated Hydra terminal:

```bash
bash <<'BASH'
set -euo pipefail
BASE=/cs/home/rlyang/hlt_u100_pairs
REPO="$BASE/code_65952ed3"
git -C "$REPO" fetch origin main
COMMIT="$(git -C "$REPO" rev-parse origin/main)"
git -C "$REPO" cat-file -e "$COMMIT:scripts/launch_luka_d20_replay_hydra.sh"
PROJECT="$BASE/code_d20_replay600k_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
AVAILABLE=$(/usr/bin/python3 -I -B -c \
  'import shutil,sys; print(shutil.disk_usage(sys.argv[1]).free//2**30)' "$BASE")
bash "$PROJECT/scripts/launch_luka_d20_replay_hydra.sh" "$COMMIT" "$AVAILABLE"
BASH
```

The detached launcher verifies exact source/runtime/backend, original metadata,
canonical starts, both teacher-bank bindings and the qualified normalizer.
It reviews the actual scripts/resources for the whole prospective campaign,
then submits prepare/accept/release. `LAUNCHER_EXIT=0` confirms bootstrap
submission; it does not establish real-GPU acceptance or science completion.
You may stop the tail with Ctrl+C and disconnect after bootstrap confirmation.

Prepare is CPU-only:4CPUs/64000MiB/2hours. It authenticates scalar membership,
copies small starts/row metadata and decodes a small real TRAIN/validation
acceptance subset, including largest TRAIN supports and every class/pT cell.
Validation has no reconstruction targets. The acceptance job requests4GTX1080Ti,
12CPUs/96000MiB/1hour, checks real graph/full-support/partial-batch/readout and
ON/OFF RNG equivalence, then measures each method against the actual original
full150k validation/input timing. No full600k particle rebuild is needed for
this separate acceptance stage. Requested times are limits, not measured ETAs.

Release requires actual COMPLETED/0:0 acceptance and authenticated numerical/
resource proofs. It then submits26 independent full20-epoch jobs, each4GTX1080Ti,
12CPUs/96000MiB/48hours, plus an afterany report. Siblings have no serial edges
or dependencies on expired historical job IDs. Every science allocation checks
GPU transport in a bounded five-minute step before full input reconstruction,
then performs a discarded real-bank miniature before scientific updates.
Metric quality never gates release or skips an experiment.

The initialized316-support inventory requires19GiB initially:17GiB conservative
output allowance and2GiB spare, including concurrent atomic checkpoint staging.
There are no automatic HOME rechecks or runtime output caps. No full dataset,
teacher bank or persistent particle cache is duplicated. Full states at epochs
3/7/9/20 are retained for original ON/OFF cells and repeats; other methods keep
native selections, compact trajectory hashes and complete epoch reports.

Current jobs/files are preserved. Do not launch twice or retry an uncertain
submission. Durable intents/responses/accepted IDs remain in the own execution
root. Preserve any failed registration/log and inspect it first. An explicitly
chosen fresh capture can use `D20_REPLAY_ATTEMPT=2` on the launcher; it is never
a workaround for unresolved submissions or partial scientific histories.
Periodic startup stack samples diagnose slow work; they do not themselves
mark a job failed. Ordinary science disables those scheduled samples.

For saved results and paired curves, replace SHORT with the pushed commit prefix:

```bash
bash <<'BASH'
set -euo pipefail
BASE=/cs/home/rlyang/hlt_u100_pairs
SHORT=REPLACE_WITH_PUSHED_COMMIT_PREFIX
ATTEMPT=1
export PROJECT_DIR="$BASE/code_d20_replay600k_$SHORT"
export ENV_DIR="$BASE/environment_pair_hydra_v1/venv"
source "$PROJECT_DIR/sbatch/luka_d20_replay_hydra_common.sh"
CLI="$PROJECT_DIR/scripts/luka_d20_replay_hydra.py"
SPEC="$BASE/runs/d20_replay600k_${SHORT}_r${ATTEMPT}/campaign_spec.json"
"$ENV_DIR/bin/python" -I -u -B "$CLI" results --spec "$SPEC" --readout RAW --rejections
"$ENV_DIR/bin/python" -I -u -B "$CLI" results --spec "$SPEC" --readout EMA05 --rejections
"$ENV_DIR/bin/python" -I -u -B "$CLI" curves --spec "$SPEC" --task B5_ON_s10_r1 --readout RAW
BASH
```

Saved metadata views do no model inference or test access. Tables show partial
epoch counts, independent AUC-selected checkpoints, paired OFF deltas and
historical D20/W5 values. R50 is available from epoch reports; R30 uses completed
fit metrics at the same AUC-selected checkpoint. Historical-anchor percentages
are labelled comparisons, including LR1's changed training schedule. New
paired OFF controls are the causal reference. Full selected native checkpoints
and aligned predictions remain available for later paired uncertainty analysis.

`results.json` and `reports/<job>.json` include all epoch curves, fixed late
summaries and repeat state-divergence reports. `first_update/<job>.json` and
epoch trajectory fields bind native/predictor/decoder tensors, AdamW and rank
RNG; `execution/<task>-<job>.json` records node/device/runtime. Numerical
differences between repeated physical executions are observations, not failures.

Interpret shuffled targets narrowly: they remove per-jet correspondence while
retaining class/pT-conditioned offline information. Similar performance after
shuffling does not prove offline structure is irrelevant. Teacher banks remain
paired to their original seeds, so remaining between-seed differences include
both student initialization and teacher realization. Two seeds and repeated
executions are not a broad robustness claim. The purpose is to narrow causes.
