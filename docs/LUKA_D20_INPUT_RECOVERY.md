# Recover unfinished full D20 branches with the persistent ROOT reader

Parent: `/cs/home/rlyang/hlt_u100_pairs/runs/d20_full_5af66449_r1`.
Original source: `5af66449d2b56ae37b01a642c7246027db94b097`.

## Future fits save RAW plus EMA05

The current source adds a separately versioned EMA05 companion to fits that
have zero committed epochs at registration. For the confirmed snapshot this
is15 fits: M0HLT_s22, all three U100-w5, all three D20, and eight seed20 variants.
The original OFFLINE/U100 teacher EMA remains unchanged. Completed or partial
RAW-only fits retain their existing history; the adapter refuses EMA backfill.

RAW remains primary. The companion averages native parameters from draw-position3
with half-life0.5 epoch and recalibrates BN on a copy using the existing fixed
8192 balanced TRAIN draws. It has independent AUC-selected native weights,
predictions, AUC/accuracy/R50/R30, passing counts, per-pT and600--2600 metrics.
No averaged parameter feeds back into the deployed RAW trajectory or teacher bank.

The original RAW artifacts/spec stay unchanged. Recovery-owned EMA_EPOCH,
EMA_METRICS, EMA_REPORT, EMA_RESULT, EMA_ACCEPTANCE and EMA_RESULTS/v1 records
bind the policy, original science/epoch/report, execution and exact file hashes.
Full restarts include `future_ema`: latest averages, selected state and complete
EMA history. Companion publication precedes final RAW completion and checkpoint
retirement, so an interrupted export resumes epoch20 without new updates.

Each affected allocation performs an actual native copy/reload, serialized
EMA next-update check and full-validation timing/memory admission before science.
The original training/reader qualification is retained; no17h repeat is added.
This additional check uses the already prepared inputs. The reader acceptance
remains probe249969 with its original proof and owner.

The initialized native state is8,573,696 bytes. Fifteen EMA outputs, full
prediction IDs/labels/probabilities, doubled concurrent latest/selected EMA
restart payloads and all four acceptance snapshots per fit add an estimated
1.523GiB before compact metadata. The original24GiB output allowance remains;
no automatic HOME admission recheck or storage cap is introduced.

The operator's saved qualification estimates with extra EMA validation are
13.76h for M0HLT,14.07h for U100-w5,31.82h for D20 and at most32.74h across
the variants, within the unchanged48h segment envelope. These are planning
estimates; actual copy/update/validation cost and memory are checked inside
each affected allocation before scientific epochs.

EMA-matched recovery is available only when both same-readout anchors exist.
Seed22 can obtain its fresh M0HLT EMA plus existing OFFLINE EMA. Seeds20/21
have no full-history M0HLT EMA: report absolute metrics and separately labelled
RAW-anchor comparisons, never call those matched EMA recovery.

## November 30: completed-prerequisite dependency repair

Probe249969 completed in9m44s. Release249970 passed reader validation and the
full scheduler dry review, then its first actual submission was rejected:
`Batch job submission failed: Job dependency problem`, on
`M0HLT_s20_p03 --dependency=afterok:243537`. The saved response has exit1,
empty stdout and no accepted replacement IDs. The old completed prerequisite
must be authenticated from accounting and its task/payload receipt instead
of requiring Slurm to retain its historical ID. The rejection establishes
the invalid dependency; scheduler record expiry is the likely explanation,
not independently verified.

Current SPEC/POLICY are v4, superseding the unlaunched v3 draft with the explicit
future-EMA inventory/policy; PROBE_POLICY/READER_PARITY stay v2 because the
numeric readers and comparison are unchanged. The new source can explicitly
reference the failed cb724c22 recovery, reuse its exact successful proof and
queue only a CPU release. It authenticates the prior source, immutable
intent/response/plan, failed release and successful probe accounting, and
requires unchanged reader/decode/probe/donor files and reader policy. It
ignores only that proven no-ID first-command rejection in its process-local
journal adapter. Original files/journals are never edited or deleted. Any
other ambiguous submission remains blocked.

Completed afterok prerequisites need successful accounting plus matching
authenticated task receipts. Terminal afterany prerequisites need terminal
accounting. These are recorded as satisfied dependencies in the replacement
plan. Active prerequisites and new replacement dependencies remain scheduler
edges. No prerequisite is silently dropped and no scientific settings change.
Saved submit errors now print the actual response and its journal path.

Use the scoped commit/push commands below, then the Hydra block with the
explicit `--previous-repair-spec` shown. It preserves the old rejection and
reuses probe249969; neither that9m44 probe nor the full GPU qualification is
repeated. Local validation:56 repair tests passed in17.58s and three original
exact segment/decoder-AdamW-RNG/export continuation checks passed in20.09s.
Actual cb724c22 policy and unchanged reader/decode/probe/donor compatibility,
clean-deployment, CLI/Bash syntax and scoped diff checks passed.
No replacement submission has yet been demonstrated for this version.

Final v4 validation:75 combined checks passed in91.45s (16 companion,
56 input/submission recovery,3 original continuation/export). This includes
actual installed-Weaver CUDA/256-example D20 updates with identical RAW
weights, optimizer and CPU/CUDA RNG, EMA native reload/serialization,
four-segment EMA continuation, native-only W5/D20/variant states, interrupted
export recovery and missing-anchor/corruption checks. Actual Hydra four-GPU
companion acceptance remains an allocation-time requirement.

## Source and launch

Qualification239597 and release239598 completed. The November30 snapshot now
contains24 completed jobs,5 failed science segments and67 cancelled segments.
M0HLT_s20_p03, U100_s20_p03, OFFLINE_s21_p03 and M0HLT_s22_p01 failed in ROOT
preparation. U100_s22_p03 passed GPU acceptance, then segfaulted during scalar
population replay; its underlying cause is unresolved. Seed20 U100 retains
epoch commits1--10. Current HOME has30GiB free in the supplied diagnostic.

The earlier c09f3f92 launcher submitted CPU probe244602 and release244603, but
the probe failed on an incorrect assumption that each selected ROOT file had
both TRAIN and validation rows. It released no scientific replacements.
The new v2 probe selects roles independently across files, covers all four
stalled QCD files and both families/roles, and publishes21--30 exact numeric
comparisons only after authenticated full scalar population replay.

This separate execution adapter uses a persistent native local reader plus
bounded fresh-worker retries. It authenticates/reuses the original scientific
source and qualification, adds a small actual CPU reader-equality probe, then
replaces only the requested failed branches and final report. No full17h GPU
qualification replay is requested. See [the contract](contracts/LUKA_D20_INPUT_RECOVERY.md).

The implementation lives in `src/hlt_classification/luka_d20_input_recovery/`:
`reader.py` changes only the physical source, `decode.py` bounds retries,
`runtime.py` declares the process-local overrides, `probe.py` checks actual
authorized data, and `controller.py` plans/journals selective recovery.
Original science files and immutable worktrees are not edited. New execution
receipts and accepted job records bind the I/O policy to replacement epochs.

In local PowerShell:

```powershell
Set-Location 'C:\Users\22rya\ComputerScience\CERN\HLT_Classification'
$Files = @(
  'src/hlt_classification/luka_d20_input_recovery'
  'scripts/recover_luka_d20_inputs.py'
  'scripts/launch_luka_d20_input_recovery.sh'
  'sbatch/run_luka_d20_input_recovery.sh'
  'tests/test_luka_d20_input_recovery.py'
  'tests/test_luka_d20_future_ema.py'
  'docs/LUKA_D20_INPUT_RECOVERY.md'
  'docs/contracts/LUKA_D20_INPUT_RECOVERY.md'
  'docs/plans/LUKA_D20_FULL_HYDRA_PLAN.md'
)
git add -- $Files
if ($LASTEXITCODE -ne 0) { throw 'Staging failed' }
git diff --cached --stat -- $Files
git commit --only -m "Resume full D20 campaign with EMA companions for fresh fits" -- $Files
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git push origin HEAD:main
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
git rev-parse HEAD
```

Shared HANDOFF/LEGACY_SOURCE_MAP are updated separately;
their unrelated existing edits are deliberately excluded from whole-file staging.

In the Hydra terminal, paste the new full commit:

```bash
bash <<'BASH'
set -euo pipefail
BASE=/cs/home/rlyang/hlt_u100_pairs
read -r -p 'Pushed input-recovery commit: ' COMMIT </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
git -C "$BASE/code_65952ed3" fetch origin main
git -C "$BASE/code_65952ed3" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="$BASE/code_d20_input_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$BASE/code_65952ed3" worktree add --detach "$PROJECT" "$COMMIT"
fi
ROOT="$BASE/runs/d20_input_recovery_${COMMIT:0:8}_r1"
bash "$PROJECT/scripts/launch_luka_d20_input_recovery.sh" \
    "$COMMIT" "$ROOT" \
    --previous-repair-spec "$BASE/runs/d20_input_recovery_cb724c22_r1/repair_spec.json" \
    M0HLT_s20_p03 U100_s20_p03 OFFLINE_s21_p03 \
    M0HLT_s22_p01 U100_s22_p03
BASH
```

Run once. The detached launcher prints/dry-reviews the actual targeted plan,
then queues CPU release using the authenticated prior probe. Without an explicit
prior repair it instead queues CPU probe -> CPU release. Existing jobs are not
cancelled before successful parity is authenticated. Release preserves completed
segments and any unrelated running fits. For the supplied November30 state,
it creates72 replacement scientific segments plus a report, retaining20
completed scientific segments and all setup. It resumes each fit from its
last authenticated epoch. Completed OFFLINE/U100 teachers remain usable.
Only exact pending descendants can be cancelled if the live state differs.

If a requested job has acquired a newer attempt, an active scientific descendant
exists, or submission is uncertain, recovery stops with evidence. Do not delete
claims or journals to rerun. Other failures require a separately registered
explicit task request after inspecting their cause; this is not a broad restart.

LAUNCHER_EXIT=0 confirms bootstrap submission, not scientific release. A fresh
probe must reach `D20_INPUT_PROBE PASSED`; a reused proof retains its old owner
and successful job binding. The CPU release then submits the
replacement branches. No17h GPU qualification replay is requested. Old c09f3f92
claims/specs/source must not be edited, deleted or reused for the v2 launch.

After launching, inspect the printed recovery log or:

```bash
squeue --me -o '%.18i %.40j %.2t %.10M %R'
tail -n 60 -f "$ROOT.launch/launcher.log"
```

After the CPU release, replacements write their normal logs and scientific
epochs under the original parent campaign. The original results/progress CLI
continues to work, because the repair appends authenticated original-format
accepted bindings. Additional I/O provenance is under the recovery root's
`reader_parity.json` (or the explicit prior-proof reference), `executions/`,
`retries/` and `released.json`.

After the release is queued, save its new ROOT. In the Hydra terminal, inspect
all completed EMA companions and teacher EMA readouts with:

```bash
export PROJECT_DIR=/cs/home/rlyang/hlt_u100_pairs/code_d20_full_5af66449
export ENV_DIR=/cs/home/rlyang/hlt_u100_pairs/environment_pair_hydra_v1/venv
source "$PROJECT_DIR/sbatch/luka_d20_full_hydra_common.sh"
REPAIR_PROJECT="$(/usr/bin/python3 -I -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["project"])' "$ROOT/repair_spec.json")"
"$ENV_DIR/bin/python" -I -u -B "$REPAIR_PROJECT/scripts/recover_luka_d20_inputs.py" \
    ema-results --repair-spec "$ROOT/repair_spec.json" --rejections
```

Per-epoch companion records are under `$ROOT/ema/FIT/epochs/`, final companion
receipts under `$ROOT/ema/FIT/result.json`, and actual acceptance proofs under
`$ROOT/ema/FIT/acceptance/`. The final afterany report writes a companion summary
under `$ROOT/ema/report-JOB.json` in addition to the unchanged original RAW report.

Historical validation on2026-11-28:34 v1 repair tests passed in48.26s, including native
ROOT/full-input-builder byte equality in all four view/target configurations,
role isolation, real spawned workers, timeout cleanup, bounded retry/replay,
checksum failure, complete probe coverage, deployment/source drift, exact
pending-only cancellation and selective live-job preservation. Eleven existing
D20 checkpoint/restore, disk/export failure, startup and qualification guards
passed in99.23s. Bash syntax and the isolated CLI parser also passed.
Current v2 validation on2026-11-30:46 repair tests passed in17.52s, including
the single-role ROOT regression, actual numeric probe publication, missing
global-role refusal, v1/v2 rejection and the73-job joint replacement journal
with all92 report dependencies. Four original checkpoint/continuation,
decoder/AdamW/RNG resume and interrupted-write/export tests passed in25.30s.
Shell/CLI syntax and clean deployment checks passed. Real v2 CPU parity and
replacement allocation acceptance remain pending; no remote job or final-test
inference was performed during this repair.
