# Recover unfinished full D20 branches with the persistent ROOT reader

Parent: `/cs/home/rlyang/hlt_u100_pairs/runs/d20_full_5af66449_r1`.
Original source: `5af66449d2b56ae37b01a642c7246027db94b097`.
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
  'docs/LUKA_D20_INPUT_RECOVERY.md'
  'docs/contracts/LUKA_D20_INPUT_RECOVERY.md'
  'docs/plans/LUKA_D20_FULL_HYDRA_PLAN.md'
)
git add -- $Files
if ($LASTEXITCODE -ne 0) { throw 'Staging failed' }
git diff --cached --stat -- $Files
git commit --only -m "Fix D20 recovery probe for role-split files and resume all failed branches" -- $Files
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
    M0HLT_s20_p03 U100_s20_p03 OFFLINE_s21_p03 \
    M0HLT_s22_p01 U100_s22_p03
BASH
```

Run once. The detached launcher prints/dry-reviews the actual targeted plan,
then queues CPU probe -> CPU release. Existing jobs are not cancelled before
the probe succeeds. Release recomputes current status and preserves completed
segments and any unrelated running fits. For the supplied November30 state,
it creates72 replacement scientific segments plus a report, retaining20
completed scientific segments and all setup. It resumes each fit from its
last authenticated epoch. Completed OFFLINE/U100 teachers remain usable.
Only exact pending descendants can be cancelled if the live state differs.

If a requested job has acquired a newer attempt, an active scientific descendant
exists, or submission is uncertain, recovery stops with evidence. Do not delete
claims or journals to rerun. Other failures require a separately registered
explicit task request after inspecting their cause; this is not a broad restart.

LAUNCHER_EXIT=0 confirms bootstrap submission, not CPU probe success. The
probe log must reach `D20_INPUT_PROBE PASSED`; then CPU release submits the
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
`reader_parity.json`, `executions/`, `retries/` and `released.json`.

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
