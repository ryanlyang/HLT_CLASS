# Pure OFFLINE auxiliary and main KD on Oscar

The [plan](plans/LUKA_FULLSTAT_OFFLINE_KD_PLAN.md) first evaluates the original
U000-taught DIRECT_D000 and then compares two fresh HLT-only students per
head placement. The [contract](contracts/LUKA_FULLSTAT_OFFLINE_KD.md)
describes the test locks and reporting.

## Launch from the repository in Windows PowerShell

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\queue_luka_fullstat_offline_kd.ps1 -Mode PublishAndQueue
```

This explicitly publishes the 17 named campaign files to origin/main and
authorizes both locked tests and the four fits. Other worktree changes
and shared documentation edits stay local. Use `-Mode Preview` to see the
list and Oscar bootstrap without writing, publishing or connecting. For an
already pushed version, use `-Mode Queue -Commit <full-hash>`.

Complete Oscar SSH and Duo in the local terminal. The launcher checks the
Oscar HOME soft quota automatically and declares the required 4 GiB allowance.
It stops before launch if the HOME row is missing, ambiguous or too low.
Keep 4 GiB free after other jobs' reservations. No new persistent
TRAIN cache is built. Keep the repetition campaign
`luka_fullstat_seed_repeats_86022c5d_r1`, its scratch HLT cache and
`banks/kd/OFFLINE`, original anchor files and restored raw data in place.
Keep the results under `luka_fullstat_recovery_9bc3cae0_r1/science/train_DIRECT_D000`
and their original owner specification and submission ledger.
Missing or mismatched inputs stop the launch.

If the old launcher failed at `/dev/tty` immediately after printing quota,
it stopped before Oscar checkout or submission. Use `PublishAndQueue` above.
Commit `492be765` predates the new order. The updated wrapper rejects that
revision before opening SSH.

Once the detached launcher prints its PID and log, you may disconnect.
The login-side launcher checks the source, inputs and all seven scheduler
requests. It submits only `direct_test` at first and waits for successful
Slurm accounting and a verified report. It then submits `preflight` and
verifies both training probes before releasing the last five jobs in order.
Scientific scores never gate the sequence.

```text
direct_test -> preflight -> aux_1101 -> aux_1102 -> main_1101 -> main_1102 -> test
```

All jobs request one L40S and six CPU cores on gpu with norm-gpu.
Preflight and fits use 192000 MiB. Each evaluation uses 64000 MiB. Preflight
allows four hours. Every other job allows 48. The launcher log shows accepted IDs
with `SUBMITTED`. A successful launcher exit confirms submission only.

## Inspect without submitting

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\queue_luka_fullstat_offline_kd.ps1 -Mode Status
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\queue_luka_fullstat_offline_kd.ps1 -Mode Results
```

Supply `-Commit <full-hash>` if more than one launch exists. Results include
published validation rows and the latest completed test comparison.
`direct_test/results.txt` shows the historical test results as soon as
they publish. `test/results.txt` combines those rows with all four new
student results. Each folder contains a machine-readable
`task_receipt.json`. Use the JSON report for
cross-entropy, exact signal thresholds, counts and achieved efficiencies.

## Recovery

Do not launch a second copy. If a launcher disconnects, check Status and
the launch log first. An interrupted or ambiguous scheduler request needs
manual reconciliation by exact job ID. Never cancel unrelated jobs.

For a fully journaled attempt where every job is terminal and the launcher
has exited, set ROOT in the Oscar shell to the original campaign directory.
Use the same immutable source and runtime. A failed fit restarts from
scratch. A published fit is reused. A new test attempt repeats acceptance.

```bash
bash <<'BASH'
set -euo pipefail
read -r -p 'Absolute original KD campaign root: ' ROOT </dev/tty
PROJECT="$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"]["project"])' "$ROOT/campaign_spec.json")"
RUNTIME=/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1
env -u PYTHONHOME -u LD_PRELOAD PYTHONPATH="$PROJECT/src" LD_LIBRARY_PATH="$RUNTIME/lib" \
    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$RUNTIME/bin/python" -B -u -s "$PROJECT/scripts/luka_fullstat_offline_kd.py" resume \
    --root "$ROOT" --authorize AUTHORIZE_FULLSTAT_DIRECT_TEST_THEN_OFFLINE_KD_V2
BASH
```

Keep that recovery terminal open through submission. If the launcher
stopped after registration and before creating any attempt, use `submit`
in place of `resume`.
