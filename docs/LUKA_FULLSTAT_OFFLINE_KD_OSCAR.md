# Pure OFFLINE auxiliary and main KD on Oscar

The [plan](plans/LUKA_FULLSTAT_OFFLINE_KD_PLAN.md) compares two fresh
HLT-only students per head placement. The [contract](contracts/LUKA_FULLSTAT_OFFLINE_KD.md)
describes the test locks and reporting.

## Launch from the repository in Windows PowerShell

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\queue_luka_fullstat_offline_kd.ps1 -Mode PublishAndQueue
```

This explicitly publishes the 17 named campaign files to origin/main and
authorizes the four fits and automatic locked test. Other worktree changes
and shared documentation edits stay local. Use `-Mode Preview` to see the
list and Oscar bootstrap without writing, publishing or connecting. For an
already pushed version, use `-Mode Queue -Commit <full-hash>`.

Complete Oscar SSH and Duo in the terminal. Read `checkquota` and supply
whole GiB of free, unreserved HOME space rounded down. Allow at least 4 GiB.
Keep other active jobs' storage reservations in mind. No new persistent
TRAIN cache is built. Keep the repetition campaign
`luka_fullstat_seed_repeats_86022c5d_r1`, its scratch HLT cache and
`banks/kd/OFFLINE`, original anchor files and restored raw data in place.
Missing or mismatched inputs stop the launch.

Once the detached launcher prints its PID and log, you may disconnect.
The login-side launcher first checks the source, inputs and all six
scheduler requests. Only the preflight job is submitted immediately.
It runs both small training probes on Oscar. The launcher waits for
successful Slurm accounting and verifies the measurement receipts before
submitting the following five jobs in serial order.

```text
aux_1101 -> aux_1102 -> main_1101 -> main_1102 -> test
```

All jobs request one L40S and six CPU cores on gpu with norm-gpu.
Preflight and fits use 192000 MiB. The test uses 64000 MiB. Preflight
allows four hours, each fit and the test allow 48. The launcher log shows accepted IDs
with `SUBMITTED`. A successful launcher exit confirms submission only.

## Inspect without submitting

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\queue_luka_fullstat_offline_kd.ps1 -Mode Status
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\queue_luka_fullstat_offline_kd.ps1 -Mode Results
```

Supply `-Commit <full-hash>` if more than one launch exists. Results include
published validation rows and, once ready, the locked test comparison.
The automatic test job writes `test/results.txt` and the machine-readable
`test/task_receipt.json` under the printed root. Use the JSON report for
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
    --root "$ROOT" --authorize AUTHORIZE_FULLSTAT_OFFLINE_KD_AND_LOCKED_TEST_V1
BASH
```

Keep that recovery terminal open through submission. If the launcher
stopped after registration and before creating any attempt, use `submit`
in place of `resume`.
