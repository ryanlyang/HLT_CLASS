# Run 3 Scouting • Hydra operator runbook

The [design](plans/RUN3_SCOUTING_OFFLINE_SUPERVISION_HYDRA_IMPLEMENTATION_PLAN.md) and
[implementation contract](contracts/RUN3_SCOUTING_HYDRA.md) describe the 60-fit study.
The entry point is [scripts/run3_hydra.py](../scripts/run3_hydra.py). Only the first section
is a local exercise. All later sections describe future operations requiring separate authorization.
Never use a preview, example quota or synthetic test to size science. For the specific
failure at job 368670 use [the recovery procedure](#recovery-after-job-368670).
All other releases require their own complete measurements. Technical fits cannot initialize science.

## Recovery after job 368670

This procedure implements [paired recovery v1](contracts/RUN3_SCOUTING_HYDRA.md#paired-recovery-v1).
Use it only after reviewing and publishing the bounded source amendment. Keep
`code_run3_hydra_bb97dc556a56`, the original checks and `tech_0a8b1b0a5fb6_r1`
intact. Do not restart the old handoff, retry the old accept task or retire its profiles.
Use a fresh root for each registration. The earlier approval tokens have no effect here.

In a fresh Bash session on Hydra, supply the **reviewed pushed** 40-character commit.
The commands below fetch and detach that revision, derive both new roots, and inspect space.

```bash
set -euo pipefail
read -rp 'Reviewed recovery commit > ' COMMIT
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
TOP=/cs/home/rlyang/hlt_u100_pairs
BASE="$TOP/run3_hydra"
REPO="$TOP/code_65952ed3"
BUNDLE="$BASE/datasets/0b46575fe616b8e4"
export PROJECT_DIR="$TOP/code_run3_hydra_${COMMIT:0:12}"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT_DIR" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT_DIR" "$COMMIT"
fi
[[ "$(git -C "$PROJECT_DIR" rev-parse HEAD)" == "$COMMIT" ]]
[[ "$(git -C "$PROJECT_DIR" rev-parse --abbrev-ref HEAD)" == HEAD ]]
[[ -z "$(git -C "$PROJECT_DIR" status --porcelain --untracked-files=all)" ]]
source "$PROJECT_DIR/sbatch/run3_hydra_environment.sh"
cmd=("$PY" -I -B -u "$PROJECT_DIR/scripts/run3_hydra.py")
launch="$PROJECT_DIR/scripts/launch_run3_hydra.sh"
prefixes="$("${cmd[@]}" design --commit "$COMMIT" | "$PY" -I -B -c '
import json,sys
d=json.load(sys.stdin)
print(d["technical_prefix"],d["development_validation_prefix"])')"
read -r tid sid <<< "$prefixes"
TECH="$BASE/campaigns/tech_${tid}_r1"
ROOT="$BASE/campaigns/science_${sid}_r1"
limits=(--writers 6 --site-minutes 2880 --host-mib 196608 --cpu-partition compute --mode auto)
df -h "$BASE"
df -i "$BASE"
printf '%s\n' "$TECH" "$ROOT"
```

For a new registration only, confirm unreserved whole GiB **after** other commitments,
at least 100,000 available inodes and permission for automatic waves. Use this same
setup block after a disconnect, followed by the status command for the existing root.
Use an unused suffix if a prior registration already exists. The plan runs installed
parity, inventories the archive, verifies prior scheduling and tests current admission
using `sbatch --test-only`. No job is queued by these commands.

```bash
read -rp 'Unreserved whole GiB for qualification > ' gib
[[ "$gib" =~ ^[1-9][0-9]*$ ]]
"${cmd[@]}" repair-plan --technical-root "$TECH" --bundle "$BUNDLE" --commit "$COMMIT" \
  --free-bytes "$((gib*1073741824))" --free-inodes 100000 "${limits[@]}"
"${cmd[@]}" dry-run --root "$TECH"
```

Review `evidence.json` for the archive digest inputs, allowed file changes and projected
seconds and minutes per segment. Review `plan.json` for two mechanics jobs, one
`paired` GPU job and one CPU `accept` plus release helpers. Only after approval,
paste the new `QUALIFY_…` token. This release stops after technical acceptance.

```bash
read -rp 'Qualification approval > ' approval
bash "$launch" "$PROJECT_DIR" "$TECH.launch1" qualify --plan "$TECH/plan.json" --approval "$approval"
```

Check progress from the same environment. After all four tasks and the final helper
finish successfully, run the complete audit and recheck free space.

```bash
"${cmd[@]}" status --root "$TECH"
# Only after completion
"${cmd[@]}" verify --complete --root "$TECH"
df -h "$BASE"
df -i "$BASE"
```

If the control diverges, inspect `attempts/paired/1/slurm-*.out` for the first
different update and component. If acceptance fails, read `attempts/accept/1/slurm-*.out`.
Preserve all records. Never edit an approval or drop a comparison. A changed environment,
missing original worktree, changed measurement or unreviewed source change blocks reuse.

After verified acceptance and a fresh storage review, register science separately.
This also tests the four requests pinned to the successful Pascal host. Review
**61 GPU allocations for 60 fits**, then one CPU report, plus release helpers.
Check both CONCAT segment times, host memory, anchor hostname and resources.
The first leg has no selected model. Dependents wait for the completed second leg.

```bash
read -rp 'Unreserved whole GiB for science > ' gib
[[ "$gib" =~ ^[1-9][0-9]*$ ]]
"${cmd[@]}" register --root "$ROOT" --bundle "$BUNDLE" --commit "$COMMIT" \
  --qualification "$TECH/accepted.json" --free-bytes "$((gib*1073741824))" \
  --free-inodes 100000 "${limits[@]}"
"${cmd[@]}" dry-run --root "$ROOT"
```

Only after separate authorization for this exact plan, use the new `SCIENCE_…` token.

```bash
read -rp 'Science approval > ' approval
bash "$launch" "$PROJECT_DIR" "$ROOT.launch1" submit --root "$ROOT" --approval "$approval"
```

Follow section 6 for monitoring and recovery. For a failed CONCAT job retry
the precise allocation key (`CONCAT_first` or `CONCAT`) after reviewing the failure.
Both use `fits/CONCAT/epochs` and the same rolling state directory. Never submit either
directly to Slurm. The original, unamended runbook continues below.

## 1. Local review

From the repository root in PowerShell, use a Python environment with the project dependencies.
The tests that exercise ParT need the pinned Weaver implementation. An optional local installation
under `artifacts/testing/kd_export_lib/installed` can be placed after `src` on the test PYTHONPATH.
The isolated CLI ignores PYTHONPATH.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONPATH = "$PWD/src;$PWD/artifacts/testing/kd_export_lib/installed"
$env:R3H_BUNDLE = "$PWD/artifacts/run3_scouting_pilot_v1/bundle"
$env:R3H_CYCLE = '1'
python -I -B scripts/run3_hydra.py inventory --local --bundle $env:R3H_BUNDLE
python -I -B scripts/run3_hydra.py design
python -I -B scripts/run3_hydra.py preview
$checks = Get-ChildItem tests/test_run3*.py,tests/test_scouting_foundation.py
python -B -m pytest -q -p no:cacheprovider -rs $checks.FullName
```

Expect 43 payloads plus the manifest, 5,602,404,705 bytes, 15 producers, 45 students,
48 cost profiles and 61 science jobs before release helpers. A skipped real-data or Weaver
check provides no evidence. The small all-ID test uses four logical CPU shards, short
sequences, reduced contrastive quotas and a tiny population. It covers optimizer steps,
selections, checkpoint replay, parents and reporting. It cannot establish four-GPU parity,
numerical results on the full population, throughput, capacity or scheduler behavior.

For the optional CUDA exercise on a single local GPU, set
`$env:R3H_CUDA = '1'` and `$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'` before starting
Python. Run `python -B -m pytest -q -p no:cacheprovider tests/test_run3_hydra_cuda.py`.
This uses four serial shards on one device. It covers the complete negative counts on
synthetic banks and tests high-weight reconstruction, combination and detached gradients.
With `R3H_BUNDLE` also set it runs two full-strength R08_W30 updates on real TRAIN jets
at 128 and 64 rows, with the same synthetic teacher convention. This larger check
used about 5.7 GiB of device tensor storage locally. Unset `R3H_BUNDLE` for just the small CUDA exercise.

## 2. Later staging

Check available personal and filesystem **bytes and inodes**, shared commitments and current
allocation rules on Hydra. Use the smaller unreserved amounts. Reserve at least 4 GiB or
15% of the declared free space, whichever is greater. The bundle already exists locally.
Only after transfer is requested, set `HYDRA_SSH` to the verified SSH alias or user@host
and `STAGE_FREE_BYTES` to measured available bytes before staging. The host key must be known.

For the Brown CS identity used by the previous Hydra scripts, run the following from the
project root. Omit `--identity` if a configured SSH alias already selects the right key.
Enter whole GiB rounded down after subtracting other commitments. For a fresh upload
allow at least 10 free GiB before staging. That minimum covers this transfer only.

```powershell
$env:HYDRA_SSH = 'rlyang@ssh.cs.brown.edu'
$key = "$HOME/.ssh/id_rsa_brown_cs"
$env:R3H_BUNDLE = "$PWD/artifacts/run3_scouting_pilot_v1/bundle"
ssh -i $key -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes $env:HYDRA_SSH 'df -h /cs/home/rlyang; df -i /cs/home/rlyang; quota -s'
```

Check the output before continuing in the same PowerShell session. If `quota -s`
is unavailable, confirm the usable personal allowance through the site's storage
information. Filesystem capacity alone may overstate the available space.

```powershell
[long]$freeGiB = Read-Host 'Unreserved whole GiB on Hydra before staging'
$env:STAGE_FREE_BYTES = $freeGiB * 1GB
python -I -B -u scripts/run3_hydra.py stage --bundle $env:R3H_BUNDLE --host $env:HYDRA_SSH --identity $key --free-bytes $env:STAGE_FREE_BYTES --upload
```

The sender validates the original split, authenticates each file and streams missing files in
one SSH session. Repeating that exact transfer accepts identical installed files. A mismatch
stops publication. The receiver refuses foreign names and links. Investigate any incomplete
temporary sibling before retrying. Do not copy ROOT samples, dense tensors, Oscar checkpoints
or additional target banks. No command in this step submits GPU work.

## 3. Exact source, environment and independent evidence

Use one clean detached Linux worktree of the reviewed pushed commit under a canonical absolute
path. Include the registry, package sources, both shell helpers, launcher and CLI. Fetch
`origin/main` before the review. Use a fresh shell for the operator session. The environment
helper changes directory and sets the managed Python library path. The following Bash
snippets assume the named variables have been assigned by the operator.

```bash
set -euo pipefail
export PROJECT_DIR="$(realpath -- "${PROJECT_DIR:?set the detached worktree}")"
COMMIT="$(git -C "$PROJECT_DIR" rev-parse HEAD)"
source "$PROJECT_DIR/sbatch/run3_hydra_environment.sh"
cmd=("$PY" -I -B -u "$PROJECT_DIR/scripts/run3_hydra.py")
BASE=/cs/home/rlyang/hlt_u100_pairs/run3_hydra
BUNDLE="$BASE/datasets/0b46575fe616b8e4"
"${cmd[@]}" inventory --bundle "$BUNDLE"
"${cmd[@]}" design --project "$PROJECT_DIR" --commit "$COMMIT"
```

Use the printed `technical_prefix` and `development_validation_prefix` for the two roots.
Choose an unused attempt number for each new registration. Never reuse a partially written root.
Normal job retries use the original root. Read [site.py](../src/hlt_classification/run3_hydra/site.py)
for the runtime pins. Resolve a mismatch before qualification. The pinned Python is a managed
venv, so the worker prepends its base interpreter's lib directory.

Use the [Hydra qualification policy](contracts/RUN3_SCOUTING_HYDRA.md#hydra-qualification)
printed under `site_evidence` by `design`. Prepare a reviewed JSON index outside both
campaign roots. Use exactly the following top-level keys.

| Key | When required | What to review |
| --- | --- | --- |
| `installed_weaver` | Always | Installed FP32 parity on Hydra with production widths and real TRAIN masks |
| `site_inventory` | Always | Site limits, storage, Slurm and shared filesystem checks below |
| `read_burst` | Only for multiple writers | Concurrent cold read measurements with integer `concurrent >= writers` |

Each value contains `file` (absolute path on the shared mount), `sha256` (lowercase
file checksum), `commit` (the exact source) and boolean `passed` set to true after
review. Include `concurrent` in the burst entry. Keep the files readable throughout.
The code verifies hashes and declarations. Review the logs for the underlying claims.
After a source change, create the new detached checkout and repeat the checks there.
Preserve earlier records under their original commit. Use the same verified bundle
and managed environment if both pass validation again.

* Follow the repository [test ladder](TESTING.md) with the Run 3 exception. The
  technical graph runs the real miniatures through the Hydra production workers.
  Its acceptance job verifies them before scientific registration. No other
  cluster, prior miniature receipt or placeholder job ID is required.
* Record Slurm account, QoS, valid partitions, eligible Pascal and Turing nodes, memory, time
  limits, quota, shared-mount locking and hard-link behavior, accounting availability and
  compute-node submission permission. The configured GPU profile is partition `gpus`,
  account `default`, QoS `normal`, one node, one task, eight CPUs and four cards.
  Verify `gpu:geforce_gtx_1080_ti:4` and `gpu:geforce_gtx_2080_ti:4` with Slurm.
  Hydra spells both GRES labels with `gtx`. CUDA must see GTX 1080 Ti or RTX 2080 Ti,
  respectively. CPU tasks need a verified CPU partition, eight CPUs and 32 GiB.
  The conditional operator checks one CPU and fourteen GPU `sbatch --test-only`
  requests, one for each family at every 16 GiB tier from 96 through 192 GiB.
  Check `sinfo -N -h -p gpus -o '%N|%G'` with `placement.verify_inventory`.
  Each family needs at least one host with at least four matching cards.
  Run `placement.probe_commands()` from the CPU probe host. Record each exact
  `command`, exit `code` and `output` in the ordered `requests` list of the
  `site_inventory` file with `commit` and `contract` set to the release commit
  and `SCOUTING_RUN3_HYDRA_SITE_EVIDENCE/v3`, respectively. The release helper
  collects this evidence without allocating GPUs or surveying driver versions.
  Review the typed requests and `placement.numerical` in the dry plan.
  Slurm can choose any node meeting the request. Both four-card mechanics
  jobs must pass. Each later GPU process runs the same
  [Scouting check](contracts/RUN3_SCOUTING_HYDRA.md#hydra-qualification)
  before using the original family reference. A driver change alone is fine.
  For a discrepancy, compare the job log and `result.json` from mechanics.
  The failed check gives the card and coordinate for a numerical difference.
  Check the node, driver, device family and runtime before a reviewed retry.
  Keep the original reference and all replay checks intact.
  Requalify on the new source even if the previous mechanics checks passed.
  Never edit a live worktree or carry an earlier approval to a new source.
  Review any errors before continuing. Start estimates do not reserve capacity.
* Start with one writer if concurrent reads have not been measured. For more writers record
  a representative concurrent cold read of the bundle and targets, including throughput,
  memory and the absence of storage errors. The count limits concurrent **fits**, each using
  four cards. Use six writers only with six-reader evidence. At most three jobs
  of either family enter a wave. Actual concurrency depends on available cards,
  CPUs and RAM on the same host.
  A slower wave can hold up the next wave.
* Choose `operator` for manual waves or `auto` if CPU workers may submit the next wave.
  Automatic release must also work in qualification. Each helper has an `afterany`
  dependency on the exact accepted wave. No GPU waits for a parent to finish.

## 4. Technical plan and separate approval

Refresh available bytes and inodes **after** staging. `SITE_MINUTES` is the verified ceiling,
at most 2,880. The 196,608 MiB site limit below is the upper bound on measured requests.
The technical plan uses 98,304 MiB per miniature or mechanics job and 114,688 MiB
per full-layout profile. Values in angle brackets in
narrative text are never authorization strings.

```bash
TECH="$BASE/campaigns/tech_${TECH_PREFIX:?}_r1"
ROOT="$BASE/campaigns/science_${SCIENCE_PREFIX:?}_r1"
limits=(--writers "${WRITERS:?}" --site-minutes "${SITE_MINUTES:?}" --host-mib 196608
        --cpu-partition "${CPU_PARTITION:?}" --mode "${MODE:?}")
"${cmd[@]}" qualify-plan --technical-root "$TECH" --bundle "$BUNDLE" --commit "$COMMIT" \
  --evidence "${EVIDENCE:?}" --free-bytes "${FREE_BYTES:?}" --free-inodes "${FREE_INODES:?}" "${limits[@]}"
"${cmd[@]}" dry-run --root "$TECH"
```

Inspect all commands, attempt paths, dependencies, profiles, GPU type, storage budget and
source. Obtain explicit technical authorization for the exact printed `QUALIFY_…` token.
Use the launcher once per action with a fresh launch directory.

```bash
launch="$PROJECT_DIR/scripts/launch_run3_hydra.sh"
bash "$launch" "$PROJECT_DIR" "$TECH.launch1" qualify --plan "$TECH/plan.json" --approval "${TECH_APPROVAL:?}"
tail -n 60 "$TECH.launch1/launcher.log"
"${cmd[@]}" status --root "$TECH"
```

A zero launcher exit covers that submission action only. The scheduler owns accepted jobs.
Use section 6 for later waves. Expect both `mechanics` and `mechanics_2080` first,
then 60 miniatures, 48 full-layout profiles and one CPU acceptance job. That is
111 technical tasks before release helpers. Both families must pass the nine
student replay layouts before any fit starts. Each profile measures three
trials with a warmup, four blocks of 64 updates, a tail, validation, state writing and
replay. Producers also exercise a full-size TRAIN export from the selected miniature.
This is substantial GPU work. Verify admission before any science submission. Peak device
memory must stay within 90%, host requests cover measured peaks at 85% utilization, and
time requests include a 25% margin plus 15 minutes. A fit exceeding site time needs a
separately engineered and requalified execution profile. Never shrink the scientific batch
or silently drop a loss.

For a new release verify `recipe.metric_replay.contract` is
`SCOUTING_RUN3_HYDRA_METRIC_REPLAY/v1`. In a reader log, `CPU metric roundoff`
records a bounded difference in ECE15, Brier or cross-entropy computed from
an already verified FIT. See the [exact limits](contracts/RUN3_SCOUTING_HYDRA.md#publication-and-restart).
The fit named in this message can be an upstream teacher. Inspect a failure
in that teacher's selected metrics and journal before diagnosing the student.
An independent logit replay failure, a population or payload mismatch and
any changed AUC or rejection still block release. Keep the failed worktree
intact and start a fresh qualification for a source change.

Check the `Hydra host memory source` and `Hydra mechanics host memory` lines.
The preferred source is the allocation's `job_<id>/memory.peak` or hierarchical v1
equivalent. On the hybrid controller layout observed in job 364915, expect
`PROCESS_BOUND/v2` with job-scoped freezer identity. At the end of mechanics
and each profile, check for six joined `loader_pools` and positive per-process
`vmhwm_kib` readings. The largest reading is `loader_peak_kib`. The parent
and largest reaped child may have the same peak, as in jobs 365050 and 365051.
Only the loader peak gets multiplied by four. Missing shutdown readings or
old v1 records require investigation and a fresh qualification. The 32 GiB
cache and runtime allowance is an estimate. Review
`host_memory` in the new dry plan before approving. For other layouts, inspect
`/proc/self/cgroup` and the memory controller mounts
**inside a batch allocation on the affected node**. Login-node readings cannot
establish GPU job memory use. A blank accounting MaxRSS supplies no measurement.
Keep the failed logs and resolve the scope before retrying. A shared Slurm service
peak can persist across allocations and must never be used for admission.

```bash
"${cmd[@]}" verify --complete --root "$TECH"
"${cmd[@]}" retirement-plan --root "$TECH"
```

The second command previews optional reclamation of technical `benchmark.npz` files.
Only after review and separate approval, `retire-profiles --root "$TECH" --approval "$RETIRE_APPROVAL"`
with the printed `RETIRE_…` token verifies every payload before removal. The 15 technical
producer benchmark files can total about 7 GiB. It keeps all qualification receipts, mini
fits, science files and inputs. If interrupted, rerun the same reviewed retirement.
No other manual cleanup is part of the workflow.

## 5. Science registration

Inspect `accepted.json`, including the two hardware records, cold rebuild overhead,
per-fit requests and cache placement. Keep the same family for each assigned job
and retry. Check the placement map in the dry plan against the
[contract](contracts/RUN3_SCOUTING_HYDRA.md#hydra-qualification).
There should be 30 fits on each family, 22 profiles on Pascal and 26 on Turing.
Inspect `data.admission.fits` for requests above 98,304 MiB. The 96 GiB tier
allows a total bound of 81.6 GiB after allowances. Each admission row includes
`host_sizing`. Compare `profile_bytes` with `cold_bytes`, which already includes
`held_bank_bytes`. The larger determines the tier. The acceptance log prints
`Host memory exception` for every fit above 96 GiB. On the shared-controller
fallback this leaves 47.6 GiB for the larger of the parent and reaped child
RSS peaks plus four times the loader peak before any cold rebuild charge.
The 112 GiB tier still fits a 128000 MiB
node. A 128 GiB request needs at least 131072 MiB. Never lower a measured
request to force a job onto a smaller node. Refresh quota
again after technical work, including any other reservations. Do not charge the same
existing files twice. A science profile may lower writer concurrency or use operator mode.
Never increase concurrency beyond the qualified limit.

With six qualified writers and sufficient disk, the science scheduler submits
ten waves of six fits. The first wave contains OFFLINE, M0HLT and CONCAT on
Pascal and COMMON, T02 and Q07 on Turing. The CPU report follows verified
completion of all 60 fits. Smaller waves are valid if quota or dependencies
constrain the scheduler. An idle GPU cannot substitute for a missing card
of the requested family. Keep each prior attempt and its approvals separate.

```bash
"${cmd[@]}" register --root "$ROOT" --bundle "$BUNDLE" --commit "$COMMIT" \
  --qualification "$TECH/accepted.json" --free-bytes "${SCIENCE_FREE_BYTES:?}" \
  --free-inodes "${SCIENCE_FREE_INODES:?}" "${limits[@]}"
"${cmd[@]}" dry-run --root "$ROOT"
```

Review the 60 four-GPU jobs and CPU report. After separate science authorization only,
supply the printed `SCIENCE_…` token.

```bash
bash "$launch" "$PROJECT_DIR" "$ROOT.launch1" submit --root "$ROOT" --approval "${SCIENCE_APPROVAL:?}"
```

## 6. Progress, interruptions and final audit

Set `STUDY` to the relevant root and `APPROVAL` to its original plan token. Inspect Slurm
and `attempts/<task>/<attempt>/slurm-<job>.out`. Status shows missing parents, job IDs,
the latest committed epoch, best epoch and provisional recovery when both anchors exist.
In operator mode use a fresh launch directory after a wave settles.

```bash
"${cmd[@]}" status --root "$STUDY"
squeue --me -o '%.18i %.38j %.10T %.12M %R'
bash "$launch" "$PROJECT_DIR" "${NEXT_LAUNCH:?}" advance --root "$STUDY" --approval "$APPROVAL"
```

An unknown accounting state blocks release. Let accounting settle. A lost response blocks
a new attempt until the exact task and job are reconciled with owner, name and comment
from the intent. Check for duplicate matches first. Never guess an ID.

```bash
"${cmd[@]}" reconcile --root "$STUDY" --fit "$TASK" --job "$JOB"
```

If site records establish non-acceptance, save a JSON proof with the intent's `content_hash`
as `intent`, boolean `confirmed_not_accepted`, nonempty `accounting_review` and `queue_review`,
and `operator` equal to the login user. Review this evidence and use `confirm-rejection`
with `--root`, `--fit`, `--proof` and `--approval` equal to `REJECT_` followed by the SHA-256
of sorted compact JSON with ASCII escapes. An empty attempt that predates the intent must
first be inspected for an interrupted journal. An accepted job cannot be rejected this way.

For a confirmed failure, resolve the cause. Once the current wave has settled, review
the exact next attempt. Use a fresh path outside the study for the review file.

```bash
(set -C && "${cmd[@]}" recover-plan --root "$STUDY" --fit "$TASK" > "${RETRY_PLAN:?}")
cat "$RETRY_PLAN"
bash "$launch" "$PROJECT_DIR" "${RETRY_LAUNCH:?}" recover --plan "$RETRY_PLAN" --approval "${RETRY_APPROVAL:?}"
```

Use `RETRY_` followed by the reviewed plan's top-level `content_hash`. Partial epochs
restart at the previous committed boundary. An export-only retry reuses the recorded winner.
A changed runtime, corrupt committed payload, changed source or unqualified resource profile
requires investigation and a new reviewed release. Poor scores do not trigger retries.

```bash
"${cmd[@]}" verify --complete --root "$ROOT"
"${cmd[@]}" report --root "$ROOT"
```

Keep `report/<hash>/results.json`, `results.md`, `fits.csv`, `comparisons.csv`,
`rejection.csv`, `uncertainty.csv`, `epochs.csv`, `gradients.csv`, `interactions.csv`
and `shortlist.json`. The epoch table includes draw-weighted loss contributions.
The gradient table uses the first batch of probe epochs. Compare every student with
R00, M0HLT and OFFLINE. Treat the 68% intervals as paired validation uncertainty for
fixed models. The screen authorizes neither seed repeats nor a final test.
