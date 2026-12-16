# Run 3 Scouting • Hydra operator runbook

The [design](plans/RUN3_SCOUTING_OFFLINE_SUPERVISION_HYDRA_IMPLEMENTATION_PLAN.md) and
[implementation contract](contracts/RUN3_SCOUTING_HYDRA.md) describe the 60-fit study.
The entry point is [scripts/run3_hydra.py](../scripts/run3_hydra.py). Only the first section
is a local exercise. All later sections describe future operations requiring separate authorization.
Never use a preview, example quota, synthetic test, historical receipt or technical fit as a
science allocation or a measurement.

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
  Compare `sinfo -N -h -p gpus -o '%N|%G'` with the
  [reviewed driver pools](contracts/RUN3_SCOUTING_HYDRA.md#hydra-qualification).
  Before testing requests, run `placement.survey_drivers()` from the Hydra login
  node in the reviewed checkout. This explicitly requests one card for up to
  one minute per idle or mixed host, at most three concurrently. Each step
  checks the host and reads the card name and driver with `nvidia-smi`.
  Use the result as `driver_survey` in both the `site_inventory` entry and
  its JSON evidence file. Include `commit` and the `requests` array in that
  file. Run `placement.probe_commands(placement.pools(driver_survey))` on
  the CPU probe host and record each exact `command`, exit `code` and `output`.
  The release helper performs these steps before operator approval.
  Inspect `placement.nodes`, `drivers`, `excluded` and `prior_observations`
  in the registered dry plan. The disconnected preview lacks the fresh survey.
  If a family depends on busy-host observations, review their dates and the
  driver rollout before proceeding. Every actual allocation checks the
  frozen driver. A host update can still stop a job. All GPU requests use
  typed GRES with the same exclusions, omitted if the exclusion list is empty.
  Requalify on the new source even if the previous mechanics checks passed.
  Never edit a live worktree or carry an earlier approval to a new source.
  Review any errors before continuing. Start estimates do not reserve capacity.
* Start with one writer if concurrent reads have not been measured. For more writers record
  a representative concurrent cold read of the bundle and targets, including throughput,
  memory and the absence of storage errors. The count limits concurrent **fits**, each using
  four cards. Use six writers only with six-reader evidence. At most three jobs
  of either family enter a wave. With only gpu2003 on the chosen Turing
  driver, its seven cards can run just one four-card job at once.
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
