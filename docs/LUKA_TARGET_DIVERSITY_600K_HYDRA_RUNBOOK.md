# TD600K operator runbook

Status on2026-12-14: all four model shapes have bounded synthetic GPU passes;
FUSION measured141.76 GiB host RAM. Request192 GiB for full technical qualification.
Real Hydra model qualification
and source-bound admission are still required. No scientific release is
authorized. Authority: [plan](plans/LUKA_TARGET_DIVERSITY_600K_HYDRA_IMPLEMENTATION_PLAN.md).

## Storage and population

Use the existing Run-2 dataset and original registered600k population:

- Base: `/cs/home/rlyang/hlt_u100_pairs`.
- Dataset: `datasets/luka_qcdrun2com_higgs2p_sb_v1` under that base.
- Original population: `runs/balanced_reco_600k_dc5920f0_r1/population`.
- Expected original hash:
  `21175a03adc3d847e62d84a447b04525fc813207685a37d0b0dcb630acafd1f1`.
- Python: `environment_pair_hydra_v1/venv/bin/python` under that base.

The operator confirmed600k TRAIN /150k natural validation and the exact hash.
Storage probe354375 reported gpu2201 with seven A6000 GPUs and515700 MiB RAM,
22 GiB available in /ltmp and252 GiB available in /dev/shm. These are recorded
operator observations, not model/resource qualification.
That A6000 probe does not describe the new four-Pascal allocation. New node
RAM/storage/capacity and every card's VRAM require fresh measurement. One host
process shares caches across four GPU replicas; four full host-cache copies
are not created. Per-card memory limits remain independent.

Large working NPY/PT payloads use immutable byte buffers owned by the allocated
Python process. NumPy views share those buffers. The kernel frees them on exit
or kill; this does not leave a large shared cache between allocations.
Small JSON metadata can remain under the working namespace. All scientific
selections, prediction arrays, moments/witnesses, bank recipes and journals stay
durable in the new HOME execution root. Full optimizer restarts stay durable
while incomplete and retire only after verified publication.

Dense banks are regenerated from the selected RAW producer when needed. Every
reconstructed shard, normalization, witness and full manifest must match its
frozen hashes. No target approximation or dataset replacement is permitted.
Cold preparation/export costs belong in admission. No old data cleanup is part
of this procedure.

## Completed FUSION diagnostic; optional isolated repeat

Job362209 at6f20e5af completed on gpu1703 in00:06:51. Its source-bound receipt
passed FUSION280/316 for two full/tail updates with CPU snapshot restoration.
The probe took212.5s and measured141.76 GiB process RSS/HWM despite125G requested.
GPU0 allocated/reserved7.13/9.67 GiB; GPUs1-3 allocated/reserved7.08/9.58 GiB.
This synthetic endpoint stress is not a real-role admission profile; the85%
per-card rule still applies to actual required measurements. Successful exit
does not show that Slurm enforced the smaller host request. The full technical
qualification below is the next step, now with192 GiB host RAM and an isolated
synthetic child that exits before real preparation. An additional FUSION-only
repeat is optional; the block below is retained for diagnosis and also requests192 GiB.

Job362009 atbbc7fa61 passed B00/280, OFFLINE/316 and CONCAT/596, then received
signal9 after FUSION/280+316 started. No FUSION pass or final success receipt
exists. Its125G request and02:00:00 ceiling are confirmed; kill cause is unknown.
The optional command isolates FUSION and records process/node/cgroup/GPU allocator
observations and construction/full-update/restore/tail phases durably as it runs. It keeps
the same model/profilev3, batch/support, precision and four cards with a192 GiB request.
Do not infer a host OOM solely from the prior signal9. Missing counters remain
unknown. A targeted pass cannot substitute for the full required qualification.

Job361115 at7c2e7ceb completed preparation in63523.2s but failed OFFLINE restart
device placement and CONCAT GPU memory. It cannot pass qualification as submitted.
The revised profile v3 copies nonpersistent counters into their existing device
buffers and stores saved activations on CPU without changing view strides,
precision, BN populations, global/local batches or full constituent support.
Neither its memory capacity nor exact CUDA parity is assumed to pass.

If repeating this FUSION-only mechanics job, use the authenticated operator terminal.
It retains actual transport, exact native three-update storage parity and the
small full/tail checkpoint guard, then tests only FUSION's280/316 support bounds
on four allocated1080Ti cards. It reads no jet data, does not perform full physical
preparation, cannot admit science, and does not release the campaign. The two-hour
limit is a ceiling, not a measured runtime. Preserve the old execution roots.
Use the final pushed40-character repair commit supplied by the implementation
handoff. Preserve all old diagnostic roots.

```bash
bash <<'BASH'
set -euo pipefail
klist -s || kinit rlyang </dev/tty
BASE=/cs/home/rlyang/hlt_u100_pairs
REPO="$BASE/code_65952ed3"
COMMIT=REPLACE_WITH_EXACT_PASCAL_COMMIT
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT_DIR="$BASE/code_td600k_${COMMIT:0:8}"
RUN_DIR="$BASE/runs/td600k_${COMMIT:0:8}_fusion_mechanics_r1"
PYTHON="$BASE/environment_pair_hydra_v1/venv/bin/python"
if [[ -e "$RUN_DIR" || -L "$RUN_DIR" ]]; then
    printf 'Run directory already exists; preserve it: %s\n' "$RUN_DIR" >&2
    exit 1
fi
git -C "$REPO" fetch origin refs/heads/codex/td600k-campaign-qualification
[[ "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$COMMIT" ]]
if [[ ! -e "$PROJECT_DIR" && ! -L "$PROJECT_DIR" ]]; then
    git -C "$REPO" -c core.autocrlf=false worktree add --detach "$PROJECT_DIR" "$COMMIT"
fi
[[ "$(git -C "$PROJECT_DIR" rev-parse HEAD)" = "$COMMIT" ]]
[[ -z "$(git -C "$PROJECT_DIR" -c core.autocrlf=false status --porcelain=v1 --untracked-files=all)" ]]
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 NCCL_P2P_DISABLE=1
LIBRARY_DIR="$("$PYTHON" -I -B -c 'import sys; print(sys.base_prefix + "/lib")')"
export LD_LIBRARY_PATH="$LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  "$PYTHON" -I -u -B "$PROJECT_DIR/scripts/luka_target_diversity_600k_hydra.py" runtime-preflight --root "$RUN_DIR"
sbatch --parsable --partition=gpus --account=default --qos=normal \
  --nodes=1 --ntasks=1 --gres=gpu:geforce_gtx_1080_ti:4 \
  --cpus-per-task=8 --mem=196608M --time=02:00:00 --export=NONE --chdir="$PROJECT_DIR" \
  --job-name=td6-fusionmem --comment="td600k-fusionmem-${COMMIT:0:8}" \
  --output="$RUN_DIR/mechanics-%j.out" \
  "$PROJECT_DIR/sbatch/luka_target_diversity_600k_hydra_qualify.sh" \
  "$RUN_DIR" "$PROJECT_DIR" "$PYTHON" mechanics "$LIBRARY_DIR" teacher_FUSION_s10 \
  | tee "$RUN_DIR/mechanics-submission.txt"
printf 'Run directory: %s\n' "$RUN_DIR"
BASH
```

The last phase is printed to the job log. Every2s and at phase boundaries,
immutable observations appear under
`technical/qualification/memory/teacher_FUSION_s10/`. Each completed shape's
measurement is published under `technical/qualification/mechanics_probes/`
before the next shape starts. A later kill cannot publish overall success.
Refresh filesystem access with `kinit rlyang </dev/tty` if reads report
Key has expired; enter credentials only in the operator's terminal.

With the exact RUN_DIR and PYTHON from the selected block, inspect the most
recent observations using standard-library JSON only (no jet or tensor reads):

```bash
"$PYTHON" -I -B - "$RUN_DIR" <<'PY'
import json, sys
from pathlib import Path
folder = Path(sys.argv[1])/'technical/qualification/memory/teacher_FUSION_s10'
files = sorted(folder.glob('*.json'))
print('Retained observations:', len(files))
for path in files[-3:]:
    row = json.loads(path.read_text())
    print('Sequence:', row['sequence'], 'Phase:', row['stage'], 'Event:', row['event'])
    print('Memory:', json.dumps(row['memory']))
    print('GPU allocator:', json.dumps(row['gpu_allocator']))
PY
```

## Exact source and full technical qualification

The FUSION-only diagnostic passed; its host-memory peak motivates the larger
request. The full command below explicitly requires all four conservative shape
probes in a separate Python child before particles. The child must exit
successfully, releasing its process-owned allocator caches before the parent
initializes CUDA or loads inputs. Both processes use the same single allocation.
The parent still
prepares/authenticates all scientific input metadata and runs real original-role
miniatures. Full preparation now logs physical rows every16384 and tree rows
every8192, including final counts. It is still expensive CPU/I/O work; no speedup
is claimed. This block uses a separate fresh run root.

Job360805 at3ac52c79 failed on gpu1702 after00:01:31 in its first synthetic
forward, before real jet preparation. The repaired transport profile restores
the established NCCL_P2P_DISABLE=1 requirement and stages ordinary inter-GPU
copies through CPU. The old failed root is retained. The new early guard checks
exact synthetic bytes and copy gradients before any model/data work; subsequent
native/full original-role qualification is still required.

The user requested switching the full campaign to four GTX1080Ti GPUs per fit.
Use the new four-Pascal source/profile for qualification and all122 fresh fits.
The earlier3b449fe2/33de89df single-A6000 blocks are superseded for this purpose.
Their roots and any existing jobs are preserved; no cancellation is implied.
Global128 updates split32/card; tail64 splits16/card. Normalization, padding,
RNG and32-row EMA BN calibration are explicitly pinned in the revised plan.

Job354759 at source3b449fe2 failed its runtime guard:1 completed check,
24 technical failures and48 dependent blocked checks. A CPU probe reproduced
import-dependent metadata discovery without changed installed runtime bytes.
The repair uses ENVIRONMENT/v2 and a data-free CPU preflight. Preserve
`runs/td600k_3b449fe2_r1`; do not modify its source/environment or reuse its v1
receipts. The login-node RTX5060 warning is separate from the job's A6000.

`PROJECT_DIR` must be a clean checkout of the final pushed implementation commit.
The implementation handoff must provide that exact commit before executing the
commands below. Do not substitute the current dirty development checkout.
Keep the existing qualified venv unchanged until its actual parity is measured.

From the operator's authenticated login terminal, use the exact40-character
four-Pascal commit supplied in the implementation handoff below. The placeholder is
intentional: the document cannot contain the identity of its own Git commit.
The live handoff supplies a complete pinned copy/paste block. This fetches into
the existing shared Git checkout and creates a separate detached checkout.
It authenticates pushed source and runs a CPU-only native/optimizer preflight
before submitting exactly one technical job. A read-only node inventory also
requires known capacity for four1080Ti cards and196608 MiB on one node.
If preflight or capacity checking fails, no GPU job is
submitted. It reads no jet data and makes no optimizer update. The allocated
job repeats the same check before full population preparation.
It then runs a small synthetic four-GPU full/tail update check before reading
jet particles. This catches basic GPU/transport errors early; its disposable
receipt cannot satisfy real-data or resource qualification.

```bash
bash <<'BASH'
set -euo pipefail
klist -s || kinit rlyang </dev/tty
BASE=/cs/home/rlyang/hlt_u100_pairs
REPO="$BASE/code_65952ed3"
COMMIT=REPLACE_WITH_EXACT_PASCAL_COMMIT
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT_DIR="$BASE/code_td600k_${COMMIT:0:8}"
RUN_DIR="$BASE/runs/td600k_${COMMIT:0:8}_r1"
PYTHON="$BASE/environment_pair_hydra_v1/venv/bin/python"
if [[ -e "$RUN_DIR" || -L "$RUN_DIR" ]]; then
    printf 'Run directory already exists; preserve it and inspect before retrying: %s\n' "$RUN_DIR" >&2
    exit 1
fi
git -C "$REPO" fetch origin refs/heads/codex/td600k-campaign-qualification
[[ "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$COMMIT" ]]
if [[ ! -e "$PROJECT_DIR" && ! -L "$PROJECT_DIR" ]]; then
    git -C "$REPO" -c core.autocrlf=false worktree add --detach "$PROJECT_DIR" "$COMMIT"
fi
[[ "$(git -C "$PROJECT_DIR" rev-parse HEAD)" = "$COMMIT" ]]
[[ -z "$(git -C "$PROJECT_DIR" -c core.autocrlf=false status --porcelain=v1 --untracked-files=all)" ]]
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_P2P_DISABLE=1
LIBRARY_DIR="$("$PYTHON" -I -B -c 'import sys; print(sys.base_prefix + "/lib")')"
export LD_LIBRARY_PATH="$LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  "$PYTHON" -I -u -B "$PROJECT_DIR/scripts/luka_target_diversity_600k_hydra.py" runtime-preflight --root "$RUN_DIR"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  "$PYTHON" -I -u -B "$PROJECT_DIR/scripts/luka_target_diversity_600k_hydra.py" site-inventory --memory-mib 196608
sbatch --parsable --partition=gpus --account=default --qos=normal \
  --nodes=1 --ntasks=1 --gres=gpu:geforce_gtx_1080_ti:4 --cpus-per-task=8 --mem=196608M \
  --time=2-00:00:00 --export=NONE --chdir="$PROJECT_DIR" \
  --job-name=td6-qualification --comment="td600k-technical-${COMMIT:0:8}" \
  --output="$RUN_DIR/qualification-%j.out" \
  "$PROJECT_DIR/sbatch/luka_target_diversity_600k_hydra_qualify.sh" \
  "$RUN_DIR" "$PROJECT_DIR" "$PYTHON" campaign "$LIBRARY_DIR" \
  "$BASE/datasets/luka_qcdrun2com_higgs2p_sb_v1" \
  "$BASE/runs/balanced_reco_600k_dc5920f0_r1/population" \
  /dev/shm/rlyang_td600k 90 | tee "$RUN_DIR/qualification-submission.txt"
printf 'Run directory: %s\n' "$RUN_DIR"
BASH
```

The technical job prepares/authenticates full scientific cache metadata once,
discards the large rebuildable buffers, and uses a separate disposable subset
with at least6000 TRAIN rows/class, all120 cells and allowed maximum-support
witnesses. It executes all24 teacher/reference and49 student architecture/
objective paths, the installed-Weaver/EMA/BN/contrastive checks, exact interrupted
resume, exact cold bank regeneration, and CPU helper measurements. It seals
verification before releasing process RAM. No scientific fit is initialized
from these disposable weights or targets. The request is four GTX1080Ti GPUs,
8 CPUs,196608 MiB (192 GiB) RAM and48 hours; actual costs still require measurement.
Scientific RESOURCES/v3 requests derive from each measured profile at85% RAM,
with a125 GiB floor and upward16 GiB rounding above it, rather than forcing
all122 jobs to use192 GiB. Node eligibility and actual worker requests are checked.

The CPU check hides the login GPU only for that command; the batch job receives
its four allocated GTX1080Ti GPUs normally. The existing venv and Run-2 dataset are reused.
This preflight does not remove the need to repeat genuine GPU qualification.

Retain its exact returned job ID and fresh logs/accounting. A source change or
an interrupted unsealed technical run needs a separately identified technical
execution; do not overwrite old receipts. Use a fresh run root before science
if qualification must be repeated. Finite poor classification does not stop
rows; technical failures block only their true dependent branches.

Read-only monitoring:

```bash
"$PYTHON" -I -B "$PROJECT_DIR/scripts/luka_target_diversity_600k_hydra.py" qualification-progress --root "$RUN_DIR"
"$PYTHON" -I -B "$PROJECT_DIR/scripts/luka_target_diversity_600k_hydra.py" admission-plan --root "$RUN_DIR"
```

The second operation requires complete sealed qualification. Saved observations
are distinct from current scheduler state. Query Slurm by the exact accepted
technical ID when reporting a live status.

## Admission without scientific release

Resource candidates retain measurements before rejection. Admit GPU/RAM only
within85% of the request and the declared conservative whole-fit time bound.
Include full scientific input preparation, cold required-parent regeneration,
validation, all EMA/BN passes, diagnostics and publication.

Create a storage-allocation evidence JSON for the exact new persistent root,
using fresh available bytes/quota evidence. Its format is:

```json
{
  "contract": "TD600K_OPERATOR_STORAGE_ALLOCATION/v1",
  "root": "/absolute/new/campaign/root",
  "available_bytes": 21474836480,
  "evidence": "Actual operator-confirmed available allocation and the exact supporting command output",
  "confirmed": true
}
```

The example20-GiB budget is a format example, not a measured allocation or a
request to reserve/delete data. Admission clamps it to fresh filesystem space
and requires the complete measured persistent upper inventory plus headroom.

```bash
"$PYTHON" -I -u -B "$PROJECT_DIR/scripts/luka_target_diversity_600k_hydra.py" admit --root "$RUN_DIR" --quota-evidence /absolute/path/to/storage_allocation.json
"$PYTHON" -I -B "$PROJECT_DIR/scripts/luka_target_diversity_600k_hydra.py" dry-run --root "$RUN_DIR"
```

Successful admission publishes immutable controls, SPEC and the complete
122-fit +2-helper COMMAND_PLAN. It submits no scientific job. Review the exact
commit, source hashes, dataset/recipe, resource requests, storage bounds, true
producer DAG and all qualification evidence before separate full-campaign
authorization. This runbook does not grant that authorization.

## Retained outcomes and exact recovery

`progress` and `results` read saved metadata/report checksums. `verify` audits
retained payloads and lineage; RAM banks are not regenerated by read-only
commands. `uncertainty` uses saved paired validation predictions only; rejection
bootstrap is explicitly requested with `--rejections` and can take substantial
CPU time. None performs final-test inference.

After eventual authorized release, scientific workers independently authenticate
their actual parents, run disposable full128/tail64 startup updates, then create
fresh scientific weights or restore a committed scientific epoch. Ambiguous
scheduler responses keep their exclusive claims. `reconcile` requires an exact
candidate job ID and fresh matching accounting. `resume-plan --exact-accounting`
requires terminal exact prior IDs and same-source valid epochs; `resume` submits
only a matching explicit plan under the existing authorization grant. Published
fits with retired optimizer states are verified rather than retrained.

Cancel no job without a separate exact-ID instruction. Do not infer any current
job state from research handoff snapshots or saved progress.
