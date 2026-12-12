# TD600K operator runbook

Status: implementation under local validation; real Hydra model qualification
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

## Exact source and technical qualification

`PROJECT_DIR` must be a clean checkout of the final pushed implementation commit.
The implementation handoff must provide that exact commit before executing the
commands below. Do not substitute the current dirty development checkout.
Keep the existing qualified venv unchanged until its actual parity is measured.

From the operator's authenticated login terminal, define the concrete checkout
and a new campaign-owned run directory. Bind pushed source before the batch job,
so the worker does not require interactive Git credentials:

```bash
BASE=/cs/home/rlyang/hlt_u100_pairs
PROJECT_DIR=/absolute/path/to/the/exact/committed/checkout
RUN_DIR="$BASE/runs/td600k_<source_commit_prefix>_r1"
PYTHON="$BASE/environment_pair_hydra_v1/venv/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
LIBRARY_DIR="$($PYTHON -I -B -c 'import sys; print(sys.base_prefix + "/lib")')"
export LD_LIBRARY_PATH="$LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PYTHON" -I -u -B "$PROJECT_DIR/scripts/luka_target_diversity_600k_hydra.py" bind-source --root "$RUN_DIR"
```

The technical job prepares/authenticates full scientific cache metadata once,
discards the large rebuildable buffers, and uses a separate disposable subset
with at least6000 TRAIN rows/class, all120 cells and allowed maximum-support
witnesses. It executes all24 teacher/reference and49 student architecture/
objective paths, the installed-Weaver/EMA/BN/contrastive checks, exact interrupted
resume, exact cold bank regeneration, and CPU helper measurements. It seals
verification before releasing process RAM. No scientific fit is initialized
from these disposable weights or targets.

Initial technical request, subject to actual site acceptance:

```bash
sbatch --parsable --partition=gpus --account=default --qos=normal \
  --gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=8 --mem=128000M \
  --time=2-00:00:00 --export=NONE --chdir="$PROJECT_DIR" \
  --job-name=td6-qualification --comment=td600k-technical-qualification \
  --output="$RUN_DIR/qualification-%j.out" \
  "$PROJECT_DIR/sbatch/luka_target_diversity_600k_hydra_qualify.sh" \
  "$RUN_DIR" "$PROJECT_DIR" "$PYTHON" campaign "$LIBRARY_DIR" \
  "$BASE/datasets/luka_qcdrun2com_higgs2p_sb_v1" \
  "$BASE/runs/balanced_reco_600k_dc5920f0_r1/population" \
  /dev/shm/rlyang_td600k 90
```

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
