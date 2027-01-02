# HLT graph classifier plus M0HLT on Oscar

This control trains the same T02 architecture on **HLT p4**, then scans
one shared logit mixture with M0HLT. It uses the same frozen natural
validation jets and equal-class TRAIN sampler as the completed Run2
campaign. It is separate from W25/W35/W45 and never cancels/restarts an
existing fit. See the [plan](plans/RUN2_HLT_GRAPH_ENSEMBLE_OSCAR_PLAN.md)
and [v1 contract](contracts/RUN2_HLT_GRAPH_ENSEMBLE.md).

All five flavors share a single graph fraction alpha. The grid is0–100%
in1% steps, with RAW mean R50 recovery as the primary validation objective.
EMA has a separate secondary scan with EMA anchors. The report keeps all
101 weights, selected/endpoints' AUC, accuracy, CE and R30, and original
DE000 comparisons. A good validation mixture would need a later frozen
test evaluation. Deployment uses two HLT networks and HLT tree building.

## Commit the separate control

After committing the fine-weight campaign, stage only the control files:

```powershell
git add -- src/hlt_classification/run2_hlt_graph scripts/run2_hlt_graph.py scripts/queue_run2_hlt_graph.sh sbatch/run_run2_hlt_graph.sh tests/test_run2_hlt_graph.py docs/plans/RUN2_HLT_GRAPH_ENSEMBLE_OSCAR_PLAN.md docs/contracts/RUN2_HLT_GRAPH_ENSEMBLE.md docs/RUN2_HLT_GRAPH_ENSEMBLE_OSCAR_RUNBOOK.md
git diff --cached --check
git diff --cached --stat
git commit -m "Add HLT T02 and M0HLT validation ensemble control"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git push origin HEAD:main
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
git rev-parse HEAD
```

Preserve unrelated workspace changes. Shared HANDOFF/source-map entries
can be selectively staged with `git add -p`. All three control phases must
use the same pushed commit. The existing fine-weight checkout stays fixed.

## Run the dense CPU benchmark first

Paste this in Oscar. The benchmark submits30 CPU source probes and one
CPU report. It uses no GPU. A later miniature is a separate submission.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_run2_t02_4e435357"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
read -r -p 'Pushed 40-character HLT graph commit: ' COMMIT </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
read -r -p 'Unreserved HOME GiB (minimum 6): ' HOME_GIB </dev/tty
read -r -p 'Unreserved scratch GiB (minimum 12): ' SCRATCH_GIB </dev/tty
[[ "$HOME_GIB" =~ ^[0-9]+$ && "$SCRATCH_GIB" =~ ^[0-9]+$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_hlt_graph_${COMMIT:0:8}"
ROOT="$BASE/checkpoints/run2_hlt_graph_${COMMIT:0:8}_r1/benchmark"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
[[ -z "$(git -C "$PROJECT" status --porcelain --untracked-files=all)" ]]
source "$PROJECT/sbatch/run2_campaign_environment.sh"
bash "$PROJECT/scripts/queue_run2_hlt_graph.sh" "$COMMIT" benchmark r1 "$HOME_GIB" "$SCRATCH_GIB"
REVIEW=$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["content_hash"])' "$ROOT/submit_1/review.json")
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_hlt_graph.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_HLT_GRAPH_TECHNICAL_V1
printf 'CPU benchmark queued: %s/benchmark.json\n' "$ROOT"
squeue --me -o '%.12i %.30j %.12T %.10M %R'
BASH
```

The benchmark measures the new HLT tree construction **including** parity
against saved M0HLT tokens. It includes dense beginning/middle/end windows
and the highest HLT-multiplicity ordinary jet for every source. No test
particles or full training are selected. Exact parent and payload checks
are retained; path existence cannot substitute for them.

## Run the genuine technical miniature

Enter the same commit again and set the currently unreserved quota.
Miniature budget is6 HOME/16 scratch GiB.
The helper prints and authenticates its exact resources before submission.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
read -r -p 'Same pushed 40-character HLT graph commit: ' COMMIT </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_hlt_graph_${COMMIT:0:8}"
read -r -p 'Unreserved HOME GiB (minimum 6): ' HOME_GIB </dev/tty
read -r -p 'Unreserved scratch GiB (minimum 16): ' SCRATCH_GIB </dev/tty
[[ "$HOME_GIB" =~ ^[0-9]+$ && "$SCRATCH_GIB" =~ ^[0-9]+$ ]]
source "$PROJECT/sbatch/run2_campaign_environment.sh"
ROOT="$BASE/checkpoints/run2_hlt_graph_${COMMIT:0:8}_r1/mini"
bash "$PROJECT/scripts/queue_run2_hlt_graph.sh" "$COMMIT" mini r1 "$HOME_GIB" "$SCRATCH_GIB"
REVIEW=$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["content_hash"])' "$ROOT/submit_1/review.json")
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_hlt_graph.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_HLT_GRAPH_TECHNICAL_V1
printf 'HLT graph technical miniature queued: %s\n' "$ROOT"
BASH
```

The DAG prepares the6144 TRAIN/768 validation subset, seals shared TRAIN
statistics, checks B128/149-node L40S capacity, runs epoch one in one job,
resumes epoch two in a separate job, and executes the101-weight CPU report.
Unresolved mini rejections are expected with small counts and never fail
qualification. Numerical integrity, source, role, restart, export and
resource checks must pass.

## Full fit after benchmark and miniature complete

Use the same commit. Full registration replays the actual benchmark,
capacity, independent restart, RAW/EMA exports, report and exact Slurm
completion bindings. It projects full training and CPU-sweep walltime,
GPU memory and durable/scratch storage. Enter unreserved quota after
allowing for other campaigns; the exact full budget is printed dynamically.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
read -r -p 'Same pushed 40-character HLT graph commit: ' COMMIT </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT="$BASE/source/HLT_Classification_run2_hlt_graph_${COMMIT:0:8}"
read -r -p 'Unreserved HOME GiB: ' HOME_GIB </dev/tty
read -r -p 'Unreserved scratch GiB: ' SCRATCH_GIB </dev/tty
[[ "$HOME_GIB" =~ ^[0-9]+$ && "$SCRATCH_GIB" =~ ^[0-9]+$ ]]
source "$PROJECT/sbatch/run2_campaign_environment.sh"
ROOT="$BASE/checkpoints/run2_hlt_graph_${COMMIT:0:8}_r1/full"
bash "$PROJECT/scripts/queue_run2_hlt_graph.sh" "$COMMIT" full r1 "$HOME_GIB" "$SCRATCH_GIB"
REVIEW=$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["content_hash"])' "$ROOT/submit_1/review.json")
"$RUNTIME/bin/python" -I -u -B "$PROJECT/scripts/run2_hlt_graph.py" submit \
    --root "$ROOT" --home-gib "$HOME_GIB" --scratch-gib "$SCRATCH_GIB" \
    --review "$REVIEW" --authorize AUTHORIZE_RUN2_HLT_GRAPH_FULL_V1
printf 'Full HLT graph fit and validation sweep queued: %s\n' "$ROOT"
BASH
```

This is30 full CPU preparations, seal, **one20-epoch graph fit**, and one
CPU validation sweep. It does not retrain M0HLT or infer new M0HLT scores.
L40S jobs exclude gpu3003/gpu3105 and use one whole-fit allocation. Final
test remains sealed. No automatic stopping based on scientific quality.

Each block prints its exact study root. Read `results.txt` under the full
root after the report completes, or use the CLI `status --root` with that
absolute root and the printed source checkout.

Never retry an ambiguous partial submission blindly. Inspect its exact
REQUEST/JOB/LEDGER receipts first. A single technically failed task can
leave downstream dependencies unsatisfied; preserve completed artifacts.
