# Queue the EMA LADDER six-model campaign on Oscar

Fresh OFFLINE, M0HLT, CONCAT, UE100, DE050 and DE000 on the new Run 2 dataset.
QCD + five hadronic signals; 200 <= offline pT < 2600 GeV, uncapped 2,488,148
balanced draws/full epoch, batch 256, LR 1e-4, 20 full epochs. Raw and EMA
validation occurs twice per epoch (40 checks). All outgoing embeddings/logits
and the OFFLINE contrastive bank come from selected EMA weights.

Use the existing scratch dataset and persistent HOME runtime. Reserve **24 GiB
free HOME** for new outputs. No persistent particle cache or standalone
preflight job. CONCAT requests one L40S for 72h; other fits one L40S for 48h,
six CPUs and 192000 MiB. Ladder jobs wait for all required selected EMA teachers.
Actual scheduling remains scheduler-controlled. The 72-hour CONCAT allocation
retains the proven single-job execution policy; its measured acceptance includes
the additional validation work. No performance improvement is assumed.

## 1. Commit and push from local PowerShell

Run from the repository. These paths select only the new campaign; review any
already-staged changes before committing. Shared README/HANDOFF/donor-map notes
can be staged separately with `git add -p` to avoid including unrelated edits.

```powershell
git status --short --untracked-files=no
git add -- src/hlt_classification/luka_sixclass_ema_ladder_oscar `
  scripts/luka_sixclass_ema_ladder_oscar.py `
  scripts/launch_luka_sixclass_ema_ladder_oscar.sh `
  scripts/queue_luka_sixclass_ema_ladder_oscar.sh `
  sbatch/run_luka_sixclass_ema_ladder_oscar.sh `
  sbatch/luka_sixclass_ema_ladder_oscar_common.sh `
  tests/test_luka_sixclass_ema_ladder_oscar.py `
  docs/plans/LUKA_SIXCLASS_EMA_LADDER_OSCAR_PLAN.md `
  docs/contracts/LUKA_SIXCLASS_EMA_LADDER_OSCAR.md `
  docs/LUKA_SIXCLASS_EMA_LADDER_OSCAR_RUNBOOK.md `
  docs/LUKA_SIXCLASS_EMA_LADDER_OSCAR_VALIDATION.md
git diff --cached --stat
git commit -m "Add uncapped Oscar EMA teacher ladder with half-epoch validation"
git push origin main
git rev-parse HEAD
```

Copy the final 40-character commit after a successful push.

## 2. Queue from your Oscar terminal

This block actually submits the six science jobs after source, runtime,
population, quota and Slurm dry-review checks. Keep the indicated runtime; do
not use the old purged scratch environment.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="${BASE}/source/HLT_Classification_sixclass_wide_b256_oscar_d534fcfe"
checkquota
read -r -p 'Pushed 40-character EMA LADDER commit: ' COMMIT </dev/tty
read -r -p 'Current free HOME GiB (minimum 24): ' QUOTA </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$QUOTA" -ge 24 ]]
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="${BASE}/source/HLT_Classification_ema_ladder_oscar_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$COMMIT"
bash "$PROJECT/scripts/queue_luka_sixclass_ema_ladder_oscar.sh" "$COMMIT" "$QUOTA"
BASH
```

The launcher detaches before scalar population replay/submission. Once it prints
`DETACHED`, Ctrl-C stops only the log view. Do not launch again. The log ends with
six `SUBMITTED` lines (`luka6ema_` jobs) and `LAUNCHER_EXIT=0` when submission succeeds. An empty
queue before that point may mean registration is still running.

```bash
squeue --me -o '%.18i %.45j %.2t %.10M %R'
```

## 3. Read progress or selected results without queueing anything

This finds exactly one registered EMA ladder campaign. If you later register another,
set `SPEC` to the intended full path instead of using discovery.

```bash
bash <<'BASH'
set -euo pipefail
shopt -s nullglob
BASE=/oscar/home/rlyang/hlt_classification
SPECS=("${BASE}"/checkpoints/luka_sixclass_ema_ladder_oscar_*/campaign_spec.json)
[[ ${#SPECS[@]} -eq 1 ]] || { printf 'Expected one campaign; found %s\n' "${#SPECS[@]}"; exit 1; }
SPEC="${SPECS[0]}"
PROJECT_DIR="$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["project"])' "$SPEC")"
ENV_DIR="${BASE}/environments/new_balanced_oscar_v1"
export PROJECT_DIR ENV_DIR
source "$PROJECT_DIR/sbatch/luka_sixclass_ema_ladder_oscar_common.sh"
"$ENV_DIR/bin/python" -u -B -s "$PROJECT_DIR/scripts/luka_sixclass_ema_ladder_oscar.py" \
    progress --spec "$SPEC" --stage OFFLINE
# Change OFFLINE above to M0HLT, CONCAT, UE100, DE050 or DE000 as needed.
# To print selected completed results instead, use:
# "$ENV_DIR/bin/python" -u -B -s "$PROJECT_DIR/scripts/luka_sixclass_ema_ladder_oscar.py" results --spec "$SPEC"
BASH
```

`results` prints accuracy/AUC, R50/R30, QCD passing counts and recoveries for raw
and EMA on in-range, full and outside validation. It works with partially
completed campaigns; missing anchors print `n/a`. This reads saved metadata and
reports, not checkpoint/prediction payloads. It performs no inference or writes. Epochs such as `4.5` are half-epoch checks.
EMA recoveries use EMA M0HLT/OFFLINE; raw recoveries use raw anchors.

## Explicit continuation after a failure

Preserve the campaign root and all attempt folders. After all prior campaign
jobs are confirmed terminal (including dependent jobs), use the same launcher
with `resume-detach`, original project/commit/root and current free quota:

```bash
bash "$PROJECT/scripts/launch_luka_sixclass_ema_ladder_oscar.sh" resume-detach \
  "$PROJECT" /oscar/scratch/rlyang/datasets/luka_qcdrun2com_higgs2p_sb_v1 \
  "$ROOT" "$COMMIT" "$QUOTA" \
  /oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1 \
  --authorize AUTHORIZE_SIXCLASS_EMA_LADDER_OSCAR_V1
```

These variables must refer to that exact original campaign. The continuation
authenticates all completed results and validation-check states, then submits only unfinished
stages. It does not cancel jobs or overwrite old attempts. An ambiguous sbatch
receipt requires scheduler reconciliation first.

See [validation evidence](LUKA_SIXCLASS_EMA_LADDER_OSCAR_VALIDATION.md) and the
[scientific plan](plans/LUKA_SIXCLASS_EMA_LADDER_OSCAR_PLAN.md).
