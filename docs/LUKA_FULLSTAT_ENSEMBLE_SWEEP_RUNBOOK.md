# Five-model validation ensemble sweep on Oscar

This searches 1,001 logit-weight combinations using the original natural
500,000 validation jets. The objective is **mean linear R50 recovery**, giving
equal weight to bb, cc, ss, qq and gg. All ten signal classes are displayed;
the five classes with censored reference rejection cannot supply finite recovery.

| Weight position | Fixed student | Selected epoch |
|---|---|---:|
| 1 | Six-teacher, subclass enabled | 17 |
| 2 | Multi3 + contrastive | 17 |
| 3 | Multi3 + contrastive + subclasses | 17 |
| 4 | Fine-tuned DE000 | Added 6 |
| 5 | Previous split-head DE000 | 16 |

Weights are nonnegative, sum to one, and change in steps of 0.1. Zero weights
allow smaller ensembles. The historical 50/50 first-two ensemble, equal-five,
and each individual model are included. The report also shows the combination
with the highest worst-class recovery, so a good mean does not hide regressions.
One weight per model applies to every class and jet. Deployment would require
every student with nonzero weight; this is not a single-network improvement.

The already-viewed final-test results are not used by this program. This is an
exploratory validation search after that test was opened, and the selected
weights do not inherit the old ensemble's independent-test claim. No inference,
training, teacher targets, raw datasets or GPU are needed. The source only
decodes fixed `validation_predictions.npz` paths after checking saved outputs.

Authority: [plan](plans/LUKA_FULLSTAT_ENSEMBLE_SWEEP_PLAN.md) and
[v1 contract](contracts/LUKA_FULLSTAT_ENSEMBLE_SWEEP.md).

## Commit and push locally

From the repository's PowerShell terminal, stage these new files explicitly.
Keep unrelated existing staged changes out of this commit; inspect the staged
diff before committing.

```powershell
git add -- src/hlt_classification/operations/fullstat_ensemble_sweep.py scripts/evaluate_luka_fullstat_ensemble_sweep.py sbatch/run_luka_fullstat_ensemble_sweep.sh tests/test_fullstat_ensemble_sweep.py docs/plans/LUKA_FULLSTAT_ENSEMBLE_SWEEP_PLAN.md docs/contracts/LUKA_FULLSTAT_ENSEMBLE_SWEEP.md docs/LUKA_FULLSTAT_ENSEMBLE_SWEEP_RUNBOOK.md
git diff --cached --stat
git commit -m "Add validation R50 ensemble weight sweep for five FullStat students"
git push origin main
git rev-parse HEAD
```

## Submit on Oscar

Paste this block on an Oscar login node. Enter the newly pushed 40-character
commit, not an old training commit. It creates a clean detached source worktree
and submits one **CPU batch job: four cores, 16 GiB, two-hour limit**. There is
no preliminary GPU job. `sbatch --test-only` is a scheduling/request check and
does not submit another job.

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_balanced_ff22b20f"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
read -r -p 'Pushed 40-character ensemble-sweep commit: ' COMMIT </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
PROJECT="$BASE/source/HLT_Classification_ensemble_sweep_${COMMIT:0:8}"
OUT="$BASE/reports/fullstat_ensemble_sweep_${COMMIT:0:8}_r1"
LAUNCH="${OUT}.launch"
[[ ! -e "$OUT" && ! -L "$OUT" && ! -e "$LAUNCH" && ! -L "$LAUNCH" ]] || {
    echo 'STOP: existing analysis or submission records; inspect before submitting again.'
    exit 1
}
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
[[ -z "$(git -C "$PROJECT" status --porcelain --untracked-files=all)" ]]
test -x "$RUNTIME/bin/python"
mkdir -p -- "$BASE/reports"
mkdir -- "$LAUNCH"

/usr/bin/python3 -I -B - "$PROJECT" "$COMMIT" "$BASE/checkpoints" "$OUT" "$RUNTIME" "$LAUNCH" <<'PY'
import json
import os
from pathlib import Path
import re
import subprocess
import sys

project, commit, checkpoints, output, runtime, launch = sys.argv[1:]
env = {k: v for k, v in os.environ.items()
       if not k.startswith(('SBATCH_', 'SLURM_'))}
command = [
    'sbatch', '--parsable', '--account=default', '--partition=batch',
    '--nodes=1', '--ntasks=1', '--cpus-per-task=4', '--mem=16G',
    '--time=02:00:00', '--export=NONE', '--job-name=lukafsens_sweep',
    '--chdir='+project, '--output='+launch+'/sweep-%j.out',
    project+'/sbatch/run_luka_fullstat_ensemble_sweep.sh',
    project, commit, checkpoints, output, runtime,
]
with (Path(launch)/'command.json').open('x') as f:
    json.dump(command, f, indent=2)
subprocess.run([command[0], '--test-only', *command[1:]], env=env, check=True)
# Record that submission is being attempted before contacting Slurm.
(Path(launch)/'submission_attempt').touch(exist_ok=False)
result = subprocess.run(command, env=env, capture_output=True, text=True)
with (Path(launch)/'submission_result.json').open('x') as f:
    json.dump(dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr), f, indent=2)
if result.returncode or not re.fullmatch(r'[1-9][0-9]*(?:;[A-Za-z0-9_-]+)?', result.stdout.strip()):
    raise SystemExit('STOP: inspect submission_result.json and squeue; do not blindly resubmit.')
job = result.stdout.strip().split(';')[0]
(Path(launch)/'job_id').write_text(job+'\n')
print('QUEUED: '+job+' -- CPU validation ensemble sweep', flush=True)
print('You may log off now; Slurm owns the job.', flush=True)
print('Watch: tail -n 60 -F "'+launch+'/sweep-'+job+'.out"')
print('Results: '+output+'/results.txt')
PY
BASH
```

You can disconnect **after `QUEUED: <job ID>` appears**. The computation runs
inside Slurm and survives SSH disconnection. A future `tail -F` is only a view.
If the shell disconnects during submission, inspect the saved attempt/result
and queue before trying again.

## Read the output

Set `OUT` to the printed results directory in a new shell, then:

```bash
cat "$OUT/results.txt"
```

`results.txt` includes the top ten combinations, a compact comparison of all
detailed candidates, accuracy/AUC and their recovery, and R50/R30 tables for all
classes. Each detailed rejection table includes signal/QCD counts, passing-QCD
counts and the change in recovery versus the old 50/50 ensemble.
`grid.csv` contains all 1,001 combinations, with weights as fractions;
`report.json` contains authenticated numeric results and output hashes.
The text tables print weights as percentages in the fixed order above.

Recovery is `100*(student-HLT)/(OFFLINE-HLT)`, evaluated separately for each
metric/class. Negative results remain visible. Zero QCD passing is censored,
not measured infinite rejection. Any candidate with unresolved objective-class
recovery is displayed but not assigned an infinite ranking score.

The seven saved model publications must still exist. Authentication checks
selected checkpoints without deserializing them, prediction/report hashes,
receipt/job bindings, original validation membership/order, AUC selection and
recomputed component metrics. It does not require old teacher banks or replay
full source/training lineage. Missing or mismatched inputs stop the analysis;
the program never substitutes another model or another split.

## Interrupted analysis

The first submission, job `10420279` from commit `76c17327`, stopped while
opening M0HLT's task receipt, before registering the sweep or calculating any
candidate. That source incorrectly assumed `task_receipt.json` for every model.
The repair uses the original anchors' `receipt.json`/`result.report_sha256` and
the five students' `task_receipt.json`/`report_hash`, with checksums still required.

For that failure, commit and push the updated operations module, tests, this
runbook and the ensemble-sweep contract. Run the submission block above with
the **new pushed commit**. The new commit prefix gives it a fresh source and
output directory; preserve the failed launch's records. No retraining,
checkpoint repair, target regeneration or deletion is needed.

Candidate receipts allow the CLI's explicit `--resume` under the same committed
source, runtime versions and input hashes. Use it in a CPU allocation only after
the earlier exact job is terminal. A `running.claim` left by abrupt termination
requires inspection; it is never automatically removed to permit another writer.
A published result is verified and returned, not overwritten. A new grid or
changed model set requires a new analysis recipe/output directory.

## Local verification

Focused tests cover all 1,001 grid points, serial/process-pool equality, exact
signal-rank thresholds and ties, logit pooling, censoring, receipt/role/payload
failures, row-order/identity checks, interrupted restart and publication hashes.
A synthetic 500,000-row local measurement processed 12 candidate weights in
2.45 seconds with one worker (209.8 MiB for the five log-probability arrays).
The 3.4-minute full-grid linear extrapolation excludes input authentication,
detailed metric calculation and cluster variability; it is not an Oscar timing
guarantee. The requested two-hour limit leaves substantial analysis headroom.
No real Oscar predictions or final-test records were opened locally.
