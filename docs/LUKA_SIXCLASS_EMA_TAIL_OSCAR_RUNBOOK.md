# Queue the remaining all-EMA ladder on Oscar

This submits **three fresh fits: UE100 -> DE050 -> DE000**. It reuses completed
OFFLINE/M0HLT and early-finalized CONCAT with selected EMA targets. Existing
jobs, including mixed-teacher DE000 job 10243899, and their results remain unchanged.
There are no cancellations and no new OFFLINE, M0HLT or CONCAT fits.

Science: uncapped 2,488,148 draws/epoch, 200--2600 GeV, six classes, batch 256,
LR 1e-4, 20 full epochs maximum, RAW/EMA checks twice per epoch. Main heads
use CE only. Auxiliary embedding/logit heads use EMA targets throughout;
DE000 retains OFFLINE contrastive 0.3. Manual finish is available at every new
stage. The first rung is named `UE100` in the code, not `DE100`.

Allow **16 GiB additional free HOME**. Each stage requests one L40S, 6 CPUs,
192000 MiB and 48 hours. Inputs remain on scratch and are rebuilt in RAM per fit.
The first fit may spend hours preparing inputs, as previous runs did.

## Commit and push from local PowerShell

```powershell
git add src/hlt_classification/luka_sixclass_ema_tail_oscar `
  scripts/luka_sixclass_ema_tail_oscar.py `
  scripts/queue_luka_sixclass_ema_tail_oscar.sh `
  scripts/launch_luka_sixclass_ema_tail_oscar.sh `
  sbatch/run_luka_sixclass_ema_tail_oscar.sh `
  tests/test_luka_sixclass_ema_tail_oscar.py `
  docs/plans/LUKA_SIXCLASS_EMA_TAIL_OSCAR_PLAN.md `
  docs/contracts/LUKA_SIXCLASS_EMA_TAIL_OSCAR.md `
  docs/LUKA_SIXCLASS_EMA_TAIL_OSCAR_RUNBOOK.md `
  docs/LUKA_SIXCLASS_EMA_TAIL_OSCAR_VALIDATION.md
git diff --cached --stat
git commit -m "Continue the all-EMA student ladder from completed teachers"
git push origin main
git rev-parse HEAD
```

Review shared README/HANDOFF/LEGACY_SOURCE_MAP additions separately; those files
already contain unrelated user work. Do not broadly stage that work. The new
namespace includes a full pinned donor inventory and required standalone docs.

## Paste on Oscar

```bash
bash <<'BASH'
set -euo pipefail
BASE=/oscar/home/rlyang/hlt_classification
REPO="$BASE/source/HLT_Classification_ema_ladder_oscar_82b10fb0"
PARENT="$BASE/checkpoints/luka_sixclass_ema_early_oscar_ac354a14_r1/campaign_spec.json"
checkquota
read -r -p 'Pushed 40-character EMA-tail commit: ' COMMIT </dev/tty
read -r -p 'Free HOME GiB, rounded down (minimum 16): ' QUOTA </dev/tty
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ && "$QUOTA" =~ ^[0-9]+$ && "$QUOTA" -ge 16 ]]
test -f "$PARENT"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="$BASE/source/HLT_Classification_ema_tail_oscar_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$COMMIT"
bash "$PROJECT/scripts/queue_luka_sixclass_ema_tail_oscar.sh" \
    "$COMMIT" "$QUOTA" "$PARENT"
BASH
```

The detached launcher authenticates source/runtime, population and completed
EMA teacher payloads, reviews all three resource requests with Slurm test-only,
then submits only these new students. Expect three `SUBMITTED` lines and
`LAUNCHER_EXIT=0`. No dependency on old cancelled students or mixed DE000 exists.
Ctrl-C exits the log viewer, not the detached launcher. Keep its printed log.
Actual full-support GPU memory/timing/parity acceptance remains inside each fit.

## Progress, results and manual finish

In a fresh Oscar shell, initialize from the same pushed tail commit:

```bash
BASE=/oscar/home/rlyang/hlt_classification
read -r -p 'EMA-tail commit: ' COMMIT
export PROJECT_DIR="$BASE/source/HLT_Classification_ema_tail_oscar_${COMMIT:0:8}"
export ENV_DIR="$BASE/environments/new_balanced_oscar_v1"
SPEC="$BASE/checkpoints/luka_sixclass_ema_tail_oscar_${COMMIT:0:8}_r1/campaign_spec.json"
source "$PROJECT_DIR/sbatch/luka_sixclass_ema_ladder_oscar_common.sh"
CLI="$PROJECT_DIR/scripts/luka_sixclass_ema_tail_oscar.py"
```

Read saved progress or completed results without inference:

```bash
"$ENV_DIR/bin/python" -u -B -s "$CLI" progress --spec "$SPEC" --stage UE100
"$ENV_DIR/bin/python" -u -B -s "$CLI" results --spec "$SPEC"
```

Replace `UE100` with the stage currently training. To end its training at the
next half-epoch boundary, publish its selected RAW/EMA states and EMA targets,
and allow the next dependent stage to run:

```bash
"$ENV_DIR/bin/python" -u -B -s "$CLI" finish --spec "$SPEC" --stage UE100 \
    --reason 'Reviewed progress and requested completion'
"$ENV_DIR/bin/python" -u -B -s "$CLI" status --spec "$SPEC" --stage UE100
```

A finish request is durable and cannot be withdrawn. It does not immediately
free the GPU: the current interval, selected inference and teacher export must
finish. It uses the current allocation's resident inputs. Do not use `scancel`
to request successful early completion; failed/cancelled jobs do not release
afterok descendants.

Repeat the original queue command after a launcher interruption using the same
commit/root. Known pending/running jobs are preserved; no duplicates are queued.
An ambiguous submission stops for inspection. For confirmed failed own jobs,
use the fourth wrapper argument `--retry` after all previous own jobs are
terminal. Successfully published fits are reused; committed failed fits resume.
The tool never cancels remaining pending jobs to force a retry.

See the [plan](plans/LUKA_SIXCLASS_EMA_TAIL_OSCAR_PLAN.md),
[contracts](contracts/LUKA_SIXCLASS_EMA_TAIL_OSCAR.md) and
[validation evidence](LUKA_SIXCLASS_EMA_TAIL_OSCAR_VALIDATION.md).
