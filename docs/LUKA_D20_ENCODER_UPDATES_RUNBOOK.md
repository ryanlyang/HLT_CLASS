# Isolated D20 encoder-update diagnostic on Hydra

This measures current full-campaign encoder gradients and genuine AdamW
updates. It does not train a model or access validation/test particles.
Existing fits continue unchanged. It cannot reconstruct the old600k seed10
optimizer trajectory from a selected native-only checkpoint.

Default tasks: `D20_s20`, `D20_EMB25_s20`, `D20_s22`. Registration copies each
latest committed full state before queueing. Completed fits normally retire
that state; an ineligible default fails registration, never silently substitutes
selected weights. Prefer snapshots after epoch3 to investigate active
reconstruction. Earlier snapshots correctly report zero scheduled influence.

Commit and push the isolated diagnostic first. The prepared patch
`tmp/d20_encoder_updates_queue.patch` excludes unrelated local work, including
unrelated portions of shared documentation. In local PowerShell:

```powershell
function Invoke-ProbeGit {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw "git failed: $args" }
}
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) { throw 'Preserve and review existing staged changes first' }
Invoke-ProbeGit apply --cached --check --whitespace=nowarn tmp/d20_encoder_updates_queue.patch
Invoke-ProbeGit apply --cached --whitespace=nowarn tmp/d20_encoder_updates_queue.patch
Invoke-ProbeGit diff --cached --stat
Invoke-ProbeGit commit -m 'Add isolated D20 encoder gradient and AdamW update diagnostic'
Invoke-ProbeGit push origin main
```

Then run once in your authenticated Hydra terminal:

```bash
bash <<'BASH'
set -euo pipefail
BASE=/cs/home/rlyang/hlt_u100_pairs
REPO="$BASE/code_65952ed3"
git -C "$REPO" fetch origin main
COMMIT="$(git -C "$REPO" rev-parse origin/main)"
git -C "$REPO" cat-file -e "$COMMIT:scripts/launch_luka_d20_encoder_updates.sh"
PROJECT="$BASE/code_d20_encoder_updates_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
bash "$PROJECT/scripts/launch_luka_d20_encoder_updates.sh" "$COMMIT"
BASH
```

The detached log prints captured epochs, actual batch-script dry runs, two
submitted IDs and `LAUNCHER_EXIT=0`. Interrupting `tail` only stops the view.
CPU preparation requests4CPUs/32768MiB/2hours, then one probe requests
4GTX1080Ti/12CPUs/96000MiB/1hour. These are limits, not measured remote ETAs.
Only1024 balanced TRAIN draws are decoded, using their unique particle rows;
no full particle-cache rebuild. Initial space admission is3GiB, including2GiB
output allowance; no later HOME space recheck is installed.

To explicitly choose different eligible registered D20 tasks, append one to
three task names to the launcher invocation. Do not relaunch an existing root
or retry an uncertain submission; preserve its durable response and reconcile
exact scheduler IDs first. No cancellation, holds or automatic resubmission.
For an explicitly chosen fresh capture after resolving a failed registration
or after an earlier probe finishes, set `D20_PROBE_ATTEMPT=2` on the launcher
invocation. Attempt numbers choose fresh output roots, never resume a model.
Do not use a new attempt to bypass unresolved submission uncertainty.

For saved measurements, substitute the actual pushed commit prefix:

```bash
bash <<'BASH'
set -euo pipefail
BASE=/cs/home/rlyang/hlt_u100_pairs
SHORT=REPLACE_WITH_ACTUAL_COMMIT_PREFIX
ATTEMPT=1
export PROJECT_DIR="$BASE/code_d20_encoder_updates_$SHORT"
export ENV_DIR="$BASE/environment_pair_hydra_v1/venv"
source "$PROJECT_DIR/sbatch/luka_d20_encoder_updates_common.sh"
"$ENV_DIR/bin/python" -I -u -B "$PROJECT_DIR/scripts/luka_d20_encoder_updates.py" \
    results --spec "$BASE/runs/d20_encoder_updates_${SHORT}_r${ATTEMPT}/campaign_spec.json"
BASH
```

The table reports reconstruction/base gradient norm ratio, gradient cosine,
incremental AdamW update/base update ratio, and cosine between updates with/
without reconstruction. A ratio0.01 means1% of the base norm. Detailed layer
groups, losses, tap VJPs, position, measured time and per-rank production parity
are in `measurements/<task>/<batch>.json`. Null zero-norm cosines and zero
influence are valid results. Coefficient0 is a same-checkpoint counterfactual,
not a trained EMB0 model. Four batches are a small diagnostic sample, not AUC
uncertainty estimates.

Tiny gradients suggest checking relative loss strength; opposed gradients
suggest conflicting supervision. Appreciable update changes with matching AUC
suggest the bottleneck is not simply a washed-out reconstruction gradient.
None of these observations alone establishes the historical seed10 cause.
