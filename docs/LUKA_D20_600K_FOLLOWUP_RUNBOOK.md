# Hydra D20 600k follow-up

26 uninterrupted fits plus two checkpoint-mixing evaluations, preserving
existing jobs. [Plan](plans/LUKA_D20_600K_STRENGTH_TIMING_NORMALIZATION_PROPOSAL.md),
[contract](contracts/LUKA_D20_600K_FOLLOWUP.md),
[validation](LUKA_D20_600K_FOLLOWUP_VALIDATION.md).

## Before launch

Commit/push the new package, CLI/launcher, two sbatch helpers, tests, proposal,
contract and documentation. Preserve unrelated dirty work; do not indiscriminately
stage the repository. Deployment requires the exact commit on origin/main.

**Free storage first.** Allowance: 16 GiB outputs plus 2 GiB initial spare.
The user-supplied 2026-12-06 HOME snapshot has only about 19 GiB free while old
jobs are writing. Keep original teachers/starts/results, replay milestones,
dataset/runtime and shared Git objects: these are required dependencies.
For filesystem "Key has expired", run kinit rlyang </dev/tty; enter the password
only in the authenticated Hydra terminal.

## Technical-only acceptance

After pushing, run once. This registers an isolated execution, dry-runs the
entire graph and submits only CPU preparation/discarded GPU acceptance.
**It does not submit a release controller or scientific fits.**
Keep the printed ROOT, PROJECT_DIR and COMMIT:

    bash <<'BASH'
    set -euo pipefail
    BASE=/cs/home/rlyang/hlt_u100_pairs
    REPO="$BASE/code_65952ed3"
    git -C "$REPO" fetch origin main
    COMMIT="$(git -C "$REPO" rev-parse origin/main)"
    git -C "$REPO" cat-file -e "$COMMIT:scripts/luka_d20_followup_hydra.py"
    SHORT="$(printf '%.8s' "$COMMIT")"
    PROJECT_DIR="$BASE/code_d20_followup600k_$SHORT"
    if [[ ! -e "$PROJECT_DIR" && ! -L "$PROJECT_DIR" ]]; then
        git -C "$REPO" worktree add --detach "$PROJECT_DIR" "$COMMIT"
    fi
    ROOT="$BASE/runs/d20_followup600k_$SHORT"
    ROOT="$ROOT"_r1
    ENV_DIR="$BASE/environment_pair_hydra_v1/venv"
    export PROJECT_DIR ENV_DIR
    source "$PROJECT_DIR/sbatch/luka_d20_followup_hydra_common.sh"
    CLI="$PROJECT_DIR/scripts/luka_d20_followup_hydra.py"
    AVAILABLE=$(/usr/bin/python3 -I -B -c 'import shutil,sys; print(shutil.disk_usage(sys.argv[1]).free//2**30)' "$BASE")
    "$ENV_DIR/bin/python" -I -u -B "$CLI" create --root "$ROOT" --commit "$COMMIT" --available-gib "$AVAILABLE"
    "$ENV_DIR/bin/python" -I -u -B "$CLI" queue --spec "$ROOT/campaign_spec.json" --accept-only
    "$ENV_DIR/bin/python" -I -u -B "$CLI" queue --spec "$ROOT/campaign_spec.json" --accept-only \
      --execute --authorize AUTHORIZE_D20_600K_STRENGTH_TIMING_SOLUTIONS_V1
    printf 'ROOT=%s\nPROJECT_DIR=%s\nCOMMIT=%s\n' "$ROOT" "$PROJECT_DIR" "$COMMIT"
    BASH

Registration can take minutes hashing NFS artifacts; do not restart it.
Preparation requests two CPU hours; acceptance requests four GTX1080Ti for
three hours. Inspect logs and successful acceptance.json before release.
Seed-10 parents were complete in supplied output; seed-11 parents were pending.
Only exact current bound jobs or authenticated complete artifacts are used,
never stale/purged historical IDs.

## Release after acceptance

To finish queue-readiness validation without submitting science, first inspect
the actual measured graph through Slurm:

    "$ENV_DIR/bin/python" -I -u -B "$CLI" science-plan --spec "$ROOT/campaign_spec.json"

This command requires successful real acceptance and accounting, then executes
only sbatch --test-only for all31 prospective fit/helper/evaluation/report jobs.
It accepts no --execute option and creates no submission intents or live jobs.
Use this path when validating implementation under a no-science-submission rule.

Load the same ROOT/environment, then:

    "$ENV_DIR/bin/python" -I -u -B "$CLI" release-only --spec "$ROOT/campaign_spec.json"
    "$ENV_DIR/bin/python" -I -u -B "$CLI" release-only --spec "$ROOT/campaign_spec.json" \
      --execute --authorize AUTHORIZE_D20_600K_STRENGTH_TIMING_SOLUTIONS_V1

The CPU controller verifies actual acceptance/accounting/resources, dry-runs
science, then queues 26 independent fits, two mixing helpers, two evaluations
and an afterany report. Mixing helpers alone may wait for old replay parents;
each evaluation waits for its helper. Scientific scores never gate release.

A future fresh execution can use the automatic detached launcher:

    bash "$PROJECT_DIR/scripts/launch_luka_d20_followup_hydra.sh" "$COMMIT" "$AVAILABLE"

Do not use it after technical-only registration created the same ROOT.
It runs once, logs to ROOT.launch/launcher.log and survives disconnect.
Tail is only a viewer; never launch twice.

## Results

With the matching environment loaded:

    for READOUT in RAW RAW_BN EMA05 EMA10 EMA05_START9 EMA10_START9; do
      "$ENV_DIR/bin/python" -I -u -B "$CLI" results --spec "$ROOT/campaign_spec.json" \
        --readout "$READOUT" --rejections --references
    done
    "$ENV_DIR/bin/python" -I -u -B "$CLI" results --spec "$ROOT/campaign_spec.json" \
      --readout EMA05_START9 --common-window --rejections
    "$ENV_DIR/bin/python" -I -u -B "$CLI" curves --spec "$ROOT/campaign_spec.json" \
      --task BAL30_s10 --readout RAW --rejections
    "$ENV_DIR/bin/python" -I -u -B "$CLI" progress --spec "$ROOT/campaign_spec.json"
    "$ENV_DIR/bin/python" -I -u -B "$CLI" mix-results --spec "$ROOT/campaign_spec.json"

Progress uses logged batches; 100% training still needs validation/publication.
Delayed epoch9 is initialization only. Historical delayed-EMA recovery is
unavailable. Completed OFF deltas require both full fits; missing rows stay visible.
The reference section includes the old0/0.3/1.0 strength arms and timing,
embedding and LR controls, distinguished from the26 new fits. References are
authenticated metadata reads, not additional jobs. Pending references leave
the consolidated report provisional; retry the terminal report when they finish.
Same-epoch curves show both the matched OFF and original B5_ON references.

Optional saved-prediction uncertainty after both required fits complete:

    "$ENV_DIR/bin/python" -I -u -B "$CLI" uncertainty --spec "$ROOT/campaign_spec.json" \
      --task BAL30_s10 --readout RAW

This CPU-only 200-replicate paired class-stratified jet bootstrap is conditional
on fixed selected checkpoints: no reselection/inference, no event-independence
claim and no across-training-seed uncertainty claim.

## Failure and retry

Preserve immutable SPEC and journals. Inspect exact logs/accounting/epochs.
Uncertain sbatch responses require reconciliation with their durable response
and exact Slurm comment; do not rerun/delete the journal.
Retry one terminal owned task explicitly with fresh scratch/new job ID:

    "$ENV_DIR/bin/python" -I -u -B "$CLI" retry --spec "$ROOT/campaign_spec.json" --task BAL30_s10
    "$ENV_DIR/bin/python" -I -u -B "$CLI" retry --spec "$ROOT/campaign_spec.json" --task BAL30_s10 \
      --execute --authorize AUTHORIZE_D20_600K_STRENGTH_TIMING_SOLUTIONS_V1

Fits resume the last committed epoch with controller/four averages/moments/RNG.
This does not rewire existing reports/dependent evaluations; retry them
explicitly when inputs are ready. Active/completed jobs remain preserved.
Disk exhaustion is an ordinary failure; no periodic HOME rechecks run.
