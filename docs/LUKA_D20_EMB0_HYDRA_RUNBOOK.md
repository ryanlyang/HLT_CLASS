# D20_EMB0 three-seed Hydra follow-up

[Plan](plans/LUKA_D20_EMB0_HYDRA_PLAN.md) ·
[Contract](contracts/LUKA_D20_EMB0_HYDRA.md) ·
[Validation](LUKA_D20_EMB0_HYDRA_VALIDATION.md)

This adds three fresh reconstruction-only fits. Each seed has one uninterrupted
four-GTX1080Ti job for20epochs, B256/LR1e-4, full200–2600GeV balanced TRAIN,
RAW and EMA05. It reads the completed original canonical setup and controls;
it does not cancel or change the current campaign. Concurrent requests share
the scheduler and filesystem normally; physical resource contention remains.

Commit and push the owned package, CLI, shells, focused tests, plan, contract,
runbook and validation document first. The local workspace contains unrelated
changes: stage named follow-up paths only, and stage the follow-up paragraphs
in README/HANDOFF/LEGACY_SOURCE_MAP selectively. Do not use `git add .`.
Deployment requires the resulting exact40character commit present on
`origin/main`; the previous campaign commit cannot launch this implementation.

In an authenticated Hydra terminal, set COMMIT to that pushed commit and run:

```bash
bash <<'BASH'
set -euo pipefail
COMMIT=PASTE_THE_NEW_40_CHARACTER_PUSHED_COMMIT
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
BASE=/cs/home/rlyang/hlt_u100_pairs
REPO="$BASE/code_65952ed3"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
PROJECT="$BASE/code_d20_emb0_${COMMIT:0:8}"
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
[[ ! -L "$PROJECT" && "$(git -C "$PROJECT" rev-parse HEAD)" == "$COMMIT" ]]
AVAILABLE_GIB=$(/usr/bin/python3 -I -B -c 'import shutil,sys;print(shutil.disk_usage(sys.argv[1]).free//2**30)' "$BASE")
bash "$PROJECT/scripts/launch_luka_d20_emb0_hydra.sh" \
    "$COMMIT" "$BASE/runs/d20_emb0_${COMMIT:0:8}_r1" "$AVAILABLE_GIB"
BASH
```

Run once. The detached launcher survives disconnects; Ctrl-C exits only its
tail view. Success prints five `SUBMITTED` IDs: prepare, D20_EMB0_s20/s21/s22,
report, and `LAUNCHER_EXIT=0`. Scheduler estimates from `--test-only` are not
accepted job IDs. If registration or scheduler admission fails, preserve the
printed root and journals and inspect the error; do not create a second root
to bypass it. A requested walltime rejection needs an explicit revised resource
plan, without splitting the fits automatically.

The first `7d79e214` launcher stopped during anchor registration with
`Parent evidence escapes exact read-only root`, before creating a campaign
spec or submitting any EMB0 job. The repair reads the existing EMA metric from
its original science task/job directory while validating the recovery receipt.
Deploy the corrected source as a new commit and use its new hash/root through
the block above. Preserve `d20_emb0_7d79e214_r1.launch/launcher.log`; do not edit
that worktree, delete prior artifacts, call resume on the failed registration,
or reuse its launcher directory. Existing Hydra jobs remain unchanged.

The request is derived from authenticated D20 training/validation/BN/input
timings for all20epochs plus both readouts. Before full decoding each job runs
the proven no-P2P GPU transport, installed-Weaver, full-support memory and EMB0
gradient checks. Then it builds only D000 TRAIN+validation and TRAIN targets in
RAM, applies the exact frozen normalizer, accepts a real-input miniature,
serialization and complete-fit budget, and trains. Jobs print input progress,
technical acceptance and `BALANCED_RECO` batch/validation markers. There is no
separate long qualification job and no `_p01`/`_p04` chain.

For results, replace the source/root suffix with the new commit's first8chars:

```bash
bash <<'BASH'
set -euo pipefail
BASE=/cs/home/rlyang/hlt_u100_pairs
SUFFIX=PASTE_NEW_COMMIT_FIRST_8_CHARACTERS
export PROJECT_DIR="$BASE/code_d20_emb0_$SUFFIX"
export ENV_DIR="$BASE/environment_pair_hydra_v1/venv"
source "$PROJECT_DIR/sbatch/luka_d20_emb0_hydra_common.sh"
SPEC="$BASE/runs/d20_emb0_${SUFFIX}_r1/campaign_spec.json"
"$ENV_DIR/bin/python" -I -u -B "$PROJECT_DIR/scripts/luka_d20_emb0_hydra.py" progress --spec "$SPEC"
"$ENV_DIR/bin/python" -I -u -B "$PROJECT_DIR/scripts/luka_d20_emb0_hydra.py" results --spec "$SPEC" --rejections --compare-current
BASH
```

Progress prints committed epochs, best RAW/EMA AUC and training-batch percentage
to the next validation. Percentage does not include the following validation
pass. Results show completed fits with same-seed/readout AUC and R50/R30 recovery.
Optional `--compare-current` reads completed original RAW and existing EMA D20/W5
metrics, including saved recovery companions; missing companions stay unavailable. These commands perform no
inference, final-test access or scheduler mutation.

After a genuine failure, inspect its exact log, own submission journals and
accounting. `resume --spec "$SPEC" --available-gib "$AVAILABLE_GIB" --authorize
AUTHORIZE_D20_EMB0_THREE_SEED_SINGLE_JOB_V1` is an explicit terminal-only retry
through the same CLI/runtime. It resumes this study's complete epoch state in
one new whole-fit job; it never resumes or modifies an old campaign. The output
retirement policy keeps one committed restart plus staged replacement per fit,
then native RAW/EMA outputs. No existing data/environment/archive cleanup occurs.
