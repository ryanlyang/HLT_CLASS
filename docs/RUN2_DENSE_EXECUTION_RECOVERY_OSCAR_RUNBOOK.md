# Run 2 dense preparation execution recovery

The eight-worker CPU benchmark10648440 completed successfully. Its reported
projection is9.87hours,13.16hours including scheduling margin, within24hours.
The next job requalifies the already completed miniature; it does not retrain it.
The [scientific plan](plans/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md) defines
the unchanged five-model campaign and this execution bridge.

## Publish this repair

Review/stage only these paths; other local work may be unrelated:

```powershell
git add -- src/hlt_classification/run2_campaign/dense_execution.py src/hlt_classification/run2_campaign/oscar.py
git add -- scripts/run2_campaign.py scripts/queue_run2_campaign.sh scripts/launch_run2_campaign.sh
git add -- tests/test_run2_dense_execution.py tests/test_run2_campaign_training.py
git add -- docs/plans/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md docs/contracts/RUN2_EXTRA_FEATURES_CAMPAIGN.md
git add -- docs/RUN2_DENSE_EXECUTION_RECOVERY_OSCAR_RUNBOOK.md docs/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_RUNBOOK.md
git diff --cached --check
git diff --cached --stat
git commit -m "Qualify Run2 full execution from dense preparation and completed miniature"
git push origin main
git rev-parse HEAD
```

Review HANDOFF/LEGACY_SOURCE_MAP/README hunks separately if committing them;
they may include other work. Do not use `git add .` or clean/reset the worktree.

## Review the short recovery job on Oscar

Supply the new pushed40-character commit and current quota headroom.
Recovery requires at least2GiB unreserved HOME and1GiB scratch, in addition to
the original mini/probe payloads. Keep both old clean source worktrees and caches.

```bash
BASE=/oscar/home/rlyang/hlt_classification
read -r -p 'Pushed 40-character recovery commit: ' COMMIT
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
checkquota
read -r -p 'Unreserved HOME GiB (minimum 2): ' HOME_GIB
read -r -p 'Available scratch GiB (minimum 1): ' SCRATCH_GIB
REPO="$BASE/source/HLT_Classification"
PROJECT="$BASE/source/HLT_Classification_run2_${COMMIT:0:8}"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
mapfile -t LOGS < <(compgen -G "$BASE/reports/run2_preparation_probe_*/probe_a*-10648440.out" || true)
[[ ${#LOGS[@]} -eq 1 ]] || { echo 'STOP: expected one benchmark log'; exit 1; }
REPORT="${LOGS[0]%/*}/report.json"
bash "$PROJECT/scripts/queue_run2_campaign.sh" \
    "$COMMIT" recover r1 "$HOME_GIB" "$SCRATCH_GIB" --preparation-report "$REPORT"
```

This authenticates the CPU report and original miniature evidence, then prints
one GPU request and a PLAN hash. No job is submitted yet. The request is one
L40S,6CPUs,64000MiB,one hour. It uses only old miniature validation particles and
saved checkpoints; it makes zero optimizer updates and leaves final test sealed.

Repeat the same command with the exact printed PLAN hash:

```bash
bash "$PROJECT/scripts/queue_run2_campaign.sh" \
    "$COMMIT" recover r1 "$HOME_GIB" "$SCRATCH_GIB" \
    --preparation-report "$REPORT" --execute PASTE_REVIEWED_PLAN_HASH
```

Run these blocks in the same Oscar Bash session so the variables remain set.
After `QUEUED requalify <ID>`, Slurm owns the job; disconnecting is safe. Recovery root:

```bash
RECOVERY="$BASE/checkpoints/run2_extrafeatures_${COMMIT:0:8}_r1/recover"
tail -n 60 -F "$RECOVERY"/requalify-*.out
cat "$RECOVERY/qualification.json"
```

The log must show all five exact RAW/EMA replays and `OSCAR DENSE QUALIFICATION
PASSED`. Full registration also requires that new exact Slurm job to be COMPLETED
with0:0; a file alone is insufficient. The old failed job is preserved as history.

## Review and launch full fits after qualification

Read `resources.required_home_gib` and `resources.required_scratch_gib` in the
qualification proof, then use actual available quota headroom at least that large:

```bash
bash "$PROJECT/scripts/queue_run2_campaign.sh" \
    "$COMMIT" full r1 "$HOME_GIB" "$SCRATCH_GIB" --recovery-root "$RECOVERY"
```

Review the21-task PLAN and its measured quota requirements, then repeat with
`--execute <FULL_PLAN_HASH>`. This is the existing full campaign: fresh M0HLT,
OFFLINE,CONCAT,DE050,DE000;20epochs each,B128,LR3e-4,balanced class sampling,
RAW and EMA outputs. CPU preparation now uses eight workers,12CPUs,64000MiB and
24hours. The20serialized five-epoch GPU chunks retain one L40S,6CPUs,192000MiB
and24hours each. No pT balancing, test inference or new scientific loss is added.

If any resource check fails, retain the evidence and inspect that failure rather
than bypassing it. A terminal interrupted recovery can be reviewed with
`--attempt 2` and then its new exact PLAN hash. Running jobs, ambiguous journals,
changed source/evidence and already published qualifications refuse blind retries.
