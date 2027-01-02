# Run 2 Hydra launch and recovery

Use the [study plan](plans/RUN2_CMS_OFFLINE_SUPERVISION_3M_HYDRA_PLAN.md)
and [execution contract](contracts/RUN2_CMS_HYDRA_3M_RELEASE.md).
The [handoff](HANDOFF.md) records actual jobs and unresolved gates.
No command in this document constitutes approval.

## Verify the two qualifications and three bank exports

On the original workstation, use the following read-only command. Enter
the key passphrase only at the SSH prompt.

```powershell
python -I -B artifacts/run2_hydra_3m_v1/training_ops.py status
```

The January 2 status log shows two `QUALIFICATION_RECEIPT` lines with
13 fits each and three `BANK_VERIFIED` lines. All five jobs completed
with exit code `0:0`. Compare the dry run against these exact receipts.
Never repeat the qualification start command after a disconnect.

| Evidence | Slurm job | SHA-256 |
|---|---:|---|
| 4×1080 Ti | 424724 | `250e41676f46fcc9d1a16e8a5516828fc85c92abf9a5016ebddae79f3d9bd4d1` |
| 4×2080 Ti | 424725 | `26a462c444ce420a691a0798ceace2af8b367f9d46bd038fe306bff970944eec` |
| DE050 | 424240 | `ff617f9bcf3a9564963cbbe73ab4582abbe71c87f930fb22daed8ab8618ec8af` |
| CONCAT | 424241 | `2d83aac66a2238f0849a084ffa55c4c60ff99c1ae73f020acbadf40ee9e94f0b` |
| OFFLINE | 424242 | `f2ac0b1ba39a937bcb10c9a5690d200c5f3f56653910ad7a4e9253cfba381203` |

## Review the intended release

Run this in the project Python environment. Preview reads the registry
without contacting Hydra. It prints every fresh edge and the CPU report.
There are 870 new epochs.

```powershell
python -I -B scripts/run2_hydra_campaign.py preview
```

The worker SHA is
`9ed0c081e5d5e8c43edeab7af88141ca257662863e5e9c4fd44c19c83847fe08`.
Its authoritative file list on the workstation is
`artifacts/run2_hydra_3m_v1/worker_code/<sha>/source.json`.
Use a separately reviewed release from the project history. Preserve
unrelated edits. At local base `e3a0d70f5ce592491f2c62e5d284c13af2cf0611`
the snapshot already included the working copy of
`src/hlt_classification/run3_pilot/sampling.py` with an optional JetClass2
QCD correction. The Run 2 order function is in `run2_campaign/sampling.py`.
Review this pre-existing dependency with its owner before publishing.
The byte check uses LF on Hydra. Do not silently substitute the HEAD file
or commit the whole working tree. Include the Run 2 modules and scripts,
their dependencies, tests and documentation. Keep local datasets, operator
logs and credentials outside Git.

On Hydra use a clean, detached worktree for the exact pushed commit under
`/cs/home/rlyang/hlt_u100_pairs/`. Fetch origin/main in the shared clone
before creating the worktree. Do not modify the qualified snapshot. Use
the same managed Python as the worker for all operator commands. Start
from the release worktree in Bash.

```bash
export PROJECT_DIR="$(pwd -P)"
source "$PROJECT_DIR/sbatch/run3_hydra_environment.sh"
export CONDA_PREFIX="${BASE_PY%/bin}"
commit="$(git rev-parse HEAD)"
base=/cs/home/rlyang/hlt_u100_pairs/run2_hydra_3m_v1
operator="$PROJECT_DIR/scripts/run2_hydra_campaign.py"
df -h "$base"
df -i "$base"
```

Confirm the remaining commitments of other projects in whole GiB rounded
up. Set the `other_gib` shell variable accordingly. Existing disk usage
is already reflected in free space. For the resource-intensive dry run,
use a compute allocation with the project mounted and the same environment.
The dry run reads the combined development bundle and banks. It uses
Slurm test-only resource probes. It cannot queue training.

```bash
"$PY" -I -B -u "$operator" dry-run "$commit" --other-gib "${other_gib:?set other_gib}"
```

Read the printed file at `$base/reviews/<review>.json`. Set `review`
and `campaign` to the two full hashes printed by this command. These
are distinct. Check the budget components, measurement proxies, tested
resources, all 58 paths and parent mappings, the CPU report, initial
six tasks, and the two excluded nodes. A wake has a placeholder for its
future numeric job ID. Inspect the unmeasured costs in the contract.
If a request cannot be justified, revise and review the plan before launch.
A changed commit requires another dry run.

## Launch boundary

The two Hydra qualifications together satisfy the real miniature rule
for this study. Check both entries under `miniature.qualifications` in
the dry-run output and all three `training.parents.OSCAR_*` digests in
the review file. The launcher derives its evidence from the validated
Hydra receipts. No additional Tigris run or manual receipt input is needed.

Only after the user explicitly approves the reviewed full submission, use
the command below once. Approval binds the release digest. It is separate
from qualification and the dry run.

```bash
"$PY" -I -B -u "$operator" start "$review" "$commit" \
  --approve "SUBMIT_$review"
```

The launch revalidates the banks and available space. Each issued task
gets its own CPU wake. Disconnecting after the jobs and wakes have
receipts does not stop them. If disconnected sooner, inspect status first.

## Inspect or recover an approved campaign

```bash
"$PY" -I -B -u "$operator" status "$campaign" "$commit"
squeue --me -h -o '%i|%j|%T|%M|%R|%k' | grep -F "${campaign:0:24}-" || true
root="$base/campaigns/$campaign"
```

Read `attempts/<key>/<attempt>/slurm-<job>.out`,
`attempts/wake-<key>/<attempt>/slurm-<job>.out`, and the exact job's
accounting. A successful CPU wake says only that it reconciled its
view of the ledger. A failed fit blocks dependent tasks. Independent
fits continue. Status reports the latest task attempt, its job, exit
state, digest, count of completed fits and never-issued tasks.

- **Failed fit or report.** Inspect the log and remedy the cause. With
  explicit retry authorization, run
  `"$PY" -I -B -u "$operator" retry "$campaign" "$commit" "$key" "$failed_id"`.
  This authorizes one retry of that precise failure. A stale job ID is
  rejected. If its family is full the request waits for a slot. Preserve
  the original spec and journals. A timeout uses the same reviewed
  allocation size and resumes at the committed boundary. A change to
  model code or scientific inputs requires a separate release decision.
- **Interrupted release or failed CPU wake.** Once accounting has settled,
  run `"$PY" -I -B -u "$operator" advance "$campaign" "$commit"`.
  It repairs missing wakes for active main jobs and fills available slots.
  A previously accepted CPU wake is never duplicated. After a failed
  wake, advance again when its parent completes if there is no other wake.
- **Lost submission reply.** Search the exact attempt comment and owner
  in both squeue and sacct. If a single job matches, run
  `"$PY" -I -B -u "$operator" adopt "$campaign" "$commit" "$key" "$attempt" "$job"`.
  Add `--wake` for a wake receipt. This recovers the ID only. Check
  status, then advance. If no definitive reply exists and no matching job
  can be found, keep the intent blocked for site reconciliation.
- **Definitive Slurm rejection.** Confirm no job was allocated. Use
  `"$PY" -I -B -u "$operator" confirm-rejection "$campaign" "$commit" "$key" "$attempt"`
  only for an explicit sbatch rejection with empty stdout and no matching
  allocation. For a wake, append `--wake` and advance after the parent
  ends. For a main job, the retry ID is `rejected-<attempt>`.
- **Storage or lineage failure.** Stop new work until the discrepancy
  is understood. Preserve failed evidence. Never rewrite an intent,
  completion, input binding or checkpoint in place.

A finished campaign has 58 successful fresh fits, a successful report
job, and a verified `report/complete.json`. Start with `report/results.md`
and `report/rejection.csv`. The results are development comparisons only.
