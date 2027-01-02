# Run 2 Hydra 3M execution contract v1

The [active plan](../plans/RUN2_CMS_OFFLINE_SUPERVISION_3M_HYDRA_PLAN.md)
defines the science. See the [operator runbook](../RUN2_CMS_HYDRA_3M_RUNBOOK.md)
for actions. All new JSON receipts use `RUN2_CMS_HYDRA_<KIND>/v1`, schema
version 1, the Oscar-three design, canonical SHA-256 and parent hashes,
and `final_test_accessed=false`. No changes to the ordered training registry,
membership, 119-file worker snapshot, teacher export or epoch contracts.

## Identity and admission

- `TRAINING` binds the two population proofs, worker, original exporter,
  three full TRAIN bank receipts, Oscar package, selection, registry and
  particles. Its digest names the campaign directory. There is one live
  ledger per such digest. The two small qualification populations are
  never accepted as sources for full training.
- `RELEASE` binds that training digest, both Hydra qualification hashes,
  installed runtime and pushed detached checkout. The release contains
  all job shapes and commands, physical edges, approval inputs, Slurm
  prerequisite outcomes, budget inputs and test-only responses. A dry
  run creates a review file only. Byte-check the worker, all 532 shards,
  the banks, small fit files, ordered validation logits, parity, paired
  traces and resumed update evidence. Check the five jobs by ID, user,
  exact comment, job name, state and exit code. Revalidate the site,
  review, population and banks before opening the campaign.
- `AUTHORIZED` binds the release, training scope, miniature evidence and
  explicit operator token to the campaign. For this study the only valid
  `miniature` has `site=hydra`, the worker digest in `source`, and
  `qualifications` keyed by `1080ti` and `2080ti`. Each entry contains
  the Slurm ID in `job` and the `QUALIFICATION/v1` digest in `receipt`.
  Both IDs and both digests must be distinct. Derive these entries from
  the verified release at launch and compare them on every reload.
  A manually supplied digest cannot replace either receipt. Review each
  resource projection separately. Never infer approval from a dry run
  or a completed qualification.
- The science operator invokes the qualified `worker.Run` with the
  original study row mapping. The immutable convenience function
  `runtime.train` constructs a distinct dictionary of the same row
  objects and fails the full-run identity guard. The new operator first
  checks object identity and the entire ordered index for each role,
  then supplies the canonical mapping. The original check stays active.
  Device probes compare FP32 behavior to the qualification for the
  assigned GPU family. A driver string change alone is allowed.

## Scheduling and recovery

There are 28 Pascal and 30 Turing allocations. Each uses four identical
cards on one node and eight CPUs. Up to three outstanding allocations per
family include both pending and running jobs. Exclude gpu1701 and gpu1902.
Fresh OFFLINE is a reporting anchor only. Resolve every core supervision
edge through OSCAR_OFFLINE, OSCAR_CONCAT or OSCAR_DE050. Fill open slots
from the deterministic priority list whenever a job finishes. No metric
is a scheduling predicate.

One job runs the complete 15-epoch fit, with durable per-epoch restart.
Each fit and the CPU report have a separate CPU `afterany` wake. Each
wake reconciles the campaign under a shared filesystem lock. It may
release work only when all required fresh parents have valid selections,
verified input ancestry, prediction and selected state digests, result
receipts and successful Slurm exits. The allocated worker independently
revalidates all parents and epochs. Failed fits remain ineligible until
one explicitly authorized retry of their exact attempt. Missing accounting,
changed lineage, unrecognized Slurm states and unknown submission outcomes
block further release. A completed forecast never certifies a fit.

Under `attempts/<key>/<n>`, `INTENT` binds the exact argv before sbatch.
`RESPONSE` retains stdout, stderr and code. `ACCEPTED` binds a parsed numeric
ID or a reconciled unique site record. `REJECTED` is an explicit operator
resolution for a documented rejection. `RESULT` binds the actual successful
worker output. `TERMINAL` caches the scheduler outcome. `RETRY` records
the precise failed job and approved next command. Missing prior attempts
or approvals cannot create a new attempt. A wake has its own intent,
response and acceptance under `wake-<key>` with the main job ID. A wake
is never a scientific result.

## Resource model

The full dry run enumerates all 59 primary commands and their 59 wake
templates. Only the future numeric parent ID varies within a wake
template. Test each distinct Slurm allocation shape once, omitting the
dependency for the CPU probe. Keep the actual reviewed shape for a retry.

For the 13 measured paths use the same family's timings. Other producers
use the maximum over FROZEN, SCOUT_SV_MATCH, OFFLINE, T02 and Q07.
Set-decoding proxies use R08 and M03, other physical or regenerated
student paths use R00, M03 and M15, and direct students use R00.
For each term take the maximum across its proxies. Per-step cost is the
larger of steady maximum and elapsed training time divided by eight,
including first-update diagnostics. Multiply by 351,570 updates.
Scale validation to 15 × 1M and replay to 1M from 192 rows. Scale build
from 5,952 to 4M, and regenerated targets from 5,760 to 3M using the
slower M03/M15 combined export. Use the measured full frozen OFFLINE
validation time as an additional floor for each fresh OFFLINE validation.
Allow 15 minutes for ordinary student bank startup and one hour for
verification. Add 35% and round up to whole hours. These are conservative
extrapolations. Tiny batches, filesystem contention, different producers
and diagnostic overhead limit precision. Inspect estimates before release.

Allow 33 GiB for packed stores based on the measured object counts,
6 GiB for imported targets, 12 GiB for runtime and staging, measured
process and three child watermarks, plus the per-fit RAM target bound.
Apply 12% margin and round up to 16 GiB tiers starting at 96 GiB.
Reject projections above 192 GiB, transient targets above 32 GiB or
GPU reservation plus full student keys above 10 GiB per card. RSS
watermarks are conservative inputs, not simultaneous job measurements.
The CPU report requests 32 GiB and seven days, the CPU wakes 8 GiB and
one hour. Confirm CPU availability with the corresponding test requests.

At initial admission require 20 GiB beyond other commitments and 10,000
free inodes. This includes 8 GiB free reserve, 6 GiB journals, 2 GiB
staging and up to 4 GiB for remaining outputs. Decrease the last term
by completed fraction. Staged files are already reflected by measured
free space. Before each worker commit recheck at least 9 GiB plus other
commitments. Reassess external use if another project changes its plans.

## Statistical release

Recheck all 870 epochs and selected prediction hashes. Recompute all
15 shared TRAIN draw proofs, class exposures, unique counts and selection
order. Check the detached control on its registered probe epochs. Use
the saved full-validation logits only. Separately replay the imported
teacher metrics against the authenticated validation join.

The CPU report uses 2,000 paired within-class bootstrap count vectors.
Each replicate uses PCG64 seeded by [12345, replicate, 91], in class
order. Shared uint16 counts occupy 4,000,000,000 bytes. Reject overflow.
Process four replicates at a time per scorer with up to four concurrent
models. Group ties before applying thresholds. Zero QCD passing gives a
censored rejection. Recovery is undefined for a nonpositive or unresolved
anchor gap. Keep unclipped negative and above-100% recoveries. Use the
Run 3 linear 16th and 84th percentiles. Suppress ratio intervals when the
point is undefined, fewer than 95% of replicates are valid or the lower
gap bound is nonpositive. Record validity counts and fractions. Compare
all fresh fits with R00, and M01 and M03 directly with T02_W10.

`REPLICATES` binds resumable per-model score arrays to the exact fit,
training and release. `REPORT` contains the metrics, uncertainty, interactions,
controls, exposure proofs, separate imported table and rankings.
`TABLES` binds all six report files and is published last. Ranking excludes
the three negative controls while retaining their data. Producer
diagnostics are separate from the deployable student ranking. No
finalist release, test access or automatic follow-up is implied.
