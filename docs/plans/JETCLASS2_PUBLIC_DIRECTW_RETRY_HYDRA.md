# Hydra DirectW 500k recovery

The DirectW CONCAT job 371375 failed the local scratch check before training.
Keep the original run read-only. Use a separate SPEC/v6 release with the
public development membership from the weaker campaign. Keep DirectW
P_KEEP 0.50 and P_KEEP_HI 0.30, 500,000 training jets, 200,000 validation
jets, class-balanced draws, no pT flattening and global batch 512. Keep
the original loss, epoch caps, patience, raw and EMA selectors. The final
test stays sealed.

## Recovery graph

Verify the original accounting, membership, authorization, checksums and
five finished reports before submission. The preparation job checks the
shared Offline inputs and fit from 370773 plus both DirectKD readouts
from 371376. Rebuild the retired HLT and halfway payloads. Require all
56 shards per collection to match the archived ordered payload records
before publishing each new manifest.

Run M0HLT and CONCAT in parallel once HLT is verified. The old M0HLT train
bank was retired, so use a new M0HLT fit for both the bank and the
recovery denominator. Record new jobs and checkpoints separately.
Hardware can affect floating-point results. DE050 requires both fits and
the verified halfway inputs. DE000 follows DE050. Report DirectW, then
combine the results with the original SoftW, IPW, CellsW, Crowd and Combined
reports. All deployable scores use HLT inputs only.

## Operations

Use scripts/stage_jetclass2_directw_retry.py with the local action and
the exact pushed commit to verify the release. The launch action takes
the commit and explicit DirectW authorization. It runs a fresh four-job
miniature, checks measured resources and runs Slurm dry runs before the
nine-job restart. Inspect an existing launch before attempting any
resubmission. No jobs from the original run are changed.

Each full fit uses four GTX 1080 Ti cards, 36 GiB RAM and a 24-hour
allocation. Exclude gpu1701 and check GPU collectives before staging.
Allow local scratch or shared memory with a 2 GiB margin over estimated
cache size. Cap the shared memory request including margin at 12 GiB.
The controller verifies submission receipts against accounting and
streams early logs. A closed terminal does not cancel an accepted job.
