# FullStat historical direct test and pure OFFLINE KD v2

[Experiment plan](../plans/LUKA_FULLSTAT_OFFLINE_KD_PLAN.md)

All new records use `LUKA_FULLSTAT_OFFLINE_KD_<kind>/v2`, schema 2, with
canonical content hashes and explicit parent bindings. The original inputs
retain their native contracts. The previous single-test v1 campaign cannot
be resumed under v2. Execution hashes the exact pushed clean
source tree and requires the repetition runtime and installed environment.
The [donor manifest](../../src/hlt_classification/luka_fullstat_offline_kd/donors.json)
records the inspected source paths, Git revision and file hashes. Local
uncommitted references are labeled separately.

## Inputs and jobs

- `SPEC` binds the repetition spec, original foundation and preparation,
  restored raw source, D000 cache, native OFFLINE bank and original anchors.
  Check registration against authenticated model owners, ledgers, receipts
  and validation membership. Recheck staged cache chunks and exact ordered
  TRAIN identities and labels before fitting. Require finite normalized
  temperature-two probabilities from the original OFFLINE checkpoint.
- Bind `train_DIRECT_D000` to the same recovery owner and submission ledger
  as M0HLT. Authenticate its original U000 dependency, D000 view, selected
  weights, 20-pass report, receipt and saved validation predictions. Recheck
  the epoch-20 selection and the ordered validation identities and labels.
  The original U000 TRAIN bank is unnecessary for inference.
- `REVIEW`, `SUBMISSION_INTENT`, `JOB` and `SUBMISSION` bind the full
  dry-reviewed commands, accepted IDs, stage order and dependencies. Only
  `direct_test` can run initially. Require successful accounting and
  verified publication before submitting `preflight`. Bind its historical
  report digest in each later review. The fit workers check that digest
  without reading scores into training. Require successful preflight
  accounting and both discarded miniature results before releasing the
  remaining five jobs. Run the two auxiliary fits first. Chain the main
  fits and test with Slurm afterok. Refuse concurrent, ambiguous or
  partially journaled attempts on recovery.
- `STARTUP` includes `MINIATURE`, parity, validation replay, peak memory and
  interval timing. Preflight exercises both placements with 44 TRAIN and
  44 validation examples each. Every fit repeats the checks on its own
  allocation, discards probe state and resets the paired seed. The fit
  needs to fit its wall and memory limits with the registered margins.
- `TRAINING_REPORT` binds the spec and teacher manifest. Require 20
  complete validations, the prescribed learning rates and objective, and
  the original selection key. A fit `TASK` publishes native weights, the
  report, startup evidence and reloaded validation predictions. A preflight
  `TASK` publishes measurements only.

## Automatic test protocol

The operator authorizes the full sequence with
`AUTHORIZE_FULLSTAT_DIRECT_TEST_THEN_OFFLINE_KD_V2`. Training processes
cannot open test particles. Raw input byte hashes and shared scalar
membership may be checked before inference. Each evaluation worker creates
its own immutable locks under `direct_test/` or `test/`.

1. `FINALIST` fixes the task, ordered classes, population, efficiencies,
   batches, metrics and model set. The first lock includes the two controls
   and DIRECT_D000. The second names only the four validation-selected
   students and binds the previously published three-model report.
2. `EXECUTION` binds that lock to the source, runtime, command, environment
   and authorization. Verify both locks against the original receipts.
3. `ACCEPTANCE` binds both locks and the test job. Replay saved validation
   probabilities on the initial and longest validation batches, using
   absolute and relative tolerances of 0.00002. Check memory and projected
   duration. Refuse test particle reads without successful acceptance,
   matching immutable records and the assigned job.
4. Read only contiguous test entry spans. Use the same HLT features for
   all students and M0HLT. Only the OFFLINE control receives offline
   features. Each `SHARD` binds its prediction payload and acceptance.
   Check identities, labels, pT, probabilities and complete registered
   coverage before publishing `TEST_REPORT` as the task's `task_receipt.json`.
   The second worker decodes only HLT particles and joins the earlier
   results unchanged. Shards and both reports carry the test access flag.

For class i, rank signal and QCD by p_i/(p_i+p_QCD), with zero for a
zero denominator. Use the descending signal score at rank ceil(efficiency
times signal count) on each reported population and include ties. Report
the QCD count divided by passing QCD. Zero passes are censored. Recovery is
100 times (model minus M0HLT) divided by (OFFLINE minus M0HLT). Missing or
censored values and nonpositive anchor gaps produce an undefined recovery.
These point estimates use the same selected checkpoint for all metrics.
Only validation determines model selection.

Retry a failed fit from initialization in a fresh attempt. Test retry
requires identical locks, new acceptance and verification of any reused
shards. Do not overwrite prior evidence or retrain published tasks. The
read-only results command never launches inference.
