# Independent all-EMA tail contracts, version 1

Authority: [active plan](../plans/LUKA_SIXCLASS_EMA_TAIL_OSCAR_PLAN.md).
New namespace: `LUKA_SIXCLASS_EMA_TAIL_OSCAR_<KIND>/v1`; canonical content
hashes, parent hashes and the inherited development-validation/sealed-test
flags are mandatory. Original campaigns retain their original semantics.

- `SPEC` binds the completed early-CONCAT parent, three immutable upstream
  result references/job identities/selected EMA checkpoint and bank references,
  original recipe/population/runtime, exact pushed source and three-task DAG.
  Missing results fail registration. Historical student jobs are not dependencies.
- `PLAN`, `SUBMISSION_INTENT`, `SUBMITTED` bind complete dry review, exact
  commands, campaign identity and accepted own job IDs. UE100 has no scheduler
  dependency; DE050/DE000 depend on their newly submitted predecessor. Ambiguous
  intent without a receipt blocks all automatic retries. No stop/hold/cancel
  artifacts or parent claim exist in this campaign.
- `CHECK_COMMIT`, `FIT_BINDING`, `TRAINING_REPORT`, `RESULT`, `BANK` bind
  new student states and fresh teacher ancestry. Only OFFLINE/M0HLT/CONCAT may
  be reused from the parent; UE100 and DE050 must resolve within this root.
  Outgoing BANK requires the selected EMA tensor hash for both normalized
  embeddings and T=2 class probabilities. A RAW checkpoint cannot substitute.
- `FINISH_REQUEST`, `TRAINING_END` retain the manual boundary policy: immutable
  accepted-job-bound request, next committed check, serialized checkpoint and
  request writers, durable endpoint before export, no further scientific
  updates on retry. Actual duration is recorded; no-request default is 40 checks.
- `RESULTS` reports matching RAW/EMA baselines, unchanged selected checkpoints,
  true fit durations and explicitly linear-gap recoveries. Poor metrics remain
  results, never gates. Final-test inference remains sealed.

Upstream payload checks authenticate original selected weights, predictions,
target arrays and their source/spec/report lineage. Registration and queueing
read all three completed publications; workers verify canonical TRAIN joins
before consuming banks. The original dataset/role population is replayed in
each allocation. No teacher regeneration or silent fallback is authorized.

The original numerical training, target normalization, EMA, sampler, view,
metric and acceptance implementations remain frozen imports. New reports and
banks use this namespace to distinguish fresh tail execution and provenance.
Local validation and actual Oscar acceptance are separate evidence layers.
