# Original FullStat ensemble final-test contract v1

Authority: [active evaluation plan](../plans/LUKA_FULLSTAT_ENSEMBLE_TEST_PLAN.md).
Implementation: `src/hlt_classification/luka_fullstat_ensemble_test/`.
Artifacts have `LUKA_FULLSTAT_ENSEMBLE_TEST_<KIND>/v1`, schema version 1,
canonical content hash, explicit parents and immutable publication. Historical
training and ordinary-loader contracts are unchanged; this is a separate,
explicitly authorized final-test consumer.

`FINALIST` fixes the four selected model/report/prediction/receipt references,
their owner specifications and scheduler ledgers, original FullStat foundation
and scalar memberships, historical preparation evidence, source, and complete
statistical protocol. Original epochs are 14/14/17/17, respectively M0HLT,
OFFLINE, Multi3+C and subclass-on six-teacher. No selection or ensemble tuning
occurs on final test. Equal native student logits form the ensemble. OFFLINE
is the only oracle; the other native models consume HLT inputs exclusively.

`EXECUTION` binds the finalist hash, exact pushed clean source, installed runtime,
two scheduler command templates, declared quota and
`AUTHORIZE_FULLSTAT_ENSEMBLE_FINAL_TEST_V1`. Changing binning, weights, uncertainty
method, models, checkpoint epochs, resources or runtime requires a new reviewed
protocol, not editing an existing lock. `ACCEPTANCE` binds both locks, job ID,
validation-only prediction replay and measured timing/memory. Final-test decoding
requires all three records before opening ROOT. Ordinary data/cache readers
continue to reject test particles.

Preparation authenticates selected payloads, owner/receipt/job links, twenty
validation rows, canonical selected metrics, identical validation identity order
and original deterministic split membership. This is selected-artifact lineage;
it does not replay discarded TRAIN banks, old training execution or live
historical scheduler accounting. Original cached particle payloads are not used.
New locks embed `PREPARATION_BINDING/v1` in `foundation.prepared_binding`.
It authenticates the preserved anchor/scientific admission, recovery and original
gates, original foundation, preflight acceptance and accepted gate-job ledger.
The original prepared hash, foundation identity, raw source, counts, source and
preflight job must agree. The binding's method is either
`admission_and_cache_metadata` or `preserved_admission_only`. The latter is
selected only when the scratch manifest is absent; a present corrupt/unreadable
manifest fails. Both workers replay the frozen method and evidence references.
No missing cache manifest or particle cache is recreated. The record explicitly
states `historical_cache_payloads_reverified=false`. This is an additive evidence
contract, not a change to numerical evaluation semantics. Older locks with
`foundation.prepared_metadata` keep that manifest requirement without fallback.

Historical admission and model-owner submission ledgers are explicitly validated
as `HCWDL_SUBMISSION_LEDGER/v2`, schema version 2, using their original
`validate_submission_ledger` implementation. This checks their content hashes,
jobs/commands, exact IDs and recovery lineage. The evaluator additionally checks
the bound campaign and accepted job. Its own locks and submission records remain
schema version 1; a historical schema is never accepted by guessing from a file.

`RAW_SOURCE_BINDING/v1` (schema 1) adds an explicit storage relocation record.
Its parent is the preserved foundation hash. It binds the historical container,
canonical absolute current container, and ordered relative path/size/SHA256
inventory. Registration authenticates every original file with the ordinary
FullStat raw-byte validator, without decoding particles or requiring deleted
transfer marker files. The finalist lock embeds this binding and the current
container. Submission/worker checks reject changed locations, inventory,
foundation, missing files and size changes; inference still rehashes raw payloads
before/after reads. Existing locks without this record retain their original
container and cannot acquire a relocation implicitly. This adds provenance
evidence only; scientific protocol and original source identities are unchanged.

An `ACCEPTANCE` compares all four models to saved validation probabilities on
canonical batches, including longest HLT and OFFLINE examples. Absolute and
relative tolerances are both 2e-5. The conservative timing estimate must fit
46 hours; observed host/GPU peaks must stay below 80%/90% of their limits. No
scientific metric improvement is required. Successful acceptance precedes the
first final-test particle request. It is integrated into the inference job.

`REVIEW` records a successful scheduler dry review of both resource shapes.
Per-task `SUBMISSION_INTENT` precedes sbatch; `JOB` immediately binds each accepted
job ID. `SUBMISSION` completes the attempt. Ambiguous attempts without a complete
ledger cannot be automatically retried. An explicit resume requires all previous
bound jobs terminal and cannot run after final report publication. Workers allow
up to 60 seconds for the acceptance receipt to arrive, covering immediate job
starts while sbatch returns. A process lock protects active writers.

`SHARD` binds both locks, acceptance file, exact ordered test identities, labels,
offline pT and five probability arrays. It is published after its hashed NPZ.
Committed shards may be reused only after their coverage, role, identities,
labels, pT and payload hashes are rechecked. Uncommitted payloads are not trusted.
An identical replay can finish publication; differing orphan bytes fail closed.
`PREDICTIONS` requires all ordered shards and exactly 1,500,000 test rows.

`SUMMARY` records paired, class-stratified influence-function covariance and
normal intervals for macro OVR AUC/accuracy. Recovery uses the full correlated
delta method and is unresolved if the 95% anchor-gap interval includes zero.
`POPULATION` records global or one fixed pT interval, 2,000 paired stratified
bootstrap replicates for R50/R30, exact passing counts, thresholds, achieved
efficiency, and a hashed replicate array. Pointwise 68% and 95% intervals include
signal-threshold estimation and shared signal/QCD fluctuations across models.
No undefined ratio replicates are silently removed. Interval validity fractions
are retained. Zero QCD passing is censored; any fixed-threshold binomial lower
bound is labeled conditional and separate from threshold-resampling uncertainty.

`REPORT` binds completed predictions and includes the summary, eight populations,
and two predeclared X_cc neighboring-bin recovery differences. Publication writes
deterministic `results.csv` and `results.txt` before `report.json`. A reporting
failure reuses verified populations and predictions. Reports preserve
`event_independence_verified=false`, `old_trial_overlap_verified=false`, and
`training_seed_uncertainty_measured=false`. Class/bin counts are conditioned on;
these are finite jet-sample intervals for fixed trained models, not detector
systematics, seed variation or simultaneous multiple-comparison intervals.

The GPU shape is L40S, 6 CPUs, 64,000 MiB, 48 hours. The dependent CPU shape is
6 CPUs, 32,000 MiB, 24 hours, with four single-thread statistical workers.
These are allocation ceilings, not measured production runtimes. Require at
least 8 GiB available output quota. Use a provisioned persistent environment,
with no package repair or installation inside this evaluator.
