# Original FullStat ensemble: locked final-test evaluation

This is a separate evaluation of the original, naturally sampled eleven-class
FullStat models. The user authorized testing the six-teacher + Multi3/contrastive
ensemble on 2026-12-09 and supplied a metadata inventory confirming the four
selected checkpoints still exist. It does not change any historical training
specification or make the old validation results test results.

## Frozen scientific comparison

Use the original 3,000,000 TRAIN / 500,000 validation / 1,500,000 final-test /
105,325 unused membership. No pT cut, balancing, training, checkpoint selection,
calibration, threshold optimization or ensemble-weight search is allowed.

| Model | Epoch | Recorded validation AUC |
| --- | ---: | ---: |
| M0HLT | 14 | 0.96552387 |
| OFFLINE | 14 | 0.96980545 |
| Multi3 + contrastive | 17 | 0.96700391 |
| Six-teacher with subclass0.5 | 17 | 0.96701898 |

The ensemble is softmax of the equal-weight sum of the two student logits.
Its deployable inputs are HLT only, and inference costs two native networks.
OFFLINE is an explicitly authorized evaluation oracle. CONCAT/FUSION teachers,
training targets and auxiliary student heads are unnecessary for this evaluation.

The six-teacher source is the completed `six_teacher_memory_2fb09f38_r1` run,
not the subclass-off variant. Models, reports, receipts, validation predictions,
foundation, memberships, source commit and protocol are authenticated and frozen
in `finalist_lock.json` before test particle decoding. `execution_lock.json`
binds that lock to the runtime, scheduler command and user authorization.
Historical ordinary loaders remain sealed. Only the separate evaluator accepts
role2 and only with both locks and successful validation-only runtime acceptance.

## Evaluation and statistical protocol

Report accuracy, macro one-vs-rest AUC, cross entropy and R50/R30 for each
component, baseline, oracle and ensemble. Recovery is the historical **linear**
gap fraction, using test-set M0HLT/OFFLINE anchors. No per-metric or per-bin
checkpoint reselection. The score is p(signal)/(p(signal)+p(QCD)), with zero
denominator mapped to zero, descending ceil(efficiency*Nsignal) rank, ties
included. Keep achieved efficiency, threshold, signal/QCD counts and QCD passing.

R50/R30 are also evaluated in the seven half-open offline-jet-pT bins
[200,600), [600,1000), [1000,1400), [1400,1800), [1800,2200), [2200,2600),
[2600,3000) GeV. Both signal and QCD must belong to the bin. Each model/class/bin
gets its own threshold. Report excluded counts; global metrics include all jets.

Use 2,000 deterministic class-stratified paired jet bootstrap replicates for
R50/R30. Reuse the same signal and QCD multiplicities across all models and
working points in a replicate; recompute thresholds each time. Report percentile
68% and95% intervals for rejection, differences, anchor gaps and linear recovery.
Bin estimates are conditional on observed bin/class counts. Seeds for disjoint
bins are independent; paired differences of their replicate recoveries quantify
the predeclared X_cc 1800--2200 contrast with each adjacent bin. These are
pointwise intervals, not simultaneous discovery claims across all cells.

Global AUC/accuracy intervals use paired, class-stratified influence-function
covariances (normal approximation), avoiding thousands of full-population AUC
sorts. Macro-AUC influences include ties and covariance between one-vs-rest
tasks. Delta-method recovery intervals are withheld if the95% anchor-gap
interval includes zero. This method is explicitly distinguished from the
bootstrap used for rejection. Cross entropy is a point diagnostic.

Never discard undefined bootstrap ratios and report a conditional interval as
an unconditional one. If any replicate is censored or has a nonpositive anchor
gap, mark that recovery interval unresolved and show valid fraction. Zero QCD
passing is censored, not infinite measured rejection or zero uncertainty.
Provide a95% one-sided binomial rejection lower bound conditional on the
observed fixed threshold for such rows; it does not include threshold error.

This estimates finite **jet-sample** variation for fixed trained models. The
historical dataset does not verify event independence or old-trial disjointness;
preserve both caveats. Do not fabricate event IDs or seed variability. No matched
seed repetitions are registered; the two different student methods are not seeds.

## Execution and recovery

On 2026-12-10 the operator restored all 16 original ROOT files from CERN to
`/oscar/scratch/rlyang/hlt_classification/datasets/luka_fullsim_fullstat_20261015_restore_v1`.
Their SHA256 checks matched the preserved foundation inventory (23.66 GiB).
Registration may now explicitly bind this container with `--raw-container`.
It authenticates every file against the original foundation before publishing
locks; it neither recreates source markers nor changes historical specifications.
The new `RAW_SOURCE_BINDING/v1` records both the historical and actual container,
the original foundation hash, and the exact relative file/size/SHA256 inventory.
Workers retain their before/after raw-byte authentication and validation parity.
Existing locks retain their frozen location. This is a storage relocation only;
the comparison, membership, test-access gate and uncertainty protocol are unchanged.

Two jobs: one L40S inference job (6CPU,64,000MiB,48h ceiling), followed by a
CPU-only uncertainty job (6CPU,32,000MiB,24h). This replaces the generic Tigris
miniature requirement for this Oscar-only evaluation with local installed-Weaver
checks and an integrated real-Oscar **validation-only** acceptance before test
access. Recreate raw endpoint inputs for selected canonical validation batches
and compare all four outputs with their saved probabilities, including longest
HLT/offline witnesses. Freeze numerical tolerances before running; no waiver
based on test metrics. Record observed runtime, hardware and peak memory.

Decode bounded contiguous selected ROOT spans, with four models sharing the
same HLT input arrays. Export fixed chunks of probabilities/identities/labels/pT
with completion-last hash receipts. A retry verifies existing chunks and resumes
the same locked calculation; no new selection. A CPU-report failure reuses the
completed prediction manifest. Exclusive scheduler submission journals and a
process lock reject simultaneous or ambiguous retries. Publication is immutable.

No test has been run during local implementation. The operator's presence-only
inventory is not checkpoint authentication or production acceptance. Remote
acceptance and exact pushed-source submission remain required execution steps.

## 2026-12-10: Missing scratch metadata recovery

The first launch at `8f7140964eaabbbd37c982a80636d3f82cf62bf6` stopped in
preparation because the original scratch `cache_manifest.json` was absent.
That failure occurred before creating either evaluation lock or submitting any
jobs. Preserve its detached-launch log; use a fresh new-commit evaluation root.

The prepared-cache identity can also be authenticated through preserved HOME
admission records. A new `PREPARATION_BINDING/v1` record freezes the anchor,
original scientific specification, recovery gate, original foundation gate,
foundation metadata, preflight acceptance and bound gate-submission ledger.
These records must agree on the original prepared hash, exact raw source,
membership/foundation hash, counts, source and technical acceptance job.
No missing cache manifest is synthesized and no training cache is regenerated.

When a cache manifest exists, it must additionally authenticate; corruption or
unreadability never selects the alternative route. The chosen evidence route
and all file hashes are frozen and rechecked by both workers. Previously frozen
manifest-backed evaluation locks retain their original requirement. Old cache
payloads are explicitly not claimed as reverified. The same selected-checkpoint
checks and validation-only endpoint replay still precede all test decoding.
This changes preparation evidence handling only: models, ensemble weights,
population, input construction, numerical tolerances, resources and uncertainty
protocol are unchanged.

## 2026-12-10: Historical submission-ledger compatibility repair

The subsequent `4db55e4ac75bf072b72e39e9bedcfadae61ee586` launch stopped
while reading the preserved gate ledger, again before locks or submission. The
ledger uses `HCWDL_SUBMISSION_LEDGER/v2` and schema version 2; the evaluator's
generic metadata reader incorrectly required version 1. Both the admission
reader and the selected-model reader now call the original ledger validator.
Content hashes, campaign/job bindings and recovery lineage remain checked.
The evaluator's own schema remains version 1 and the scientific protocol is
unchanged. Tests construct historical ledgers with the production builder and
exercise both readers, rather than using invented version-1 ledger fixtures.
