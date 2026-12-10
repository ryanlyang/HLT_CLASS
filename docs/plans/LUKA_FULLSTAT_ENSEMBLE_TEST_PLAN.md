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
