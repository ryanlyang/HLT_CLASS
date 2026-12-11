# Five original FullStat students: exploratory validation weight sweep

The user requested five-model ensembling and different weights on 2026-12-10,
then explicitly prioritized R50 recovery across classes. This is a new
development-validation analysis after the original fixed two-model final-test
report was viewed. It does not amend that evaluation's finalist/execution locks
or use its test predictions. Results are exploratory validation-selected results,
not new independent test evidence.

Use the original natural 500,000 validation jets, eleven-class probabilities,
and original M0HLT/OFFLINE anchors. Freeze these five already AUC-selected HLT-only
students: Six-teacher subclass-on (epoch17), Multi3+contrastive (17),
Multi3+contrastive+subclass0.5/contrastive0.3 (17), fine-tuned DE000 (added6),
and previous split-head DE000 (16). These are five strong methods with different
training histories, not a claim that they are the five highest individual AUCs.
No new seed-repeat model, teacher, richer-input rung, balanced-data run or
post-selection epoch is silently included.

Search all 1,001 nonnegative five-component weight vectors in steps of0.1 that
sum to1. Include zero weights (sub-ensembles), every singleton, equal-five, and
the historical Six-teacher/Multi3+C 50/50 reference. One scalar weight per model
applies to every jet/class; no class-dependent pooling or temperature fitting.
Reconstruct logits with FP64 log probabilities and softmax their weighted sum.
This agrees with logit pooling up to stored probability precision. Do not clip
stored zeros: any candidate that assigns positive weight to a model with zero
probabilities is explicitly unresolved. Other candidates and individual saved
model metrics remain reportable.

Rank by the arithmetic mean of linear R50 recovery over X_bb, X_cc, X_ss, X_qq,
X_gg with equal class weight. Their original anchor gaps must be finite/positive.
The other five signals have censored reference rejection and cannot be assigned
finite recovery or averaged as infinity. Display all ten classes for detailed
finalists. Secondary tie-breakers: largest minimum recovery across the same five,
then lexicographic integer weight tuple. Also display the best worst-class
candidate separately. Do not reject scientifically poor or negative results.
Candidates with censored objective-class rejection retain unresolved status and
are not ranked as infinitely good. Record passing-QCD counts and signal counts.

Evaluate every grid candidate on all validation jets; no downsample shortlist.
Use partition-based signal quantiles with descending ceil(0.5*Nsignal) rank and
inclusive ties. Compute full AUC/accuracy/CE and all-class R50/R30 for the top10
ranked candidates, best worst-class candidate, five singletons, equal-five and
original pair (deduplicated). No confidence interval from this in-sample search
is advertised as correcting weight/model selection. Full grid CSV and all-class
finalist tables preserve gains and regressions relative to the original pair.

Authenticate original metadata, selected checkpoint/report/prediction output
receipt bindings, accepted job ledgers, original population token, AUC selection,
prediction checksums and identical unique identity/label ordering. Only original
validation_predictions.npz files are decoded. Original TRAIN banks, raw ROOT,
old environments, inference and final-test artifacts are unnecessary. Do not
claim replayed full source/training lineage or live scheduler accounting.

Implementation is an additive operations module and thin CLI/CPU Slurm worker.
Source/recipe/input hashes and versions accompany an immutable analysis manifest;
candidate receipts allow an explicit interrupted restart under the same manifest.
No previous report is overwritten. Use one CPU-only batch job, four workers,
one BLAS thread each,16GiB and2h ceiling. Local synthetic tests verify probability
pooling, grid coverage, exact ties, input/role/receipt failures and resumability.
As there is no model execution, installed-Weaver parity or a GPU miniature is
not applicable. Nothing is submitted by local implementation.
