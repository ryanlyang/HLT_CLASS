# Controlled DE000 B128 Oscar contracts

Authority: [active scientific plan](../plans/LUKA_SIXCLASS_B128_OSCAR_PLAN.md).
Implementation: `src/hlt_classification/luka_sixclass_b128_oscar/`.
This is a new experiment, not an execution override of the B256 fit.

All owned artifacts use `LUKA_SIXCLASS_B128_OSCAR_<KIND>/v1`, schema version 1,
canonical SHA256 content hashes, explicit parent hashes and development-validation
scope flags. Original teacher artifacts retain their original contracts and
parents. They are never rewritten to appear native to this experiment.

## Registration and reuse

`RECIPE` declares TRAIN batch 128, evaluation batch 256, 19,439 updates per epoch,
20 epochs and 2,488,148 draws per epoch. Its reference-recipe parent is the exact
wide-B256 recipe. All existing loss, optimizer, seed, population and schedule
semantics are inherited unchanged. The only registered task is `train_DE000`.

`REUSE` binds the completed wide-long b94cb3d2 spec file and source, plus all six
reference model receipts and their origin specs. Expected jobs are 9544070,
9544071, 9636337, 9636338, 9636339 and 9636340. OFFLINE/M0HLT resolve through
the original d534fcfe baseline campaign. Authentication runs the original
validator in the original checkout/runtime, verifies successful terminal
accounting, selected reports/checkpoints/predictions and bank payload hashes.
Original source snapshots must still match. Registration and submission fail
if any required historical artifact is missing or changed.

`SPEC` binds that reuse record, the same raw transfer/foundation/population,
exact pushed source, installed runtime/backend, node seeds, recipe and resources.
Resources are one L40S, six CPUs, 192000 MiB and 2880 minutes. The 4 GiB output
budget is additional space; it assumes the dataset, runtime and parents remain
in place. No particle cache or outgoing teacher bank is published.

## Execution

`PLAN`, `SUBMISSION_INTENT`, `SUBMITTED` and the writer lock provide single-job
submission with scheduler dry review. An unresolved sbatch intent blocks retries.
Explicit resume requires exact prior jobs to be terminal; completed DE000 cannot
be resubmitted. No automatic cancellation or modification of parent jobs occurs.

`FIT_BINDING` binds the new spec/population and four original teacher receipts.
Each bank revalidates TRAIN identities, labels, checkpoint/report and normalization
parents before use. Pure-HLT inputs feed DE000; offline information is supervision.

`EARLY_MEMORY`, `STARTUP_PHASE` and `STARTUP` record real allocation checks,
installed-Weaver parity, a discarded two-epoch miniature, gradients, deployment
parity, B128 maximum-support TRAIN stress, B256 evaluation stress, matching parity,
and the measured full-fit time/memory estimate. No probe state initializes the
scientific fit. Invalid/nonfinite inputs or insufficient resources stop execution;
poor classification metrics do not.

`EPOCH_COMMIT` publishes only after complete student/optimizer/CPU-and-CUDA RNG
state. Epoch rows authenticate draw order, class/bin exposures, update count,
LR, coefficients, losses and both validation populations. Resumption replays
only uncommitted epochs and preserves the original initialization and draw RNG.

## Evaluation and publication

`TRAINING_REPORT` uses the same in-range macro-AUC checkpoint selection and
tie breakers as B256. Full Hbb selection remains a labeled diagnostic. Final
test roles remain sealed. `METRICS` includes in-range, outside, pooled full
validation and per-bin diagnostics. Pooled AUC and rejection thresholds are
recomputed, not averaged across subsets. Zero-passing rejection is censored.

`RESULT` is completion-last and binds selected native HLT weights, report,
in-range/outside predictions, metrics, view proof and startup acceptance.
`RESULTS` compares old/new DE000 with the same frozen M0HLT/OFFLINE anchors.
The progress/results commands verify metadata/report bindings only and state
that binary payloads, full lineage and scheduler state were not rechecked.

Source reuse is recorded in `donors.json`: 115 source files with exact byte
hashes, including original provenance dependencies and adapted worker code.
No `Fresh_check` runtime dependency is introduced.
