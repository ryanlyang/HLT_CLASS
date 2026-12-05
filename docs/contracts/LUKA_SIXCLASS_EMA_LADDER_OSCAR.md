# Uncapped EMA ladder artifact contract, version 1

Authority: [active plan](../plans/LUKA_SIXCLASS_EMA_LADDER_OSCAR_PLAN.md).
Implementation: `src/hlt_classification/luka_sixclass_ema_ladder_oscar/`.

Owned artifacts use `LUKA_SIXCLASS_EMA_LADDER_OSCAR_<KIND>/v1`, schema 1,
canonical content hashes, exact parent hashes and the development-validation
flags. They cannot be substituted for CAP50K, half-draw or WIDE-B256 results.
The reused population deliberately retains its original WIDE-B256 contract
and identity `57eb7febd6ee6ae2c9729bdcc5f58a4f34dea232d7b1eaf12b7901ca405025d1`.
Population replay checks frozen foundation/extended roles and canonical scalar
TRAIN/validation payloads. No final-test row arrays or particle reads are added.

`SPEC` binds clean pushed source, donor hashes, actual runtime and Weaver
sources, dataset transfer identity, population, recipe, DAG, storage reservation,
backend settings and per-stage resources. `RECIPE` declares uncapped full-epoch
draw/update counts, two-check validation policy, EMA policy, selected-EMA-only
teacher readout and EMA OFFLINE contrastive supervision. Native CE and the
existing auxiliary Smooth-L1/logit-KL/contrastive losses are unchanged.

`CHECK_COMMIT` files are named `train_STAGE/checks/01.json` through `40.json`.
Each binds one accepted job, fit parents, metrics row and full state file under
that job's immutable attempt folder. The marker is written last. `pass_number`
is the **validation check index**, not a full training epoch. `cursor` gives
`check_index`, full `epoch` containing the check, `epoch_fraction`, batch offset,
absolute `update`, current-epoch `draws_consumed`, and cumulative `total_draws`.
The raw/optimizer/EMA/RNG state repeats that cursor and the consumed draw-prefix
hash. Midpoint continuation authenticates the entire history and replays the
same full-epoch draw sequence before skipping the committed prefix. Negative
sampling uses the original absolute occurrence positions, including repeats.

Row loss means cover draws since the previous check; `loss_draws` binds that
interval. Sampling counts/hash/unique rows describe the consumed prefix of the
current epoch. Raw and EMA each store in-range and full-validation metrics and
full Hbb diagnostics. Full metrics are pooled from in/outside predictions, not
averages of AUCs or rejections. The publication additionally stores separate
in-range/full/outside summaries at each readout's selected checkpoint.

`TRAINING_REPORT` requires exactly 40 checks, `full_epochs=20`, identical
registered cursors, correct loss identities and LR/contrastive schedules.
`selected_pass`/`ema_selected_pass` are check indices; `selected_epoch` and
`ema_selected_epoch` are their fractional epoch labels. Raw and EMA independently
maximize the existing in-range selection key. `ema_selected_state_sha256` hashes
the actual selected native EMA tensors (names, shapes, dtypes and bytes).

`BANK` is TRAIN-only, with exact stage/coordinate, canonical IDs/labels,
selected EMA checkpoint/report file references, `teacher_readout="ema"`, and a
`selection` containing check, epoch, update and tensor hash. Both producer and
consumer verify that the checkpoint's tensor hash matches the selected EMA
state in the authenticated training report. Raw checkpoints, wrong report
bindings, different populations and mislabeled readouts fail closed. Embeddings
are the native classifier input, 128-wide FP32; probabilities are T=2 softmax
from the same selected EMA state. Standardization uses unique eligible TRAIN
rows, FP64 mean/std and 0.001 floor. The immutable arrays include those statistics.
DE000's normalized OFFLINE keys derive from this very bank, not a raw fallback.

`RESULT` is completion-last and binds selected raw/EMA files, both metrics and
prediction sets, report, accepted job, teacher receipts, view and startup proof,
plus a selected-EMA bank for every outgoing teacher. `RESULTS` and `progress`
read metadata only, use matching-readout anchors, preserve selections, and mark
unpublished fits provisional. Zero background passes remain censored; recovery
is unresolved for absent/nonpositive anchor gaps. Scientific underperformance
never fails acceptance or suppresses an experiment.

Submission uses six fit tasks, exact source and scheduler identity checks,
whole-DAG test-only review, intent-before-sbatch journals and an exclusive writer
lock. Explicit resume accepts only confirmed-terminal prior jobs, validates
committed states/results, and submits only unfinished fits. It does not cancel
or mutate prior jobs. Ambiguous submissions require reconciliation. Runtime
probes include real Weaver parity, four-check/two-epoch raw+EMA miniature,
maximum-support stress, native deployment, matching parity and measured memory/
remaining walltime. They are discarded before the seeded scientific fit.
