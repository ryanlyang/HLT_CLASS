# D20 encoder-update probe v1

Authority: [plan](../plans/LUKA_D20_ENCODER_UPDATES_HYDRA_PLAN.md).
Namespace `LUKA_D20_ENCODER_UPDATES_HYDRA_*/v1`. Scope TRAIN gradient diagnostic;
final_test_sealed=true, final_test_accessed=false, diagnostic_updates_discarded=true.

SPEC binds exact pushed source/import closure/runtime, parent immutable full-D20
SPEC and population, exact copied EPOCH/full-state references, task/seed/start/
bank/normalization parents, production batch256 and four GPU ranks. SNAPSHOT is
completion-last and content authenticated. It is never resumed as training.
INPUTS binds fixed balanced draw indices, unique TRAIN rows and canonical
identities, raw file/source/role evidence, applied full-TRAIN normalization and
same-seed standardized bank rows. No final-test or validation particle access.

MEASUREMENT separates sample-weighted global gradients for CE, embedding and
encoder reconstruction, their sums, decoder gradients and tap VJPs. Norms and
cosines have explicit scope/group definitions. Zero-norm ratios/cosines are
null with zero norms retained. No gradient size or metric quality threshold
may fail or skip a registered measurement.

Counterfactual AdamW steps reload the exact same optimizer moments, parameter
groups/model parameters and RNG; report gradients separately from updates.
The original coefficients and draw position own the production parity check.
At a valid zero-decoder-weight NO_PREP checkpoint, an isolated unweighted VJP
is measured while the scheduled optimizer alternatives retain zero decoder/
encoder weight. Its diagnostic unweighted loss is not substituted for the
production kernel's deliberately skipped decoder loss.
Coefficients0/2.5/5 compare instantaneous updates at a frozen checkpoint and do
not constitute trained-model ablations. State is reset for every probe batch.

PLAN/INTENT/RESPONSE/SUBMITTED bind own actual scripts and exact scheduler IDs;
no job cancellation/holding or parent lock is exposed. One CPU preparation and
one whole GPU probe job. RESULT binds all batch measurements, input/snapshot
receipts, source/runtime and per-rank numerical acceptance. Failure leaves own
journals and reports for inspection. Parent campaign files/jobs are read-only.
