# CAP50K Oscar contracts, v1

Authority: [active plan](../plans/LUKA_SIXCLASS_CAP50K_OSCAR_PLAN.md).
The `LUKA_SIXCLASS_CAP50K_OSCAR_* /v1` family is distinct from wide-B256 and
half-draw artifacts. Canonical SHA256 hashes omit only `content_hash`.

`contracts.py` defines the six classes, immutable counts, cap, seed, stage DAG,
losses, optimizer schedule, EMA policy and allocation limits. Rehashed changes
to these semantics are rejected by `campaign.check`. Original dataset source
and extended roles are replayed using the pinned donor implementation. Raw
producer label 206 remains excluded under the established label policy.

`population_audit.json` is the portable scalar audit. Population hash:
`bf26882a6fb1895f42cb126440ca539b460bc0deac78748587e82cdae65fff69`.
Canonical rows payload SHA256:
`3ed9d90c283010153c4e69701edeb7dd7decc8ad7e2a1d75b62ae51d9683ea5e`.
`POPULATION` binds foundation and extended-role parents, full and capped class
occupancies, preserved validation membership, maximum particle support, and
the relative rows payload. Loading replays selection and compares every saved
TRAIN/validation identity, label, pT and retained original TRAIN index.
There are no exported final-test row arrays. `255` is a transient excluded-read
code for rejected TRAIN rows, not a reassignment in the original role records.

`RECIPE` binds the fixed population, replacement draws, partial final batch,
raw teacher policy, EMA and selection. `SPEC` binds source snapshot/commit,
runtime fingerprint, dataset transfer/producer, population, recipe, teacher
graph, resource requests and storage reserve. Only fresh same-campaign teachers
are allowed. All models share the fixed retained TRAIN rows; teacher banks are
not sampled lists of repeated training occurrences.

`EPOCH_COMMIT` is published after the full checkpoint. It binds spec, population,
teacher result receipts, exact stage/epoch/job, draw-order hash and metric row.
State contains student, AdamW state, CPU/CUDA RNG, optimizer cursor and EMA
native parameters/buffers/update cursor. Resume authenticates every committed
epoch and raw/EMA best selections. Uncommitted attempt payloads remain separate.
Completing training and then failing export resumes publication without extra
training updates. The final two-jet batch is an ordinary optimizer update and
one EMA update; it is neither dropped nor padded.

`BANK` binds raw selected checkpoint/report, spec, capped population and recipe.
Its `teacher_readout` must equal `normal`. TRAIN identities/labels must exactly
match the consuming student. Embeddings have width 128, train-fitted mean/scale
with the existing 0.001 floor, and T=2 six-class probability targets. No EMA
bank is published. M0HLT has a bank because UE100/DE050 require it.

`STARTUP` and `EARLY_MEMORY` bind real authorized longest-row witnesses,
installed-Weaver and native-deployment parity, finite connected gradients,
CE-only native classifier gradients, two-epoch raw/EMA save/reload, measured
memory, and walltime estimate including two validation readouts. CONCAT uses
the pinned pair-storage and pointwise-gradient policies and parity witnesses.
Acceptance runs inside science allocations and cannot initialize a science fit.

`RESULT` is completion-last and binds both selected native checkpoints, one
training report, normal/EMA in-range and outside prediction files, metrics,
view/acceptance evidence and raw outgoing bank where applicable. Readout
selections are independent; full and outside validation keep their respective
in-range-selected checkpoint. Tie order is macro AUC, lower cross entropy,
macro log R50, then earlier optimizer update, matching the existing selector.

`RESULTS` and the CLI use same-population, same-readout anchors. Recoveries with
missing/censored measurements or nonpositive OFFLINE-minus-M0HLT gap are null.
Full validation is recomputed on pooled predictions, never an average of AUCs
or rejection values. All reported results are development validation.

`PLAN`, `SUBMISSION_INTENT` and `SUBMITTED` bind reviewed commands and exact
scheduler IDs. A missing/uncertain submission receipt blocks retries until
reconciled. Resume requires terminal accounting for all previous campaign IDs,
and authenticates completed dependencies before omitting them. No wildcard
cancellation, silent replacement, automatic test evaluation, or failed-score
gate exists. `final_test_sealed=true` and `final_test_accessed=false` are required
throughout. Event independence and old-trial overlap remain unverified.

Reused files are pinned by Git-object SHA256 at commit
`78fc576939ee0543ee3861e623b25933931f74ad` in `donors.json`; the clean pushed source
snapshot additionally binds all owned implementation files.
