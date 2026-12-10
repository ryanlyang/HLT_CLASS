# FullStat original-method student repetitions v1

Authority: [active plan](../plans/LUKA_FULLSTAT_SEED_REPEATS_PLAN.md).
Implementation: `src/hlt_classification/luka_fullstat_seed_repeats/`.
Donor commit: `afd24ad4bb84f419023c7f9783c5c455b8c3d40b`.

`LUKA_FULLSTAT_SEED_REPEATS_{KIND}/v1`, schema 1, uses canonical content hashes,
explicit parent hashes and immutable publication. Kinds are RECIPE, SPEC,
BLOCK, CHUNK, HLT_CACHE, REVIEW, SUBMISSION_INTENT, JOB, SUBMISSION, STARTUP,
EPOCH, TRAINING_REPORT, TASK and RESULTS. All are development-validation only;
test remains sealed. The original bank, recipe and selected-output contracts
remain unchanged. New locations do not redefine original scientific identities.

SPEC binds the two original parent specifications, prepared-population
admission, foundation, all seven embedding banks, six logit banks, subclass
targets/prototypes, four reference selected outputs, exact pushed source,
runtime fingerprint, restored raw file identity and dedicated storage roots.
Each frozen payload is fully hashed before submission. Only absent originals
can use the explicit archive; existing corrupt originals fail closed.

Historical multiview owners retain their original versions: CONCAT uses
`LUKA_FULLSTAT_MULTIVIEW_SPEC/v2` (schema 2), and recovered FUSION uses
`LUKA_FULLSTAT_MULTIVIEW_RECOVERY_SPEC/v1` (schema 1). The explicit owner
reader dispatches these two contracts to the original multiview validator;
it does not accept arbitrary self-declared schema versions. Owner file and
content hashes, scope flags, root and bank parent bindings remain checked
during admission and reuse. Bank manifests and repeat records remain schema 1.
This compatibility repair changes no scientific contract or training recipe.

RECIPE embeds the unchanged donor recipes and explicitly overrides their
historical random seeds through new streams. For root seed 1101 or 1102,
each stream is the unsigned little-endian integer of the first four bytes of
SHA256(`FULLSTAT_STUDENT_SEED/v1:{root_seed}:{stream_name}`). Native
initialization/dropout, order, matching, subclass, candidate sampling, and
each teacher's embedding/logit head have separate streams. Shared streams
are identical across the two methods within a pair. Donor seed constants in
embedded recipes are historical descriptions, not the effective repeat seeds.
All effective streams are saved in the recipe and training reports.

The HLT cache stores only original TRAIN and validation identities and labels.
Each ROOT interval excludes sealed-test and unused rows; it requests only HLT
particle branches. The unchanged physical and feature transformations produce
exactly the original D000 endpoint. Cache blocks bind the original foundation
and original prepared-population token; a new HLT_CACHE hash authenticates the
new cache itself. The RamCache's legacy `foundation_sha256` attribute retains
the prepared-population token required by donor bank validators. It does not
claim that the reconstructed cache is the original seven-view cache.

One CPU setup and four serial scientific allocations form an `afterok` chain.
Scheduler templates, dry review, intent, accepted IDs and final submission
ledger are saved per attempt. Submission failure does not automatically retry
or cancel anything. Explicit resume requires all old exact jobs terminal and
a complete ledger. Accepted IDs, commands, source, runtime, allocation and
backend are checked by each worker. A partial ledger is deliberately ambiguous.

EPOCH binds task/spec/recipe, accepted job, all original loss diagnostics,
validation metrics and full student/optimizer/CPU-RNG/CUDA-RNG state. Resume
requires a contiguous authenticated prefix, keeps the original epoch and
update numbering, and restores optimizer and RNG state. Interrupted partial
epochs are repeated from the last completed epoch. All 20 states remain on
scratch. Publication keeps the selected native HLT model and validation
predictions in HOME and verifies them against the selected full state.
Finite poor metrics never reject a fit or its dependent tasks.

RESULTS uses each model's original AUC-selection key and the original M0HLT
and OFFLINE anchors. Ensembles have fixed equal logit weights, reconstructed
by averaging log probabilities up to stored probability precision. A zero
stored probability makes this derived ensemble unresolved; it does not fail
the student fit. Results include accuracy, AUC, R50, R30 and linear recovery.
Three-pair sample standard deviations are conditional student-seed variation,
not finite-test-sample confidence intervals or teacher-training variation.
There is no seed selection, weight search, test evaluation or teacher refit.
