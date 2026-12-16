# Run 2 six-class membership v1

Implementation: `run2_inputs/membership.py`. The active
[scientific plan](../plans/RUN2_SIXCLASS_MEMBERSHIP_PLAN.md) fixes production
budgets, selection and source. Historical FullStat/Run 3 membership formats are
not interchangeable with this namespace.

All records use schema_version 1 and canonical SHA-256 content hashes through
`data/cache_contracts.py`. Formats are `RUN2_SIXCLASS_MEMBERSHIP_{POLICY,SOURCE,
SPEC,MANIFEST,SUBMISSION}/v1`.

* POLICY binds the complete input audit spec/report, population identity, raw
  label map, role order, exact budgets, seed, algorithm and NumPy version.
* SOURCE inventories all isolated working-snapshot files by bytes and SHA-256,
  including generated namespace initializers; it records the base Git commit
  and explicitly states `committed_release=false`. This metadata-only workflow
  does not claim a published production training release.
* SPEC binds POLICY and SOURCE, audited source files, raw location, input
  contract, parent metadata file checksums and the scalar-only access scope.
* MANIFEST binds POLICY, execution SPEC and input audit report; it inventories
  deterministic NPZ membership files, class quotas, counts and split identity
  hashes. It records source/environment/access scope and leaves test inference
  sealed. All publication is atomic and refuses different existing bytes.
* SUBMISSION binds release/spec and the exact Slurm job/resources/output paths.

## Deterministic semantics

Population identity is canonical SHA-256 of domain
`RUN2_SIXCLASS_MEMBERSHIP_POPULATION/v1`, payload hashes and raw row counts sorted
by hash, six-class ordering, raw-label mapping and eligibility string
`known_six_raw_label_and_hlt_matched_and_both_nonempty`. Paths do not enter it.
Duplicate payload hashes fail, rather than silently deduplicating jets.

Class order is QCD, X_bb, X_cc, X_ss, X_qq, X_gg. For each class, canonical
SHA-256 of domain `RUN2_SIXCLASS_MEMBERSHIP_CLASS_PERMUTATION/v1`, population
hash, split seed and class index is interpreted as a base-16 integer and passed
to NumPy PCG64. Permute the ascending canonical row indices for that class.
Record and require the same NumPy version for exact assignment replay.

For each role in validation/final_test/TRAIN order, allocate its budget
proportionally to the remaining class capacities: integer floors of
`capacity * budget / total_remaining`, then one extra for the largest integer
remainders until the budget is exhausted. Break ties by ascending class index.
Subtract those quotas before allocating the next role. Unassigned eligible
capacity is unused; it is zero for the approved production budgets. With fixed
validation/test budgets, changing a later TRAIN budget does not reshuffle them.

Role codes are uint8: TRAIN=0, validation=1, final_test=2, unused=3, excluded=255.
Per-source NPZ arrays span all raw entries. Entry identity is implicit in row
position. Arrays: `jet_label` int32, `hlt_matched` bool, `jet_nparticles` int32,
`hlt_jet_nparticles` int32, `jet_pt` float32, `labels` int8 and `roles` uint8.
Integers/floats use little-endian storage. `labels` is 0..5 for eligible jets
and -1 otherwise. Empty/unmatched jets and other truth classes are excluded.
Offline `jet_pt` is an observer only; it never affects selection or allocation.

Each role's identity hash starts with UTF-8 bytes of
`RUN2_SIXCLASS_MEMBERSHIP_IDENTITY_SEQUENCE/v1`, NUL, role name, NUL, then rows
ordered by payload hash and entry. Every row contributes exactly 40 bytes:
the 32 payload-hash bytes followed by the uint64 little-endian entry index.
No filename, model seed, timestamp or class label is part of a jet identity.

## Verification and access

Authenticate complete audit content/parent hashes and its original source
snapshot, reject unknown labels/duplicate payloads/incomplete coverage, and
rehash each ROOT before reading its five scalar branches. Check scalar truth
counts against per-file audit counts and reject file changes during reading.
Native particle builders are not called.

`verify(root)` hashes membership and execution payloads, validates source,
shapes/dtypes/eligibility/counts, replays exact assignment and recomputes identity
hashes. It needs no ROOT data or particle access. Corrupt or stale artifacts fail
closed. Ordinary membership selection accepts only TRAIN and validation.
Role metadata cannot itself authorize final-test inference.

`event_independence_verified=false`: no event identifiers were supplied.
`final_test_inference_sealed=true`, `particle_reads=false`, `model_inference=false`
and `training_ready=false` describe this freeze's scope. Future training and
evaluation contracts must bind this immutable manifest without rewriting it.
