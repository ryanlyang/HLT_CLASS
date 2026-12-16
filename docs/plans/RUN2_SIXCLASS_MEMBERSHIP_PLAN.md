# Run 2 six-class frozen membership

This plan governs only source selection and immutable row assignment for the
December 14 extra-feature data. It follows the accepted complete technical audit
under `RUN2_EXTRA_FEATURES_INPUTS/v3`. It does not authorize model training or
final-test inference. The user authorized freezing all eligible jets and chose
approximately 4.5M TRAIN, 1M validation and 2M test. The 7,526-jet remainder goes
to TRAIN, so no eligible jet is discarded.

| Role | Jets |
|---|---:|
| TRAIN | 4,507,526 |
| Validation | 1,000,000 |
| Final test | 2,000,000 |
| Unused eligible jets | 0 |

## Population

Use all 30 authenticated ROOT files and the six raw-label classes QCD, X_bb,
X_cc, X_ss, X_qq and X_gg. Require `hlt_matched` and positive native Offline
and HLT particle multiplicities. The full audit already validated the v3 inputs
for these rows. Raw labels 161..187 map to QCD; 0,1,2,3,9 map respectively to
bb,cc,ss,qq,gg. Other recognized classes remain excluded. QCD in Higgs-production
files is included: directory names never override the row's raw label.

The eligible population is 7,507,526 jets, without a pT cut or pT flattening.
Its natural class proportions are retained in every split. Later training will
apply equal-class sampling to TRAIN only. Freezing this membership neither
implements nor applies that sampler. Validation/test retain natural weights.

## Assignment

Use `RUN2_SIXCLASS_MEMBERSHIP_*/v1`, detailed in the
[reusable contract](../contracts/RUN2_SIXCLASS_MEMBERSHIP.md).
The split seed is 12345 and is independent of subsequent model seeds.
Order files by payload SHA-256, then entries within each file. Derive a separate
PCG64 seed per class from the fixed population identity and split seed, and
permute that class's eligible row indices. Allocate validation, then final test,
then TRAIN using sequential integer Hamilton quotas with class-index ties.
Each role gets its exact total. Every eligible row receives exactly one role.

No particle matching, input reconstruction, fitted normalization or model is
needed. Rehash the ROOT payloads and read only five scalar branches. Bind the
complete audit, exact input definition, numerical environment and source snapshot.
Verify the persisted membership by replaying the assignment before declaring
the freeze complete. Retries reuse identical bytes and cannot change the policy.

The canonical Oscar foundation is
`/oscar/home/rlyang/hlt_classification/foundations/run2_extrafeatures_sixclass_v1`.
Keep its small membership arrays and manifests in HOME, with ROOTs on scratch.
A single CPU job requests 2 CPUs, 8 GiB and two hours. A root-wide submission
claim prevents concurrent source attempts from launching duplicate freezes.

## Scope and limitations

Identity is `(source payload SHA-256, raw entry index)` in the audited tree.
The ntuples have no event/run/lumi IDs. This establishes disjoint jets, not
verified disjoint events. Exact producer provenance and possible overlap with
old productions remain unverified. The two previously inspected development
files belong to this source and were technically inspected before assignment;
no model results were obtained from them.

Final-test inference remains sealed. Labels, role codes, source indices and
Offline pT are membership/observer metadata and are forbidden deployable inputs.
The ordinary selector accepts only TRAIN and validation. A later locked evaluator
must implement final-test particle access separately. A genuine production-worker
miniature and exact published source remain prerequisites for training release.
