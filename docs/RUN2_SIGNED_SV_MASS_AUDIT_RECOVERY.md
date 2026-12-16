# Signed secondary-vertex mass and Run 2 audit recovery

The operator now reports recovery job **10636786** completed with exit0:0
in3m38s. The saved submission binds spec
`69bc7f5d4644ee24b87fd911b94cc00e930304a0e4be9d9352392bd423f20704`.
Its output root is
`/oscar/home/rlyang/hlt_classification/reports/run2_extrafeatures_audit_5d9ded1048ff_r1`.
The operator provided the final summary: all30 files passed,8,081,321 raw
rows and8,079,932 built matched nonempty rows. Six-class candidates total
7,507,526, with no unknown raw codes. See the
[complete count record](RUN2_FULL_DATASET_AUDIT_RESULTS_2026-12-15.md).
The full `report.json`, including exact reuse/signed-mass counters and pT
occupancy, has not been independently retrieved. Partial v2 totals below
remain historical.

The original audit, job 10635265, finished with 29/30 files passing.
It stopped on `jetclass2/train_higgs2p/merged/ntuple_merged_3.root`,
in the interval [358400,359424). The follow-up read-only probe found one
affected matched jet in that interval, at entry 359348. Its raw label is187
(QCD under the provisional code map) and jet pT is406.6277466 GeV.

## Diagnosed value and policy

The offending SV has pT373.6612549 GeV, absolute eta1.48623097 and
stored mass-0.198358491 GeV. All the printed SV fields are finite.
The original adapter rejected every negative mass before reconstructing its
four-vector. That guard was too restrictive for a signed ROOT mass field.

[ROOT's Cartesian Lorentz-vector mass definition](https://root.cern.ch/doc/master/genvector_2inc_2Math_2GenVector_2PxPyPzE4D_8h_source.html)
returns -sqrt(-m-squared) when the invariant mass-squared is negative.
Therefore the inverse is m-squared = m*abs(m), rather than always m*m.

For this SV, the derived momentum magnitude is868.1322643 GeV and signed
mass-squared is-0.039346091 GeV-squared. The ratio abs(m-squared)/p-squared is
5.2207e-8, smaller than float32 epsilon1.1921e-7. This is compatible with
four-vector rounding near the light cone. The unrounded source vectors are
not available, so the precise origin of the negative value is not established.
Massless, signed-mass and absolute-mass reconstructions all round to the same
float32 energy for this particular SV.

The active contract becomes `RUN2_EXTRA_FEATURES_INPUTS/v3`.

- Retain the jet and vertex and preserve the stored signed SV mass feature.
- Continue the original normalizations and finite, pT and geometry checks.
- For nonnegative SV masses, retain the exact v2 hypot(mass,pt*cosh(eta)) energy.
- For a negative mass, reconstruct E=sqrt((pt*cosh(eta)) squared minus mass squared).
  Require positive finite energy-squared.
- Count accepted negative signed masses. Do not silently take abs(mass),
  clamp the mass feature, remove the jet or weaken other validations.

This is an explicit change to the adopted input representation, with a new
contract identity. It is not a claim that we have authenticated the exact
December 14 producer implementation.

## Reusing the 29 successful checks

The recovery registers a new immutable spec and output directory. It does not
rewrite the failed audit. Its source release is
`5d9ded1048ffd90368e3439a61665f60ac09c6dc9c2184f51c0e1a1487c1f7fd`,
and the v3 input-contract hash is
`39b8f85a324676957e5552b331a12b1d1d1fae93ba77776a633bd44ccc6c11d9`.

The v2-to-v3 bridge accepts only the exact original parent spec
`6bef7a0d4ed8ed74b1b734aeae1502e5ed39f64d52bffe3a2c8917d53c87ff8f`
and input definition
`9ba4cbd08124f0ed4f795c5bc169ca4c1d64eb2a2886e92fc20420b27da08bbb`.
It authenticates the parent report, each completed file record, the original
source snapshot and inventory. Label mapping, pT diagnostic bins, numerical
environment and all input parameters must agree, apart from the declared
SV-mass policy and contract version.

The old inputs source is pinned by SHA-256
`5d4ff69e5cea227bf2fda87f5dc4030754e96ac0c3e7a739bd23a8c3c151d680`.
Its AST outside the SV builder must match the new implementation. Successful
v2 scans establish nonnegative masses on all selected vertices. On that
domain, v3 executes the same transforms and preserves the exact v2 energy
calculation. Regression tests compare all HLT, Offline and CONCAT tensors
bit for bit with the frozen original source.

Each reused ROOT payload is freshly rehashed. Reused per-file records acquire
explicit previous-file and reuse-proof parents. The unsuccessful file is
decoded again under v3. Parent metadata changes, unsupported definitions,
source drift and payload differences fail closed.

The versioned proof envelope is `RUN2_FULL_DATASET_AUDIT_REUSE_PROOF/v1`.
The audit spec/report storage formats remain v1 and bind the new v3 input
definition. The new report records its reused-file count.

## Tests and execution

All 53 focused tests passed. They cover the actual offending SV values,
finite native-model forward and gradients, bitwise v2 equivalence on the
nonnegative domain, recovery with a failing signed-mass fixture, immutable
parent guards, corrupted inputs and both normal/recovery CPU submission.

The source bundle is ready for a CPU recovery request with2 CPUs,12 GiB
and a4-hour limit. Only the failed file needs particle decoding; every ROOT
payload is still rehashed. Actual submission status and job ID are recorded
in the local `artifacts/run2_full_audit_oscar_5d9ded1048ff/oscar_submission.json`
receipt once authenticated submission succeeds.

The original 29-file totals are partial:7,715,484 raw rows and7,714,170
input-valid matched rows. They must not be labeled as full-dataset totals.
The recovery's complete report is the next evidence needed before selecting
membership sizes or training. No inference, training, class resampling, pT
cut, source ROOT change or final-test access occurs in this recovery.

