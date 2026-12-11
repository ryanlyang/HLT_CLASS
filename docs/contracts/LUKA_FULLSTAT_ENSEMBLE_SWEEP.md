# Exploratory FullStat ensemble sweep v1

Authority: [active plan](../plans/LUKA_FULLSTAT_ENSEMBLE_SWEEP_PLAN.md).
Package: `hlt_classification.operations.fullstat_ensemble_sweep`.

`LUKA_FULLSTAT_ENSEMBLE_SWEEP_{RECIPE,MANIFEST,CANDIDATE,REPORT}/v1`
uses schema1, canonical content hashes and explicit parents. MANIFEST binds
source files/commit, runtime metric-library versions, fixed input receipts and
byte hashes, ordered identity digest, original prepared-population token and
the exact grid/objective. It explicitly records that prior final-test results
have been observed, while this analysis accesses validation only. Historical
model/scientific schemas remain unchanged; HCWDL submission ledgers keep v2.

CANDIDATE binds manifest and integer weight tuple. It stores objective-class
R50, recovery, counts, mean/minimum recovery, or an explicit unresolved reason.
REPORT binds every candidate receipt plus detailed finalist metrics, fixed
references, ranking and output tables. No NaN/infinity is encoded as a measured
metric. Existing artifacts must match their identity; resume never searches a
different grid or replaces old weights, inputs, runtime or source.

No test-evaluation authorization, final-test prediction reference, raw-file
reader, inference, teacher fit or checkpoint reselection belongs to this module.
The registered input and basename allowlist is checked before payload decoding.
The comparison uses seven saved validation files (five students plus anchors).
Full source and training-payload lineage are not independently replayed.

Historical publication layouts are explicit: original M0HLT and OFFLINE use
`receipt.json` with `result.report_sha256`; the five students use
`task_receipt.json` with `report_hash`. Both must bind the selected report hash.
The recorded provenance retains the actual receipt path. There is no
existence-based fallback to a different receipt (in particular, split-head
training also has a lower-level `receipt.json` that is not its task publication).
This compatibility repair does not change v1 pooling, selection or output
semantics and does not alter any historical artifact.
