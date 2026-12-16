# Full Run 2 dataset audit on Oscar

Recovery10636786 has now passed all30 source files under v3. The
[final count record](RUN2_FULL_DATASET_AUDIT_RESULTS_2026-12-15.md) documents
8,081,321 raw rows,8,079,932 built matched rows and7,507,526 six-class
candidates. The original v2 execution below is preserved as history.

The original v2 audit finished with 29/30 files passing. Higgs file 3 stopped
on a finite negative stored SV mass. The passing-file totals below are
incomplete until recovery. The v3 adapter preserves ROOT's signed mass and
reconstructs compatible positive energy, without dropping the vertex or jet.
The recovery uses a new spec and an authenticated positive-mass-domain proof
to rehash and reuse the 29 passed files and rescan the failed file. Original
source, spec, report and completed file records are retained.
See the [signed-mass recovery](RUN2_SIGNED_SV_MASS_AUDIT_RECOVERY.md) for the
exact observed values, policy and reuse proof.

The requested read-only dataset audit was submitted as **10635265**.
This is a CPU data-quality job, with no training, model inference, class
resampling, pT cut or train/validation/test membership assignment.

## Registered execution

| Field | Value |
|---|---|
| Dataset | /oscar/scratch/rlyang/hlt_classification/datasets/luka_run2_extrafeatures_20261214_v1 |
| Source | /eos/user/l/llambrec/jetclass/output_20261214_extrafeatures |
| ROOT files | 30, comprising 11 Higgs-production files and 19 QCD files |
| ROOT bytes | 49,139,321,751 |
| Input contract | RUN2_EXTRA_FEATURES_INPUTS/v2 |
| Resources | 4 CPUs, 12 GiB, 12-hour limit, no GPU |
| Output | /oscar/home/rlyang/hlt_classification/reports/run2_extrafeatures_audit_7cf72102fd33_r1 |

The registered spec content hash is
`6bef7a0d4ed8ed74b1b734aeae1502e5ed39f64d52bffe3a2c8917d53c87ff8f`.
The isolated source release is
`7cf72102fd33bb476bc0ae3a3b02e9628517092448161f1aefaee9102c6f6179`.
The local submission receipt is
`artifacts/run2_full_audit_oscar_7cf72102fd33/oscar_submission.json`, with hash
`7ac577cc6e8126fc9b9947e142b59d0d0556b52119eb9354b337455f099e1094`.

The operator previously transferred the full source and reported every CERN
checksum as OK. Registration found a complete checksum list, required its
exact 30-member inventory and total bytes, and checked its two development-file
references against the authenticated local samples. The compute job hashes
every ROOT payload against that list before decoding it.

The source bundle freezes only the audit modules, input adapters, their small
dependency set, CLI and reference schema. It uses explicitly generated empty
namespace initializers to avoid importing unrelated sibling pipelines. It
contains about 28 KiB of compressed tools and metadata, without ROOT payloads.
This is an authenticated working-tree snapshot for a data audit, not a clean
pushed training release. It preserves unrelated local changes.

## Checks and outputs

Each bounded worker processes one ROOT file at a time and checks its complete
logical schema against the authenticated 127-branch development reference.
The latest tree cycle, schema hash and payload identity are recorded.
Every particle field's jagged length is checked against the rest of its
collection and the available declared collection count. Raw nonfinite values
are counted, including branches outside the chosen feature list.

All HLT-matched rows with nonempty native PF collections pass through both
the HLT and Offline v2 builders. This includes rows outside the six-class
candidate set. Native geometry, vectors, transformed features and valid masks
must pass. Missing-significance replacements and cap losses are counted.
The adopted impact mapping and masks follow the
[input contract](contracts/RUN2_EXTRA_FEATURES_INPUTS.md).

The six-class candidate map is QCD=161..187, X_bb=0, X_cc=1, X_ss=2,
X_qq=3 and X_gg=9. Codes 10..14 are recorded as other recognized classes.
Every raw code is counted. Unknown codes remain explicit and block successful
acceptance. The numeric-to-physics map retains the existing provisional
JetClass-II interpretation; this audit does not authenticate the exact
producer's truth-matching implementation.

Counts are grouped by payload and raw labels. QCD rows found in a Higgs-production
file remain QCD candidate rows in this diagnostic. No choice about including
or excluding them from future training is made here. Offline-pT counts,
min/max and fixed-bin occupancy are reported for each of the six candidate
classes. There is no pT flattening or range selection.

Outputs are immutable, content hashed and source/spec bound.

| File | Meaning |
|---|---|
| audit_spec.json | Frozen dataset inventory, reference schema, input mapping and source |
| files/*.json | Completed individual payload audits, usable for an exact-spec resume |
| report.json | Combined counts, pT occupancy, repairs, schema and integrity diagnostics |
| results.txt | Human-readable totals, six-class counts and any file errors |
| submission.json | Saved Slurm job and source/spec bindings |
| scheduler_estimate.txt | Successful test-only resource-request response |
| audit-10635265.out | Job log |

A complete per-file result can be reused only after validating its metadata,
spec parent and current ROOT payload hash. Failed files do not discard completed
file results. Overall acceptance requires every file, known label codes and no
duplicate payload hashes. Invalid input findings produce a failed audit with
diagnostics, without changing the data. No downstream training job is submitted.

The report explicitly leaves event independence and training readiness false.
The available schema cannot establish event-level independence merely from
distinct row positions. Membership construction and a production-worker
miniature remain later steps.

## Watching the existing job

From an existing Oscar terminal:

```bash
A=/oscar/home/rlyang/hlt_classification/reports/run2_extrafeatures_audit_7cf72102fd33_r1
squeue -j 10635265
tail -n 40 -F "$A/audit-10635265.out"
```

Ctrl-C stops only the log view. Once complete:

```bash
cat /oscar/home/rlyang/hlt_classification/reports/run2_extrafeatures_audit_7cf72102fd33_r1/results.txt
```

The saved receipt establishes successful submission. Live scheduling and final
results were not independently read back during this session. Do not relaunch
the stage helper to request another audit while this job is pending or running.

## Implementation and local validation

Reusable logic lives in `run2_inputs/full_audit.py`. Source-bundle and
SSH/submission logic live in `run2_inputs/audit_oscar.py`.
The thin CLIs are `scripts/audit_run2_dataset.py` and
`scripts/stage_run2_dataset_audit.py`.

All 45 focused tests passed across the new audit tests and the existing
input/transfer tests. Coverage includes real synthetic ROOT scans, serial and
parallel processes, schema/count checks, raw-label and pT totals, corrupt-file
rejection even after a saved result, source drift, unknown codes, immutable
resume, isolated package imports, the SSH receive protocol, CPU-only submission
arguments and duplicate-submission protection.

The new formats are `RUN2_FULL_DATASET_AUDIT_{INVENTORY,SPEC,FILE,REPORT}/v1`,
`RUN2_AUDIT_REFERENCE/v1`, `RUN2_AUDIT_SOURCE_BUNDLE/v1` and
`RUN2_AUDIT_OSCAR_SUBMISSION/v1`. The scientific native input contract stays v2.
The [source map](LEGACY_SOURCE_MAP.md) records the reused in-repository code.
A successful full Oscar audit is still needed before claiming full-source
input validation. No full campaign or production training miniature ran here.

