# CAP50K Oscar implementation validation

Local implementation evidence, 2026-12-01. No Slurm jobs were submitted or
changed and no final-test inference was performed.

## Scientific configuration

- New dataset; QCD plus five hadronic classes; TRAIN pT [200,2600) GeV.
- Fixed maximum 50,000 TRAIN jets in each class/100-GeV bin; 1,598,978 retained.
- 1,598,978 replacement draws per epoch; batch 256,20 epochs, LR 1e-4 peak.
- 6,247 updates/epoch, final batch2; no discarded or padded draws.
- Fresh OFFLINE/M0HLT/CONCAT/UE100/DE050/DE000; raw teacher banks only.
- Raw and EMA results for every fit, with matching raw/EMA recovery anchors.

## Scalar population audit

Replayed the authenticated new-dataset foundation and extended split metadata
locally. Selected the capped subset before particle materialization; no particle
data or final-test predictions were read for this audit.

| Class | Retained TRAIN jets |
|---|---:|
| QCD | 1,073,676 |
| X_bb | 109,657 |
| X_cc | 105,367 |
| X_ss | 102,755 |
| X_qq | 102,146 |
| X_gg | 105,377 |
| Total | **1,598,978** |

The cap removes 889,170 QCD TRAIN rows and retains all 525,302 signal rows.
In-range validation 497,954; outside validation 68,078; combined 566,032. Existing
validation identities are preserved. Final-test role counts remain sealed and
unchanged. Maximum retained TRAIN support: HLT 280, OFFLINE 316, CONCAT 596.

Population SHA256:
`bf26882a6fb1895f42cb126440ca539b460bc0deac78748587e82cdae65fff69`.
Rows payload SHA256:
`3ed9d90c283010153c4e69701edeb7dd7decc8ad7e2a1d75b62ae51d9683ea5e`.
Portable evidence: `src/hlt_classification/luka_sixclass_cap50k_oscar/population_audit.json`.
The full local replay is under `artifacts/audits/sixclass_cap50k_oscar_v1`.

Replayed selection and canonical payload serialization using an isolated
NumPy 2.2.6 wheel, matching Oscar's NumPy version. The complete capped TRAIN
and unchanged validation rows produced the identical payload SHA256 above.
Evidence: `artifacts/testing/cap50k_numpy_parity_2.2.6.json`. The working Python
environment was not modified.

## Focused checks

Baseline before implementation: **86 passed** for the wide-B256 and half-draw
test modules (`artifacts/testing/cap50k_baseline_r1.log`).

New campaign suite: **36 passed in 137.31s**, with no skips, recorded in
`artifacts/testing/cap50k_final_r1.log`:

- Six production architectures with real Weaver forwards/backwards on CUDA,
  B256 acceptance, two-epoch raw/EMA miniature selection and reload, and the
  final two-jet training batch. CONCAT's pointwise gradient path was forced on
  small synthetic inputs to exercise it without allocating an int32-scale tensor.
- Six complete20-epoch production-worker fixtures with reduced transformer
  depth and synthetic particles, including five authenticated raw teacher banks,
  raw/EMA outputs, reporting and cross-stage target joins. These are software
  checks, not scientific training results. Scheduler/resource guards and the
  expensive startup phases are mocked only in these end-to-end fixtures; the
  separate CUDA acceptance checks use the production architecture.
- Interrupted fitting resumes to identical raw/EMA checkpoints and metric/loss
  history. An export failure resumes after 20 committed epochs without additional
  optimizer steps. Tampered row arrays and teacher bindings are rejected.
- Actual synthetic ROOT reads verify that capped-out TRAIN, final-test and unused
  particles are not read for any of the six stages. HLT-only stages request only
  HLT branches. Validation identity order is preserved.
- EMA arithmetic, buffer handling and RNG/optimizer isolation; deterministic
  parallel matching candidates equal the prior identity/epoch/occurrence policy,
  while rejecting positions beyond the new epoch draw budget.
- Distinct numerical raw/EMA fixtures verify that EMA recoveries use EMA
  anchors and each readout retains its independently selected epoch.
- Dry submission review, exact dependency journals, duplicate/ambiguous-submission
  refusal, shell syntax and real Bash detachment with fake scheduler/runtime
  commands. No actual scheduler calls are made in tests.
- All 122 donor file hashes verified against Git objects at
  `78fc576939ee0543ee3861e623b25933931f74ad`.

Local GPU: NVIDIA RTX 2000 Ada Generation Laptop GPU. Python 3.10.19,
PyTorch 2.5.1/CUDA 12.1, NumPy 2.0.1, authenticated Weaver 0.5.3 source under
`artifacts/testing/wide_b256_weaver_053`. This is not an Oscar L40S measurement.
Oscar retains its registered persistent HOME runtime; workers perform their own
authoritative environment, longest-row memory, parity and timing acceptance.

## Storage and execution

Production-sized raw/AdamW/EMA tensor serialization plus bank/prediction formulas
and measured population metadata estimate **9.06 GiB** of payload. The 18-GiB
HOME reservation leaves space for reports, logs, probes and serialization
overhead. Evidence: `artifacts/testing/cap50k_storage.json`. No persistent
particle cache is created. Uncommitted failed-attempt files are not credited
as reusable storage.

The existing single 72-hour CONCAT allocation and proven pair-storage/input-
gradient corrections are retained. Other fits request 48 hours. Runtime estimates
include raw and EMA validation and unique-TRAIN teacher export. Actual elapsed
time and scientific recovery improvements are not established locally.

## Remaining operational steps

Commit/push the scoped campaign files, check current HOME quota, then run the
[Oscar queue block](LUKA_SIXCLASS_CAP50K_OSCAR_RUNBOOK.md). The source, metadata
replay and scheduler dry review precede submission. Real Oscar acceptance occurs
inside the science jobs, as authorized by the active plan; no extra preflight
or Tigris job is required. No user work or historical campaign was overwritten.
