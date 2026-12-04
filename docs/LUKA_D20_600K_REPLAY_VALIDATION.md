# Controlled600k D20 replay validation

Date2026-12-04. Original source, specs, old results and live jobs are unchanged.
No remote submission, source commit/push, inference or final-test access was
performed during implementation. Real four-GTX1080Ti acceptance remains pending.

The original focused baseline passed21 tests (35 deselected) in90.19s before
editing. The final replay suite passed45 tests in107.98s. The unchanged original
selection again passed21 tests (35 deselected) in24.27s. An additional release
accounting/coverage check passed in13.40s; it verifies accounting lag handling,
complete method proofs and absence of a metric-quality gate.

Coverage includes exact original-kernel updates and optimizer moments at both
old seeds, literal LR/encoder schedules, two-seed26-fit registration, unchanged
repeat RNG formulas,22 independent full-graph mechanism checks, decoder-active
encoder-OFF control, EMB0 capability guards, conditional TRAIN derangement,
installed-Weaver0.5.3 CUDA graph parity, production four-readout publication,
repeat trajectory equality, exact interrupted resume, retained checkpoint
scope, natural validation prediction/metric publication, old teacher producer
layout and fixed-bank roundtrip, real spawned ROOT reader/full-normalizer
byte parity, bounded acceptance particle scopes, DAG/torchrun parsing,
uncertain submission journals, actual allocation guards, clean pushed source
checks and committed dependency/config hashes.

Local CUDA is NVIDIA RTX2000AdaGenerationLaptopGPU. It does not establish
four-Pascal SyncBatchNorm/NCCL behavior or a remote whole-fit runtime. Actual
four-GPU transport, independent reference parity, ON/OFF delayed equality,
real-bank readout/partial64 miniatures, largest-support memory and measured
resource admission are required remotely before full release. No Tigris
execution is claimed for this Hydra campaign.

Primary inspection/adaptation source:
`6e7636ad52ef3a4276d330c3ab15c1175bdb136a`.
Historical source:`dc5920f0ed95beeb288816276beb36c485332561`.
Eight scientific dependency files remain byte-identical across those commits:
original contracts, model, kernel, readouts, training,20-epoch optimizer recipe,
reconstruction training and batched assignment. `donors.json` records those
identities,565 reusable dependency/config pins, all adapted files and four
fixture-source hashes. New namespaces/contracts visibly separate interventions
and repeats from the original study.

Initialized full316-support inventory:8,573,696 native bytes;142,007,988 bytes
per conservative restart;32 retained full milestone states. Conservative total
18,039,029,330 bytes rounds to17GiB output allowance, plus2GiB initial spare.
This includes all26 fits staging restarts concurrently. There are no automatic
HOME checks or persistent particle caches. Parent banks/population are read-only.

Local command environment: tagging-hlt Python, PYTHONDONTWRITEBYTECODE=1,
PYTHONPATH=src;tmp/r8-followup-weaver, CUBLAS_WORKSPACE_CONFIG=:4096:8.

```powershell
python -B -s -m pytest -q -p no:cacheprovider tests/test_luka_d20_replay_hydra.py
python -B -s -m pytest -q -p no:cacheprovider tests/test_luka_balanced_reconstruction_hydra.py -k 'chunked_update or ce_only_capabilities or epoch_resume or matrix_clock'
```


Eight numerical donor dependencies are byte-identical to the historical
source. Shared input/normalization changes are the documented frozen-record
repair; the same full TRAIN normalizer is applied exactly and numeric payload
parity is tested. New metadata, bounded process retries and source/runtime
checks do not redefine old scientific artifacts. CPU/CLI syntax, Bash shebangs,
argument boundaries and scoped document links pass locally. The isolated
commit patch is checked against the index without staging unrelated work.
