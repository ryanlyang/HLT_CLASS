# Mixed EMA/RAW DE000: validation evidence

Implementation date: 2026-12-07. No remote jobs were submitted, held or
cancelled during implementation. The user's read-only Oscar snapshot confirmed
UE100 job 9636338 and DE050 job 9636339 have their checkpoint files and every
manifest-listed target array present. This establishes availability only.
The launcher must authenticate payloads and ordered TRAIN identity/label joins.

That snapshot also showed CONCAT finalizer 10233735 running and the three
manual-upgrade students 10235559/10235560/10235561 pending. The launcher
rechecks these identities and states before replacing only pending students.

## Local checks

Runtime: `C:/Users/22rya/miniconda3/envs/tagging-hlt/python.exe`, with installed
`weaver-core==0.5.3` under `.tmp/mixed_ema_weaver_053`. Tests used
`PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=src;.tmp/mixed_ema_weaver_053`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, disabled pytest cache and fresh temporary
output directories. Elevated local execution was needed to read this test
dependency and temporary paths through the Windows sandbox.

- Unchanged manual-control and B128 reuse baseline: **38 passed in 160.69 s**.
- New mixed-worker suite plus the original production-architecture B256 CUDA
  DE000 acceptance test initially had **16 passed and 1 failed in 143.31 s**.
  The failure was the tiny fixture's mocked contrastive sampler retaining CPU
  keys during a CUDA test. The production sampler already honors its device.
  Only the new test fixture was corrected.
- CPU and CUDA manual-boundary/publication retries after that correction:
  **2 passed in 77.77 s**. Both devices run; neither was skipped.
- Additional dry-review, exclusive-parent-claim and live-job retry guards:
  **3 passed in 5.16 s**.

All **19 distinct new tests** and the separate production-architecture CUDA
acceptance test passed across these focused runs. Unchanged tests that already
passed were not rerun after the fixture correction. An earlier full mixed-fit
target-authentication test independently passed in 61.04 s.

The full mixed-worker miniature first publishes five historical RAW fixtures,
new EMA anchors and a finalized EMA CONCAT. It authenticates and consumes their
actual saved banks, trains fresh DE000 for all 40 checks, reloads independently
selected RAW/EMA checkpoints and publishes both validation populations. Every
saved RAW tensor hash, EMA tensor hash and loss matches an independent run of
the unchanged numerical loop with the same mixed targets. Parent files remain
unchanged; the follow-up creates no new teacher fits or outgoing bank.

Target tests reject corrupt payloads, reordered identities, wrong labels,
final-test rows, readout substitution and rehashed semantic changes. Result
tests check matching new RAW/EMA anchors for in-range, outside-range and full
validation. Scheduler tests preserve pending/running/completed finalizers,
submit only one DE000 with the correct dependency, refuse started students,
bad bindings and missing targets, and authenticate targets before holding jobs.
They cover automatic descendant cancellation, interrupted cancellation,
ambiguous submission, exclusive parent claims and retries of live jobs.

Manual-stop tests crash after checkpoint commit but before acknowledgment,
then fail selected-prediction publication on retry. The final retry keeps the
same one-check endpoint and performs no further scientific training. Both CPU
and CUDA cases use installed Weaver. The independent production-architecture
CUDA test exercises B256, the complete objective, native EMA, selected reload
and the 84-jet tail with the inherited acceptance code.

Synthetic miniature tests mock scheduler, source-location and actual-allocation
checks. They are not real-data Oscar or Tigris executions. The inherited actual
GPU parity, full-support memory, objective, discarded miniature and conservative
timing acceptance remain enforced inside the Oscar allocation before science.
The active plan carries forward the parent's explicit Oscar acceptance route.

## Storage and provenance

The existing production tensor-serialization measurement in
`artifacts/testing/ema_ladder_storage.json` records a DE000 continuation state
of 36,666,679 bytes and a native selected checkpoint of 8,643,676 bytes.
Forty states, two selected checkpoints and approximately 81,508,608 bytes of
uncompressed dual-readout predictions total about **1.46 GiB**. The **6 GiB**
additional HOME reservation leaves margin for reports, probes and attempts.
This is an estimate from measured tensor sizes, not a new Oscar disk measurement.
Old teacher banks and population records are referenced without copying;
particle inputs are built in allocation RAM and no persistent cache is added.

The new donor catalog records **209 files** and commit
`a033d715df31d9d58c98f60b6656a1526509ea33`. Donor-file hashes are tested.
Original EMA/manual/early-recovery and WIDE-B256 numerical modules are unchanged.
New scientific and operational contracts use
`LUKA_SIXCLASS_MIXED_EMA_OSCAR_* /v1`; original artifact meanings are preserved.

Python syntax, CLI help, three Bash scripts, runbook Bash blocks and local
documentation links were checked. Next: commit/push the scoped implementation,
then use the [runbook](LUKA_SIXCLASS_MIXED_EMA_OSCAR_RUNBOOK.md). Actual Oscar
source/runtime/target authentication and allocation acceptance remain required.
