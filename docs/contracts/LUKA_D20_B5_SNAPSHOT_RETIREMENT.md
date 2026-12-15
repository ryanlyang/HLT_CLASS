# Exact B5 diagnostic-state retirement v1

Authority: the operator approved removal of the32 listed B5 replay snapshots
on2026-12-15 after measuring4.007 GiB, each with one hard link. This is a
post-study retention override, separate from the original replay's intentional
milestone retention. No scientific result, training method or original contract
is rewritten. No other run, selected model, prediction, dataset or population
is authorized for removal.

Standalone helper: `scripts/retire_luka_d20_b5_snapshots.py`. Standard library
only; no Torch, jet reader, model loading, package installation, Slurm submission
or cancellation. Its CLI fixes `/cs/home/rlyang/hlt_u100_pairs` and the original
`runs/d20_replay600k_c4889444_r1` source
`c488944490fbd169e2d8b000745553e9655f0e8a`. It accepts no replacement root.

The explicit eight task/job pairs are:

| Fit | Job |
| --- | --- |
| B5_OFF_s10_r1 |297960 |
| B5_OFF_s10_r2 |297968 |
| B5_OFF_s11_r1 |297973 |
| B5_OFF_s11_r2 |297981 |
| B5_ON_s10_r1 |297958 |
| B5_ON_s10_r2 |297967 |
| B5_ON_s11_r1 |297972 |
| B5_ON_s11_r2 |297980 |

Only `fits/<fit>/runs/<job>/fit/state_<epoch>.pt`, for epochs03/07/09/20,
is eligible. No deletion wildcard or recursive deletion is used. Exact spec,
result/report/epoch contracts and canonical hashes must validate. Completed
twenty-epoch results must publish RAW/RAW_BN/EMA05/EMA10. Every retained selected
checkpoint, prediction, metric, report and initialization file is authenticated
before planning and again after deletion. All32 snapshot bytes must match their
original epoch references before the first unlink, with regular nonsymlink
canonical paths and one hard link. Other epochs/jobs/files stay untouched.

`LUKA_D20_B5_DIAGNOSTIC_RETIREMENT_<KIND>/v1` (schema1) defines PLAN, INTENT,
DELETED and COMPLETE. Each has canonical SHA256 and `final_test_accessed=false`.
PLAN binds original spec/result/epoch/file references, retained outputs, exact
32 targets, helper SHA256, authorization and the lost diagnostic capability.
INTENT and DELETED bind PLAN/index/target; COMPLETE binds PLAN and32 outcomes.
Records live at `retired_campaigns/d20_replay_b5_diagnostic_states_v1`.
Publication is exclusive and atomic via fsynced temporary file and hard link;
existing records must match. A nonblocking Linux file lock excludes concurrent
helpers. An intent is durable before each unlink; a missing file is resumable
only with that exact prior intent. A reappeared deleted file, corrupt record,
unknown absence, changed retained output or changed source fails closed.
Original campaign metadata is never rewritten to hide missing snapshots.

A fresh `squeue` work-directory/command guard rejects queued/running replay jobs
before planning and before every deletion. It permits unrelated work and TD6.
This checks direct scheduler references; it is not proof of arbitrary external
programs' input dependencies. Do not schedule a new old-replay operation while
retirement runs. No latest job states are inferred from historical notes.

Preview is the default and writes no operation records. Apply requires
`--apply --authorization RETIRE_EXACT_32_B5_DIAGNOSTIC_STATES_V1`; the operator
has already authorized this exact scope. It permanently removes the full
optimizer/decoder/RNG/averaging states at these diagnostic epochs. Selected
inference weights and saved scientific comparisons remain available. The new
TD6 study trains fresh models and requires none of these32 snapshots.

Reported file bytes are not a guarantee of immediate filesystem free-space
change: verify `du`/`df` after completion. No remote deletion or storage saving
is established by local fixture tests.
