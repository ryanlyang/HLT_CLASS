# Manual EMA student controls: validation evidence

Implementation date: 2026-12-07. No remote jobs were submitted, cancelled or
held during implementation. The user's read-only snapshot showed early
recovery finalizer 10233735 and students 10233736/10233737/10233738 pending.
The upgrade rechecks live state; the snapshot is not treated as live evidence.

## Local execution

Runtime: `C:/Users/22rya/miniconda3/envs/tagging-hlt/python.exe`, installed
Weaver 0.5.3 through `.tmp/ema_ladder_weaver_053`. Tests use
`PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=src;.tmp/ema_ladder_weaver_053`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, disabled pytest cache and a fresh temporary
output root for each invocation.

- Before changes: existing early-recovery tests, **19 passed in 146.59 s**.
- Combined manual-control and early-recovery suite: **36 passed in 214.84 s**,
  no skips. This includes installed-Weaver CUDA execution.
- Final focused run after upstream target-integrity and locking additions:
  **18 passed in 109.17 s**, no skips. The combined run above includes the
  separate 19-test regression suite for the unchanged early recovery.

Tests exercise all three real miniature student workers. UE100 finishes after
one half-epoch check, DE050 after two checks, and DE000 defaults to all 40
checks. The unchanged donor loop is run as a comparison: without a request,
every saved RAW tensor hash, EMA tensor hash and loss value matches exactly.
Both readouts reload and reproduce their selected metrics; outgoing selected
EMA banks are authenticated and consumed by the next student. Partial reports
are rejected by the original full-duration validator.

Interruption tests cover a crash after checkpoint commit but before endpoint
publication and an interrupted export. Both retry at the same endpoint with
no additional scientific optimizer updates. Requests are idempotent, bind the
accepted running job, reject wrong jobs/stages/boundaries and late requests,
and serialize against checkpoint publication. The CUDA test uses a real
Weaver student, BF16 training/validation, RAW/EMA selected-state reloads and a
selected-EMA target probability comparison at the production export batch shape.

Scheduler tests simulate pending, running and completed CONCAT finalizers,
preserve each, replace only pending students, verify afterok dependencies,
refuse running or already-started descendants and bad job bindings, exercise
automatic dependency cancellation, and resume interrupted cancellation.
Ambiguous submission never submits another job. Original source modules have
no changes; 185 donor-file hashes are checked against the pinned commit.

The miniature uses synthetic paired inputs and reduced local model dimensions;
it is not an Oscar real-data run. The inherited actual allocation checks,
installed-Weaver parity, full-support memory, gradient connectivity, discarded
two-epoch miniature and conservative timing guards remain in the worker.
Those actual Oscar measurements are still required at runtime. No real-data
Tigris or Oscar miniature was run during this implementation.

Python syntax, CLI help, three Bash scripts and runbook Bash blocks were
checked locally. The new scientific/operational contracts are under
`LUKA_SIXCLASS_EMA_MANUAL_OSCAR_* /v1`; no original v1 semantics were changed.

Next: commit/push the scoped files, then use the
[upgrade commands](LUKA_SIXCLASS_EMA_MANUAL_OSCAR_RUNBOOK.md) while the old
students remain pending. Finish controls apply to the replacement students,
not the already-queued ac354a14 code.
