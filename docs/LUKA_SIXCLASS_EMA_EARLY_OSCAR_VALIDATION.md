# Manual CONCAT finalization: validation evidence

Date:2026-12-07. See the [active plan](plans/LUKA_SIXCLASS_EMA_EARLY_OSCAR_PLAN.md)
and [queue runbook](LUKA_SIXCLASS_EMA_EARLY_OSCAR_RUNBOOK.md).

Original EMA ladder baseline: **41 tests passed in207.26 seconds**, including
real installed-Weaver CUDA checks. No original scientific module was edited.
Focused recovery suite: **19 tests passed in142.40 seconds**, including the
real installed-Weaver CUDA finalizer miniature, with no skipped tests.
New Python syntax, new documentation links and `git diff --check` also pass.

Coverage includes an actual small synthetic parent fit, a frozen CONCAT
prefix, independent raw/EMA selections, zero-update finalization, real selected
EMA bank export, and all three fresh20-epoch student workers. A completed
student's interrupted export resumes with no additional optimizer steps.
Corrupt state bytes, wrong readout tensors, mismatched selected validation,
rehashed partial-duration semantics and running descendants are rejected.

Scheduler tests use a fake scheduler: complete dry review and anchor
authentication precede every hold/cancel/submit, exact bound IDs are used,
afterok invalidation of descendants is handled, interruption resumes, and
ambiguous sbatch acceptance never causes duplicate submission. Quota tests
exclude abandoned attempt files and parent payloads from reservation credit.
Shell scripts receive Bash syntax checks; all175 donor hashes are checked
against the pinned Git objects (local Windows CRLF checkout differences are
normalized only in the local comparison, not in production authentication).

The CUDA finalization miniature uses real installed Weaver, selected CUDA
parent states, full-support finite forwards, parity and measured export probes,
the production recovery worker, selected raw/EMA re-evaluation and actual
EMA teacher probabilities. Transformer depth and populations are reduced for
the lifecycle test. Original baseline CUDA tests separately cover the full
production architectures. Local resource numbers are not Oscar measurements.

Reproduce locally with the installed environment and readable Weaver0.5.3:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH="$PWD\src;$PWD\.tmp\ema_ladder_weaver_053"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$TestRoot=Join-Path $PWD ('.tmp/ema_early_tests_'+[guid]::NewGuid().ToString('N'))
& C:\Users\22rya\miniconda3\envs\tagging-hlt\python.exe -B -s -m pytest -q `
  -p no:cacheprovider --basetemp="$TestRoot" `
  tests/test_luka_sixclass_ema_early_oscar.py
```

Storage uses the original production tensor serialization evidence in
`artifacts/testing/ema_ladder_storage.json`:120 new student states, eight
selected native checkpoints, three new EMA banks and four models' raw/EMA
validation predictions. Parent checkpoints, anchors and population are reused.
Those payloads total8.425 GiB. The16-GiB reservation leaves7.575 GiB for metadata/probes/temporary
files; failed attempts remain accounted for in current free quota.

No Oscar/Tigris job was submitted or cancelled during implementation. No real
JetClass Tigris miniature was run. As explicitly specified by the active Oscar
plan, actual L40S allocation identity, installed runtime, longest-row support,
memory and timing are enforced inside the replacement allocations. Exact pushed
source, full-DAG sbatch test-only review and authenticated current parent state
are still required at launch. Final-test inference remains sealed.
