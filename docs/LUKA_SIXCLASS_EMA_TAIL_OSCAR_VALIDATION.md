# All-EMA student continuation: validation evidence

Implementation date: 2026-12-08. Authority:
[active plan](plans/LUKA_SIXCLASS_EMA_TAIL_OSCAR_PLAN.md),
[v1 contracts](contracts/LUKA_SIXCLASS_EMA_TAIL_OSCAR.md).

## Changes and provenance

Added `src/hlt_classification/luka_sixclass_ema_tail_oscar/`, its thin Python
CLI, queue wrapper, detached launcher, Slurm worker and focused test file.
The new namespace registers three fresh students against authenticated,
completed OFFLINE/M0HLT/CONCAT publications. It preserves all existing jobs.
Documentation comprises the plan, contract, runbook and this evidence file,
plus small additions to README, HANDOFF and LEGACY_SOURCE_MAP.

Donor commit: `6e0d815c3d115ff0e00a6cb4be27b335a163feae`. The manual EMA
package and four corresponding entrypoints supply orchestration, publication
and manual-finish scaffolding. Existing early-finalization and EMA-ladder
tests supply the miniature fixtures. `donors.json` inventories 199 frozen
runtime/entrypoint files with individual Git-blob SHA256 hashes. Numerical
training, EMA, view construction, sampling, targets and metrics remain
unchanged imports. No external legacy source or Fresh_check runtime import.

New artifacts use `LUKA_SIXCLASS_EMA_TAIL_OSCAR_<KIND>/v1`; previous campaign
contracts are unchanged. The active plan explicitly preserves the registered
teacher graph and linear-gap historical recovery despite separate manuscript
revisions discussing other protocols.

## Local checks

Tests use the `tagging-hlt` Python with bytecode disabled, source on PYTHONPATH,
and an isolated real installation of Weaver 0.5.3 from an existing cached
wheel. CUDA tests use `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

- Before edits: existing manual-control suite, **18 passed in 171.96 s**.
- Final continuation suite: **20 passed in 488.28 s**, including registration,
  partial submission, CPU workers, failure injection and CUDA EMA export.
- Inherited production-architecture CUDA startup checks for UE100, DE050 and
  DE000: **3 passed in 201.46 s**. These exercise installed-Weaver parity,
  EMA/checkpoint reload, the main objective, B256 and the final 84-jet batch;
  DE000 also exercises the contrastive sampler and serial parity.
- Python AST parsing passed for all 12 new Python files. All three Bash
  scripts, four runbook Bash blocks and its PowerShell block passed syntax
  checks. All nine relative links in the new documents resolved; new-file
  whitespace and shared-file `git diff --check` passed. The CLI help command
  also completed successfully.

The tests cover the following substantive behavior:

- Independent three-stage DAG, authenticated inputs and complete scheduling
  review before submission; all existing parent/mixed jobs are preserved.
- Idempotent re-entry, partial submission after a durable accepted receipt,
  ambiguous submission refusal, and reuse of successful stages during retry.
- Registration binds the actual published upstream selections, refuses a
  missing CONCAT publication before creating a new root, and rejects changed
  upstream receipt bindings or corrupt bank arrays.
- Three real installed-Weaver CPU workers consume the new teacher chain.
  UE100 and DE050 finish at requested boundaries; DE000 completes the default
  40 checks. Its no-request raw/EMA states and losses match the original
  numerical loop exactly on the synthetic fixture.
- Checkpoint/export interruption after a finish request resumes publication
  without additional scientific updates. Request/job/history bindings and
  serialized boundary handling are exercised.
- A real CUDA UE100 worker publishes a selected EMA teacher bank; the saved
  T=2 probabilities match fresh inference from that selected EMA state.
- RAW/EMA selected reports and matching-readout recovery are readable through
  the production reporting path. Donor hashes are checked individually.

Reproduce the complete focused suite from local PowerShell:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=((Join-Path (Get-Location) 'src')+';'+(Join-Path (Get-Location) 'artifacts/testing/ema_tail_weaver053'))
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& 'C:/Users/22rya/miniconda3/envs/tagging-hlt/python.exe' -B -m pytest -q `
    -p no:cacheprovider --tb=short tests/test_luka_sixclass_ema_tail_oscar.py
& 'C:/Users/22rya/miniconda3/envs/tagging-hlt/python.exe' -B -m pytest -q `
    -p no:cacheprovider --tb=short tests/test_luka_sixclass_ema_ladder_oscar.py `
    -k 'production_architecture and (UE100 or DE050 or DE000)'
```

The isolated Weaver directory is a local test dependency, not part of the
campaign source or a runtime change on Oscar.

## Remaining execution checks

No Oscar or Tigris job was submitted by this implementation, and no full-data
remote miniature was run. The continuation worker fixtures use synthetic
populations and reduced architectures; scheduler, site allocation, full-data
views and memory acceptance are mocked in those worker tests. The additional
CUDA startup probes use the production architectures and batch sizes with
small synthetic particle support. They establish wiring, installed-Weaver
parity and numerical continuity, not full-scale resource measurements or
recovery gains.

The original Oscar-specific plan authorizes installed-Weaver local miniatures
plus actual-allocation startup acceptance in place of generic Tigris release
validation. Each science allocation retains the original installed-Weaver
parity, complete particle-support, memory and timing gates. Exact pushed
source, persistent runtime, population, completed upstream payloads, current
HOME headroom and actual Slurm test-only admission must pass before submission.

Next: commit and push the scoped implementation, then use the
[queue commands](LUKA_SIXCLASS_EMA_TAIL_OSCAR_RUNBOOK.md). Reserve 16 GiB
additional HOME. Original results, jobs and final-test seal remain unchanged.
