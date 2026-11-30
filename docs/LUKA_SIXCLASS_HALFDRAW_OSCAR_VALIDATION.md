# Half-draw DE000 and EMA validation evidence

Recorded November30,2026. Implementation is locally validated and queue-ready
after a scoped commit/push; nothing has been submitted remotely. The
[plan](plans/LUKA_SIXCLASS_HALFDRAW_OSCAR_PLAN.md) defines the experiment and the
[runbook](LUKA_SIXCLASS_HALFDRAW_OSCAR_RUNBOOK.md) gives exact commands.

## Local evidence

Existing B128 baseline:20 tests passed in113.35s before implementation.
The user's batch256 revision uses v2 artifacts and authorization. The revised
half-draw/EMA checks cover24 tests with no skips:23 passed in96.39s in the full
focused run; its sole failure was a comparison still expecting the predecessor's
schema1. After allowing the declared version change and explicitly asserting
schema2, that focused test passed in5.86s. No failed check remains.
Logs: `artifacts/testing/halfdraw_b256_final_r1.log` and
`artifacts/testing/halfdraw_b256_recipe_r1.log`.

Tests verify:

- Half-budget/full-pool sampling with a bitwise exact original epoch prefix,
  preserved occurrence-based contrastive candidates, TRAIN batch256,
  4,860 updates per epoch, last batch170, fixed
  initialization/losses and CE-only deployed classifier gradients.
- EMA first-step copy,0.999 arithmetic, floating buffers, integer counters,
  frozen native graph, no RNG consumption, state restoration and policy drift
  refusal, including rejection of the unsubmitted v1/B128 draft. EMA tracking
  plus validation leaves the normal synthetic trajectory
  and final RNG state bitwise identical to a run without a shadow.
- Complete synthetic reference ladder/full-B128 reuse,20-epoch half-draw
  publication, separate normal/EMA selection, and interruption before epoch11.
  Resume reproduces both selected state dictionaries and every loss, exposure,
  normal/EMA validation row exactly. Parent artifacts remain byte-identical.
- Rejection of changed recipe/population/resources, wrong full-draw reference
  identity, altered reports/checkpoints and bank payloads; original validators
  execute in the recorded source/runtime.
- One-job dry review, submission journal, ambiguous-response refusal, duplicate
  protection, exact Slurm/runtime bindings and real Bash detached-launch flow
  with stand-in scheduler/runtime. Read-only progress/results cover in-range,
  pooled full and outside metrics, both readouts, historical references and
  explicitly unavailable EMA-matched recovery anchors.

Real installed Weaver0.5.3 plus the local CUDA device exercised the production
DE000 architecture, installed-Weaver forward/backward parity, native deployment
parity, B256 objective/stress steps, eval256, contrastive candidate parity and
a discarded two-epoch miniature with normal and EMA reloads. Input jets were
small synthetic fixtures; host-RSS readings were stubbed for Windows, while
CUDA computation/memory were real. This does not qualify full Oscar capacity.

Testing caught a real exact-reload issue: native EMA export initially retained
trainable parameter flags while the shadow was frozen. The differing execution
paths gave slightly different inference rounding. Export now restores frozen
EMA parameter flags before evaluation; strict metric equality remains enforced.
Normal inference retains the reference behavior.

All17 owned Python files parsed, three shell entrypoints and three runbook Bash
blocks passed syntax checks, and the detached lifecycle test executed. All134
donor hashes match exact Git bytes atc29d73ea. Current working dependencies match
after normalizing the two Windows CRLF files to their Linux checkout bytes;
those predecessor files were not changed by this implementation.

Reproduce with a fresh workspace temporary directory:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH="$PWD\src;$PWD\artifacts\testing\wide_b256_weaver_053"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& 'C:\Users\22rya\miniconda3\envs\tagging-hlt\python.exe' -B -s -m pytest -q tests/test_luka_sixclass_halfdraw_oscar.py --basetemp=artifacts/testing/halfdraw_fresh_verification
```

Use a new basetemp if that path already exists. The installed local Weaver
directory required execution outside the local sandbox; no package was installed
or changed. Test logs remain under ignored `artifacts/testing/`.

## Oscar boundary and next action

No remote job, upload, inference, cleanup, commit/push or final-test access
occurred. No Tigris miniature ran; the active Oscar plan explicitly uses real
acceptance inside the science allocation. Registration/queueing authenticate
the existing raw dataset, full population, teacher lineage, full-draw B128,
pushed source/runtime, current output quota and scheduler acceptance.

Next action: scoped commit/push, then the runbook's detached launcher. It
submits one DE000 job with normal and EMA evaluation, no standalone preflight.
The48h budget includes both validation streams in its measured estimate and
5GiB output reservation. Actual full-support memory/time and runtime parity
must pass on Oscar before the scientific fit. No remote performance claim or
EMA-matched anchor comparison is made by local tests.

Final B256/v2 recipe SHA256:
`ef63c435a50019e9d282585aa44e4f292ae3fb135e2e0e00bdf1de5cf300218d`.
