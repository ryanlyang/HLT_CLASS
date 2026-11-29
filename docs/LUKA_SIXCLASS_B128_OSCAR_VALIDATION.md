# Controlled B128 DE000 validation evidence

Recorded November 29, 2026. Implementation is queue ready, not submitted.
The [plan](plans/LUKA_SIXCLASS_B128_OSCAR_PLAN.md) defines the scientific
comparison; the [runbook](LUKA_SIXCLASS_B128_OSCAR_RUNBOOK.md) gives exact commands.

## Local results

- Existing wide-B256 campaign: **62 passed in 126.78s** before implementation.
- New B128 campaign: **20 passed in 68.37s**, no skips, final focused run.
- All 15 owned Python files parsed; all three shell entrypoints passed Bash
  syntax checks. The detached lifecycle was executed with a stand-in runtime
  and scheduler, including successful continuation after the tail exited.
- All 115 donor hashes matched their b94cb3d2 Git blobs. Working donor source
  also matched after Windows-to-Linux line-ending normalization.

The focused tests cover fixed initialization/objective equality, CE-only
classifier gradients, unchanged full-epoch draws, repeated-identity contrastive
candidates across batch boundaries, fixed evaluation batching and timing,
semantic drift rejection, exact scheduler/runtime bindings, one-job dry review,
submission ambiguity/duplicate protection, and original-artifact replay.

A synthetic six-teacher reference was completed through production workers,
then reused by the new worker. A fresh DE000 and an interrupted/resumed DE000
produced identical selected weights and epoch losses, sampling and validation
metrics. Parent file hashes stayed unchanged. Corrupt bank payloads were rejected.
Reporting exercised sparse per-bin diagnostics, both validation populations,
the combined population, and fixed-anchor AUC/R50/R30 recovery.

Real installed Weaver 0.5.3 and a local CUDA device exercised the production
DE000 architecture: native B128 updates, B256 evaluation, installed-Weaver
forward/backward parity, discarded two-epoch miniature and checkpoint reload,
full-objective gradients, occurrence matching parity and deployment parity.
Those inputs were small synthetic jets. Windows host-RSS measurement was stubbed;
CUDA memory and computation were real. This is not a full-statistics capacity
benchmark or a claim of bitwise equivalence across local and Oscar runtimes.

The first new-suite run found three test-fixture issues (recipe metadata scope,
Windows `resource` availability and a subprocess argument index). They were
corrected. The final run also executed the original reference validator and
verified that it rejects changed bank bytes.

Reproduction on this workstation:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH="$PWD\src;$PWD\artifacts\testing\wide_b256_weaver_053"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& 'C:\Users\22rya\miniconda3\envs\tagging-hlt\python.exe' -B -s -m pytest -q -p no:cacheprovider tests/test_luka_sixclass_b128_oscar.py --basetemp=artifacts/testing/b128_new_20261129_r3 --tb=short --show-capture=no
```

Use a fresh basetemp path for a later run. Access to the existing isolated Weaver
installation required execution outside the local sandbox; no runtime package
was installed or changed by this task.

## Oscar boundary

No remote job, transfer, inference, cancellation or final-test access occurred.
No Tigris miniature was run. The active Oscar plan uses its integrated science-job
acceptance instead: live source/runtime authentication, actual maximum-support
rows, full input/target joins, installed-Weaver parity, a discarded miniature,
and measured memory/time before scientific training.

Next operator step: commit/push the scoped changes and invoke the detached
launcher. It authenticates the original completed six-model lineage in place,
checks at least 4 GiB free HOME, performs scheduler dry review and submits one
DE000 job only. Actual Oscar readiness is checked in that allocation; the
48-hour request is a budget, not a measured runtime guarantee.

Recipe SHA256:
`8a7da6fb894b78411e9a11e5d787a7cfd1153b557270371fec1964f2c7bb3cbc`.
