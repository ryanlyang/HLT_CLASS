# Uncapped EMA-teacher ladder validation

Local implementation evidence, 2026-12-05. No Slurm jobs were submitted or
changed; no final-test inference or scientific training was performed.

## Scientific configuration checked

- Existing new Run 2 dataset and authenticated uncapped WIDE-B256 population;
  QCD plus five hadronic signals, TRAIN pT [200,2600) GeV.
- 2,488,148 eligible TRAIN rows and balanced replacement draws per full epoch;
  20 full epochs, batch256, peak LR1e-4, existing two-epoch warmup/cosine schedule.
- 9,720 updates/epoch and final batch84. Check1 at update4,860/draw1,244,160;
  check40 at update194,400/draw49,762,960. No shortened training schedule.
- Fresh OFFLINE/M0HLT/CONCAT/UE100/DE050/DE000. Native CE coefficient1, auxiliary
  embedding/logit losses unchanged, final OFFLINE contrastive weight0.3.
- Selected EMA native states supply every outgoing teacher embedding/logit
  bank, including M0HLT and the OFFLINE contrastive keys. Raw and EMA results
  retain independent in-range-selected checkpoints and matching recovery anchors.
- Natural validation unchanged: in-range497,954, outside68,078, combined566,032.
  The original population contract/identity is reused rather than regenerated
  under a scientifically different identity. Registration replays its scalar
  membership and verifies the frozen identity before submission.

## Local checks

Original CAP50K regression: **36 passed in144.05s**, no skips, recorded in
`.tmp/ema_ladder_baseline_authoritative.log`. Initial sandbox attempts could not
read the cached Weaver package; tests were rerun successfully with an isolated
workspace installation of the pinned Weaver0.5.3 and the required cuBLAS setting.
No global Python environment was changed.

New campaign suite: **41 passed in185.00s**, no skips, recorded in
`.tmp/ema_ladder_new_b.log`. Coverage includes:

- Six complete synthetic production-worker fits, each with40 commits and20 full
  epochs, with actual native/auxiliary model forwards and backwards at reduced
  transformer depth. Real selected EMA tensors generate all five teacher banks.
  Exported embeddings, unique-TRAIN normalization statistics and T2 probabilities
  are compared numerically with the selected EMA model. Raw checkpoint substitution
  and a bank relabeled as raw are rejected.
- Interruptions before checks11,12 and40 reproduce uninterrupted raw/EMA selected
  checkpoints, loss/metric/sampling histories, final optimizer/model/RNG states.
  This covers full-epoch and midpoint recovery, including the final tail interval.
  Export failure after40 commits resumes without another optimizer update.
- Midpoint validation leaves the raw training trajectory and EMA trajectory
  unchanged. Absolute negative occurrence positions survive midpoint lookahead
  resumption; optimized and parallel candidates match the frozen reference.
- Real installed-Weaver CUDA acceptance for all six full production architectures,
  B256 synthetic stress, four-check/two-epoch miniature raw/EMA selection/reload,
  and the84-row training tail. CONCAT's pointwise input-gradient fallback is
  forced on small support to exercise it without an int32-scale allocation.
- Synthetic ROOT reads prove that excluded/test/unused particles are never read,
  HLT-only fits request HLT branches only, and canonical validation order is kept.
  The existing cap audit's authenticated original cell counts sum to the uncapped
  2,488,148; sampler batches consume every draw and preserve the midpoint suffix.
- Matching-readout recovery calculations with distinct raw/EMA anchors;
  checkpoint/report lineage and semantic corruption checks; exact Slurm dependency
  journals, full-DAG test-only review, wrong-cluster rejection, duplicate and
  ambiguous-submission refusal; four shell syntax checks and real Bash detached
  launch tests with fake runtime/scheduler commands.
- All153 donor/audit/test-fixture hashes checked against Git objects at
  `c488944490fbd169e2d8b000745553e9655f0e8a`.

The worker lifecycle tests stub scheduler identity, resource acceptance and
resident data construction around small synthetic inputs. The separate CUDA
checks use real installed Weaver and the production architecture. Neither is
a measurement of Oscar L40S longest-row memory or end-to-end scientific runtime.

Reproduce the suite from PowerShell, using a readable isolated Weaver0.5.3:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = "$PWD\.tmp\ema_ladder_weaver_053;$PWD\src"
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
& C:\Users\22rya\miniconda3\envs\tagging-hlt\python.exe -B -s -m pytest -q `
  -p no:cacheprovider tests/test_luka_sixclass_ema_ladder_oscar.py `
  --basetemp .tmp/ema_ladder_recheck
```

## Storage and remote acceptance

Production-architecture model/AdamW/EMA tensor serialization and analytic
bank/prediction sizes estimate **15.54 GiB**: 240 check states,12 selected native
checkpoints, five uncapped EMA banks, dual-readout selected validation predictions
and a400-MiB scalar population budget. The **24-GiB HOME reservation** leaves
8.46 GiB for probes, reports, logs, serialization overhead and temporary outputs.
Evidence: `artifacts/testing/ema_ladder_storage.json`. No persistent particle
cache or new dataset copy is created.

Queue tooling uses one72-hour CONCAT job and five48-hour jobs, each on one L40S,
6CPUs and192000MiB. Timing acceptance includes resident preparation, remaining
updates, two readouts at each remaining check, selected validation and EMA bank
export,1.3 timing factor and60-minute fixed margin. Partial continuation accounts
for the saved update cursor; completed training requires only finalization.

The active Oscar plan explicitly uses integrated real-data acceptance inside
the science allocations instead of a separate Tigris/preflight job. Actual
Oscar runtime authentication, longest-row memory, full-support stress and
timing have **not** been run locally. Those remain enforced before scientific
updates on the cluster. Queue tooling also requires a clean exact pushed commit,
current HOME quota and successful Slurm test-only review. Next operational step:
scoped commit/push, then the [queue block](LUKA_SIXCLASS_EMA_LADDER_OSCAR_RUNBOOK.md).
