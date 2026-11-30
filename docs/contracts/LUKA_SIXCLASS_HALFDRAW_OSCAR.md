# Half-draw DE000 artifact contracts

Authority: [scientific plan](../plans/LUKA_SIXCLASS_HALFDRAW_OSCAR_PLAN.md).
All owned artifacts use `LUKA_SIXCLASS_HALFDRAW_OSCAR_<KIND>/v2`, schema2,
canonical content hashes, explicit parents and development-validation flags.
The v2 family rejects the earlier unsubmitted half-draw B128 draft. Existing
historical B128/wide artifacts retain their own schemas and hashes.

- `RECIPE`: parent is full-draw B128 recipe; explicit eligible rows2,488,148,
  draws1,244,074, batch256/eval256,4,860 updates, final batch170,20 epochs, prefix policy,
  shortened-epoch schedule and EMA policy. The single registered task is
  `train_DE000`.
- `REUSE`: contains the unchanged B128 teacher-reuse record plus authenticated
  full-draw B128 spec/result/report hashes (sourcec29d73ea,job9771555). The copied
  model-reference inventory must equal the nested original record exactly.
  Authentication runs the old validators in their recorded source/runtime;
  reports alone are insufficient to authorize teacher reuse.
- `SPEC`: pins population, source, installed runtime/backend, immutable recipe,
  teachers,6CPU/192000MiB/oneL40S/2880minutes and5GiB output reservation. Source,
  root and data are separate from the existing reference campaigns.
- `PLAN`, `SUBMISSION_INTENT`, `SUBMITTED`: scheduler dry review, a writer lock,
  exact authorized job, no duplicate submission and terminal-only continuation.
- `FIT_BINDING`: new spec/population and four original teacher receipts.
- `EARLY_MEMORY`, `STARTUP_PHASE`, `STARTUP`: installed-Weaver and native parity,
  discarded two-epoch miniature with both normal and EMA selected reloads,
  connected objective gradients, full-support B256/eval256 stress and measured
  timings. Training timing includes shadow updates; evaluation reserves two
  readouts per epoch and two selected evaluations. EMA policy is authenticated.
- `EPOCH_COMMIT`: completion-last row/state publication. State contains student,
  AdamW, CPU/CUDA RNG, exact draw hash and native EMA tensors/policy/update count.
  Rows record normal and EMA in-range/full AUC/accuracy/CE and full Hbb metrics,
  together with sampling exposure, LR, updates, losses and gradient snapshots.
  Resume restores latest state plus independently selected normal/EMA states.
- `TRAINING_REPORT`: twenty authenticated rows, independent normal/EMA in-range
  selections, identical selection policy, no EMA feedback into normal training.
- `METRICS`: explicit `readout=normal|ema` and report parent; in/out/full metrics
  and pT diagnostics calculated at that readout's selected checkpoint.
- `RESULT`: completion-last eleven-file inventory: normal and EMA checkpoints,
  normal and EMA in/out prediction pairs, two metric reports, training report,
  startup acceptance and view proof. Both selected epoch numbers are bound.
- `RESULTS`: original anchors/B256/full-B128 and new normal/EMA results with
  independent selected epochs; explicit `matched_ema_anchors=false`. Fast result
  inspection checks metadata/report hashes, not binary/source/scheduler replay.
  `training_batch_size=256` and `primary_comparison=DE000 B256` identify the
  same-batch full-draw comparison; B128 remains a supplementary historical row.

`AUTHORIZE_SIXCLASS_HALFDRAW_OSCAR_V2` is required for the revised submission.
An old v1 spec/state cannot resume under this source. The EMA decay stays0.999
per optimizer step, with4,860 shadow updates per epoch.

EMA follows first-step-copy then0.999 exponential averaging of native parameters
and floating buffers, latest integer buffers, no BN recalibration or RNG use.
Neither inference graph contains teachers or training heads. Final test remains
sealed; zero-passing rejection is censored and nonpositive anchor gaps have no
recovery value. No threshold-specific reselection.

`donors.json` pins134 predecessor files at
`c29d73ea90b517661f5bc3a24ca1115b0a9adf3a`, including its115-file dependency
closure and19 additional predecessor files. No `Fresh_check` runtime import.
