# Controlled wide-range DE000 batch-128 experiment

The November 29 user instruction authorizes implementation and queue readiness
of one fresh DE000 fit. Submission remains an explicit operator action. This
plan defines a new experiment; completed wide-range results remain immutable.

## Controlled change

Train DE000 from scratch with batch 128 instead of 256, using the completed
`luka_sixclass_wide_long_b94cb3d2_r1` experiment as the reference. Keep its exact
initialization domains, architecture, full HLT particle support, BF16 forward,
FP32 losses, AdamW parameter groups and hyperparameters, and loss coefficients.
Do not initialize from its trained DE000 checkpoint.

Use the identical new Luka six-class population (QCD, X_bb, X_cc, X_ss, X_qq,
X_gg), frozen split roles, offline-pT range [200,2600), and 24 bins of 100 GeV.
Preserve the same equal class/bin replacement sampler and epoch draw sequence:
2,488,148 draws/epoch for 20 epochs. Batch 128 means 19,439 updates/epoch and a
final 84-row batch, with no accumulation or drop-last. This is a fixed-draw,
fixed-epoch comparison; it does not match optimizer update counts. Stochastic
forward paths and BatchNorm can differ as a consequence of batch grouping.

Peak LR 1e-4, floor 5e-6, two-epoch linear warmup and cosine through epoch 20 are
unchanged. Schedule position and contrastive ramp use updates/19,439. Native
validation batching stays 256, as in the reference, so only TRAIN batching changes.

## Frozen supervision and anchors

Reuse the exact selected OFFLINE, CONCAT, UE100 and DE050 checkpoints/banks from
the completed reference, including original normalization and export bytes.
Their original spec/source/recipe parents are never relabeled. Resolve OFFLINE
and M0HLT through the reference's original d534fcfe baseline parent. Expected
jobs are OFFLINE 9544070, M0HLT 9544071, CONCAT 9636337, UE100 9636338,
DE050 9636339 and previous DE000 9636340. Authenticate selected receipts, reports,
epochs, source and binary payloads before training; verify TRAIN IDs/labels
against every bank. Read existing banks in place, without copying or re-export.

The objective is unchanged:

`CE(main,y) + 2.5 sum_4 SmoothL1(embedding,target)`
`           + 0.25 sum_4 4*KL(teacher_T2 || auxiliary_T2)`
`           + ramp(epoch)*0.3*OFFLINE_contrastive`.

The deployed main head receives CE only. Contrastive keys, temperature 0.1,
1024 negatives and occurrence-based candidate RNG are retained. The same draw
occurrence must receive the same candidates regardless of its batch boundary.
No subclass branch, new teacher, optimizer-state transfer or test inference.

## Evaluation

Retain natural 497,954 in-range validation jets and 68,078 outside-range jets.
Primary selection remains in-range six-class macro OVR AUC, then original CE,
macro log R50 and update tie breakers. Every epoch records in-range/full AUC,
accuracy, full Hbb AUC/R50/R30 and exposure. Selected predictions and metrics
cover in-range, pooled 566,032 full validation and outside diagnostics. Never
average subgroup AUCs. R50/R30 thresholds are recomputed within each population.
Final test stays sealed. Poor scores are valid results, never job failures.

Progress/results compare B128 with the completed B256 DE000 and use the same
frozen M0HLT/OFFLINE anchors for both. No historical checkpoint reselection.

## Execution and acceptance

Separate `luka_sixclass_b128_oscar` namespace, spec and output root. One L40S,
six CPUs, 192000 MiB, 48h; no standalone preflight job and no teacher jobs. Reuse
scalar population artifacts read-only; rebuild HLT particle views in RAM. No
persistent particle cache. Reserve 4 GiB new HOME outputs; runtime already exists.

The source must be exact, clean and pushed. Detached registration authenticates
the completed reference, then scheduler dry review precedes an explicitly
authorized single submission. Journal ambiguous submissions; explicit resume
requires terminal accounting and complete epoch model/optimizer/RNG state.
Preserve original roots, claims, jobs and all unrelated work. No cancellation.

Use the existing Oscar acceptance model: real installed-Weaver parity, a
discarded two-epoch production-model miniature, full-objective gradients,
maximum-support B128 training/B256 validation checks and measured memory/time
inside the science allocation. This is the Oscar-specific acceptance boundary;
the generic Tigris requirement does not add a Tigris or standalone preflight job.
Local tests prove contracts, parity, replay and orchestration, not full Oscar
capacity or runtime. Record that boundary explicitly in the validation note.
