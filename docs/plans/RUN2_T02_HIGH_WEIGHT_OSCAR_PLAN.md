# Run2 T02 high-weight refinement, version 2

The user replaces the unsubmitted 15/25/30/35/40 full sweep with exactly
**30, 40, 75, 100, 125, 150, 200**. This plan supersedes that pending full
scope. The completed version-1 miniature at source
`11b794c95d2f521a4b7ceb80b538ae26179402d3` remains historical evidence and
is not relabeled as high-weight qualification. All earlier source checkouts,
models, banks, reports and jobs stay unchanged. No W15/W25/W35 full fit is
scheduled by version 2.

## Scientific controls

Reuse the full T02 teacher/bank/HLT population from original SPEC
`cd883901d6bdde841ab8d4c355e0d4d4536ab480d5caf83a94fb484b73804864`,
source `4e435357d161151d8706f59a8c6c4ff5c36ec9fd`.
Keep all 4,507,526 TRAIN and the same natural 1,000,000 validation jets,
4,507,392 equal-class replacement exposures per full epoch, 20 full epochs,
B128, seed12345, AdamW, LR3e-4, original warmup/cosine schedule and all
original DE000 CE/embedding/KD/contrastive objectives. Pure Offline
contrastive stays 0.3. The additional graph term remains coefficient times
FP32 mean SmoothL1 of the original removable projection onto the frozen,
full-TRAIN standardized RAW T02 E128 target, with a three-epoch ramp.
Each fit starts fresh from the same seed; no warm start, logit KD from the
graph teacher, target refit or changed gradient clipping is introduced.

Independent RAW/EMA AUC/CE/earliest-epoch checkpoint selection and matching
anchors remain fixed. R50 and R30 use those selected checkpoints without
reselection. Original W50 selected epoch5 while lower weights selected
epoch3, so these are selected-model comparisons. W50's RAW R50 gains do not
establish a global-AUC improvement or a significant optimum. Keep all
metrics and all seven outcomes, including poor results. Final test stays
sealed; no raw-particle reads, graph reconstruction or teacher retraining.

## New high-weight technical qualification

Version-2 metadata uses `RUN2_T02_REFINEMENT_*/v2`, schema_version2;
version-1 artifacts are incompatible and cannot satisfy the new gate.
Source-matched mini uses the same deterministic 1,024 TRAIN/class and
128 validation/class and 12,288 exposures/epoch, but **three epochs** so
the genuine production updates actually reach the full W200 coefficient.
Train all seven weights and independently restart W30 after epoch1.
Full-bank target scales and joins are retained even in the mini.

Before mini fits, a separate genuine L40S `capacity` job evaluates the
actual DE000 objective plus graph weight200 at full B128 charged90/neutral60
caps, production BF16 native/FP32 auxiliary precision, native EMA and an
AdamW step at peak LR. Synthetic inputs and sufficiently large synthetic
teacher/negative banks exercise only technical numerical/memory behavior;
they are not scientific jets. Record loss/gradient/parameter finiteness,
actual applied graph coefficient, GPU memory and device. Never accept an
old W50 capacity record or two-epoch mini as W200 evidence.

Full registration requires the new capacity and all seven mini FITs with
their exact execution/completion receipts, RAW/EMA standalone replay and
separate-job W30 restart. Use the actual three-epoch timing denominator
for 20-epoch projections, full-bank memory margins and HOME budgets for
seven fits. Request 26..48h per whole full fit; fail technical qualification
if resource bounds are exceeded. No scientific metric is a gate.

## Queue, inspection and operator stop

Full jobs are serialized W30 -> W40 -> W75 -> W100 -> W125 -> W150 -> W200,
then CPU report, each in one job; exclude gpu3003/gpu3105. Mini adds capacity
and W30_stop before the seven fits. No original campaign is canceled or
resubmitted. Exact clean pushed source, real new mini, quota, Slurm dry
review and explicit version-2 phase authorization precede submission.

The read-only progress command prints each completed epoch for a selected
weight (or current selected best for every weight), RAW/EMA AUC and R50
recoveries against matching completed anchors/W50. It validates metadata
and job/epoch bindings without particle reads or inference. In-progress
values are provisional and not matched-duration comparisons with completed
W50; no per-class selection. R30 remains in saved epoch metrics and final
reports.

An explicit operator stop may cancel a chosen weight and all subsequent
larger-weight/report jobs, by exact IDs authenticated from this campaign's
ledger. Preview defaults to no action; `--apply` records a source-bound
request before calling scancel on live IDs. Never cancel earlier weights,
unrelated jobs or by broad names. Completed outcomes/checkpoints remain;
canceled and unrun tasks are explicit in status/partial progress rather
than presented as completed experiments. This is manual control, never an
automatic poor-metric early-stopping rule. A stopped campaign cannot publish
the all-seven completed report without completing its registered fits.
