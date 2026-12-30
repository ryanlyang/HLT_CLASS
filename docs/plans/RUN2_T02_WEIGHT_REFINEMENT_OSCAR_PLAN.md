# Run2 T02 weight refinement: 15, 25, 30, 35, 40

Historical version-1 scope. Its completed miniature remains pinned at
source11b794c; the user replaced the pending full sweep with the
[version-2 high-weight plan](RUN2_T02_HIGH_WEIGHT_OSCAR_PLAN.md).

This is a separate, exploratory validation study requested after reviewing
the original 1/5/10/20/50 sweep. It does not extend that sweep's immutable
registry or alter its running workers. Original source/qualification, teacher,
bank, inputs and results remain read-only. Final test remains sealed.

Train five fresh DE000 students with peak graph SmoothL1 weights
**15, 25, 30, 35, 40**. Use the same T02 RAW AUC-selected teacher and frozen
unique-TRAIN standardized E128 bank from full campaign
`run2_t02_4e435357_r1/full`, SPEC
`cd883901d6bdde841ab8d4c355e0d4d4536ab480d5caf83a94fb484b73804864`.
No teacher training, geometry construction, bank export, raw particle read,
new split, warm start or test access is needed.

## Fixed scientific controls

Use all 4,507,526 frozen TRAIN and the same natural 1,000,000 validation
jets, six classes and native HLT 19/7 inputs. Keep 20 epochs, batch 128,
seed 12345, 4,507,392 equal-class replacement exposures per epoch,
AdamW, peak LR 3e-4, two-epoch LR warmup and the original cosine schedule.
Keep all original DE000 losses: native CE 1, OFFLINE/CONCAT/DE050 embedding
budget 10, auxiliary logit KD budget 1 at T=2 with T squared, and pure
OFFLINE contrastive weight 0.3 with its original negatives and ramp.

The additional term is `w * min(1, global_update/(3*steps_per_epoch)) *
mean(SmoothL1(project(h), frozen_T02_target, beta=1))`. The removable
128->128 GELU->128 head uses the original isolated initialization and the
same native embedding from the same forward pass. Keep native BF16 and
FP32 auxiliary arithmetic. No graph logit KD, target renormalization,
dropout change, loss renormalization or change to optimizer defaults.
Each model starts from the same seed, not another weight's checkpoint.

Reuse native EMA policy and independent RAW/EMA AUC selection, then lower
CE, then earlier epoch. Preserve per-epoch metrics, sampling evidence,
loss/gradient diagnostics, optimizer/trimmer/native-EMA restart and exact
stripped-native selected prediction replay. These checkpoints remain
HLT-only. Use matching RAW/EMA M0HLT/OFFLINE anchors; undefined/nonpositive
anchor gaps are n/a, not job failures.

## Source and target reuse

Authenticate the original source and qualification in its pinned checkout,
the tree/common-identity metadata, completed T02/bank/W1 receipts and all
consumed teacher-bank and HLT payloads. The extension uses a new package and
new artifact prefix `RUN2_T02_REFINEMENT_*/v1`. The old closed registries and
scientific modules remain byte-for-byte unchanged. An explicit adapted
student runner supports the new closed weight list; never monkeypatch
the old weight parser or relabel a new fit as an old task.

The technical miniature selects 1,024 TRAIN/class and 128 validation/class
deterministically from the same canonical full-role identities using the
original Run2 subset seed convention. It uses 12,288 equal-class exposures,
B128 and two epochs. It reuses the full-TRAIN standardized teacher targets,
including the graph bank, through checked row-index maps. Neither base nor
graph targets are restandardized to the mini subset. It trains all five
weights through production workers and independently restarts W15 at epoch
one. Its recovery percentages are not scientific full-validation results.

## Qualification and queueing

Local installed-Weaver tests must compare the adapted update to the old
runner at a common coefficient, verify the exact new weights/ramp, frozen
target joins, epoch restart and RAW/EMA standalone exports. A genuine
Oscar miniature is required before full registration. Reuse the original
full-cap W50 capacity evidence because model shapes/inputs are identical
and all new coefficients are below 50. New measured GPU and projected
full-bank memory must fit as well.

Estimate full durations from the new mini's training, validation and replay
measurements with margins; request at least 26 hours and no more than 48
hours for each whole fit. If the measurements do not fit, stop qualification
for a resource revision. Calculate HOME quota for all new epoch checkpoints
and selected predictions from actual sizes; require only small scratch
headroom because no bulk cache is copied. Exclude gpu3003 and gpu3105.

Submit one job per full student, serialized within this extension, then a
CPU report. No dependency on or cancellation of the existing W50/report
chain is introduced. Every submission requires an exact pushed clean source,
successful Slurm dry review, concrete review hash and explicit phase token.
Separate exact-ID journals support retries; ambiguous submissions stop.

## Reporting and interpretation

Retain every new weight, including poor results. Report accuracy, macro and
per-class AUC, CE, Brier/ECE, R50/R30 and passing counts, and linear recovery
using the same AUC-selected checkpoint per readout. Compare against the
original DE000 and available, authenticated original graph-weight results.
Keep unavailable historical runs explicitly marked pending. No per-class
checkpoint reselection or training changes after observing the new rows.
The refinement is post-hoc validation tuning, one seed; it cannot establish
an independent test improvement or a statistically significant optimum.
