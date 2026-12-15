# Run 3 Scouting pilot with equal class sampling

This follow-up trains M0HLT, OFFLINE, CONCAT, DE050 and DE000 again with
equal class exposure in every training epoch. It uses the same prepared
600,000 TRAIN and 100,000 validation pairs as the
[original pilot](RUN3_SCOUTING_PILOT.md). The only scientific intervention is
the TRAIN sampling distribution. It is a separate development experiment.

## Motivation and reference

The operator reported completion of DE000 job 10586109 from commit
066eeed44ba4eafc7211e5ecebbbc855b3d07759. The five selected models gave

| Model | Epoch | Accuracy | Macro OVR AUC |
|---|---:|---:|---:|
| M0HLT | 14 | 0.809340 | 0.92131837 |
| OFFLINE | 15 | 0.831820 | 0.93672416 |
| CONCAT | 15 | 0.832810 | 0.93774035 |
| DE050 | 15 | 0.827630 | 0.93376812 |
| DE000 | 14 | 0.816440 | 0.92496501 |

Original DE000 recovery was 31.58% in accuracy and 23.67% in AUC. R50
recovery was 13.58% for X_bb, 24.32% for X_cc, 71.30% for X_ss,
64.59% for X_qq and 104.23% for X_gg. These numbers come from the
operator's pasted saved report. They were not retrieved independently.

## Population and exposure budget

Keep all original unique rows. No new sample is selected.

| Class | Unique TRAIN jets available | TRAIN draws per epoch | Validation jets |
|---|---:|---:|---:|
| QCD | 400,000 | 100,000 | 75,000 |
| X_bb | 40,000 | 100,000 | 5,000 |
| X_cc | 40,000 | 100,000 | 5,000 |
| X_ss | 40,000 | 100,000 | 5,000 |
| X_qq | 40,000 | 100,000 | 5,000 |
| X_gg | 40,000 | 100,000 | 5,000 |
| Total | 600,000 | 600,000 | 100,000 |

For every class, draw uniformly with replacement within its unique TRAIN
pool. Concatenate the six 100,000-draw lists and shuffle globally. Exact
balance applies to each complete epoch. Individual batches have ordinary
sampling fluctuations. The average exposures per available jet per epoch
are 0.25 for QCD and 2.5 for each signal. A jet can be absent or appear
multiple times in an epoch.

Use NumPy PCG64 seeded by [12345, epoch, 2], where epoch is one-based.
All five fits use the same identity-ordered population and draws at a
given epoch. Source entries remain the join key. The sampler performs no
pT, eta or mass balancing and adds no class weights to any loss.

The 15-epoch budget stays at 9,000,000 TRAIN exposures per fit, with
4,688 updates per full epoch at B128. The final batch contains 64 draws.

## Teachers, losses and validation

All five models start fresh. The new M0HLT and OFFLINE define recovery.
DE050 consumes the new OFFLINE, CONCAT and M0HLT banks. DE000 consumes the
new OFFLINE, CONCAT and DE050 banks, and uses new OFFLINE contrastive keys.
There is no historical model initialization.

Keep every original architecture, view builder, cap, optimizer setting,
learning-rate schedule, loss coefficient, matching rule and selection rule.
Keep CE at 1, total embedding regression at 10, separate auxiliary logit
KD at 1 and DE000 contrastive matching ramped to 0.3. Additional Offline
field reconstruction is deferred.

Export each teacher on all 600,000 unique TRAIN identities, once per jet.
Embedding standardization continues to use the original FP64 statistics
over that unique population, with a standard-deviation floor of 0.001.
Changing normalization weighting would add a second intervention.
Repeated draws index the same frozen target for that identity. The
existing contrastive negative construction remains the same and excludes
the anchor identity regardless of its number of training exposures.

Use the original validation set once per validation pass. Report AUC,
accuracy, CE, class efficiencies, class AUCs, R50, R30 and their matching
recoveries at the AUC-selected epoch. Compare absolute metrics as well as
recovery, since the two new anchors can have a different gap. Validation
accuracy still reflects its original QCD-heavy mixture.

## Versioned execution and evidence

The new sampling contract is SCOUTING_RUN3_EQUAL_CLASS_SAMPLING/v1.
The new specification contract is SCOUTING_RUN3_PILOT_BALANCED_SPEC/v1.
Original SCOUTING_RUN3_PILOT_SPEC/v1 and natural recipes remain readable.
Other artifacts retain their existing formats and bind the new spec hash.

Use the --class-balanced option for both phase planning and submission.
Study and cache names begin with run3_scouting_balanced. Slurm names begin
with r3scb_. The historical run uses separate roots and r3sc_ names.
Every epoch records the sampler identity, exact class exposure counts,
number of unique jets per class, maximum exposure of one jet, and SHA-256
of the identity order. Restart checks reproduce the prior epoch orders.

A separate Oscar miniature runs the balanced worker on the same 8,192
unique TRAIN and 1,024 validation rows used by the original miniature.
Its one training epoch has 12,288 draws, exactly 2,048 per class.
Measurements scale training by draw count, and export/preparation by
unique population count. The original resource margin checks remain.
See the [operator runbook](../RUN3_SCOUTING_CLASS_BALANCED_OSCAR.md).
