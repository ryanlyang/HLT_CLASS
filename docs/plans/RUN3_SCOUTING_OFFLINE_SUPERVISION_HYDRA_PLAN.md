# Can Scouting recover what the extra Offline measurements tell us?

**Run 3 Scouting · six classes · 600k TRAIN · 100k validation · Hydra**

Research plan, 15 December 2026. **60 fits at one seed** replace the
earlier 120-fit proposal. Add 12 reconstruction weight variants. Keep the original 35 Run 3 fits and add 13
focused comparisons inspired by the [Run 2 target-diversity study](../LUKA_TARGET_DIVERSITY_600K_HYDRA_CAMPAIGN_OVERVIEW.md).
The campaign uses the Run 3 ladder throughout. Multi3, U100 and FUSION
are outside the scope. The Oscar and Run 2 studies remain separate.

The [local implementation](../RUN3_SCOUTING_HYDRA_RUNBOOK.md) awaits Hydra qualification and separate approval.

Use the [separate implementation blueprint](RUN3_SCOUTING_OFFLINE_SUPERVISION_HYDRA_IMPLEMENTATION_PLAN.md)
for the 60-fit registry, exact objectives, engineering decisions and acceptance tests.

## The experiment in brief

Train one Scouting classifier, **DE000**, in several different ways. Each
version sees exactly the same Scouting inputs at prediction time. During
training we can look at the paired Offline jet and ask the student to learn
something extra about it. Which target most improves classification,
especially X_bb and X_cc rejection against QCD?

The first comparison is between **R12, R13 and R14**. Give an
Offline classifier access to the extra measurements through one narrow branch.
Teach DE000 to predict what that branch learned, how it changed the jet
representation, or both. All three experiments use the **same fitted teacher**.
This lets us change the target without also changing the teacher.

The next question is whether a different architecture sees something that
the extra branch misses. **M01** pairs a graph of Offline jet splittings
with R14's learned extra information and its effect on the classifier.
**M03** adds reconstruction of secondary vertices to that same combination.
Together with R00, T02_W10 and R14, these fits tell us which addition helped.

| Design decision | Current plan |
|---|---|
| Transfer | Copy the verified 5.22 GiB Run 3 bundle. Leave trained Oscar models and target banks on Oscar. |
| Retraining | Train fresh balanced M0HLT, OFFLINE, CONCAT, DE050 and DE000 on Hydra. DE000 is R00. |
| Balance | Exactly 100,000 draws per class per epoch. Keep the original validation mixture. No pT flattening. |
| Hardware | Aim for four GTX 1080 Ti GPUs on one node **per fit**, global batch 128, FP32. Parallelize independent fits as resources allow. |
| First screen | **15 teachers or references and 45 Scouting-only students**. Of the 60 fits, 13 cover the selected target-diversity comparisons. |
| Smaller side study | Two teacher/student pairs cover appending SVs and matched extra track fields to Scouting. |
| Storage | Plan for about 30 GiB of free HOME space. Share the three frequently used teacher files and rebuild occasional targets in RAM. |
| Follow-up | Repeat the most informative comparisons with their controls at two more paired student seeds. See [seed options](#seed-options). |

The scope is set. Freeze the proposed branch widths, weights, radii and
follow-up criteria in a versioned registry before scientific runs.
This document describes [Run 3 Scouting](RUN3_SCOUTING_PILOT.md), separate from
the [Run 2 target-diversity campaign](LUKA_TARGET_DIVERSITY_600K_HYDRA_IMPLEMENTATION_PLAN.md).
Only the ideas and comparisons transfer. All weights, target banks, feature
statistics and anchors come from the new Run 3 fits.

**Jump to** [TRAIN evidence](#why-start-with-vertices-and-tracks) ·
[Balanced recipe](#2-common-data-and-training-recipe) ·
[Frozen teacher](#learn-a-correction-to-a-frozen-classifier) ·
[Original students](#4-student-experiments-and-why-they-are-worth-running) ·
[Controls](#three-controls-worth-the-extra-fits) ·
[Target diversity](#g-target-diversity-on-run-3) ·
[Six combinations](#h-combining-architecture-and-offline-information) ·
[Fit counts](#dependencies-and-fit-counts) ·
[Storage](#6-hydra-transfer-and-resource-plan)

## 1. What we want to learn

There are at least three plausible sources of an Offline advantage.

1. **Better measurements of shared quantities.** A charged particle can have
   a momentum and impact parameter in both views, with different measured values.
2. **Additional measurements of the same particle.** Offline can supply the
   three-dimensional impact parameter significance and detector layer information.
3. **Additional objects.** Lost tracks and reconstructed secondary vertices
   (SVs) can provide evidence absent from the Scouting collections.

Our original Oscar pilot gave **23.67% macro AUC recovery** and **31.58%
accuracy recovery**. Its reported X_bb and X_cc R50 recoveries were 13.58%
and 24.32%. Those figures describe the original QCD-heavy training run.
See the [recorded results and equal-class follow-up](RUN3_SCOUTING_CLASS_BALANCED_PLAN.md).
The Hydra study will establish its own reference numbers.

### Why start with vertices and tracks?

A TRAIN-only count on the pinned 32 shards found the following. Count a jet
once if at least two of its first ten stored SVs have raw `sv_d3dsig > 10`.
This is a descriptive diagnostic before feature scaling.

| True class | TRAIN jets | Passing jets | Fraction |
|---|---:|---:|---:|
| QCD | 400,000 | 56,999 | 14.25% |
| X_bb | 40,000 | 23,595 | 58.99% |
| X_cc | 40,000 | 10,495 | 26.24% |
| X_ss | 40,000 | 6,710 | 16.78% |
| X_qq | 40,000 | 7,298 | 18.25% |
| X_gg | 40,000 | 14,760 | 36.90% |

The X_bb separation makes this a useful starting target. The X_gg rate
also shows why a vertex count alone is ambiguous. The real question is
whether the Scouting jet contains enough correlated evidence for the
student to learn a better decision boundary.

**523,299 of 600,000** jets have at least one appended lost track. In
**9,556** jets, lost tracks are present and the combined charged collection
exceeds 90 objects. The order of removing lost tracks and imposing the cap
can therefore change which ordinary tracks survive. We must audit that effect.

## 2. Common data and training recipe

Use the existing paired ScoutingAK8 2024 sample and source-file split. The
[equal-class sampler](../../src/hlt_classification/run3_pilot/sampling.py)
already implements the proposed exposure policy. Preserve all unique rows.

| Class | Unique TRAIN jets | Draws per epoch | Mean exposures per jet per epoch | Validation jets |
|---|---:|---:|---:|---:|
| QCD | 400,000 | 100,000 | 0.25 | 75,000 |
| X_bb | 40,000 | 100,000 | 2.5 | 5,000 |
| X_cc | 40,000 | 100,000 | 2.5 | 5,000 |
| X_ss | 40,000 | 100,000 | 2.5 | 5,000 |
| X_qq | 40,000 | 100,000 | 2.5 | 5,000 |
| X_gg | 40,000 | 100,000 | 2.5 | 5,000 |
| **Total** | **600,000** | **600,000** | **1.0** | **100,000** |

Draw uniformly **with replacement** within each class, concatenate, then
shuffle globally with PCG64 seeded by `[seed, one_based_epoch, 2]`. Use one
global order across GPUs. Balance holds over the epoch. Individual batches
fluctuate. Record exposure counts, unique counts, maximum multiplicity and
the ordered identity hash. No additional loss weighting or balancing in pT,
mass or eta. Use the same policy for every teacher, control and student.

Compute statistics and export targets once per **unique TRAIN jet**. Repeated
draws look up the same target by source file, tree and original entry. Keep
validation disjoint and evaluate each validation jet once per pass. Teacher
validation uses its own permitted inputs. No validation targets supervise
students. No final-test data enter this campaign.

### The five fresh fits

| Model | Inputs | Purpose and training parents |
|---|---|---|
| M0HLT | Scouting, 90 charged × 19 fields and 60 neutral × 7 | Truth-only Scouting baseline and lower recovery anchor |
| OFFLINE | 90 charged including lost tracks × 30, 60 neutral × 7, 10 SVs × 11 | Truth-only full Offline reference, upper anchor and contrastive keys |
| CONCAT | Both views pooled without a source flag, 180 charged × 19 and 120 neutral × 7 | Truth-only teacher with both measurements of the jet |
| DE050 | The pilot's matched midpoint using shared channels | Distill OFFLINE, CONCAT and M0HLT |
| DE000 / R00 | Identical native Scouting inputs to M0HLT | Distill OFFLINE, CONCAT and DE050. Add pure OFFLINE contrastive matching. |

Use the pilot's [view builders](../../src/hlt_classification/run3_pilot/views.py)
and [native model](../../src/hlt_classification/run3_pilot/model.py). Each
collection has a separate input MLP, then one shared eight-block Particle
Transformer (ParT), a 128-dimensional jet embedding and six logits. Include
the existing four-vectors and masks. Preserve the pilot's DE050 salience
assignment, including its exclusion of appended lost tracks. Every DE000
student uses the same fresh OFFLINE, CONCAT and DE050 supervision.

Start all five fits from fresh weights. The balanced Oscar implementation at
`62dd01da73db59f1ff8a1ba75443644a32ebb92a` is
a reference for the science. It uses BF16 in its native training forward.
Hydra uses a new four-GPU FP32 execution profile, which can change the
training trajectory. Rebuilding the full chain gives every comparison the
same precision, sampling, teachers and anchors. We can prepare Hydra without
waiting for any further Oscar exports.

### Shared schedule and the R00 objective

Use seed 12345 for screening, 15 epochs, 4,688 updates per epoch, final
batch 64. AdamW uses betas (0.9, 0.999), epsilon 1e-8 and weight decay 0.01.
Warm up for two epochs to 3e-4, then cosine decay to 1.5e-5. Train the full
schedule even if validation peaks early.

| DE000 loss term | Coefficient | Where it acts |
|---|---:|---|
| Six-class cross-entropy | 1 | Native logits used for prediction |
| OFFLINE, CONCAT, DE050 embeddings | 10/3 each | Three separate standardized Smooth L1 heads |
| OFFLINE, CONCAT, DE050 logit KD | 1/3 each | Three separate auxiliary heads, teacher-to-student KL at T = 2, multiplied by 4 |
| OFFLINE contrastive matching | 0 → 0.3 | Separate query head, linear ramp over three epochs |
| Proposed new supervision | Varies by family | Removable auxiliary heads, absent in R00 |

Keep the [original objectives](../../src/hlt_classification/run3_pilot/objectives.py)
for R00 and its extensions. B04 changes only the strength of the existing
embedding losses. All other additions use separate training-only heads.
Contrastive matching uses cosine temperature 0.1 and 1,024 distinct negatives
per positive. Draw 512 broadly balanced and 256 more from the same class.
Draw the last 256 from ranks 257–1,024 of 4,096 other-class proposals.
Exclude the positive identity even if it appears twice in the training batch.
Standardize embeddings with FP64 unique-TRAIN statistics and a 0.001 floor
on standard deviations. Keep original teacher weights fixed when adding heads.

**Deployment check.** Export the native six-logit Scouting model alone.
Replay its validation predictions with all auxiliary inputs and heads removed.
Offline variables, predicted corrections, assignment indices, identities and
teacher logits have no path into the deployed classifier.

## 3. The main teacher experiment

### Preserve the association within Offline

Suppose two tracks have the same large impact parameter significance. One
carries a sizeable fraction of the jet momentum, the other is a soft track
far from the jet core. Pooling those significances before joining them to
their tracks would erase that distinction.

Use the [Scouting schema](../../src/hlt_classification/scouting/schema.py)
and the pilot's `FULL`, `CHARGED` and `VERTEX` lists. Split the native
`cpfcandlt` collection at `n_cpfcands`, before any sorting. The following
`n_lts` entries are lost tracks. Preserve the original slot internally.

| Information family | What the teacher sees |
|---|---|
| Common Offline | Ordinary Offline charged particles with the 19 shared features and neutral particles with the seven shared features, plus their Offline four-vectors |
| Track measurements | `VTX_ass`, `btagSip3dVal`, `btagSip3dSig`, `btagJetDistVal`, each joined to the same ordinary track's common token |
| Detector layers | Pixel barrel and endcap plus strip TEC, TIB, TID and TOB layers with measurements, joined by that same slot |
| Lost tracks | Separate objects with their own kinematics and measured features. Preserve `isLostTrack` as the eleventh added charged field. The storage boundary determines membership. |
| Secondary vertices | Separate objects with momentum, mass, direction, track multiplicity, fit quality, transverse and 3D displacement and significance |

The common model takes its top 90 ordinary charged particles by unweighted
pT **after excluding lost tracks**. Build the extra inputs using the full
OFFLINE top-90 charged selection, first 60 neutral slots and first ten SVs.
Use the common token for the exact same ordinary particle, collected before
jet pooling. Carry its original slot through sorting, trimming and masking.
Keep the full feature block together under every permutation. Never join
independently trimmed lists by their new positions.

This design preserves the full reference's retained extra measurements.
In crowded jets COMMON can also retain ordinary tracks that lost tracks
displaced from OFFLINE. Report the realized count of differing selections
and check teacher performance separately on identical-support jets. A gap
between these architectures cannot be attributed entirely to extra fields.
No correspondence between Scouting and Offline tracks is needed here.

### Learn a correction to a frozen classifier

First train **COMMON** on the reduced Offline view with truth CE. Compare
M0HLT → COMMON → OFFLINE in absolute AUC and rejection. The first gap
includes differences in particle collections and reconstruction. The second
includes extra fields, extra objects and changes in architecture.

Then freeze COMMON, including its classifier, normalization statistics and
stochastic layers. Train the extra encoder and fusion layers. The proposed
information flow is

```text
Ordinary Offline particles ──► frozen COMMON ────────► h (128)
                                    │                    │
                          per-track context              │
                                    ▼                    │
Extra track fields ──► same-track join                   │
Lost tracks ─────────► extra encoder ──► e (64) ──► gated correction Δh
Secondary vertices ──►                   │               │
                                         │          h + Δh
                                         │               ▼
                                  student target    frozen classifier
```

For **FROZEN**, start with a 64-dimensional pooled extra embedding `e`.
One possible correction is `Δh = sigmoid(G([h,e])) ⊙ W e`, with a
bias-free projection W. The only route from the extra inputs to the
classifier passes through e. Forcing e to zero must exactly recover COMMON
in evaluation mode. Let `z₀ = classifier(h)` and `z₁ = classifier(h + Δh)`.

Train the correction with a proposed 0.75 truth CE and 0.25 KD from the
fresh full OFFLINE teacher, at T = 2 with the T² factor. The KD term here
acts on the corrected **teacher** logits. The student keeps its existing
native CE and auxiliary KD heads. Compare corrected performance with both
COMMON and OFFLINE. Matching full OFFLINE performance is an empirical question.

Two variants test the architecture itself.

- **JOINT** uses the same split, bottleneck and teacher objective, with
  both branches trainable from scratch. It can adapt the common features
  to the extra information but may divide the work differently.
- **MULTI** keeps COMMON frozen. Use four 32-dimensional embeddings for
  extra track measurements, detector layers, lost tracks and vertices.
  Fuse them into one correction. Mask absent collections explicitly.
  Disable each embedding in turn at evaluation to see which ones matter.

Because e receives common context, it can encode ordinary tracking information
too. The context-only control below tests how much this matters. Also check
per-coordinate variance, the norm of Δh and the change in logits. A large
Δh can lie in directions the classifier barely uses.

## 4. Student experiments and why they are worth running

Families A–F start from the R00 recipe with fresh student weights. Within
a seed, match the native student initialization, sampling order and validation
identities. All uses of a given teacher share the same selected bank.
Register separate random streams for new heads so adding one cannot
silently redraw the native model.

### A. Summaries and distributions

| ID | Added prediction target | Question |
|---|---|---|
| R00 | None | How much does the balanced three-teacher ladder already recover? |
| R01 | SV count, number above significance thresholds, two highest significances, associated masses and track counts | Can a short description of displaced decays improve heavy-flavor tagging? |
| R02 | R01 plus lost-track multiplicity and pT fraction, track significance tails, vertex association fractions and detector layer summaries | Does extra tracking information help beyond vertices? |
| R03 | Per-jet histograms of displacement and layer counts, plus joint track pT versus significance bins | Do distributions preserve structure that a few summary numbers discard? |

For example, a jet with SV significances 24, 13 and 2 supplies R01 with a
count of three, two above ten and leading values 24 and 13. For one SV the
second slot is masked. For zero SVs, supervise the count and absence.
Use meaningful zeros only. For R03 predict normalized bin fractions separately
from multiplicity. Fix bin edges and robust transforms from TRAIN alone.

### B. Where is the extra activity?

| ID | Added prediction target | Question |
|---|---|---|
| R04 | For each retained charged Scouting token, predict nearby SV presence, displaced-track counts and lost-track pT within ΔR < 0.1 | Can a local neighborhood teach useful structure without a one-to-one match? |
| R05 | Predict the same quantities in disjoint annuli bounded by 0, 0.05, 0.1 and 0.2 | Does separating a nearby core from wider activity help? |

Use physical directions from four-vectors in a common frame with wrapped
azimuth. Use SV momentum direction for this hypothesis. Do not subtract
relative coordinates computed around two different jet axes. Predict track
properties as summaries of tracks inside the region. A detector layer count
has no angular location independent of its track. Align supervision with the
actual Scouting tokens surviving Weaver's sequence trimming and exclude padding.

### C. Reconstruct sets of objects

| ID | Added prediction target | Question |
|---|---|---|
| R06 | Up to ten SVs with presence, four-vectors and all eleven SV fields | Will reconstructing a small set retain the decay structure lost in R01? |
| R07 | Displaced charged objects from the retained Offline collection, including qualifying lost tracks | Does concentrating on informative tracks help more than reconstructing the jet core? |
| R08 | Full retained Offline view, 90 charged × 30, 60 neutral × 7 and 10 SV × 11, plus presence and four-vectors | Is broad reconstruction useful once the additional Offline features are available? |

Use the pooled Scouting embedding and final particle tokens as decoder
memory. Match **predicted slots to measured targets** separately by object
type with a permutation-invariant assignment. A slot need not correspond
to a Scouting particle. Supervise absence for unused slots, continuous
quantities only on present valid objects, and discrete fields with categorical
or binary losses. Average within each jet and family so numerous ordinary
particles cannot overwhelm the SV targets. Define R07's displacement cut,
field validity and assignment costs before the screen.

The [earlier reconstruction study](../LUKA_RECONSTRUCTION_RESEARCH_HANDOFF.md)
found 72.70% versus −18.61% raw AUC recovery at two different seeds for the
same D20 setup. On the larger sample the embedding baseline beat D20 at all
three reported seeds. That was a different dataset and recipe. Keep embedding
prediction here, start with R06, and compare R08 against a detached decoder.
The [old decoder contract](../contracts/LUKA_DIRECT_OFFLINE_RECONSTRUCTION.md)
is a design reference. Its targets and artifacts belong to the older study.

### D. Specialized teachers

| ID | Added prediction target | Question |
|---|---|---|
| R09 | Embedding of EXTRA, a six-class CE teacher using SVs, lost tracks and extra track fields with minimal pT and angular context | Can a teacher trained to classify from those measurements discover a useful summary? |
| R10 | Centered difference of full OFFLINE and COMMON logits | Is it enough to predict how the two classifiers disagree? |

Subtract each six-vector's mean across classes before differencing. Evaluate
calibration and logit scales. Independently trained models can disagree
through optimization or calibration alone. Their embedding coordinates are
arbitrary, so avoid directly subtracting their embeddings.

### E. The extra branch and its effect on the decision

| ID | Teacher | Added prediction target | What the comparison tests |
|---|---|---|---|
| R11 | JOINT | e | Can the two branches learn a useful division of labor together? |
| R12 | FROZEN | e | Does freezing COMMON focus that representation? Compare with R11. |
| R13 | FROZEN | Δh | Does the useful change to the embedding transfer better than e? |
| R14 | FROZEN | e and Δh | Do the evidence and its effect complement one another at the same total weight? |
| R15 | FROZEN | Centered z₁ − z₀ | Is the six-class decision change sufficient? Compare with R10 and R13. |
| R16 | MULTI | All four specialized embeddings | Does separate supervision prevent a dominant family from crowding out the others? |
| R17 | MULTI | Four embeddings and the combined Δh | Does learning the joint effect add value beyond R16? |

R13 and R14 use a correction within one frozen coordinate system. This is
what makes Δh well defined. Save all targets from one selected teacher per
architecture. A student sees the true e or Δh only on the target side of a loss.

### F. Small study of Scouting particles with extra Offline information

Limit this idea to **two teacher fits and two student fits**. Both teachers
start from the native Scouting particle view and train on truth CE. Both
students add one embedding target from the corresponding selected teacher.

| ID | Teacher to train | What the comparison tests |
|---|---|---|
| R18 | SCOUT_SV appends Offline SV tokens to the Scouting particles | What does a teacher with vertex information add without matching any tracks? |
| R19 | SCOUT_SV_MATCH also attaches extra measurements of matched ordinary Offline tracks to charged Scouting tokens | Does approximate track association add anything over R18? |

Express SV directions in the Scouting frame. For R19, retain Scouting
kinematics and shared features. Use the pilot's linear-salience assignment
as a candidate map, then accept only ordinary charged pairs with compatible
charge and a small angular distance (proposed ΔR < 0.05). Mask unavailable
measurements and unmatched slots. Do not attach lost tracks as matched
particles. Record acceptance, unmatched fractions, angular distances and
pT response by class. The [assignment contract](../contracts/HCWDL_FULLCARD_SALIENCE_MATCHING.md)
forces matches on the smaller side, so the assignment alone cannot establish
particle identity. Treat R19 as a privileged teacher experiment. No matching
code, validity mask or SV input is needed by its student at inference.

### Proposed auxiliary budgets

Keep the standard DE000 loss intact. For the first screen ramp the extra
coefficient linearly over three epochs. Use these as starting hypotheses.

| Rows | Total additional coefficient | Reduction |
|---|---:|---|
| R01–R05 | 10 | Average active field groups within jet, then jets. Use BCE for flags, CE for distributions and robust regression for continuous targets. |
| R06–R08 | 2 | Average normalized set losses across collections. Track presence and matched-object losses separately. |
| R09–R19 | 10 | Standardize each target coordinate on unique TRAIN jets and use mean Smooth L1. For centered logit differences use a single TRAIN RMS scale with a floor. |

R14 splits 5 / 5. R16 uses 2.5 per branch. R17 reserves 5 for
Δh and splits 5 equally across the four branches. These numbers give a
common total coefficient within the embedding comparisons. They do not
guarantee equal gradient strength. On fixed TRAIN probe batches record the
weighted encoder gradient norms and cosine with CE for each loss and their
joint contribution. Keep probe updates out of training.

### Three controls worth the extra fits

| ID | Matched setup | What it rules out |
|---|---|---|
| C01 | Give R00 one more head predicting the existing OFFLINE embedding at weight 10 | Checks whether extra weight and another ordinary prediction head explain gains such as R09 or R18 |
| C02 | Repeat R14 using a CONTEXT teacher trained with frozen COMMON and the same KD and gate, but only ordinary common tokens and no exclusive measurements, counts or occupancy masks | Checks whether another network processing already visible context can explain the correction |
| C03 | Repeat R08 with the decoder training on detached student tokens and pooled embedding | Checks whether the reconstruction gradient reaching the encoder matters |

Keep control initialization, loss reductions, schedules and random streams
paired with their counterparts. C03 should leave the native training path
unchanged under deterministic execution. Investigate any drift before
interpreting R08.

### G. Target diversity on Run 3

Train three new Offline teachers. Each supplies a single-target student
and two combination students. Each teacher is fitted once on the balanced
Run 3 draws, selected by validation macro AUC, then frozen. Preserve the IDs
from the wider proposal so comparisons remain traceable. Gaps in numbering
are intentional.

| Teacher | What it learns from Offline | Single-target student | Reason to include it |
|---|---|---|---|
| T02 | LundNet-style graph of the full Cambridge/Aachen splitting tree, one 128-vector | T02_W10 | Splitting hierarchy could complement the displaced-track information in R14. |
| T06 | ParticleNet-style dynamic neighborhoods, one 128-vector | T06_W10 | Local relationships between tracks, vertices and particles could add to the four specialized summaries in R16. |
| Q07 | Six 128-dimensional class evidence vectors, one per class for every jet | Q07_W10 | Training on five signal-versus-QCD decisions targets distinctions relevant to R50 and R30. |

**T02** uses the ordinary Offline charged and neutral constituents with
the COMMON selection. Exclude lost tracks before the charged cap. Never
add SVs as extra energy. Build the full tree over retained particles and
use relative kT, opening angle, momentum sharing, mass and orientation.
Train the graph classifier with truth CE.

**T06 and Q07** use full OFFLINE inputs. Encode the 30 charged fields
including lost tracks, seven neutral fields and eleven SV fields by
collection, with their four-vectors and masks. Keep extra track measurements
on the corresponding track. Use valid neighbors and common angular
coordinates for T06 and train it with CE. The T02 versus T06 comparison
changes both inputs and architecture.

For Q07, each query reads Offline tokens and its evidence vector contributes
to its own class logit. Train with multiclass CE plus the mean of five
binary losses, each computed on one signal and QCD using their logit
difference. Reduce eligible counts and sums globally across GPUs before
division. A missing signal/QCD pair contributes zero to the fixed five-term
mean. Never supply truth as a query input. Predict all six vectors for
every TRAIN jet, including QCD jets.

Each W10 student adds a total coefficient of 10 above R00, with the
three-epoch ramp, unique-TRAIN standardization and coordinate-mean Smooth L1.
For Q07 divide 10 evenly between the six class vectors. Distill only the
selected representations. Keep OFFLINE as the sole contrastive key source.

**B04** is the fourth student in this group. Add the same ramped weight 10
to R00's three existing embedding losses, 10/3 extra per loss, without adding
heads. Compare every W10 row with both R00 and B04. That tests whether
stronger existing supervision can match the benefit of a different target.
It does not control for extra predictor capacity.

### H. Combining architecture and Offline information

The six students below retain R00 once. Each consumes the same selected
teacher outputs as its single-target comparisons. Adding R14 or R16 means
adding those losses during training. No combination requires fitting a new
teacher or waiting for another student to finish.

| Student | Added family, weight 10 | Additional Run 3 losses | Most informative comparison |
|---|---|---|---|
| M01 | T02 | R14 | Compare with T02_W10 and R14 for splitting structure plus a learned correction. |
| M03 | T02 | R14 + R06 | Compare with M01 to measure the incremental SV reconstruction effect. |
| M06 | T06 | R16 | Compare with T06_W10 and R16 for neighborhoods plus specialized embeddings. |
| M08 | T06 | R16 + R04 | Compare with M06 to test whether local activity targets still help. |
| M13 | Q07 | R14 | Compare with Q07_W10 and R14, especially for X_bb and X_cc rejection. |
| M15 | Q07 | R14 + R06 | Compare with M13 to measure the incremental SV reconstruction effect. |

R14 adds 5 each for e and Δh. R16 adds 2.5 per specialized embedding.
R06 adds 2 for SV set reconstruction and R04 adds 10 for local
neighborhoods. Ramp each term over three epochs. The total extra coefficient
is 20 for M01, M06 and M13, 22 for M03 and M15, and 30 for M08. Log
gradient contributions because these losses have different scales.

**Start with R00, T02_W10, R14 and M01.** For a higher-is-better metric m,
measure the gain from adding T02 to R14 and compare it with the gain from
adding T02 to R00. The interaction is
`[m(M01) − m(R14)] − [m(T02_W10) − m(R00)]`. A positive value indicates
more than additive gains on that scale. A combination can still beat both
singles without a positive interaction. Apply the same comparison to M06
and M13 with their respective single-target runs. The design tests useful
combinations, without isolating every possible capacity or weight effect.

## 5. How to run and interpret the screen

### Dependencies and fit counts

| Work | Fits | Dependency |
|---|---:|---|
| M0HLT, OFFLINE, CONCAT | 3 | Verified Run 3 data and views |
| DE050 | 1 | First three selected TRAIN banks |
| COMMON, EXTRA | 2 | Run 3 data and the new Offline feature definitions |
| JOINT, FROZEN, MULTI, CONTEXT | 4 | OFFLINE for KD. All except JOINT also need selected COMMON. |
| SCOUT_SV, SCOUT_SV_MATCH | 2 | Paired inputs, plus assignment for SCOUT_SV_MATCH |
| R00–R08 | 9 | OFFLINE, CONCAT, DE050 and row-specific TRAIN targets |
| R09–R17 | 9 | Same base banks plus the named teacher outputs |
| R18–R19 | 2 | Same base banks plus their Scouting-based teachers |
| C01–C03 | 3 | Same base banks, plus CONTEXT for C02 and reconstruction targets for C03 |
| **Original subtotal** | **35** | **12 teachers or references and 23 students** |
| T02, T06, Q07 | 3 | Run 3 Offline views and the T02 splitting tree |
| T02_W10, T06_W10, Q07_W10 | 3 | R00 banks and the corresponding new teacher |
| B04 | 1 | R00 banks, increased embedding weight |
| M01, M03, M06, M08, M13, M15 | 6 | R00 banks, one new teacher, FROZEN or MULTI and any local or SV targets |
| **Expansion subtotal** | **13** | **3 teachers and 10 students** |
| R06, R07 and R08 weight variants | 12 | Four additional weights per decoder, 0.5, 5, 10 and 30, with base weight 2 above |
| **Full first screen** | **60** | **15 teachers or references and 45 students** |

Count M0HLT once as a reference. Each fit uses four GPUs. Preparation,
exports, technical qualification, reports and retries are separate scheduler
work. Scientific performance never gates downstream jobs.

Train M0HLT, OFFLINE, CONCAT, COMMON and T02 independently as resources
allow. DE050 needs the first three. FROZEN needs COMMON and OFFLINE.
Prioritize R00, B04, R12–R14, C02, T02_W10 and M01 once the corresponding
banks are ready. Run decoder rows when qualified. Group users of the same
teacher where that reduces preparation time, subject to available memory.
All 60 fits remain in the report, including poor results.

### What counts as an improvement?

1. **Primary comparison.** Select each checkpoint by highest validation macro
   one-vs-rest AUC, then lowest CE, then earliest epoch. Report the paired
   AUC difference from R00 and the change in recovery in percentage points.
2. **Flavor performance.** At the same checkpoint report X_bb, X_cc, X_ss,
   X_qq and X_gg R50 and R30, with signal and QCD passing counts. Highlight
   heavy-flavor gains and regressions separately. Also report per-class AUC,
   efficiency, accuracy, CE, Brier and ECE15. Accuracy reflects 75% QCD.
3. **Recovery.** For each finite higher-is-better metric use
   `100 × (student − M0HLT) / (OFFLINE − M0HLT)` with the fresh Hydra
   anchors. Mark nonpositive gaps unresolved. Preserve negative recovery
   and values above 100%. Always show all three raw metrics.
4. **Operating points.** Use the [pilot scorer](../../src/hlt_classification/run3_pilot/reporting.py).
   Rank the signal-minus-QCD logit difference, take the descending signal
   score at rank `ceil(efficiency × N_signal)` and include ties. Rejection
   is QCD total divided by QCD passing. Zero passing is censored.
5. **Uncertainty.** For comparisons carried forward, bootstrap the same
   validation identities jointly across models within each class, recomputing
   thresholds and recovery each time. Report the 16th–84th percentiles,
   the unresolved fraction and the anchor gap. Flag unstable ratios. Physical
   event independence is unverified. Quote training-seed variation separately.

### Seed options

Use the 60 fits to screen hypotheses. Carry forward the best macro AUC
candidate and a distinct heavy-flavor candidate selected by mean X_bb and
X_cc log R50 gain over R00, with both rejections measured. Report all five
classes. Repeat R00, the shortlisted students, their constituent comparisons
and the relevant controls at two new paired student seeds. For K distinct
students including R00 and the controls, budget 2 × K additional fits.
These repeats are outside the 60.

Keep teacher banks and anchors fixed to isolate student-seed variation.
Repeated comparisons on one validation set can favor lucky winners. Treat
the initial ranking as exploratory. Teacher-seed replication and final-test
evaluation would each require a separate design.

## 6. Hydra transfer and resource plan

The portable bundle is already local at `artifacts/run3_scouting_pilot_v1/bundle`.
It contains 32 TRAIN shards, 11 validation shards and one manifest, totaling
5,602,404,705 bytes. The pinned manifest content hash is
`0b46575fe616b8e4799a800f5dba03969dca41b0618d21f3b1ccb402af85b934`.
Stage this bundle once in an isolated Run 3 directory. Verify every size and
SHA-256 with [staged_manifest](../../src/hlt_classification/run3_pilot/transfer.py).
The current uploader targets Oscar. A Hydra destination still needs implementing.

### Working within about 30 GiB of free HOME space

Treat 30 GiB as a planning assumption. Verify actual available quota and
concurrent commitments before staging. The [existing Hydra workspace](../LUKA_HYDRA_WORKSPACE_HANDOFF.md)
and its Run 2 data are separate. This plan assumes no space recovered by
deletion and has no cleanup step for other campaigns.

| Item | Approximate size | Proposed location and lifetime |
|---|---:|---|
| Compressed 600k TRAIN and 100k validation bundle | 5.22 GiB | One shared copy in HOME |
| OFFLINE, CONCAT and DE050 targets | 1.02 GiB together | Persist three verified pilot-format files including embeddings, logits, identities and labels. Each feeds 45 students. |
| **Known shared subtotal** | **6.24 GiB** | Excludes outputs and working space |
| T02 and T06 embedding values | 0.29 GiB each | Optional shared caches if timed rebuilds warrant them and quota allows |
| Q07 embedding values | 1.72 GiB | Rebuild in host RAM at the start of each of its three student jobs |
| Other specialized targets | Measure per producer | Rebuild as needed. Prioritize FROZEN for optional caching because several students use it. |
| Dense Scouting and Offline views | 7.26 and 10.24 GiB | Stage required views in allocated RAM or qualified temporary node storage |
| Dense CONCAT and DE050 views | 14.48 and 7.26 GiB | Build only for their producers, then release temporary copies |

The [pilot layouts](../../src/hlt_classification/run3_pilot/population.py)
would use approximately 44.5 GiB for the compressed bundle plus all four
dense views alone. Avoid keeping those dense views together in HOME.
One 128-coordinate FP32 target over 600,000 unique jets occupies 293 MiB.
Q07 has six such vectors. These value-only estimates exclude metadata.

With 30 GiB free, about 23.76 GiB remains after the known subtotal.
Actual peak storage still needs measurement. Reserve space for selected
checkpoints, validation predictions, durable restart states, recipe metadata,
logs, temporary publication and concurrent jobs before spending any remainder
on optional caches. If space is tight, limit simultaneous writers and
optional caching while preserving the scientific inputs and results.

### Avoid repeated teacher work

1. Retain each selected teacher, source and parent hashes, ordered identities,
   normalization moments, sample checks and expected shard hashes. Authenticate
   a full initial export before allowing regeneration. Adapt the existing
   [Hydra bank recipe](../../src/hlt_classification/luka_target_diversity_600k_hydra/bank_recipes.py)
   to Run 3 with new artifact identities.
2. Load the three shared targets once per student job. For a missing optional
   target, run the frozen teacher in evaluation mode over the 600,000 unique
   TRAIN rows once at job start. Reuse the canonical export order and batch
   size. Validate regenerated values and metadata against the original hashes
   before student initialization or RNG restoration. Release the teacher.
3. Index the targets from host RAM for all 15 epochs, including repeated
   draws. Export no private per-student copy to HOME. Independent jobs and
   restarts must budget a fresh rebuild when a shared file is unavailable.
4. Measure input preparation, teacher inference, verification and shared-file
   read times separately in qualification. Rank optional caches by total
   expected seconds saved across consumers per GiB. Include tree construction
   for T02. Measure peak RAM with targets and student data resident together.
   Compare projected walltime with and without caching before fixing the
   storage policy. No speedup or fit within quota has been measured yet.

### Before implementation can be released

- Give this study separate versioned recipes, roots and provenance. Bind
  the exact source, environment, population, draw order, view and parent
  hashes. Validate identities and labels before every target join, then
  publish immutable artifacts atomically. Keep technical fixtures separate.
- Freeze field masks, transforms, histogram edges, decoder costs, branch
  widths, matching acceptance and all coefficient schedules. Unit-test
  empty collections, shared slot alignment, disabled corrections, repeated
  draws, absence of privileged inputs at inference and epoch-boundary restart.
- Qualify four cards on one node with 32 draws per GPU, 16 on the last step.
  Verify global reductions, normalization, padding, trimming, negative draws
  and worker RNG state. Check known-value transfers and gradients on all
  cards using the [Hydra transport lessons](LUKA_TARGET_DIVERSITY_600K_HYDRA_IMPLEMENTATION_PLAN.md).
  Measure peak VRAM per GPU, host RAM, disk and elapsed time, particularly
  for CONCAT, T02, T06, Q07, MULTI and the reconstruction combinations.
  Keep existing site workspaces separate.
- Before submission, review the exact pushed source and complete dry run,
  satisfy repository testing and installed-Weaver parity requirements, run
  real production-worker miniatures including Hydra, and obtain explicit
  campaign authorization. Invalid inputs or broken lineage stop execution.
  Weak targets and weak classification results remain scientific results.

**Next step.** Measure available Hydra space, then implement a versioned
Run 3 registry and qualify the balanced five-fit chain plus COMMON, FROZEN,
T02 and their R14, T02_W10 and M01 students. This exercises the first
combined comparison before adding the larger decoders.
