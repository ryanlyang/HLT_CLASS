# Hydra 600k target-diversity campaign: full implementation plan

Status: scientific design v1.7, 2026-12-14 (host-RAM allocation revision; registry unchanged). Four-Pascal execution is being implemented;
scientific execution and real Hydra qualification remain outstanding.
Runtime-contract correction on2026-12-12: ENVIRONMENT/v2 and a data-free import
preflight replace import-dependent package discovery. The scientific registry,
architectures, inputs, weights, draw clock and readout policy are unchanged.
The user subsequently requested four GTX1080Ti GPUs per fit. Execution profile
v2 below supersedes the single-A6000 profile for all122 fresh fits. The physical
normalization/padding/RNG policy is explicitly revised; single-GPU trajectory
equivalence is not claimed. Existing failed qualification roots remain historical.
Transport correction on2026-12-12: job360805 failed the first synthetic forward
before particle preparation. Profile TD600K_FOUR_PASCAL_EXECUTION/v2 and
ENVIRONMENT/v3 now pin NCCL_P2P_DISABLE=1, exact known-byte GPU checks and
host-staged inter-GPU output/gradient copies. Historical Hydra evidence found
corruption with default peer transport; this is a concrete missing setting,
not proof of job360805's root cause. Fresh four-device acceptance remains required.
Execution repair on 2026-12-13: operator job361115 passed synthetic mechanics
and prepared full inputs in63523.2s, then failed OFFLINE restart device placement
and CONCAT GPU memory. Profile TD600K_FOUR_PASCAL_EXECUTION/v3 preserves the
registered batches/BN/support and uses blocking, layout-preserving CPU storage
for tensors saved by each CONCAT replica's training forward. Nonpersistent trimmer
buffers restore in place on their original device. Native three-update exact
storage parity and synthetic full/tail/restart/support probes precede costly
particle preparation; a separate mechanics-only command runs those checks
without jet reads or campaign release. These repairs still require real CUDA
evidence; neither small-run AUC nor a synthetic pass is scientific acceptance.
Operator job362009 subsequently passed bounded HLT/OFFLINE/CONCAT support probes
and was killed during FUSION. Its signal9 cause remains unresolved. New
TD600K_MECHANICS_MEMORY/v1 observations and independently durable probe receipts
support FUSION-only diagnosis without changing execution profilev3, model,
precision, batch/support or allocation. A targeted pass cannot replace full
qualification, whose early mechanics worker explicitly selects all probes.
See the [current implementation evidence](../LUKA_TARGET_DIVERSITY_600K_HYDRA_VALIDATION.md)
and [versioned contracts](../contracts/LUKA_TARGET_DIVERSITY_600K_HYDRA.md).
Short name: TD600K. This document specifies the agreed scientific campaign:
**122 scientific fits, comprising 24 teacher/reference fits and 98 HLT fits**.
It is an implementation specification, not evidence of trained models, remote
qualification, measured resources, accepted Slurm jobs, or final-test access.

The user requested this document after agreeing to both target families, their
registered combinations, two student seeds, and a **total new-target coefficient
of 10**. The selected lower-strength comparisons use 5. Earlier conversational
coefficients 2.5/5 are superseded here; the original Multi3 embedding budget
remains 10 and its contrastive coefficient remains 0.3.

## 1. Purpose, authority, and permitted claims

Improve a native HLT Particle Transformer by giving its encoder useful
training-time targets from richer paired jets. Family 1 supplies embeddings
from different offline representations and architectures. Family 2 supplies
class-specific offline evidence vectors. Every exported student consumes
authenticated HLT features, four-vectors, and masks only.

Read the [research premise](../HLT_OFFLINE_RESEARCH_PREMISE.md),
[distillation handoff](../LUKA_DISTILLATION_RESEARCH_HANDOFF.md),
[experiment ledger](../LUKA_DISTILLATION_EXPERIMENT_LEDGER.md), and
[reconstruction handoff](../LUKA_RECONSTRUCTION_RESEARCH_HANDOFF.md) for motivation.
Reconstruction is parked: this campaign contains no student particle-set
reconstruction, decoder assignment, D20 continuation, or reconstruction-gradient
intervention.

The original natural FullStat Multi3+C result motivates this campaign. Its
eleven-class population, original COARSE_U100 teacher, natural sampling,
historical anchors, and reported recovery percentages are not this experiment.
This is a fresh six-class, balanced-draw 600k analogue.

The scientific question is whether the new targets improve native HLT
classification beyond matched Multi3+C, and whether combinations improve
transfer at a fixed additional coefficient. Better teacher AUC, smaller target
error, or a larger nominal target count is not itself success. Useful offline
transfer and effects on optimization can coexist; neither mechanism is assumed.

This plan governs only new TD600K artifacts. Existing immutable campaign specs,
contracts, outcomes, active jobs, and source-bound executions remain unchanged.
Follow the repository authority order and [experiment contract](../EXPERIMENT_CONTRACT.md).

### 1.1 Explicit reconciliation with earlier documents

| Earlier rule or recipe | TD600K decision |
| --- | --- |
| Generic initial ten-class JetClass data contract and 128-particle cap | Use the versioned Luka six-class FullSim population and complete constituent support described below; do not apply the generic cap or synthetic HLT-v3 kernel |
| Generic CE-selected baseline | Select RAW checkpoints by six-class macro OVR AUC, then CE, macro log R50, earliest update |
| Generic combined-signal score 1-P(QCD) | Use the Luka class-versus-QCD score separately for each hadronic signal |
| Original 600k reconstruction campaign primary EMA05 | RAW is primary for this new campaign; EMA05 is a separate student/reference companion |
| Original 600k U100 incoming and outgoing EMA05 targets | Fit a new U100 with RAW OFFLINE supervision and export RAW-selected targets; old EMA-target models are not equivalent |
| Original FullStat COARSE_U100 | Use the newly declared single-predecessor 600k U100 hybrid teacher |
| Conversational additional budget 5, weaker 2.5 | Main additional budget 10, selected weaker budget 5 |
| T12 described alongside twelve representations | T12 aliases the OFFLINE_s10 bank; it is not a thirteenth/fresh Family 1 teacher |
| Q09/Q10 described alongside ten target strategies | Both consume Q01's bank; only Q01-Q08 are teacher fits |
| Two student seeds | All teacher configurations use one seed-10 realization, shared by students at seeds 10/11; OFFLINE_s11 is a recovery reference only |

These are declared new-campaign semantics, not edits to historical identities.
All reusable lineage, atomic publication, source authentication, HLT-only
preprocessing, fail-closed input rules, and final-test isolation remain required.

## 2. Decisions fixed before implementation

1. Keep the deployed HLT architecture unchanged for every scientific student.
2. Use the exact authenticated 600k/150k membership and native paired views.
3. Train all scientific fits for twenty complete epochs; no quality gates.
4. Use two student seeds, 10 and 11, with paired starts and draw streams.
5. Freeze one bank per teacher realization and share it between student seeds.
6. Keep the original Multi3+C loss present in all T, Q, and combination students.
7. Use total additional target coefficient 10; lower comparisons use 5.
8. Average targets hierarchically: coordinates, slots, classes, teacher families,
   then jets as specified. Six vectors never silently become weight 60.
9. Export every teacher bank from its own RAW AUC-selected checkpoint.
10. Keep all source embeddings in their own coordinate spaces; mix losses, not
    independently trained embedding axes.
11. Declare all combinations now. No validation-selected mixture or automatic
    removal of a disappointing teacher is part of this registry.
12. Use four GTX1080Ti GPUs per fit with global batch128 and FP32. The full
    four-replica profile requires new measured qualification before admission.
13. Submit whole-fit jobs, with exact resume capability. Five-epoch science
    segments are not the initial execution design.
14. Reuse physical preparation and target banks through authenticated interfaces.
    Do not copy old orchestration wholesale or import Fresh_check at runtime.
15. Keep raw particles read-only and preserve all unrelated user work.

Suggested architectural choices in Sections 8-10 are the TD600K defaults. They
define campaign adaptations, not a claim to reproduce a paper's published
benchmark architecture and training recipe exactly. Any required scientific
change must update the design/recipe version before affected science runs.

## 3. Scientific registry and exact counts

### 3.1 Teacher/reference fits: 24

| Fit IDs | Count | Purpose / outgoing bank |
| --- | ---: | --- |
| teacher_OFFLINE_s10 | 1 | Native six-class offline ParT; contrastive keys, global embedding, and U100 logits |
| teacher_OFFLINE_s11 | 1 | Same architecture/recipe, independent reference seed; recovery denominator only |
| teacher_U100_s10 | 1 | Hybrid-view teacher; U embedding |
| teacher_CONCAT_s10 | 1 | HLT+OFFLINE multiset teacher; C embedding |
| teacher_FUSION_s10 | 1 | Two-stream teacher; F embedding |
| teacher_T01_s10 through teacher_T11_s10 | 11 | Eleven new Family 1 teachers |
| teacher_Q01_s10 through teacher_Q08_s10 | 8 | Eight new class-query teachers |
| Total | 24 | T12 and Q09/Q10 add no teacher fits |

OFFLINE_s11 needs no outgoing training bank. It must retain RAW and EMA05
reference predictions/checkpoints. OFFLINE_s10 is both a teacher and the
seed-10 reference. Those roles are explicit and not separate fits.

### 3.2 HLT configurations: 49, each at seeds 10 and 11

| Family | Configurations | HLT fits |
| --- | ---: | ---: |
| B00-B07 baselines/controls | 8 | 16 |
| T01-T12 at W10 | 12 | 24 |
| T02,T04,T06,T09 at W05 | 4 | 8 |
| Q01-Q10 at W10 | 10 | 20 |
| Q01,Q03,Q05,Q07 at W05 | 4 | 8 |
| F1-C01 through F1-C08 | 8 | 16 |
| X-C01 through X-C03 | 3 | 6 |
| Total | 49 | 98 |

There are exactly 122 scientific fits. Preparation, bank publication, CPU
reports, setup/profile jobs, disposable miniatures, readouts, task retries,
and export-only recovery are not additional scientific fits or seeds.

Canonical student IDs are B00_s10, T02_W10_s11, Q03_W05_s10,
F1-C06_s11, etc. Each configuration expands over exactly [10,11].
Main coefficients and mixture fractions must be stored as rational numerator/
denominator pairs, not rounded decimal strings.

### 3.3 Baselines and controls

Let E_U, E_C, E_F denote the three independently normalized embedding losses,
C_O the frozen pure-OFFLINE contrastive task, and r the ramp in Section 6.

| ID | Exact student objective |
| --- | --- |
| B00 | CE only; M0HLT anchor |
| B01 | CE + 5 E_U; W5 reference |
| B02 | CE + (10/3)(E_U+E_C+E_F); Multi3 without contrastive |
| B03 | L_base = CE + (10/3)(E_U+E_C+E_F) + 0.3 r C_O |
| B04 | L_base + (5 r/3)(E_U+E_C+E_F); extra-existing-weight control |
| B05 | L_base + (10 r/3)(E_U+E_C+E_F); extra-existing-weight control |
| B06 | L_base + 10 r times mean of six pooled-head losses to copies of OFFLINE_s10's global embedding |
| B07 | L_base + 10 r times mean of six auxiliary-query-head losses to copies of that same global embedding |

At plateau B04 has existing embedding coefficient 15; B05 has 20.
B04/B05 strengthen the SAME original predictors, not additional predictors.
B06 uses the same six-head geometry and initial tensors as Q01_W10.
B07 uses the same auxiliary student query geometry and initial tensors as
Q10_W10. Each duplicate head has independent parameters. There is no class-
dependent target value in B06/B07.

B00 loads no offline target payload. B01 loads only U100. B02 loads U/C/F but
does not load contrastive keys. B03-B07 have only their declared capabilities.

### 3.4 Family 1 individual-target students

| ID | Target source | Exported summaries | Main budget | Extra lower-budget row |
| --- | --- | --- | ---: | ---: |
| T01 | Three-coordinate full Lund tree | whole_tree[128] | 10 | none |
| T02 | Five-coordinate full Lund tree | whole_tree[128] | 10 | 5 |
| T03 | Five-coordinate primary-branch graph | primary[128] | 10 | none |
| T04 | Five-coordinate tree transformer | whole_tree[128] | 10 | 5 |
| T05 | Full-tree graph with two readouts | global[128], primary[128] | 10 total | none |
| T06 | Dynamic-neighborhood ParticleNet | global[128] | 10 | 5 |
| T07 | Fixed-geometric-neighborhood ParticleNet | global[128] | 10 | none |
| T08 | Two-scale ParticleNet | small_scale[128], large_scale[128] | 10 total | none |
| T09 | Particle Flow Network | global[128] | 10 | 5 |
| T10 | Energy Flow Network | energy_flow[128] | 10 | none |
| T11 | LorentzNet-style invariant readout | global[128] | 10 | none |
| T12 | Existing new OFFLINE_s10 ParT | global[128] | 10 | none |

For T05/T08, E_T = (E_summary0 + E_summary1)/2. Each summary therefore
receives coefficient 5 at the main setting. They do not receive 10 each.
Every row optimizes L_base + W r E_T.

T12 is scientifically informative: OFFLINE supplies contrastive keys to B03,
but is not one of B03's three coordinate-regression targets.

### 3.5 Family 2 class-specific-target students

Class order is fixed: QCD, X_bb, X_cc, X_ss, X_qq, X_gg.

| ID | Teacher / student strategy | Bank layout | Main budget | Extra lower-budget row |
| --- | --- | --- | ---: | ---: |
| Q01 | Independent class queries, teacher multiclass CE | 6 x 1 x 128 | 10 | 5 |
| Q02 | Compact class vectors | 6 x 1 x 64 | 10 | none |
| Q03 | Two query slots per class | 6 x 2 x 64 | 10 total | 5 |
| Q04 | Four query slots per class | 6 x 4 x 32 | 10 total | none |
| Q05 | Shared global query plus class queries | global128 + 6 x 1 x 128 | 10 total | 5 |
| Q06 | One-versus-rest teacher objective | 6 x 1 x 128 | 10 total | none |
| Q07 | Multiclass plus signal/QCD teacher objective | 6 x 1 x 128 | 10 total | 5 |
| Q08 | Communicating teacher class queries | 6 x 1 x 128 | 10 total | none |
| Q09 | Q01 targets; supervise true-class and QCD only | reuse Q01 | 10 total | none |
| Q10 | Q01 targets; student auxiliary queries read particle tokens | reuse Q01 | 10 total | none |

Each row optimizes L_base + W r A_Q. Exact reductions and teacher objectives
are in Section 10. Q09/Q10 do not retrain Q01 or create a new scientific bank.

### 3.6 Predeclared mixtures at total budget 10

| ID | Constituent target families | Per-family rational coefficients |
| --- | --- | --- |
| F1-C01 | T02, T06 | 5, 5 |
| F1-C02 | T02, T04 | 5, 5 |
| F1-C03 | T02, T09 | 5, 5 |
| F1-C04 | T02, T10 | 5, 5 |
| F1-C05 | T06, T10 | 5, 5 |
| F1-C06 | T02, T06, T10 | 10/3, 10/3, 10/3 |
| F1-C07 | T02, T06, T11 | 10/3, 10/3, 10/3 |
| F1-C08 | T02, T06, T09, T10, T11 | 2, 2, 2, 2, 2 |
| X-C01 | T02, Q01 | 5, 5 |
| X-C02 | T06, Q01 | 5, 5 |
| X-C03 | T02, T06, Q01 | 10/3, 10/3, 10/3 |

A mixture uses L_base + r sum_j alpha_j A_j, with sum alpha_j = 10.
A_Q01 is already averaged over six classes: in X-C01 each class-vector loss
therefore has coefficient 5/6, not 5. All eleven combinations run at both
student seeds regardless of individual-target performance. No best-of-family
selection changes these constituents.

## 4. Authenticated population, views, and capabilities

The dataset is Luka paired FullSim
luka_qcdrun2com_higgs2p_sb_v1: QCD
output_20261028_fullsim_fullstat_qcdrun2com and signal
output_20261111_fullsim_fullstat_higgs2p_sb.
This is paired simulation, not collision-data HLT and not fixed_hlt_v3.

Reuse the exact membership defined by the
[600k population contract](../contracts/LUKA_BALANCED_RECONSTRUCTION_HYDRA.md):

~~~
parent population:
5092ce94a5e32fac10bdbd5b91b1becddc3fe9123affc41a93a0b312db2ea616
selected 600k/150k population:
21175a03adc3d847e62d84a447b04525fc813207685a37d0b0dcb630acafd1f1
classes: [QCD, X_bb, X_cc, X_ss, X_qq, X_gg]
labels:  [0,   1,    2,    3,    4,    5]
offline jet pT: [600,2600) GeV
TRAIN: 600000 distinct eligible rows
validation: 150000 distinct rows, natural frequencies
TRAIN class counts: [427186,35806,34645,33939,33774,34650]
bins: twenty 100-GeV bins; 120 class/pT cells
subset selection seed: 2026111901
~~~

Replay the original subset selection domain and original ordered identities.
Do not run the same-looking sampler under a new prefix and silently obtain
another population. New POPULATION_BINDING records parent artifact hashes
and exact ordered-array hashes; its own content hash is necessarily new.

TRAIN sampling is uniform cell, then uniform row within cell, with replacement,
600000 draws/epoch. These are exposures, not 600000 unique rows per epoch.
Preserve the donor PCG64/SeedSequence draw ordering. Validation is never
resampled, loss weighted, or rebalanced. Raw label 206 stays quarantined.

Reduced-out rows keep their original roles. The in-range 822313 and outside-
range 610553 test rows remain sealed; these historical counts locate protected
roles and must be replayed from manifests rather than taken as current files.
No new outside-validation evaluation, unused-role access, or test API is
introduced. Event-level independence is unverified unless authenticated event
groups become available; a jet identity is not an event-independence proof.

### 4.1 Native and privileged inputs

- D000: exact native HLT particles, independent HLT axes, features, vectors, mask.
- OFFLINE: complete native offline particles, independent offline frontend.
- U100: the existing matched-offline-field hybrid on HLT particle support,
  generated from authenticated physical views and original assignment semantics.
- CONCAT: full multiset union of HLT and offline measurements, with duplicates
  retained, common conversion/source-blind ordering, one frontend on the union.
- FUSION: native HLT primary stream plus native offline context stream.

Source identities, labels, construction indices, matching indices, file/entry
coordinates, and offline jet axes do not enter the deployed HLT input.
No genuine particle truth correspondence is assumed. Construction metadata may
authenticate training targets but never becomes a learned student feature.

The raw stored Luka schema is not the generic fourteen-channel JetClass tensor.
Use the validated Luka source conventions to convert stored momentum and
tracking units, PID/charge applicability, zero-error and invalid-track states.
Do not infer units, truth ancestry, secondary vertices, or validity from zeros.
The native seventeen-feature transform is reused byte-for-byte.

All true constituents are retained. Native padding uses each batch's actual
maximum and minimum support 16. Weaver trim is disabled. No 128-particle
truncation, top-pT crop, fixed 298-token cap, or count-based row omission.

### 4.2 Role capability table

| Operation | Allowed inputs |
| --- | --- |
| Teacher training | Its declared TRAIN view and TRAIN labels |
| Teacher checkpoint selection | Same teacher's declared validation view and labels, class-score evaluation only |
| Teacher target publication | Selected RAW checkpoint, selected TRAIN rows only |
| Target normalization / graph feature moments | Selected TRAIN rows only |
| Student optimization | HLT TRAIN inputs, labels, and identity-joined declared TRAIN banks |
| Student selection | HLT validation inputs and labels only |
| BN calibration | Fixed HLT TRAIN draws for students; OFFLINE TRAIN draws for reference companions |
| Contrastive negatives/mining | Authenticated pure-OFFLINE TRAIN bank only |
| Representation diagnostics | Frozen TRAIN probes and saved allowed validation class predictions |
| Final test / unused roles | Inaccessible in this campaign |

Do not export validation embedding targets in v1. Teacher validation inputs
serve teacher selection, never student supervision. Technical miniatures
have separate identities and cannot publish scientific artifacts.

## 5. Student architecture and prediction surfaces

Every deployed model is the installed-Weaver six-output native ParT:
17 particle features; standard four pair features; embedding [128,512,128];
pair embedding [64,64,64]; eight particle blocks; two class-attention blocks;
eight attention heads; GELU; trim=False; native 128-dimensional final vector h.
Keep native dropout and normalization settings from the pinned factory.
No input-channel addition, classifier expansion, retained prediction head,
tree computation, ensemble, or extra native class query is deployed.

Default target predictors are independent:
Linear(128,128) -> GELU -> Linear(128,d), where d is that target slot's width.
There is no predictor dropout, student-side target standardization, or
additional loss calibration coefficient. CE acts on the native classifier;
auxiliary predictions are never concatenated into its input.

One predictor exists for each exported summary/class/slot. Q03/Q04 use separate
slot predictors. Mixtures reuse the same primitive teacher/summary definitions.
Multiple slots are fixed semantic positions in a trained teacher, not an
unordered set to rematch. There is no Hungarian assignment or slot-permutation
minimization in the student's embedding loss.

Q10/B07 read final HLT particle-block-8 tokens through training-only queries
and cloned pooling weights as specified in Section 10. The native HLT encoder
runs once. Those branches do not change the exported model.

Installation parity must prove that stripped checkpoints strictly load into the
native six-class factory and reproduce the training wrapper's native predictions.
Inference must succeed with every teacher/bank path unavailable.

## 6. Objectives, normalization, clocks, and optimization

### 6.1 Loss reductions and weights

For slot b of teacher j:
z_jb = (raw_embedding_jb - TRAIN_mean_jb) / max(TRAIN_std_jb,0.001).

Moments are population moments accumulated in FP64 over each of the 600000
unique selected TRAIN jets exactly once. They are not weighted by draw
frequency, class balance, pT cell, or the true class of a class-specific slot.
Every slot's statistics include all TRAIN jets.

E_jb(i) = mean over its d coordinates of SmoothL1_beta1(pred_jb(h_i), z_jb(i)).
The batch loss is mean over jets. Targets and statistics are detached.

A single-summary family uses E_j0. A two-summary family uses (E_j0+E_j1)/2.
For a standard class family:
A_Q(i) = (1/6) sum_c [(1/M) sum_m E_cm(i)].

Thus Q03 gives each vector coefficient 10/12 and Q04 gives 10/24 at plateau.
Q05 uses 0.5 E_global + 0.5 A_classes.
Q09 uses the mean over the unique active classes {true_class, QCD}.
For a true QCD row that set has one member; otherwise it has two.

The base objective is:
L_base = CE + (10/3)(E_U+E_C+E_F) + 0.3 r(t) C_O.
Individual candidates add W r(t) A, W in {10,5} only as registered.
Mixtures add r(t) sum alpha_j A_j.

No student logit KD, frozen-readout CE, subclass loss, reconstruction loss,
gradient projection, adaptive coefficient controller, or extra contrastive
teacher is included.

Weight 10 is a nominal group budget, not proof of equal encoder gradient or
information content. Keep loss units and denominators explicit and report them.

### 6.2 Exact draw clock

Each epoch has 4688 updates: 4687 full batches of 128 and one batch of 64.
There are 93760 optimizer updates in a completed fit and 12000000 total draws.

At a step endpoint, t = completed_scientific_draws / 600000, including that
step's actual batch size. All LR, ramp and EMA clocks use this same t.
r(t) = min(1,t/3); the first step has a small positive coefficient.
No three-epoch delay is introduced.

LR(t), in (0,20]:
- t <= 2: 3e-4 * t / 2;
- t > 2: 1.5e-5 + 0.5*(3e-4-1.5e-5)*(1+cos(pi*(t-2)/18)).

Use AdamW, betas (0.9,0.999), epsilon 1e-8, weight decay 0.01.
Honor the native no-weight-decay set, including the native class token.
New query vectors are also no-weight-decay. All other new trainable parameters,
including biases and normalization affine parameters, receive 0.01 decay.
Materialize the exact named parameter groups and hash them; do not introduce
optimizer-dependent undocumented defaults.

Global physical batch 128, no accumulation, FP32 model/heads/losses,
TF32 disabled for matmul and cuDNN, no AMP or hidden mixed precision.
No LR scaling, clipping, optimizer reset, per-architecture patience, or
validation-driven changes. All teachers use this twenty-epoch schedule too;
their source papers' schedules are not silently imported.

### 6.3 Frozen normalization and degenerate targets

The v1 persistent layout stores normalized FP32 targets, per-slot FP64 moments,
and raw/normalized FP32 witnesses from sixteen full canonical TRAIN batches
of 128 rows. Select their starting indices by lowest SHA256 ranks of compact
JSON [TD600K_BANK_WITNESS/v1,start_index], excluding the final partial batch.
This gives2048 rows while preserving export batch context without thousands
of extra batched re-forwards. Raw full-bank values are staged
temporarily for moment fitting/normalization, then retired only through the
target builder's own verified staging receipt. They are not retained twice.
Re-export witnesses directly from the pinned checkpoint in the same original
batch context. Inverting normalized FP32 values is not a bitwise reconstruction
of original raw floats and must not be advertised as such.

Near-constant or redundant finite coordinates are scientific observations.
Apply the fixed std floor and report counts; do not reject a teacher or drop
coordinates based on target quality. Nonfinite required values or malformed
shapes fail closed.

### 6.4 Seeds and canonical initialization

Student seed indices are 10/11. Preserve the established seed formulas for:
native = 2026111911 + 1000003*s;
native_dropout = 2026111917 + 1000003*s;
sampler = 2026111921 + 1000003*s.
Bind actual initial state hashes and first-draw hashes; equal seed names alone
do not establish equal starts.

Canonical tensor-copy groups override architecture-ID RNG differences:
all Q teachers copy the same untrained native seed-10 particle/pooling state;
T01/T02/T03/T05 copy compatible trunk/readout tensors from a canonical
untrained T02 state, excluding incompatible input/output shapes;
T06/T07 copy the same complete untrained T06 state.
Record explicit key mappings and post-copy hashes. T08's two branches have
independent initialization. Never copy a trained teacher merely to obtain
these paired starts.

Use isolated construction RNGs for U/C/F predictors, matching head, all new
heads and queries. Base head tensors must match between B02/B03 and every
candidate at the same student seed. B06 and Q01, and B07 and Q10, must have
identical corresponding auxiliary starting tensors.

Define the auxiliary seed function as int.from_bytes(digest[:4], 'little'),
where digest is SHA256 of the UTF-8 compact canonical JSON array
[campaign_prefix,student_seed,head_geometry,semantic_slot,domain].
It excludes coefficient, task ID, readout, combination membership and wall
time. Materialize the full seed table in INITIALIZATION.

For Family 1 use semantic summary roles global, primary, small_scale,
large_scale; whole_tree and energy_flow map to global for initialization only.
A standalone target's predictor must match its copy in a mixture.
Same-width single-summary heads share the same global-slot initialization
across teacher identities. Mixture copies are distinct parameter objects even
when their starting tensors coincide. Class-head slot keys are [class,slot,d],
shared by Q01 and B06. Query-head keys are shared by Q10 and B07.
Native training RNG must not advance merely because more auxiliary modules
are constructed or evaluated. Auxiliary predictors have no dropout; Q10/B07
auxiliary pools use dropout zero. Teacher dropout uses its own fit RNG.

Teacher configurations use seed index 10. Architecture-specific teacher
initialization/dropout seeds use that same function with teacher role and
architecture ID in the geometry field. OFFLINE_s10/s11 and native HLT anchors
use the corresponding native seed formula; FUSION's context seed offset is
200000. Do not use student-seed-specific banks: both student seeds consume
the same teacher checkpoints and normalized target bytes.

## 7. Fresh foundation teachers

### 7.1 OFFLINE_s10 and OFFLINE_s11

Use the native six-output ParT and complete pure-OFFLINE view, CE coefficient 1.
OFFLINE_s10 publishes its selected RAW embedding and temperature-2 raw-logit
supervision for U100. It supplies the sole contrastive key bank and aliases T12.
OFFLINE_s11 supplies only recovery references.

Retain RAW and EMA05 predictions/checkpoints for both references. A teacher
bank selected from EMA05 is not acceptable for this campaign's RAW-target role.

### 7.2 U100_s10

Reproduce the existing U100 hybrid view definition on the selected HLT support,
with its authenticated source assignments. Use a fresh native six-output ParT:
0.25 CE + 0.75 * T^2 KL(q_OFFLINE_RAW(T) || p_U100(T)), T=2.
KL is class-summed, jet-mean, with T^2 applied exactly once.
Export the selected RAW native preclassifier 128-vector, not predicted vectors
or teacher probabilities masquerading as embeddings.

This U100 is not original FullStat COARSE_U100, hybrid UE100, or an incoming-
EMA legacy 600k teacher. Its contract must name the exact view and RAW parent.

### 7.3 CONCAT_s10

Use the complete HLT/offline particle multiset, retaining both measurements,
without particle matching, deduplication, source tags, source-specific scales
or positional IDs. Apply the shared physical conversion and frontend once
after source-blind canonical ordering. Natural feature differences can still
reveal origin statistically; no stronger source-independence claim is made.

Use native ParT, CE1, full union support and a selected RAW 128-vector.

### 7.4 FUSION_s10

Use the existing asymmetric two-stream ParT: HLT queries attend to offline
context after blocks 2,4,6,8 with the existing geometry, masks, gates and
zero-initialized residual projections. Both streams train from scratch with
CE1. Export its final enriched HLT-stream 128-vector, which still required
offline inputs to produce.

Preserve exact full-pair populations. Synchronous host offload or exact
activation checkpointing requires parity of logits, gradients, BN buffers,
RNG and AdamW updates; no token crop or smaller global batch may repair memory.
Scientific bank and readout policies are new TD600K policies even when donor
model code is reused.

## 8. Family 1: physical representations and teacher architectures

All new teachers in this section consume pure OFFLINE inputs. Their feature
restrictions are part of their registered architecture/input identity.
Every target is on the teacher's classification path, immediately before
its final linear class readout or as a declared component of a concatenated
readout. An untrained/disconnected projection cannot become a target.

### 8.1 Shared physical conventions and deterministic full tree

Use GeV four-vectors after source validation. Compute physical invariant mass
with m2 = E^2-px^2-py^2-pz^2 and reject negative m2 beyond
1e-6*max(E^2,|p|^2,1 GeV^2); clamp only tolerated roundoff to zero.
Reject negative energy and nonfinite physical quantities.

Build one exclusive Cambridge/Aachen tree using all supplied constituents,
E-scheme four-vector addition, rapidity-azimuth squared distance, and no beam
removal or kT/soft-drop cut. Continue until one root remains. Include zero-pT
leaves; their features use fixed finite conventions. Do not silently inherit
the older summary helper's zero-pT filtering.

For finite rapidity use 0.5*log(max(E+pz,1e-12 GeV)/
max(E-pz,1e-12 GeV)); phi=atan2(py,px), with atan2(0,0)=0.
Wrapped phi differences use atan2(sin(delta_phi),cos(delta_phi)).
Tie merges by lexicographic physical four-vector multiset keys, never labels,
row identities or source indices. Exact duplicate four-vectors are symmetric;
keep their multiplicity. Numeric reductions use a frozen canonical ordering.

At each splitting order children a,b by decreasing pT, then their physical keys.
Define:
Delta = hypot(y_b-y_a, wrap(phi_b-phi_a));
kT = pT_b * Delta;
z = pT_b/(pT_a+pT_b), or zero when that sum is zero;
m = invariant mass of a+b;
psi = atan2(y_b-y_a,wrap(phi_b-phi_a)), with zero for zero separation.

Three node inputs are ln(max(kT/GeV,1e-8)),
ln(max(Delta,1e-8)), ln(max(z,1e-8)).
The five-input variant adds ln(max(m/GeV,1e-8)) and psi/pi.
These floors and angular convention are registered campaign adaptations.

Nodes represent internal splits, with bidirectional parent/child edges between
split nodes. No leaf padding is mistaken for a split. For one-constituent
jets use a masked split stub and a learned empty-split readout; do not drop
the jet. A zero-constituent offline source is invalid under the Luka source
contract and must not be invented by preparation.

Primary branch follows the larger-pT child at every splitting. T03 retains
only those split nodes; T05 marks them for a second readout while retaining
the full graph. The source tree always accounts for all original particles.

Fit node-feature mean/std on valid TRAIN splits only, FP64 population moments,
std floor 0.001. Freeze and reuse on validation. This node normalization is
different from equal-jet target-vector normalization.
Use these common full-tree TRAIN moments before selecting T03's primary chain;
T03 does not fit a second feature transform. If an entire typed population has
no valid split nodes, record count zero, zero mean and scale 0.001, preserving
the learned-empty-readout scientific case.

A hand-computed slow FP64 clustering implementation is the authority for ties
and edge cases. Any FastJet/heap/vectorized backend must match its tree and
features, including wrap boundaries, degenerate splits, permutations and
zero-pT leaves. Backend disagreement is technical failure, not a reason to
increase a tolerance until results pass.


### 8.2 T01/T02: Lund graph backbones

Use six residual EdgeConv blocks with two message layers each and output widths
32,32,64,64,128,128. Messages receive [h_i,h_j-h_i], use two
Linear/valid-node-BN/ReLU layers, and are averaged over valid neighbors.
Add a projected shortcut and apply ReLU. Isolated nodes use self messages.
Masked BN sees only real nodes/edges: with fewer than two valid values use
stored running statistics without updating them. With no valid splits bypass
the trunk for that jet and use the declared learned empty readout. Conditional
empty-graph parameters receive connected zero gradients so AdamW bookkeeping
is explicit; no valid jet is dropped and no NaN variance is manufactured.
Concatenate the six outputs, map 448->384 with valid-node BN/ReLU, then
mean-pool real split nodes.

Head: Linear(384,256), ReLU, dropout 0.1, Linear(256,128), LayerNorm(128),
Linear(128,6). Export the normalized 128-vector in eval mode. The added
bottleneck is on the classification path, not a random export projection.
T01/T02 differ only in three versus five input coordinates; pair common
initial tensors wherever shapes permit. No kT pruning is introduced.

These are [LundNet](https://arxiv.org/abs/2012.08526)-inspired campaign
adaptations with a new bottleneck, six-class readout, normalization and optimizer.
Do not claim exact reproduction of its published training recipe.

### 8.3 T03: primary branch

Use T02's features and six-block graph backbone on the primary split chain,
with bidirectional chain edges and the same readout. This intentional
representation restriction never removes source particles before clustering.

### 8.4 T04: full-tree transformer

Embed five standardized node features with 5->128->128 and GELU.
Use eight pre-LN attention blocks, width 128, eight heads, FF512, GELU,
dropout 0.1. Attention is global over all real split nodes.

Add learned per-head biases for ordered relation
self/parent/child/ancestor/descendant/other and graph distance clipped at eight.
Direct parent/child takes precedence over ancestor/descendant.
There are no index-position embeddings. Distances and relations come from
the authenticated C/A tree; clipping distance does not remove attention edges.

Mean-pool nodes, then Linear128->128, GELU, LayerNorm, Linear128->6.
Export the normalized128 vector; use Section 8.1's empty-split handling.

### 8.5 T05: global plus primary readouts

Run T02's full graph trunk once. Mean-pool its384-channel output over
(a) all valid splits and (b) primary-branch splits. Each has an independent
384->256->128 readout matching T02. Concatenate both 128 vectors directly
into Linear256->6, so both exported targets receive classification gradients.
Normalize each slot independently; average their student losses.

### 8.6 T06/T07/T08: particle-cloud graph teachers

Use complete OFFLINE seventeen-feature inputs and offline-derived geometry.
This is broader field access than momentum-only tree teachers.

T06 is a ParticleNet-style adaptation: three residual EdgeConv blocks with
message widths (64,64,64), (128,128,128), (256,256,256), k=16.
The first graph uses wrapped relative eta/phi distance; later graphs use
Euclidean learned-feature distances. Use mean neighbor aggregation, valid-node
BN, ReLU and projected shortcuts. Concatenate block outputs, Linear448->1024,
BN/ReLU, global mean pool, Linear1024->256, ReLU/dropout 0.1,
Linear256->128, LayerNorm, Linear128->6. Export128.

T07 fixes every layer's neighbors to the initial geometric k=16 graph.
Trainable architecture and starting tensors otherwise match T06.

T08 has two independent T06 branches with k=8 and k=32, jointly classified
by Linear256->6 on their two normalized128 vectors. This is one teacher fit,
with no separately selected branch models or extra branch CE terms.
Export both vectors and average student losses.

Use min(k,N-1) neighbors, excluding self; use a self message only for N=1.
Never repeat real neighbors to pad the neighborhood. Exclude padded particles.
Ties use canonical physical-feature keys, not source/identity metadata.
Freeze search dtype and stable ranking. Exact chunked search is permitted;
approximate edges, sampled neighbors, changed k or token cropping are not.

[ParticleNet](https://arxiv.org/abs/1902.08570) motivates this family;
the target bottleneck and two-scale variant are explicit adaptations.

### 8.7 T09: Particle Flow Network

Per-particle map of all 17 OFFLINE features: 17->128->128->256 with ReLU.
Sum all valid mapped particles, then 256->256->128 with ReLU,
LayerNorm128, Linear128->6. Export128.
The aggregation is a sum, not mean; there is no per-particle BN or cutoff.

### 8.8 T10: Energy Flow Network

Use only relative rapidity and wrapped phi, with axis from summed offline p4,
and weights z_i=pT_i/sum_j pT_j. No PID, charge, tracking, multiplicity,
absolute jet pT or extra scalar inputs. Nonpositive scalar pT sum is invalid.

Angular map: 2->128->128->256 with ReLU. Form sum_i z_i Phi(angle_i), then
the same 256->256->128 ReLU/LayerNorm/linear readout as T09. No particle-level
BN or particle-count normalization. Zero-weight particles remain in source
accounting and contribute zero to the sum.

[PFN/EFN](https://arxiv.org/abs/1810.05165) motivate these set-based models.
T10's information restriction is deliberate; T09-T10 cannot isolate
architecture alone from differences in field access.

### 8.9 T11: LorentzNet-style adaptation

Use all offline p4 plus charge and five PID flags. Detector-frame impact
parameters are not treated as Lorentz scalars.
Internal x=(E,px,py,pz)/1000 GeV, a fixed scale; scalar inputs are
[charge,PID5,log(1+m2/GeV^2)] from validated physical m2.
Learned coordinate states need not remain physical p4 and are not mass-clipped.

Use six scalar-width 128 equivariant message blocks. For every ordered
non-self pair and psi(s)=sign(s)*log(1+abs(s)):
m_ij = MLP_e([h_i,h_j,psi(x_i.x_i),psi(x_i.x_j),psi(x_j.x_j)]);
a_ij = sigmoid(Linear(m_ij));
v_i = mean_j(a_ij*m_ij);
h_i' = LayerNorm(h_i + MLP_h([h_i,v_i]));
x_i' = x_i + 0.001*mean_j((x_i-x_j)*tanh(MLP_x(m_ij))).
Dot products use diag(1,-1,-1,-1). Every MLP has one hidden128 SiLU layer;
message/scalar outputs are128, coordinate coefficients one.
For N=1 use zero aggregate/increment and retain the scalar residual update.

Implementation clarification v1.1: the last coordinate update has no subsequent
scalar block, so its coordinate MLP cannot learn through the declared scalar
readout. Freeze that final coordinate MLP explicitly and retain its defined
update for coordinate diagnostics. All earlier coordinate MLPs remain trainable.
This avoids presenting an unused parameter group as classifier supervision and
does not add a coordinate-dependent classifier path.

Initialize h with a 7->128->128 scalar MLP. Mean-pool final scalar states,
then Linear128->128, SiLU, dropout 0.1, LayerNorm128, Linear128->6.
Export invariant128. Do not flatten Cartesian coordinates into the readout or
normalize coordinates by per-jet pT.

This explicit [LorentzNet](https://arxiv.org/abs/2201.08187)-inspired teacher
is an adaptation, not exact upstream architecture parity. Test permutation
invariance, coordinate Lorentz covariance and invariant class/embedding
readout under controlled physical transforms.
Retain every ordered pair; exact chunking may bound memory.

### 8.10 T12 and information accounting

T12 aliases OFFLINE_s10's exact global bank: producer, RAW checkpoint,
normalization, values, identities and labels. It creates no new teacher fit.
Report field access, parameter count, target dimensions, cost and selected
metrics for every teacher. Better teacher metrics do not suppress weaker
registered children or substitute for student classification results.

## 9. Family 2: class-specific offline evidence teacher

### 9.1 Shared encoder and independent queries

Use the installed-Weaver eight-particle-block offline encoder. Each Q teacher
starts from the same canonical UNTRAINED seed-10 particle/pooling tensors;
none loads trained OFFLINE weights. New queries/projections are initialized
in isolated RNG domains. All eight Q fits train independently from scratch,
so they have no model dependency on OFFLINE_s10.
Every learned query has 128 dimensions and fixed [class,slot] semantics,
truncated-normal initialization std0.02 in an isolated RNG domain.

Each query reads all valid particle tokens and itself through the same two
native class-attention blocks and final normalization; pooling weights are
shared across queries. In Q01-Q07, query streams do not attend to one another.
No true-class input, imposed particle partition, disjoint-attention penalty,
index-position embedding, or assignment solver is used.

For class c, concatenate its projected slot vectors and apply a dedicated
linear scalar readout l_c. Compute all six logits for every jet.
Q01 uses the normalized128 vector directly.
Q02/Q03/Q04 use separate learned Linear128->d plus LayerNorm(d) projections
per [class,slot], before both export and scalar readout.

The exported vectors must lie on the classifier's computation path.
A disconnected export projection or a separate classifier bypass is forbidden.
Learned class vectors are not certified physical explanations; redundancy and
collapse are scientific observations.

### 9.2 Exact teacher variants

| Teacher | Geometry | Training objective |
| --- | --- | --- |
| Q01 | 1 query/class,128 output | multiclass CE1 |
| Q02 | 1 query/class,64 output | CE1 |
| Q03 | 2 queries/class,64 each | CE1 from per-class concatenated128 |
| Q04 | 4 queries/class,32 each | CE1 from per-class concatenated128 |
| Q05 | global query + 1 query/class | CE1 from [global128,class 128] readouts |
| Q06 | Q01 geometry | mean six one-versus-rest BCEWithLogits, coefficient 1 |
| Q07 | Q01 geometry | CE1 + macro signal/QCD pair BCE, coefficient 1 |
| Q08 | Q01 + query communication | CE1 |

Q05's global query shares the pooling weights. Each scalar readout consumes
[g,e_c], so both global and class vectors affect CE. Export both; the student
uses 0.5 E_global +0.5 mean_class E_class.

Q06 averages BCE over jets and classes using one-hot TRAIN labels.
For consistent teacher selection use softmax raw logits and the common AUC
rule; sigmoid-based AUC is a separately labeled, nonselecting diagnostic.
It is one joint teacher fit, not six fits.

Q07, for each signal c=1..5, uses only TRAIN rows labeled0 or c and binary
target [label==c], with logit l_c-l_0. Mean eligible-row BCE within each pair,
then mean over five pairs. A pair absent from a batch contributes a connected
zero to that batch's fixed five-pair average. Keep native multiclass CE1.
Distributed implementations reduce global pair sums/counts before division,
not rank-local conditional means.

Q08 adds one pre-LN self-attention residual block after independent pooling:
width 128, eight heads, FF512, GELU, dropout 0.1, final LayerNorm.
Its fixed six queries communicate without a true-class attention mask.
Export the post-communication vectors used by the scalar readouts.

All eight teachers retain the same full support, roles, selection and
twenty-epoch optimizer policy. No extra attention-map loss or adaptive
diversity penalty is introduced.

## 10. Student supervision of class vectors

### 10.1 Q01-Q08 pooled predictors

Every [class,slot] has its own 128->128->d predictor reading native h.
Compute all heads for every TRAIN jet. Average coordinates, slots within
class, classes within jet, then jets.
Source targets come from that exact Q teacher's RAW bank, never ordinary
OFFLINE vectors relabeled by class. All these heads disappear on export.

### 10.2 Q09: true-class plus QCD

Reuse Q01's bank and six pooled heads. Use loss-only mask over unique
{true_class,0}, normalized to sum one per jet.
Labels enter the loss mask and ordinary CE, never model/predictor inputs.
Stack all heads before zero masking so inactive heads have explicit zero
gradients rather than a different omitted-head AdamW policy.

Each signal row gives its two active vectors W/2 each.
A QCD row gives its sole vector W. Sampling and total per-jet W are unchanged.

### 10.3 Q10: training-only student queries

Read final HLT particle-block-8 tokens with six learned128 queries and two
shared auxiliary pooling blocks, cloned initially from the native class
pooling. Auxiliary blocks own independent parameters and use dropout zero;
they are not tied to native class pooling. Each normalized query output
feeds its own 128->128->128 predictor. Run the native particle encoder once.

Auxiliary losses reach particle blocks and auxiliary pools/heads, not the
native classifier or native class-pooling blocks through that branch.
CE trains the complete native classification path.
B07 duplicates this exact graph, initialization and RNG policy, changing only
targets to six copies of the ordinary OFFLINE global vector.
Remove the entire auxiliary graph for deployment.

### 10.4 Control scope and diagnostics

B06 matches Q01's six pooled heads, with repeated global targets.
B07 matches Q10's full query graph, with repeated global targets.
They control these comparisons, not every Q02-Q08 capacity or teacher effect.

Log target dimensions, auxiliary parameters, prediction error per class/slot,
target covariance/effective rank, inter-query similarities and teacher scores
on fixed TRAIN probes. No minimum rank, diversity, gradient size or target
quality may reject a finite scientific run.


## 11. Pure-OFFLINE contrastive task

Preserve the [Multi3+C task](LUKA_FULLSTAT_MULTI3_CONTRASTIVE_PLAN.md), adapting
the candidate quotas and guards explicitly from eleven to six classes.
Keys are OFFLINE_s10's TRAIN-standardized128 vectors followed by the donor's
FP32 L2 normalization, epsilon 1e-12. Queries use the independent
Linear128->GELU->Linear128 head and the same L2 normalization.

Each query has one authenticated paired positive and1024 distinct negatives.
Temperature0.1; loss is logsumexp of 1025 cosine logits minus the positive logit,
jet-mean, with coefficient 0.3*r(t). No temperature-squared factor.

Use G512/S256/H256:
- G: class-balanced broad random rows, including the anchor class;
- S: uniform distinct same-class rows;
- H:4096 class-balanced different-class proposals, sorted by frozen teacher
  similarity, then256 sampled without replacement from ranks 257..1024 inclusive.
Construct H, S, G in that order, excluding prior choices and the positive.
Integer class-quota remainders are assigned with the isolated sampler RNG.
Rank ties use canonical identity, not nondeterministic GPU ordering.

Honor authenticated event/alias exclusions; otherwise report grouping absent.
No validation/test keys, student-similarity mining or alternate teacher keys.
Repeated replacement draws of an anchor within an epoch intentionally reuse
the same identity/epoch/component candidate streams.

The existing sampler rejects banks unless labels span eleven classes.
It therefore cannot be imported unchanged. Implement a new six-class adapter
and a slow independent reference. Preserve draw/exclusion order while versioning
the new RNG domain as TD600K_CONTRASTIVE_SAMPLER/v1.
RNG data are the canonical compact JSON array
[domain,2026103102,student_seed,epoch,identity_hex,"training",component].
Hash SHA256, interpret the full digest little-endian, seed NumPy PCG64.
Use diagnostic stream "diagnostic" separately.

Six-class H proposal quotas reach ceil(4096/5)=820 per eligible class, not the
old ten-class guard410. Validate worst-case exclusions against full class
capacities before training. A sufficient uniform guard is at least 820 eligible
rows per class after the worst authenticated group exclusion; separately prove
S/G sequential availability. The real population comfortably exceeds nominal
counts, but actual group exclusions still require verification.

Accelerated sampling must reproduce candidate identities, component counts,
hard-rank evidence and masks. Stable GPU ranking and bounded immutable
lookahead are allowed after parity. Keep pure-OFFLINE keys resident if measured
memory permits; no teacher forwards, decompression or whole-bank hashing per
update. Shared keys do not mean different query heads or model predictions
are interchangeable.

## 12. Training, readouts, checkpoint selection, and export

### 12.1 Forward and execution policy

One native HLT encoder forward per student update. Only Q10/B07 add auxiliary
token-query pooling. Target tensors reach the loss interface, not the native
model arguments.

Primary execution is four GTX1080Ti GPUs, FP32/TF32-off, global physical128.
One host process owns shared physical/target caches and a master AdamW state on
cuda:0. Four autograd-linked model replicas process contiguous ordered shards:
32 rows each for a full update and16 each for the real64-row tail. Ragged/tree
graphs and paired FUSION views are collated independently by jet indices;
generic tensor scattering of graph edges is forbidden. All logits, auxiliary
predictions and contrastive queries are gathered in original row order before
the unchanged global objective is evaluated. In particular Q07 computes its
conditional class-pair means over the global batch, not four local means.
One backward sums replica parameter gradients into one master optimizer step.
Flattened FP32 gradients are added in device order0,1,2,3 on the master rather
than through a topology-dependent reduction; byte broadcasts do no arithmetic.
Inter-GPU Tensor.to calls stage through CPU explicitly, including their
autograd copy-backward paths. NCCL_P2P_DISABLE=1 alone does not control those
ordinary CUDA peer copies. All broadcasts are checked with known bytes before
real inputs; no automatic transport fallback or approximate transfer is allowed.
The learning-rate, loss-ramp, EMA and sampler clocks count actual global draws.

Training BatchNorm uses replica-local statistics, local padding and the master
replica's running buffers, matching the declared four-replica policy. This is
an explicit execution change from full-batch single-GPU normalization. All
teacher/reference and student fits are fresh under this policy; old single-GPU
weights, banks, normalizers and acceptance are not interchangeable evidence.
Temporary forward-hook dictionaries and FUSION offload counters are isolated
between replicas. CUDA dropout generators have independent per-device seeds;
all four generator states are saved/restored for exact continuation. No
parameter replica or optimizer is persisted beyond the registered master state.
Execution profile v3 stores saved training activations synchronously on CPU
inside each CONCAT replica thread. Other models retain their existing storage
policy. It preserves dtype, logical shape and strides by
copying the physical storage span and rebasing its offset to zero. Restoration
to the original device is blocking. Existing FUSION inner pair hooks retain
their declared synchronous policy. There is no recomputation, chunked BN,
microbatching, precision change, token crop or reduction in global/local rows.
GPU and host peaks and transfer costs must be measured with this policy active.
Before real-particle preparation, require exact three-update native parity for
logits/loss, input/parameter gradients, BN buffers, RNG and AdamW state. Also
restore an actual CPU snapshot between synthetic full128 and tail64 updates.
Conservative shape probes use HLT280, OFFLINE316, CONCAT596 (sum of endpoint
maxima, not a claim of joint attainment) and FUSION280/316. These synthetic
probes fail closed but cannot satisfy original-role/resource acceptance.
Checkpoint restoration copies registered nonpersistent trimmer counters into
their existing buffers; it must not replace a CUDA buffer with its CPU payload.
Check every master parameter and buffer's device before broadcasting replicas.
Enable deterministic PyTorch algorithms; disable cuDNN benchmark; freeze
attention backend and installed-Weaver source. If a required kernel cannot
meet this policy, supply an exact deterministic kernel or version the execution
policy before science; do not silently weaken flags.

Teacher export and scientific validation use canonical consecutive row ranges
of128, including the tail, split over up to four replicas in eval mode. Their batching/padding policy is
hashed because BN and numeric replay can depend on it.

### 12.2 RAW teacher selection and target source

Select every teacher by softmax six-class macro OVR AUC, then softmax CE,
then macro log R50, then earliest update. Q06 also uses this common softmax
selection convention despite its independent BCE training objective.

Export TRAIN vectors once from that selected RAW checkpoint, not final-epoch,
EMA, best-Hbb or predicted states. Validate tap, class/slot order and actual
classifier path. Teacher completion includes checkpoint/report, strict
class-prediction readback and the required bank. OFFLINE_s11 has no bank.

### 12.3 Student RAW and EMA05

RAW is primary live parameters with live BN. EMA05 is separately selected
report-only companion, never a replacement chosen after observing scores.
No START9, EMA10, RAW_BN, parameter mixtures or inference ensembles are added.

Initialize averages on the first step with t>=3. Thereafter decay is
2^(-actual_batch_draws/(0.5*600000)). Average native floating-point parameters
only, excluding auxiliary parameters and live BN buffers.

For EMA05, use a copy and recalibrate native BN on the fixed8192 balanced TRAIN
draws from seed2026111927, consecutive calibration batches32 on the isolated
master copy, dropout disabled. Every one of the8192 rows is consumed. Reset BN statistics
and counters and use the pinned donor's cumulative calibration procedure.
Restore RNG/modes and never mutate live buffers. OFFLINE references calibrate
on their OFFLINE TRAIN views, students on HLT TRAIN views.
OFFLINE_s10/s11 need RAW/EMA05 references; other teachers need RAW only.
No teacher EMA output is used as a target.

### 12.4 Complete budgets and exact restart

Each fit commits20 contiguous scientific epochs, with full allowed validation
after each. Epoch0 is not selectable. Censored macro log R50 is null and uses
the donor's lower-than-any-finite tie sentinel internally; never serialize that
sentinel as a nonfinite measured quantity.

Atomically save model including auxiliaries, AdamW groups/moments/steps,
draw/LR/ramp/EMA clocks, selected states, sampler cursor, epoch/update counts,
Python/NumPy/PyTorch RNG and all four CUDA generator states, trimmer runtime flags, and all data,
source, bank and initialization parents.
Resume must restore original upcoming batches and not restart warmup/ramp.

Retain two committed rolling restart generations while active. Never remove
the only valid state before its replacement commits. Retain selected RAW full
wrapper, native RAW/EMA05, source-bound validation predictions and reports.
After terminal verification, rolling retirement requires an implemented
predeclared own-root journal; without it retain states and include their bytes
in quota admission. Teacher checkpoints/banks stay protected until all consumers
and retention requirements are satisfied.

Twenty trained epochs with failed export is an export-only recovery case,
not a new scientific seed. Startup failure has no scientific outcome.
Technical failures preserve artifacts and never trigger blind retries.

### 12.5 Deployment and finite scientific failures

Strip all auxiliary graph/state and strictly reload into the installed native
six-class ParT. Compare wrapper-with-auxiliaries-disabled and native exported
predictions over the full registered validation population, with the same
batching. Bind exact payload hashes and recomputed metrics.

Logits, required losses/gradients, input values and required artifact arrays
must be finite. A disconnected required graph is technical failure, tested on
nondegenerate fixtures. Finite zero gradients on real data are valid; zero-norm
diagnostic cosines become null, not NaN.

Poor finite AUC, negative recovery, low rejection, redundant queries or tiny
target variance never fail a job, stop later rows, suppress a bank or prevent
an otherwise valid export. Slurm COMPLETED and file existence alone prove
neither artifact validity nor scientific superiority.

## 13. Evaluation, recovery, uncertainty, and interpretation

### 13.1 Primary comparison

Primary scientific quantity: RAW selected-checkpoint delta macro OVR AUC versus
B03 at the SAME student seed. Report absolute AUC as well as recovery.
Compare all methods on identical ordered150k validation jets.
Accuracy, CE, five signal-class R50/R30, thresholds, achieved efficiencies,
passing-QCD counts, costs and late-window AUC are secondary outcomes at the
same selected checkpoint.

Reuse the six-class Luka probability metric kernel, including its FP32
prediction output followed by FP64 metric arithmetic. Hash the numeric
protocol. Record logits as an optional authenticated diagnostic, not a source
for silently changing the selected scores.
Macro AUC uses six softmax class probabilities and the registered OVR definition.
Signal-versus-QCD score is p_c/(p_c+p_0); donor zero-denominator fallback is zero.
Track zero-denominator counts rather than changing the rule after seeing results.
Threshold is descending signal score at ceil(efficiency*N_signal)-1, inclusive
ties, for efficiency0.5 or0.3.

Zero passing QCD is censored, rejection null with one-event resolution N_QCD.
It is not infinite measured rejection. Required class absence, undefined
ratios and nonpositive anchor gaps remain explicitly unresolved.
Do not optimize checkpoints separately for Hbb/R50/R30.

### 13.2 Fixed anchors and teacher-seed distinction

For student seed s/readout R:
recovery =100*(metric_student_s,R - metric_B00_s,R)/
                  (metric_OFFLINE_s,R - metric_B00_s,R).

OFFLINE_s11 is an independent reference, not a second bank producer.
Both student seeds consume teacher_s10 banks. Thus this recovery is a
matching-seed reference-gap normalization; it does NOT imply that the bank
teacher has the same seed as every student. Store both reference identity and
supervision identity explicitly.

Never replace OFFLINE ParT with a stronger T/Q teacher as the denominator.
Do not use original FullStat or full-data anchors, RAW anchors for EMA,
different pT populations, or a smaller favorable denominator.
Report individual seeds, paired deltas, mean/min/max and sample SD; do not
infer a training-seed significance result from n=2.
Teacher randomness is not replicated by this screen.

### 13.3 Class and pT diagnostics

Report R50/R30 globally and in fixed200-GeV bins over [600,2600), using offline
pT only for diagnostics. Both signal and QCD are restricted to each bin and
thresholds recomputed there. Those pT values never enter deployed inputs.
Retain counts, censoring and missing-class status; do not drop difficult bins.
Keep AUC-selected results even if another checkpoint has stronger Hbb rejection.

Report per-epoch curves and fixed epochs 16-20 mean AUC as retention diagnostics.
A selected peak and late retention are different outcomes.

### 13.4 Finite-sample uncertainty

Use saved paired predictions only. For R50/R30 recovery, predeclare2000 paired
class-stratified bootstrap replicates, seed 2026121101, shared row resamples for
methods and anchors; recompute rejection thresholds in each replicate.
Use percentile2.5/97.5 intervals with NumPy linear quantiles. If any required
replicate has an undefined/nonpositive gap or censored rejection, flag that
recovery interval unresolved rather than silently discarding replicates.
Preserve the bootstrap indices/generator specification and invalid counts.
For AUC/accuracy deltas and recovery, use paired stratified influence/delta
intervals, including covariance with both anchors and denominator uncertainty.
Validate against explicit small-sample resampling fixtures and label the method
separately from rejection bootstrap. This avoids thousands of full multi-model
AUC sorts without pretending the two procedures are identical.
Saved-prediction uncertainty is an on-demand CPU reporting helper, with measured
cost and its own receipt. It does not block immediate progress/point estimates
or count as another scientific fit.

These are conditional jet-sample intervals, not training-seed, detector-systematic
or simultaneous intervals. Event independence remains unverified. Repeated
validation selection over 49 configurations creates selection uncertainty.
Report broad patterns and paired effect sizes; do not advertise a tiny selected
maximum as independent confirmation or a proven information ceiling.

### 13.5 Controls and deferred claims

B03 is the main comparator. B04/B05 test extra existing-target strength.
T12 tests adding the existing global offline embedding.
B06/B07 test repeated global targets with matched extra prediction graphs.
These controls do not fully equate all encoder gradients, compute, teacher
capacity or information restrictions across architectures.

| Predeclared contrast | What it can assess |
| --- | --- |
| B03 versus B02 | Contrastive increment in this600k analogue |
| T rows versus B03/B05/T12 | New representation package versus baseline, extra existing strength, ordinary offline regression |
| T02 versus T03 | Full versus primary-tree representation package |
| T06 versus T07 | Dynamic versus fixed graph with matched architecture/starts |
| Q01 versus B06 | Class-specific target package versus repeated global targets with matched student heads |
| Q03/Q04 versus Q01 | Query-slot organization at 128 coordinates per class |
| Q10 versus B07 | Class-specific targets versus repeated global targets with matched auxiliary queries |
| Each mixture versus its constituent W10 rows | Complementarity under the same total new-target budget, not independent additive gains |

The user explicitly deferred HLT-tree-only models and HLT ParT/tree inference
ensembles. They are not among these122 fits. If a tree target helps, later
matched-cost HLT-tree/ensemble controls can address the reviewer question.
Other deferred work: teacher-seed replication, third student seed, target
pairing shuffles, architecture-matched field ablations, final testing,
full-data confirmation, more mixture weights or an all-twelve-target mixture.
No fused teacher-combiner target from the rejected third idea is included.

## 14. Target banks, preprocessing caches, and storage

Storage clarification v1.3, following the operator's request to reduce saving
and the measured26-GiB HOME /22-GiB compute /ltmp /252-GiB /dev/shm availability:
the registered population remains the existing 600k TRAIN / 150k validation
Run-2 population. No FullStat substitution, dataset replacement or deletion is
part of this change. Measured storage admission must distinguish authoritative
persistent outputs from rebuildable node-local working data.

Persist source/runtime/population contracts, complete cache metadata and hashes,
selected teacher and student states, prediction arrays, normalization, small
BANK_RECIPE archives, witnesses and accepted-job/retirement journals.
The default compact profile keeps full dense target banks in qualified node-local
RAM, alongside rebuildable inputs/trees and raw export staging. It does not
reserve18 GiB of HOME for dense target arrays. A BANK_RECIPE retains the full
original BANK manifest and all expected shard hashes, ordered TRAIN identities/
labels, exact FP64 moments, raw/normalized direct witnesses, and the small
OFFLINE six-logit arrays. It can only be published after a full bank was exported
and authenticated. Selected producer weights and lineage remain durable.

The preferred RAM backend owns immutable NPY/PT byte buffers in the allocated
Python process and exposes zero-copy NumPy views. Large working payloads are
never named persistent files. JSON metadata can remain under the working
namespace. Process termination, including SIGKILL, releases the large buffers
through the operating system; there is no unreserved multi-job RAM cache.
Use a fresh allocation/process namespace, enforce a payload budget from the
actual Slurm RAM request and measure full process RSS. Full scientific restart
states remain durable in HOME until completed-fit verification permits retirement.
Target export/cache materialization happens before fresh initialization or
exact scientific RNG restoration. Every allocation must budget cold rebuilding.

A recipe is not a readable embedding bank. Before every fit or explicit resume,
required full banks must be present and authenticated in working memory, or
reconstructed using their exact selected RAW teacher, canonical TRAIN inputs,
canonical B128 export and original normalization semantics. Every reconstructed
array, moment, witness and complete BANK manifest must match the original hashes
exactly. Approximate targets, different populations or quietly changed moments
are forbidden. Rebuilding may use only authorized TRAIN inputs; student
validation still opens HLT inputs only. Rebuilding cost and RAM, including
actual-parent startup, belong in resource qualification and walltime admission.
Persisting a full target bank remains an explicit optional storage profile,
not a prerequisite to the default compact profile.

Loss of working copies requires authenticated rebuilding; it cannot alter
membership, support, values, normalization or clocks.
Working-cache ownership uses source/population identities and exclusive locks;
incomplete or corrupt roots remain failures, never existence-based reuse.

Normalized FP32 banks may use declared lossless byte-shuffle/zlib encoding.
Each encoded payload binds both stored and decoded NPY SHA256/lengths. Decoding
must reproduce the original FP32 bytes before memory mapping on working storage.
This is not FP16 supervision, quantization or target approximation. Retain the
same canonical B128 exports, shard boundaries, FP64 moments and raw witnesses.
Measure compression on real technical banks; do not assume a savings ratio.

Retain two full restart generations while a fit is incomplete, including failed
export. After complete FIT and native/bank verification and a durable TASK,
retire only owned full restart payloads through a separate plan and receipt.
Selected states, all epoch metadata, teacher banks and provenance remain.
Identical serialized selected/native checkpoints may share a hard link only
after byte-hash equality; otherwise retain separate files. No old campaign
artifact is eligible for these campaign-owned operations.

The preferred compact layout must fit the measured HOME quota with publication
and active-restart headroom, and separately fit the actual GPU node's working
filesystem/RAM. The login node's /ltmp capacity is not a GPU-node measurement.
If 26 GiB cannot pass these checks, report the measured shortfall before choosing
an alternative. A larger raw dataset is not a remedy for this storage issue.
Disk inventory includes three active restart generations at publication and
a separate free margin of at least max(1 GiB,5% of available allocated bytes).
The 85% GPU/RAM admission rule is unchanged. Bound simultaneous restart storage
by fresh typed-node GRES/memory inventory, not an invented scientific dependency
or a family serialization. No compression or hard-link savings are required
in an uncompressed certified upper inventory; measured savings are reported
separately. Disposable technical model payloads stay on working storage, with
population/source/qualification receipts retained durably.

### 14.1 Immutable bank semantics

Each bank binds producer scientific fit, selected RAW checkpoint/report,
source commit and per-file source hashes, architecture/input contracts,
population/ordered TRAIN IDs and labels, readout name, eval mode, slot schema,
dtype, normalization moments/floor, export batch policy, payload checksums,
parents and validation evidence.

Use bounded row shards with a manifest published last. Atomic publication
requires a fresh temporary path on the destination filesystem and durable
payload completion before manifest publication. Interrupted or corrupt outputs
are preserved and cannot masquerade as reusable banks.
Consumers validate roles, ordered identities, labels, shapes and content hashes
before every fit and explicit resume; existence is insufficient.

T12, Q09 and Q10 are typed aliases to existing producers, not separately
normalized or duplicated banks. B06/B07 reuse global OFFLINE arrays.
Per-fit target loaders open only needed banks, memory-map on host, gather a
batch and transfer it. Keep contrastive keys resident if measured to fit.
Do not duplicate full banks per DataLoader worker or GPU rank.

### 14.2 Shared physical preparation

Authenticate source inventory and the old600k membership, then materialize
campaign-owned ragged physical arrays and reusable tree/initial-geometry
descriptors once. Bind physical units, validity and source counts.
A cache can use existing immutable payloads by reference only after exact
validation. No new copy of the entire raw dataset is required by this design.

Tree descriptors carry leaf/node counts, p4, edges, primary masks and split
features; they are teacher-training metadata, never deployed HLT features.
Dynamic ParticleNet graphs are computed from current features each layer.
Static geometric graphs can be cached with their exact k/search/tie contract.
Input and graph caches publish completion manifests and validate before reuse.

Cache maxima may describe full allowed validation support for allocation
stress, but no validation-derived normalization, target vocabulary, learning
statistic or architectural cutoff may be fitted.

### 14.3 Lower-bound dense target inventory

Assuming FP32 normalized targets, unique600k rows, no duplicate raw banks:

| Banks | Target coordinates per jet across producers | Bytes |
| --- | ---: | ---: |
| OFFLINE/U100/CONCAT/FUSION | 512 | 1228800000 |
| T01-T11, including two summaries for T05/T08 | 1664 | 3993600000 |
| Q01-Q08 | 5888 | 14131200000 |
| Total normalized embeddings | 8064 | 19353600000 |

This is about18.02 GiB of embedding values alone. U100 incoming six-logit
supervision adds14400000 bytes. Keys, identities, moments, raw reproduction
witnesses, teacher/student checkpoints, two rolling generations, graphs,
prepared inputs, predictions, logs, temporary publication and headroom are
additional. Aliases add no dense target values.

Measure the complete peak storage inventory before launch. Do not inherit an
old8-GiB campaign allowance. Determine quota as well as filesystem free space.
No cleanup of old research roots is authorized by this plan.
Synthetic tests must use tiny networks/rows and temporary directories, not
hundreds of GiB of persistent full-depth fixture checkpoints.

### 14.4 Retention

Preserve all target-producer checkpoints, normalization, manifests, selected
native student states, prediction hashes, source snapshots, task receipts and
accepted-job journals required by any consumer.
Retirement is a separate exact-root operation with dependency validation and
a receipt. Never infer deletion permission from teacher completion, empty
queues, failed jobs, or archived historical runbooks.

## 15. Planned package and versioned contracts

Implement reusable semantics under src/hlt_classification/luka_target_diversity_600k_hydra/.
Thin CLI/Slurm wrappers only; no runtime Fresh_check imports.

| Module group | Responsibilities |
| --- | --- |
| contracts.py, registry.py | Frozen122-fit expansion, rational weights, input/target/architecture identities, semantic hashes |
| population.py, inputs.py | Existing membership replay, six-class roles, bounded physical/HLT readers |
| trees.py, graph_inputs.py | Full C/A, primary masks, geometry, finite conventions, deterministic ties |
| teacher_models.py or teachers/ | Native, multiset/fusion, graph, tree, set, Lorentz and class-query adapters |
| students.py, losses.py | Native taps, independent heads, class/query reductions, controls, deployment stripping |
| banks.py, normalization.py | Typed sharded RAW exports, moments, aliases, joins, witnesses |
| contrastive.py | Six-class reference/accelerated sampling, keys, parity and capacity guards |
| training.py, readouts.py | Draw-clock updates, EMA/BN copies, exact restarts, selection and export |
| parallel.py | Four CUDA replicas, ordered graph-safe index collation, isolated taps, global losses and fixed-order FP32 gradient reduction |
| diagnostics.py | RNG-neutral TRAIN probes, gradients, target summaries, timing |
| reporting.py, statistics.py | Partial progress/results, matched deltas/recovery, censoring, saved-prediction intervals |
| resources.py, qualification.py | Actual full-support miniatures, profile admission and measured storage |
| execution.py, submission.py | Source/runtime guards, planned DAG, exact IDs, detached release, explicit recovery |

Future contract prefix: LUKA_TARGET_DIVERSITY_600K_HYDRA_<KIND>/v1.
The runtime-contract exception is ENVIRONMENT/v3: canonical installation roots,
package origins and duplicate-finder normalization replace mutable sys.path
discovery. A native/AdamW import-boundary preflight runs before particle reads.
Actual package/version/source/binary changes still fail, with field-level
diagnostics. The v3 envelope also binds the actual required NCCL transport flag;
ENVIRONMENT/v1/v2 cannot satisfy the repaired execution. The inventory correction addresses
qualification354759's reproduced metadata-discovery failure without altering
scientific meaning. These schema specifications do not imply measured readiness.

The four-Pascal revision adds RECIPE/v2 and SPEC/v2, with RESOURCES now v3 and
`TD600K_FOUR_PASCAL_EXECUTION/v3` embedded in recipe and measured resources.
ENVIRONMENT is v3; other envelopes remain v1. This prevents silent reuse
of single-GPU recipe/resource/spec evidence under the new normalization/RNG/
batching policy.

Required kinds:
RECIPE; SCIENCE_REGISTRY; ARCHITECTURE; INPUTS; POPULATION_BINDING; CONVENTIONS;
SOURCE; ENVIRONMENT; UPSTREAM_PROVENANCE; INITIALIZATION; DRAW_ORDER;
PHYSICAL_CACHE; TREE_CACHE; BANK; BANK_ALIAS; NORMALIZATION;
TECHNICAL_SPEC; TECHNICAL_RECEIPT; RESOURCES; STORAGE; ACCEPTANCE;
SPEC; COMMAND_PLAN; SUBMISSION_CLAIM; SUBMISSION_LEDGER; EPOCH;
TRAINING_REPORT; FIT; TASK; PROGRESS; RESULTS; BOOTSTRAP;
RESUME_PLAN; RETENTION_PLAN; RETENTION_RECEIPT.

Every object has schema version, canonical content hash, parents and explicit
scope/role flags. New artifacts must not validate under old similarly named
schemas. Source identity is a commit plus an exact consumed-file inventory,
not a timestamp, filename or dirty-working-tree claim.

No final-test reader or evaluation contract is added. Existing unrelated test
authorizations never open this campaign's test role.


## 16. Hydra execution, prerequisites, and recovery

### 16.1 Site and resource policy

This campaign targets Hydra, overriding generic Tigris site defaults for these
new artifacts only. Intended base: /cs/home/rlyang/hlt_u100_pairs.
Dataset: datasets/luka_qcdrun2com_higgs2p_sb_v1 under that base.
Persistent environment candidate: environment_pair_hydra_v1/venv.
These are handoff locations, not a fresh availability/authentication audit.

Preferred scientific profile:
Hydra partition gpus, account default, QoS normal;
four typed geforce_gtx_1080_ti GPUs on one node; global batch128; FP32;
eight CPUs and a48h fit ceiling. The original128000 MiB host-RAM envelope is
superseded: full technical qualification requests196608 MiB (192 GiB).
Operator FUSION-only probe362209 completed but measured141.76 GiB process RAM
against a125 GiB request; its success does not establish memory enforcement or
explain earlier signal9. More host RAM is explicitly authorized by the user.
The new request provides headroom; it is not proof that every real role fits.
Bind actual scheduler spelling, CPU allocation, memory, GPU name/count,
environment and projected walltime in RESOURCES after qualification.

RESOURCES/v3 embeds TD600K_HOST_RAM_REQUEST/v1: derive each scientific profile's
request from its measured role peak plus authenticated full-input/bank/state
bounds, divided by0.85 and rounded upward. Keep a128000 MiB floor; larger
requests round upward to16 GiB. Do not force all122 fits to request192 GiB.
Record per-profile eligible nodes and simultaneous-fit bounds from known node
RAM and typed four-card inventory. Unknown RAM cannot prove placement.
Workers authenticate positive Slurm RAM against ReqTRES; scientific workers
require the exact accepted request. Old RESOURCES/v2 is not silently upgraded.
The85% host/GPU admission rules and the75% working-payload cap are unchanged.

All122 training fits use the four-Pascal layout; all98 HLT fits share the same
qualified precision/normalization policy. Single-GPU acceptance is insufficient.
Qualification records each device's actual model/capability/memory and maximum
allocated/reserved memory separately. The85% VRAM bound applies to each card,
never pooled VRAM. Scheduler capacity is floor(typed GPUs/4), additionally
bounded by per-node host RAM. The four-device runtime must pass exact restart,
all architecture/objective paths and full-support stress before release.
A profile change cannot shrink the scientific method or count as seed replication.

Workers set PYTHONNOUSERSITE=1 and PYTHONDONTWRITEBYTECODE=1.
Every campaign worker and operator preflight exports NCCL_P2P_DISABLE=1 before
Python; allocation guards reject a missing/different value before CUDA queries.
Known-value checks cover coalesced broadcasts, host-staged output/gradient
transfers and their copy-backward gradients on all four cards. Every scientific
allocation repeats the check before rebuilding physical inputs or targets.
The initial exact CUDA profile additionally sets
CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing Torch, enables deterministic
algorithms, disables cuDNN benchmarking and disables TF32. Qualification must
interrupt a disposable fit after epoch1, restore it and reproduce epoch2
weights, optimizer and selected predictions exactly, as well as proving that
completed-budget export recovery performs zero further updates. An unsupported
deterministic operation is a technical profile failure requiring an exact
implementation revision, never a reason to omit a registered model or silently
accept approximate resume.
For a conda-bound environment, prepend ${CONDA_PREFIX}/lib to LD_LIBRARY_PATH;
for the qualified venv, record the underlying prefix/library directory
explicitly rather than assuming CONDA_PREFIX exists.
Source helpers from the absolute ${PROJECT_DIR} path, never the spool copy.
Use isolated qualified environment executables, with -I -u -B where supported.
No package installation, destructive storage cleanup or secret handling inside
science workers. Site credentials are entered only in the user's terminal.

### 16.2 Qualification must measure the actual methods

Before expensive particle preparation, an explicitly synthetic GPU mechanics
guard may exercise the actual native model, four replicas, parameter broadcast,
full128/tail64 loss/backward/AdamW and per-device RNG restoration using generated
eight-constituent inputs. It reads no jet data, retains no weights or targets,
and has acceptance_eligible=false and real_original_roles=false. It is a cheap
ABI/driver/transport check only; it cannot satisfy any real-role, full-support,
resource or scientific qualification requirement below. A failure stops before
population/particle preparation and retains its technical error receipt.

Full technical qualification runs the complete synthetic guard in a separate
Python child within the same Slurm allocation, before parent CUDA initialization.
The parent waits for successful child exit and verifies complete same-source,
same-runtime, same-allocation all-probe evidence. Child exit releases its
process-owned host/pinned/CUDA allocator caches before real inputs are prepared.
TD600K_MECHANICS_PROCESS_BOUNDARY/v1 binds that boundary in a technical receipt;
it is not acceptance. Qualification requires at least192 GiB, preserving the
same model/profilev3, four cards, FP32, batches, targets and constituent support.

Before full science release:
1. Authenticate population, conventions, source, environment and allowed views.
2. Run installed-Weaver authoritative FP32 parity for the six-output native
   adapter, taps, wrapper and stripped deployment.
3. Validate each new teacher's architecture/shape/gradient and raw-prediction
   reload; test graph geometry and independent slow references.
4. Exercise full 128 and tail64 batches, complete candidate1025 loss, full
   proposal 4096 mining, every target layout, Q09 masks and Q10/B07 queries.
5. Stress true maximum permitted TRAIN support and allowed validation support,
   including CONCAT union, full trees and dense Lorentz pairs.
6. Run genuine Hydra production-worker miniature teacher/export/student chains
   for each architecture/objective family with disposable weights.
7. Measure warmed full updates including sampling, forward, all loss components,
   backward, optimizer, target gather, validation, normalization/export, source
   authentication, graph preparation, report CPU/RAM, and peak storage.
8. Produce the complete122-fit source-bound dry run, dependencies and accepted
   reuse ledger before obtaining the explicit full-campaign authorization.

Technical miniatures may use smaller explicitly typed subsets of original
TRAIN/validation roles, never test/unused rows. Use a real TRAIN candidate pool
with at least 6000 rows/class and full 1025/4096 contrastive counts; include all 120
supported TRAIN cells. The technical draw/epoch counts and population identity
are separate from the 600k scientific recipe and cannot satisfy a science receipt.
A scalar-only population audit verifies exclusions/capacity before GPU work.

Initial setup may use clearly marked technical parent banks. Each actual
scientific child allocation must then repeat a short production-path miniature
with its real published parent banks, full candidate pool and actual target
normalization, resetting all weights/optimizer/RNG afterward.
Technical outputs are never scientific initializers or outgoing science banks.

Measure every distinct profile or provide an explicit, checked upper-bound
equivalence argument over measured profiles; a new largest shape cannot inherit
an unrelated acceptance. Admit only within 85% GPU/RAM limits and a conservative
estimate: measured preparation/export/authentication once, plus
2x measured 20-epoch train/validation cost plus 900 s. Include all EMA/BN passes.
Save timing/memory diagnostics before rejection. If the estimate exceeds the
site ceiling, record technical infeasibility and design a qualified exact
execution revision; do not reduce epochs, support or candidate counts.

A genuine Hydra miniature with these production workers is this campaign's
required research-compute acceptance. It does not retroactively satisfy the
unrelated initial Tigris transfer block or imply that Tigris was tested.

### 16.3 Dependency DAG

Logical prerequisites:
~~~
source/environment/population/physical preparation
                  -> technical qualification
                  -> explicit authorized scientific release

OFFLINE_s10 -> U100_s10
OFFLINE_s10 -> pure-OFFLINE bank / keys / T12 alias
CONCAT_s10  -> C bank
FUSION_s10  -> F bank
teacher_Tnn -> its T bank
teacher_Qnn -> its Q bank
~~~

B00_s10/s11 require no teacher. B01 requires U.
B02 requires U/C/F. B03-B07 require U/C/F/O.
Every T/Q/combination student requires U/C/F/O plus precisely its additional
bank producers. Q09/Q10 and both lower-weight/combination aliases depend on
the Q01 teacher bank, not on a Q01 student.
OFFLINE_s11 is required for seed 11 recovery reporting, not student optimization.

No student depends on another student's score or completion. No family-wide
serial lane, artificial afterany teacher ordering, cross-family barrier or
concurrency cap is part of the science. Scheduler limits and a later explicitly
resource-approved operational cap, if needed, must be separate from the
scientific DAG. Preparation/qualification prerequisites and true producer
dependencies are legitimate; family names do not create dependencies.

Use afterok for required published producer tasks and independently validate
their bank receipts at startup. A finite poor teacher succeeds and releases
its children. A technical failed teacher blocks only dependent rows; independent
branches remain eligible. A final report uses afterany and marks every missing
or blocked outcome. Results/progress are available before that report.

### 16.4 Exact submission and retry behavior

Prepare a structured COMMAND_PLAN with one entry per scientific fit and each
declared helper; never infer fit count from array bounds or helper jobs.
Fit IDs are semantic registry keys; scheduler IDs are separate fields.

Use --parsable exact Slurm IDs, campaign comments, absolute worker paths,
exclusive claims, pre-submission intent and post-acceptance journal entries.
An ambiguous scheduler response preserves its claim and is reconciled against
exact accounting; never erase the claim and resubmit blindly.
Slurm test-only output is not accepted scientific submission evidence.

A durable Slurm CPU release process may queue all authorized eligible nodes
after successful technical acceptance. The reviewed authorization must cover
the complete fixed scope, source, resources and dependency plan. This document
does not provide that live-submission authorization.
No login-host watcher is required. CPU release/report helpers are separately
counted operational jobs with measured resources.

Resume uses a new explicit resume plan and journal while retaining immutable
failed attempts and exact accepted IDs. Restore a valid same-source committed
epoch; export-only recovery does no optimizer updates.
Changed scientific source/semantics requires a new versioned execution.
Cancel only exact campaign-bound IDs when separately authorized.
No current job is submitted, canceled, held, reprioritized or modified by this
documentation work.

## 17. Progress, reporting, and diagnostics

Provide read-only CLI operations from the beginning of implementation:
registry, describe, dry-run, progress, results, verify, and explicit resume-plan.
They must authenticate whichever claims their output makes without triggering
inference, training, submission, source mutation or bank rebuilding.
Label reports that validate retained metadata only versus full payload audits;
do not claim one from the other.

Progress includes task/attempt identity, accepted job ID if known, producer
availability, committed epochs, current stage, best provisional metrics and
last durable log marker. Queue status and saved fit progress are separate
observations. Refresh current scheduler/accounting if reporting live state;
do not reuse handoff snapshots as current telemetry.

Results includes every planned row and seed:
- pending, blocked-by-technical-parent, running/provisional, failed-startup,
  incomplete-training, trained-unpublished, export-failed, or published;
- selected epoch/readout, absolute metrics and matched B03 delta;
- same-seed/readout recovery with explicit missing references;
- target sources, slot counts, exact plateau/ramp coefficients, source hashes;
- finite scientific underperformance, censoring, costs and late-window retention.

A missing seed is null, not zero or a negative result. A20-epoch log is not
a certified native export. Readouts/repairs are not additional seeds.

Use fixed TRAIN probe identities, independent of model/auxiliary RNG, at
epochs 1,4,8,12,16,20. Log CE/base-embedding/contrastive/new-family weighted losses,
per-family encoder gradient norms and cosines with CE, and native versus
auxiliary parameter counts. Preserve modes, buffers, RNG and optimizer state
around probes. Zero norms produce null cosines. Loss magnitudes are not gradient
magnitudes, and gradient norms are not AdamW update magnitudes.

Do not introduce a new cloned-optimizer causal probe campaign implicitly.
Saved optimizer states and these observations can support later registered
mechanism analyses. Compare target diversity, transfer gain and input coverage
without asserting that any correlation proves useful physics transfer.

## 18. Tests and acceptance matrix

Follow [the repository testing ladder](../TESTING.md). Required focused tests:

### 18.1 Registry, coefficients, permissions

- 24 unique teacher/reference fits, 49 unique HLT configurations, 98 unique
 student IDs, 122 total; no T12/Q09/Q10 teacher fits.
- Only the agreed lower-weight IDs exist; coefficients are10/5, never2.5.
- All mixture rational sums equal10; multi-summary/class reductions preserve
 total family weight; B04/B05 ramp matched extra5/10.
- All scientific students export the same native six-logit architecture.
- Old eleven-class, natural FullStat, old EMA-target and new RAW-target artifacts
 fail cross-contract reuse.
- True labels influence Q09/Q07 losses only; source metadata cannot reach
 model inputs; sealed roles fail through library APIs as well as CLIs.

### 18.2 Trees and physical models

- Hand-calculated two/three/four-leaf C/A examples, E-scheme conservation,
 deterministic exact ties, physical-key permutation invariance, zero-pT leaves,
 zero separation, mass roundoff policy, wrapped angles, one-leaf readout.
- All N leaves accounted for and N-1 splits for N>=1; no hidden filtering.
- Primary-chain membership and T05's two classifier-connected outputs.
- T06/T07 paired weights, geometric versus learned graphs, k clipping, no padded
 neighbors, ties and exact chunked-versus-unchunked parity.
- PFN sum/padding/permutation behavior; EFN zero-energy and controlled collinear
 splitting/soft-particle continuity; no forbidden features in T10.
- Lorentz block covariance/invariant readout, permutation/padding, full-pair
 chunk parity and physical versus learned-coordinate validation separation.

### 18.3 Class-query architecture and loss algebra

- All class/slot shapes, shared pooling parameters, independent slot projections,
 no true-class forward dependency, and every exported vector on classifier path.
- Q02/Q03/Q04 target-coordinate budgets and correct slot/class denominators.
- Q05 50/50 global/class budget, not seven equally weighted summaries.
- Q06 stable mean BCE and common softmax selection convention.
- Q07 binary masks, per-pair averaging and globally reduced conditional means.
- Q08 communication after pooling; no accidental communication in Q01-Q07.
- Q09 unique {label,0} mask, explicit zero gradients and AdamW behavior.
- Q10/B07 initial-state identity, expected gradient routes, auxiliary stripping.
- B06/Q01 head identity and duplicate-global targets, not relabeled Q targets.

### 18.4 Banks, sampler and initialization

- FP64 equal-jet TRAIN moments, all-class slot statistics, zero-variance floor,
 FP32 export, exact aliases, checkpoint/tap binding, raw witnesses and corruption.
- Six-class CPU/GPU sampler parity, repeated-anchor streams,820-capacity guard,
 inclusive hard ranks 257..1024, unique exclusions, partial batches and zero keys.
- Canonical native/base heads/data/RNG match across all same-seed students;
 auxiliary construction and diagnostic probes do not advance native RNG.
- Selected wrapper/native predictions strictly reload; deployment works without
 any teacher, bank, labels or graph cache.

### 18.5 Training and execution

- Draw-endpoint LR/ramp and tail64,93760 updates,12000000 draws.
- Twenty tiny synthetic epochs and poor finite outputs complete every row.
- Exact restart at multiple boundaries, selected state/EMA/BN equivalence,
 no updates in export-only recovery, source/bank mismatch rejection.
- RAW versus EMA05 separation and both-seed/readout reference matching.
- World1/full-batch reference versus any proposed distributed profile, including
 global BN, sample-weighted sums and Q07 global denominators.
- Complete dry DAG, no performance dependencies, producer bank completion,
 admission failures, accepted-ID ambiguity, detached release, partial reporting.
- Atomic corruption/interruption injection and own-root-only retention.
- Full pure-Python registry/link audit; installed-Weaver authoritative FP32 parity;
 genuine Hydra real-data production-worker miniature with actual-parent checks.

Do not generate persistent full-size local checkpoint fixtures. Use tiny
synthetic backbones for full 122 registry path coverage and separate bounded
real-Weaver tests. Passing local tests is not real Hydra readiness.

## 19. Implementation sequence and completion gates

### Block A: registry, contracts, source audit

Create the new versioned package, exact registry and contract validators.
Expand the appendix's executable-design registry and prove count/weight/dependency
tests before implementing models. Audit proposed donor/upstream source and
licenses; record copied donor files and their actual commits only when copied.

Gate: no unbound scientific row, source role, loss coefficient or model-input
capability; all 122 IDs and aliases mechanically verified.

### Block B: data and full-support representations

Implement population binding, capability readers, canonical physical conversion,
full C/A tree and graph caches. Reproduce HLT input bytes and existing native
frontends from the authenticated600k preparation. Do not copy the old
zero-pT-dropping clustering helper as if it met the new contract.

Gate: tree/reference/property tests, role isolation, full counts, cache hashes
and corruption/resume tests pass.

### Block C: native foundation and Family 1 teachers

Implement new six-class OFFLINE/U100/CONCAT/FUSION ownership, RAW bank policy,
graph/tree/set/Lorentz adapters and connected target taps.
Use real installed-Weaver parity for native and FUSION code.
Scientific teacher fits wait for qualification; implementation tests use
disposable weights only.

Gate: each model has complete architecture/input/target schemas, finite
forward/backward, classifier-connected exports and strict reload tests.

### Block D: class-query teachers and student losses

Implement Q01-Q08 plus Q09/Q10 reuse, controls, pooled/query auxiliary graphs,
normalization and all mathematical reductions. Add T/Q mixture composition
through the same reusable loss interface; no campaign-specific loss copies.

Gate: exact coefficient/gradient and native-export parity; B06/Q01 and B07/Q10
matching controls; class/slot ordering and bank roundtrips.

### Block E: training, readouts, diagnostics and metrics

Implement single whole-fit production workers, six-class sampler, exact
restart, RAW/EMA05, saved-prediction reports and uncertainty.
Run tiny end-to-end122-path synthetic coverage with deliberately poor targets.

Gate: all local ladder layers through synthetic execution pass; no scientific
quality gate; no native inference dependency on auxiliary artifacts.

### Block F: Hydra orchestration and qualification

Implement new immutable SPEC/COMMAND_PLAN, measured resource/storage admission,
durable release, exact ID journaling and partial results.
Pin clean pushed source and qualified environment. Run the genuine Hydra
miniature, exact actual-parent startup checks, and full dry run.

Gate: all technical evidence exists with explicit counts/limitations, and a
concrete complete submission plan is ready for the user's final authorization.
Do not claim queued science merely because this document or code exists.

### Block G: separately authorized scientific execution

After the required explicit live authorization, release all 122 registered
fits with only genuine dependencies. Read partial results without changing
the registry. Preserve scientific disappointments and technical missing cells.
Consolidate validation evidence before choosing any later third seed,
teacher-seed repetition, HLT-tree/ensemble control or full-data campaign.

Gate: every registered slot is accounted for with authenticated terminal
scientific/technical status; published results and missing outcomes remain
distinct. Final-test access remains false.

After each material block update HANDOFF with actual files, donor commits,
contract versions, focused results, genuine validation and exact next blocker.

## 20. Source map, licensing and references

Documentation inspection base: repository HEAD
e1ec5184f9d4ee7b315590a04cde03096017c0f5.
The worktree contains pre-existing user changes. This hash identifies the
inspection baseline, not an attestation that dirty files equal that commit.
A later implementation must pin its own clean source and exact consumed-file
hashes, including any deliberately adopted user changes.

Prospective internal donors:
- luka_balanced_reconstruction_hydra/{population,inputs,training,readouts}.py:
  membership, HLT bytes, draw clock and native EMA/BN patterns; no reconstruction.
- luka_sixclass_balanced_oscar/{sampling,model,reporting}.py:
  six-class sampling/frontend/metric semantics; strip unrelated ladder/KD code.
- luka_fullstat_multiview/{views,model,fusion,targets}.py and
  luka_u100_multiview/teachers.py: multiset/fusion/taps; new ownership and roles.
- luka_u100_contrastive/{sampling,losses}.py and luka_fullstat_multi3_contrastive/:
  objective/candidate ordering; new six-class sampler and deterministic profile.
- luka_fullsim/{particles,stage2}.py: validated units, PID/charge/track conventions.
- luka_pretext_structure_hydra/structure.py: physical helpers/slow reference
  ideas only; its existing cluster function excludes zero-pT leaves and its
  branches function summarizes only the primary sequence.
- luka_subclass_ddp_hydra/distributed.py: observations and global reductions,
  only if a separately qualified multi-GPU profile is implemented.

These are prospective donors, not migrated files. No LEGACY_SOURCE_MAP entry
may claim a copy that has not occurred. During implementation record actual
file paths, source commits, license obligations and semantic changes there.

External mathematical/model references:
[LundNet](https://arxiv.org/abs/2012.08526),
[ParticleNet](https://arxiv.org/abs/1902.08570),
[PFN/EFN](https://arxiv.org/abs/1810.05165),
[LorentzNet](https://arxiv.org/abs/2201.08187), and
[class-query pooling precedent](https://arxiv.org/abs/2107.10834).
Their reported gains are not evidence of TD600K transfer or predicted recovery.
Audit exact upstream revisions/licenses before any port. Do not vendor mutable
HEAD, execute network installation on workers, or advertise campaign adaptations
as exact published benchmark reproductions.

## 21. Frozen choices versus measurements still required

Frozen here: 122 scientific fits; both student seeds; teacher identities and
aliases; six-class membership; native deployment; complete support; target
geometries; loss objectives/reductions; main 10/lower 5; mixture fractions;
RAW targets/primary; EMA05 companion; draw clocks/schedule; selection and metrics;
absence of performance gates, test access and reconstructed-particle objectives.

Implementation/measurement requirements that remain unfulfilled today:
completion of the new package/contracts/tests; audited dependency/source/license pins;
source-authenticated physical export availability; benchmarked GPU/CPU/RAM/time;
measured total peak quota/storage; real Hydra production miniatures; installed-
Weaver acceptance for the new wrappers; complete dry plan and submission
authorization. These are not missing scientific result rows or permission to
silently substitute a different method.

If any architectural/numerical default above proves technically unsuitable,
revise its explicit version and affected registry before science. Do not edit an
existing scientific spec, silently skip that row or choose a replacement based
on validation performance.

## 22. Original documentation-only completion evidence

Completed locally on 2026-12-11:

- Four existing focused checks passed in the tagging-hlt scientific environment:
  FullStat multiview registered science, Multi3+C scientific recipe, 600k
  matrix/clock/teacher semantics, and required repository scaffold.
- The registry/alias/coefficient/count/storage/local-link audit passed:
  24 teacher/reference fits, 49 HLT configurations, 98 student fits, 122 total;
  eleven fixed mixtures; main 10/lower 5; 8064 normalized target coordinates and
  19353600000 dense FP32 embedding bytes. A separate 122-node dependency closure/acyclicity audit also passed.
- Three additional existing model/deployment test cases failed at import
  because Weaver is absent from tagging-hlt. They did not execute model checks.
  The shell's default Python also lacks NumPy/package setup; it is not the
  scientific environment. No dependency was installed or runtime code changed.
- Scoped documentation verification passed for eleven new local Markdown links,
  balanced fences, list syntax and preservation of all pre-existing index/
  handoff bytes. Final whitespace verification is recorded in the task report.

There is no new runtime implementation, implemented schema, migrated donor
file, installed-Weaver acceptance, Hydra miniature, measured resource request,
remote artifact authentication or submitted scientific job from this task.
Prospective source references above are not donor migrations.
Next implementation task is Block A, not a campaign launch.

## Appendix A. Machine-readable design registry

This JSON is a documentation fixture for mechanical auditing and subsequent
implementation. It is not a published campaign_spec.json or a runtime
authorization. Expand every student template over student_seeds, suffixing
_s<seed>; teacher IDs are already concrete. Resolve aliases before determining
producer dependencies and target-coordinate storage. Group weights multiply
the hierarchical losses defined above, not each raw output vector separately.

~~~json
{
  "format": "TD600K_DESIGN_REGISTRY/v1",
  "design_only": true,
  "student_seeds": [
    10,
    11
  ],
  "expected_counts": {
    "teachers": 24,
    "student_configurations": 49,
    "students": 98,
    "total_scientific_fits": 122
  },
  "teacher_readout": "RAW",
  "primary_student_readout": "RAW",
  "companion_readout": "EMA05",
  "new_main_budget": [
    10,
    1
  ],
  "new_lower_budget": [
    5,
    1
  ],
  "bank_aliases": {
    "T12": "O",
    "Q09": "Q01",
    "Q10": "Q01",
    "O_REPEAT_POOL": "O",
    "O_REPEAT_QUERY": "O"
  },
  "bank_coordinates": {
    "O": 128,
    "U": 128,
    "C": 128,
    "F": 128,
    "T01": 128,
    "T02": 128,
    "T03": 128,
    "T04": 128,
    "T05": 256,
    "T06": 128,
    "T07": 128,
    "T08": 256,
    "T09": 128,
    "T10": 128,
    "T11": 128,
    "Q01": 768,
    "Q02": 384,
    "Q03": 768,
    "Q04": 768,
    "Q05": 896,
    "Q06": 768,
    "Q07": 768,
    "Q08": 768
  },
  "teachers": [
    {
      "id": "teacher_OFFLINE_s10",
      "bank": "O",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_OFFLINE_s11",
      "bank": null,
      "seed": 11,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_U100_s10",
      "bank": "U",
      "seed": 10,
      "view": "U100",
      "objectives": {
        "CE": [
          1,
          4
        ],
        "KD": [
          3,
          4
        ]
      },
      "logit_parent": "teacher_OFFLINE_s10"
    },
    {
      "id": "teacher_CONCAT_s10",
      "bank": "C",
      "seed": 10,
      "view": "CONCAT",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_FUSION_s10",
      "bank": "F",
      "seed": 10,
      "view": "HLT_PLUS_OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T01_s10",
      "bank": "T01",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T02_s10",
      "bank": "T02",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T03_s10",
      "bank": "T03",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T04_s10",
      "bank": "T04",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T05_s10",
      "bank": "T05",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T06_s10",
      "bank": "T06",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T07_s10",
      "bank": "T07",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T08_s10",
      "bank": "T08",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T09_s10",
      "bank": "T09",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T10_s10",
      "bank": "T10",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_T11_s10",
      "bank": "T11",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_Q01_s10",
      "bank": "Q01",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_Q02_s10",
      "bank": "Q02",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_Q03_s10",
      "bank": "Q03",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_Q04_s10",
      "bank": "Q04",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_Q05_s10",
      "bank": "Q05",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_Q06_s10",
      "bank": "Q06",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "mean_OVR_BCE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_Q07_s10",
      "bank": "Q07",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ],
        "mean_signal_QCD_BCE": [
          1,
          1
        ]
      }
    },
    {
      "id": "teacher_Q08_s10",
      "bank": "Q08",
      "seed": 10,
      "view": "OFFLINE",
      "objectives": {
        "CE": [
          1,
          1
        ]
      }
    }
  ],
  "student_templates": [
    {
      "id": "B00",
      "base": "CE",
      "groups": [],
      "control": null
    },
    {
      "id": "B01",
      "base": "W5",
      "groups": [],
      "control": null
    },
    {
      "id": "B02",
      "base": "MULTI3",
      "groups": [],
      "control": null
    },
    {
      "id": "B03",
      "base": "MULTI3_C",
      "groups": [],
      "control": null
    },
    {
      "id": "B04",
      "base": "MULTI3_C",
      "groups": [],
      "existing_increment": [
        5,
        1
      ]
    },
    {
      "id": "B05",
      "base": "MULTI3_C",
      "groups": [],
      "existing_increment": [
        10,
        1
      ]
    },
    {
      "id": "B06",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "O_REPEAT_POOL",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "B07",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "O_REPEAT_QUERY",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T01_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T01",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T02_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T03_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T03",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T04_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T04",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T05_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T05",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T06_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T06",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T07_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T07",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T08_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T08",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T09_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T09",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T10_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T10",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T11_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T11",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T12_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T12",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "T02_W05",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            5,
            1
          ]
        }
      ]
    },
    {
      "id": "T04_W05",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T04",
          "weight": [
            5,
            1
          ]
        }
      ]
    },
    {
      "id": "T06_W05",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T06",
          "weight": [
            5,
            1
          ]
        }
      ]
    },
    {
      "id": "T09_W05",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T09",
          "weight": [
            5,
            1
          ]
        }
      ]
    },
    {
      "id": "Q01_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q01",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q02_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q02",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q03_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q03",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q04_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q04",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q05_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q05",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q06_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q06",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q07_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q07",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q08_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q08",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q09_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q09",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q10_W10",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q10",
          "weight": [
            10,
            1
          ]
        }
      ]
    },
    {
      "id": "Q01_W05",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q01",
          "weight": [
            5,
            1
          ]
        }
      ]
    },
    {
      "id": "Q03_W05",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q03",
          "weight": [
            5,
            1
          ]
        }
      ]
    },
    {
      "id": "Q05_W05",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q05",
          "weight": [
            5,
            1
          ]
        }
      ]
    },
    {
      "id": "Q07_W05",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "Q07",
          "weight": [
            5,
            1
          ]
        }
      ]
    },
    {
      "id": "F1-C01",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            2
          ]
        },
        {
          "target": "T06",
          "weight": [
            10,
            2
          ]
        }
      ]
    },
    {
      "id": "F1-C02",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            2
          ]
        },
        {
          "target": "T04",
          "weight": [
            10,
            2
          ]
        }
      ]
    },
    {
      "id": "F1-C03",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            2
          ]
        },
        {
          "target": "T09",
          "weight": [
            10,
            2
          ]
        }
      ]
    },
    {
      "id": "F1-C04",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            2
          ]
        },
        {
          "target": "T10",
          "weight": [
            10,
            2
          ]
        }
      ]
    },
    {
      "id": "F1-C05",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T06",
          "weight": [
            10,
            2
          ]
        },
        {
          "target": "T10",
          "weight": [
            10,
            2
          ]
        }
      ]
    },
    {
      "id": "F1-C06",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            3
          ]
        },
        {
          "target": "T06",
          "weight": [
            10,
            3
          ]
        },
        {
          "target": "T10",
          "weight": [
            10,
            3
          ]
        }
      ]
    },
    {
      "id": "F1-C07",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            3
          ]
        },
        {
          "target": "T06",
          "weight": [
            10,
            3
          ]
        },
        {
          "target": "T11",
          "weight": [
            10,
            3
          ]
        }
      ]
    },
    {
      "id": "F1-C08",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            5
          ]
        },
        {
          "target": "T06",
          "weight": [
            10,
            5
          ]
        },
        {
          "target": "T09",
          "weight": [
            10,
            5
          ]
        },
        {
          "target": "T10",
          "weight": [
            10,
            5
          ]
        },
        {
          "target": "T11",
          "weight": [
            10,
            5
          ]
        }
      ]
    },
    {
      "id": "X-C01",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            2
          ]
        },
        {
          "target": "Q01",
          "weight": [
            10,
            2
          ]
        }
      ]
    },
    {
      "id": "X-C02",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T06",
          "weight": [
            10,
            2
          ]
        },
        {
          "target": "Q01",
          "weight": [
            10,
            2
          ]
        }
      ]
    },
    {
      "id": "X-C03",
      "base": "MULTI3_C",
      "groups": [
        {
          "target": "T02",
          "weight": [
            10,
            3
          ]
        },
        {
          "target": "T06",
          "weight": [
            10,
            3
          ]
        },
        {
          "target": "Q01",
          "weight": [
            10,
            3
          ]
        }
      ]
    }
  ]
}
~~~

The implemented registry must reproduce this exact expansion and its scientific
semantics. Do not replace it with a validation-driven search or count a retry
as a new template. Expected metadata and numerical probes remain separate
artifacts; this JSON cannot certify any scientific execution.
