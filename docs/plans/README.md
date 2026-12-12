# Scientific Implementation Plans

The [Hydra 600k target-diversity implementation plan](LUKA_TARGET_DIVERSITY_600K_HYDRA_IMPLEMENTATION_PLAN.md)
fixes the proposed two-family, 122-fit campaign: 24 teacher/reference fits and
49 HLT configurations at two seeds. It specifies the fresh Multi3+C analogue,
full-tree/graph/set/Lorentz offline targets, class-query vectors, eleven mixtures,
weight-10 main and weight-5 companion budgets, unchanged native HLT deployment,
versioned artifact/DAG requirements and qualification gates. Its machine-readable
appendix is a design registry, not an executable or submitted campaign.
The [implementation evidence](../LUKA_TARGET_DIVERSITY_600K_HYDRA_VALIDATION.md)
records current tested components and the remaining production/qualification work.

The [600k D20 strength/timing/normalization plan](LUKA_D20_600K_STRENGTH_TIMING_NORMALIZATION_PROPOSAL.md)
describes four additional weight-sweep fits and ten timing fits at the
original seeds10/11, twelve solution-oriented fits, two checkpoint-mixing
evaluation jobs and delayed EMA companions within the new fits. Adaptive
gradient strength, paired encoder LR, projection and decoder catch-up target
robust RAW gains; 65% recovery remains a research target. Further normalization
jobs remain TBD. Its saved-metadata audit
shows that RAW_BN preserves the seed-10 reconstruction gain and dip; this is
an evidence record. Its isolated implementation and technical acceptance path
are documented in the [follow-up runbook](../LUKA_D20_600K_FOLLOWUP_RUNBOOK.md);
no scientific fits were submitted during implementation.

The [controlled600k D20 replay plan](LUKA_D20_600K_REPLAY_PLAN.md) defines26
whole fits at the original two seeds, same-seed teachers, encoder ON/OFF,
execution repeats, embedding/LR controls and targeted schedule/alignment tests.
It restores the original600k/B128/coreLR3e-4 recipe and preserves active jobs.

The [D20 encoder-update diagnostic](LUKA_D20_ENCODER_UPDATES_HYDRA_PLAN.md)
is an isolated TRAIN-only observation of current full checkpoints, with saved
optimizer/RNG counterfactual steps and one short four-GTX1080Ti probe job.

The [D20_EMB0 Hydra follow-up](LUKA_D20_EMB0_HYDRA_PLAN.md) adds three fresh
full-population reconstruction-only seeds, zero embedding from epoch1, RAW/EMA,
and one uninterrupted four-GTX1080Ti allocation per fit. Existing jobs and
campaign artifacts remain untouched; its runbook has the deployment commands.

The [embedding-assistant, response and regional-target campaign](LUKA_EMBEDDING_BRIDGE_RESPONSE_REGION_HYDRA_PLAN.md)
is implemented as a 30-fit screen for two-GTX1080Ti Hydra execution.
It specifies three fixed-U100-space assistant ladders, shared-teacher response
targets, regional embedding supervision, matched controls, exact losses,
resource qualification and a durable automatic-release DAG. The
[queue runbook](../LUKA_EMBEDDING_BRIDGE_HYDRA_RUNBOOK.md) and
[validation record](../LUKA_EMBEDDING_BRIDGE_HYDRA_VALIDATION.md) distinguish
local queue readiness from the real Hydra acceptance still required.

The [direct OFFLINE reconstruction follow-up](LUKA_DIRECT_OFFLINE_RECONSTRUCTION_IMPLEMENTATION_PLAN.md)
specifies twelve implemented R fits on top of native CE+U100-w5. It compares global
and global-plus-particle-token decoders, preserves complete source collections,
defines one-to-one matching and mixed-field losses, and includes replicated
main arms, weights, whole-jet consistency and HLT-source controls. It maps the
work onto the existing Hydra stack and requires a separate measured setup.
See its [Hydra runbook](../LUKA_DIRECT_OFFLINE_RECONSTRUCTION_RUNBOOK.md) and
[validation evidence](../LUKA_DIRECT_OFFLINE_RECONSTRUCTION_VALIDATION.md).
The original forty-row campaign stays separate; no remote R jobs were submitted locally.

The [next supervision ideas draft](LUKA_NEXT_SUPERVISION_CAMPAIGN_IDEAS.md)
starts an expandable campaign proposal with mixture-density prediction of U100
jet embeddings, global-HLT-conditioned OFFLINE set denoising, a learned
HLT/OFFLINE compatibility judge, structured OFFLINE questions, particle-soup
membership, intact pair/triplet membership and learned offline pattern frequencies.
Particle soup was prioritized within that screen and includes several negative sampling
laws. Every proposed arm retains native CE+U100-w5. Preferred configurations, ablations, data needs
and implementation references are documented. Group A has an additive
[Hydra implementation and runbook](../LUKA_NEXT_SUPERVISION_GROUP_A_RUNBOOK.md);
Group B now extends that foundation with9 structured-target fits and its own
[Brown runbook](../LUKA_NEXT_SUPERVISION_GROUP_B_RUNBOOK.md). Group C now adds
seven D/S fits through the same foundation and its own
[Brown runbook](../LUKA_NEXT_SUPERVISION_GROUP_C_RUNBOOK.md). All selected
methods are implemented; additive A/B/C release scopes require separate real
setup acceptance. A combined full40 execution manifest remains a separate step.

The [three-group implementation proposal](LUKA_SEVEN_CANDIDATE_IMPLEMENTATION_PLAN.md)
selects38 candidate/control configurations plus2 shared native reference rows
from that wider catalog. Compatibility/membership, structured targets and
probabilistic objectives form the implementation groups. Queue preferences
interleave all seven families, with their preferred setups first. Every science
fit is submitted independently, with no dependencies between fits or family
lanes. Read-only partial results/progress are required from the campaign's start.

The [shared-message Hydra plan](LUKA_SHARED_MESSAGE_HYDRA_PLAN.md) registers twelve
fresh HLT CE+U100-w5 fits on RTX A6000. It tests jointly learned HLT/privileged
messages with a shared downstream classifier, against the same HLT attention
predictor without privileged messages, plus weight, seed and fade ablations.
See the [runbook](../LUKA_SHARED_MESSAGE_HYDRA_RUNBOOK.md).

The [Brown CS Hydra port](LUKA_U100_PAIR_HYDRA_PLAN.md) preserves the four U100
correction fits while consuming the verified compact transfer. It uses a separate
pinned environment, native-control portability checks and genuine shared setup
before two L40 fit lanes. See the [runbook](../LUKA_U100_PAIR_HYDRA_RUNBOOK.md).

The [serial contrastive continuation](LUKA_U100_CONTRASTIVE_SERIAL_PLAN.md)
amends the original identification screen for remaining fits: one debug lane,
min15/max30 epochs with validation-AUC patience5, durable best checkpoints,
and the unchanged30-epoch learning-rate schedule. It reuses successful431341db
targets, measured resources and completed fits. The detached transition replaces
pending old campaign jobs only and lets running fits publish their results.
See the [runbook](../LUKA_U100_CONTRASTIVE_SERIAL_RUNBOOK.md); no new setup or
preflight is scheduled, and historical30-epoch results remain explicitly labelled.

The [U100 particle/pair correction plan](LUKA_U100_PARTICLE_PAIR_CORRECTION_PLAN.md)
specifies four new debug fits that each add to CE1/U100 embedding5: direct pair
prediction, corrected particles, corrected particles with derived-pair supervision,
and independent particle/pair branches. Compare their additional recovery against
the completed u100_w5_s0 reference (job 21993056), reused without retraining or
another reference job. Corrections guide later attention and remain in HLT-only
deployment. The additive implementation and
[v1 contract](../contracts/LUKA_U100_PAIR_CORRECTION.md) now provide an automatic
shared-setup-to-science debug workflow; see the
[runbook](../LUKA_U100_PAIR_CORRECTION_RUNBOOK.md). New-model remote resource
acceptance remains inside the shared setup, before the four scientific fits.

The [U100 plus paired OFFLINE identification study](LUKA_U100_OFFLINE_CONTRASTIVE_PLAN.md)
preserves CE1/U100 embedding5 and tests eighteen independent matching-head fits
plus two fresh controls on the original small-data split. The
[debug runbook](../LUKA_U100_CONTRASTIVE_RUNBOOK.md) provides one shared setup
followed automatically by twenty ranked students in two lanes and a report.
Real sampling-inclusive resource admission precedes scientific submission.

The [FullStat three-teacher multiview study](LUKA_FULLSTAT_MULTIVIEW_PLAN.md)
adapts CONCAT and cross-attention FUSION teachers to Oscar 3M/500k, 20 epochs.
One native HLT student predicts their embeddings and the original U100 teacher's
embedding, with CE1 and total embedding10 split equally. Prediction heads are
removed at inference. Its [runbook](../LUKA_FULLSTAT_MULTIVIEW_RUNBOOK.md) provides
a detached three-fit launch with inline technical checks and no separate preflight.

The [FullStat retained U100 predictor](LUKA_FULLSTAT_RETAINED_PLAN.md) adapts
the retained multiview arm to Oscar, with 3M TRAIN/500k validation and 20 epochs.
It queues CE1/embedding5 first, then the same expanded HLT-only architecture
with CE only. Both deploy the predictor and combined classifier. The completed
corrected readout authenticates original U100 targets and Oscar resources;
bounded checks run inside each fit, with no standalone preflight. The
[runbook](../LUKA_FULLSTAT_RETAINED_RUNBOOK.md) supplies a detached two-job launch.

The [FullStat U100 frozen-readout CE adaptation](LUKA_FULLSTAT_READOUT_PLAN.md)
registers one fresh HLT-only Oscar student on the existing 3M TRAIN / 500k
validation split, with 20 epochs and the original FullStat U100-w5 teacher/bank.
It adds ramped CE through the frozen U100 classifier to CE1/embedding5 and
reuses historical U100-w5 results. Inline checks precede training in the same
job; [the runbook](../LUKA_FULLSTAT_READOUT_RUNBOOK.md) provides a detached launch.

The [U100-centered multiview embedding/readout design](LUKA_U100_MULTIVIEW_READOUT_PLAN.md)
specifies an implemented staged SPORC/debug screen: two fresh untagged-concatenation and
HLT-anchored cross-attention oracle teachers, seven core HLT student fits, and
one retained-predictor capacity control. It fixes total embedding weight 5 and
isolates frozen-classifier CE/KD and expanded HLT-only inference. The
[runbook](../LUKA_U100_MULTIVIEW_RUNBOOK.md) queues real debug acceptance first,
then a separately reviewed measured science DAG. Historical U100 artifacts and
all other campaigns remain unchanged; remote acceptance is not yet claimed.

The [dz-fix fixed-slot K=2 concatenation ladder](JETCLASS2_DZFIX_FIXED_SLOT_CONCAT_K2_LADDER_PLAN.md)
records a separate one-encoder study: one original HLT slot plus two
salience-matched rich slots per HLT particle, fixed threefold support, rich-only
overflow cropping, the fixed D100 -> D075 -> D050 -> D025 -> D000 ladder,
an HLT x3 endpoint, and final KD into HLT x1. D100 is native offline + HLT +
fillers, not the old persistent-U000 multiset. Its isolated ten-fit
[debug-only staged campaign](../contracts/JETCLASS2_DZFIX_CONCAT_K2.md)
is implemented; fresh expanded-input GPU acceptance must pass before science.
The
[local 6.86M-jet count audit](../JETCLASS2_DZFIX_K2_CAPACITY_AUDIT.md) found
0.4731% overflow overall but substantial class-dependent tails. Exact new K2
preparation and expanded-input resource acceptance run in the new workflow;
neither old one-to-one maps nor old GPU acceptance are reused.

The isolated [dz-fix fusion-to-fusion coarse chain](JETCLASS2_DZFIX_FUSION_CHAIN_500K_PLAN.md)
reuses selected matching, not CMS checkpoints: 500k/1M/1M, fresh U000 and first
fusion, five adjacent pairs, then direct and same-view-bridge single-D000
endings. All new jobs run on SPORC/debug behind their own real GPU gate.

The active [JetClass2 Delphes 20260918 dz-fix 500k migration](JETCLASS2_DELPHES_DZFIX_500K_MIGRATION_PLAN.md)
freezes a capacity-safe partial producer snapshot, re-inventories and verifies
it on SPORC, then rebuilds the TRAIN_500K salience screen and three-spine
campaign without reusing old dataset-bound artifacts. Old jobs remain untouched
until the new snapshot, screen, and production dry run are authenticated.

The [CMS-calibrated JetClass2 HLT response comparison](CMS_CALIBRATED_JETCLASS2_HLT_RESPONSE_THREE_FAMILY_IMPLEMENTATION_PLAN.md)
specifies an isolated CPU-only SPORC calibration study: three response families,
nine candidates at three data budgets, at least 2M CMS fitting jets plus separate
selection/confirmation files, fixed-key response replicas, and offline-only
JetClass2 transfer. It is a detailed design, not an implemented or authorized
live campaign; existing CMS and JetClass2 experiments are unchanged.

The isolated [native-CMS salience learned dense ladder](CMS_SALIENCE_LEARNED_DENSE_500K_PLAN.md)
specifies one Strategy-B dense spine on original CMS/Scouting data with
500k/250k/250k role budgets, fresh references and direct KD on SPORC A100.
Its [contract](../contracts/CMS_SALIENCE_LEARNED_DENSE.md) is distinct from
the existing JetClass2 and full-population Tigris campaigns.

The standalone
[JetClass2 Delphes offline auxiliary-supervision 500k plan](JETCLASS2_DELPHES_OFFLINE_AUXILIARY_SUPERVISION_500K_PLAN.md)
specifies CE, offline composition, offline structure, and combined supervision
for a single HLT-only classifier: ten loss-weight discovery fits, then twelve
matched-seed confirmation fits. It freezes targets/losses, internal validation
roles, deployment isolation, compact storage and real-A100 readiness gates.
Its [isolated implementation contract](../contracts/JETCLASS2_DELPHES_OFFLINE_AUXILIARY_SUPERVISION.md)
documents staged queue tooling, local evidence and the remaining genuine
installed-Weaver/A100 gate. No jobs have been submitted by this implementation;
it does not alter the separate migration or any existing ladder.

The [JetClass2 Delphes dataset migration plan](JETCLASS2_DELPHES_DATASET_MIGRATION_IMPLEMENTATION_PLAN.md)
records the September 10 production's local audit, implemented 11-class/common-input
adapter, provisional producer assumptions, file-group splits, fresh HLT/offline
references, and the route to a separately versioned four-spine campaign. The
[local implementation contract](../contracts/JETCLASS2_DELPHES.md) distinguishes
tested preparation/training/orchestration code from the remaining remote
preparation and real-Weaver/A100 gates on SPORC. No job submission is authorized by these documents.

The additive
[TRI60 D000 matched-seed diversity ablation](HCWDL_TRI60_D000_SD5_ABLATION_PLAN.md)
re-fits the five frozen LOGIT D000 teacher edges with the exact five distinct
CE5 seed domains, then evaluates one fixed uniform validation-only ensemble.
It changes only stochastic domains, launches all five fits in parallel, and
cannot mutate or depend on the running TRI60, dense, or CE5 jobs. Its contract
and launch procedure are in the
[contract companion](../contracts/HCWDL_TRI60_D000_SD5_ABLATION.md) and
[runbook](../HCWDL_TRI60_D000_SD5_ABLATION_RUNBOOK.md).

The additive
[TRI60 dense-extension plan](HCWDL_MHPE_TRI60_DENSE_EXTENSION_PLAN.md)
reuses exact completed specialists from the running full-data campaign while
adding LOGIT D083/D050/D017 and RSET/RREL D075/D025 ensemble stages. It owns a
separate immutable graph, root, job namespace, ledger, source-completion gate,
and recovery path; it cannot mutate or control the running source campaign.
Its contracts and queue procedure are in the
[contract companion](../contracts/HCWDL_MHPE_TRI60_DENSE_EXTENSION.md) and
[runbook](../HCWDL_MHPE_TRI60_DENSE_EXTENSION_RUNBOOK.md).

The implementation-authoritative
[full-data three-track 60-pass ensemble-compression plan](HCWDL_MHPE_THREE_TRACK_60E_FULL_IMPLEMENTATION_PLAN.md)
defines one shared fresh U000 root, a full triangular LOGIT ladder, shorter
triangular RSET and RREL ladders, fixed within-track probability ensembles,
and an `M1_LOGIT + M1_RSET + M1_RREL -> M1E -> M2` HLT-only compression.
It freezes 32 fresh fits, 12 reducers, batch size 256, 60 passes, RAM-only
representation targets, durable compact probability banks, disabled rolling
resumes, and parallel full-data execution under one immutable campaign DAG.
Its reusable identities and operational handoff are in the
[contract companion](../contracts/HCWDL_MHPE_THREE_TRACK_60E_FULL.md) and
[source-pinned runbook](../HCWDL_MHPE_THREE_TRACK_60E_FULL_RUNBOOK.md).

The additive
[TRI60 full-data CE60 control plan](HCWDL_MHPE_TRI60_CE60_CONTROL_PLAN.md)
registers the independent pass-matched exact-HLT CE-only comparator without
changing the immutable three-track graph.

The additive [HCWDL-MHPE refined continuation](HCWDL_MHPE_REFINED_CONTINUATION_300K60_PLAN.md)
tests an ensemble-refine-project route from the completed uniform 300k MHPE
campaign using seven new fits and three equal-component reducers.

Campaign-specific scientific plans live here. A plan must freeze scientific
meaning, controls, access rules, selection, metrics, artifacts, and execution
stages before implementation.

The original implemented campaign is the
[Scouting Particle-Matched Alpha-Repair Distillation plan](SCOUTING_ALPHA_REPAIR_DISTILLATION_OPTIMAL_CAMPAIGN.md).
The user explicitly invoked its implementation mandate on 2026-08-05. PMARD's
versioned contracts govern Scouting data, matching, repair, teachers, students,
selection, storage, and final-test access.

The completed precursor design is documented in the
[high-coverage HLT-to-offline matching research plan](HIGH_COVERAGE_HLT_OFFLINE_MATCHING_RESEARCH_PLAN.md).
It framed the correspondence, coverage, confidence, audit, endpoint, and
storage questions and remains the research record rather than a reinterpretation
of the fitted-strict pilot. The independently selected matcher and portable
handoff are now imported normatively by the successor ladder plan below.

The current active successor plan is the
[high-coverage cold/warm distillation ladder plan](HIGH_COVERAGE_COLD_WARM_DISTILLATION_LADDER.md)
on 2026-08-08. It fixes Shell Exact v1 as the primary endpoint, ports the
high-coverage completion-shell matcher, requires less than 10% overall token
dustbins on both selected train and validation roles, and defines complete cold
and warm ladders, a 60-pass/every-pass-validation protocol, AUC-first checkpoint
selection, a deferred immutable optimization recipe, one-time assignments, and
the final-test lock boundary. Its endpoint qualification is diagnostic rather
than a validation-driven repair selector. It does not reinterpret the original
PMARD pilot.

The implementation-authoritative supplemental
[HCWDL structural-feature homotopy plan](HCWDL_STRUCTURAL_FEATURE_HOMOTOPY_IMPLEMENTATION_PLAN.md)
defines the next validation-only 300k study. It adds a deeply specified
`TOFF -> U -> D100` structural-support bridge and compares a depth-matched
factorized `U then D` path with a joint `U+D` path. It explicitly
distinguishes the native two-stream TOFF oracle from the unified 21-channel P0
carrier, requires U100 to be byte-identical to existing D100 and both terminal
paths to be byte-identical HLT, registers stationary-depth controls, and never
reinterprets completed HCWDL or dense artifacts. Its presence authorizes
the implemented validation-only contract and local verification, not a live
campaign or final-test access. The reusable artifact identities are frozen in
the [structural-feature homotopy contract](../contracts/HCWDL_STRUCTURAL_FEATURE_HOMOTOPY.md),
and the source-pinned dry-run, smoke, monitoring, resource-capture, pilot, and
recovery procedure is in the
[structural-feature homotopy runbook](../HCWDL_STRUCTURAL_FEATURE_HOMOTOPY_RUNBOOK.md).

The implementation-authoritative successor
[HCWDL unified-root balanced homotopy plan](HCWDL_UNIFIED_BALANCED_HOMOTOPY_IMPLEMENTATION_PLAN.md)
defines a separate future campaign without changing the running HCWDL-UJ
execution. It promotes a CE-trained unified P0 model to the `U000` root,
replaces the cost-ordered U switch schedule with a deterministic balanced
atomic coordinate, and replaces confidence-warped D motion with uniform
continuous strength plus deterministic nested population-level switches for
discrete groups. It also freezes paired legacy-U and legacy-D ablations, a
sealed larger-data test boundary, and a six-arm concurrent
CE/parent-KD/grandparent-KD study sharing one authenticated U000 root. The
successor also records the user's explicit decision to carry forward prior
production-worker evidence instead of running another standalone smoke
campaign.
Its implemented reusable semantics are frozen in the
[unified-balanced homotopy contract](../contracts/HCWDL_UNIFIED_BALANCED_HOMOTOPY.md),
and its source-pinned foundation, six-arm submission, monitoring, recovery,
aggregation, and sealed-test procedure is in the
[unified-balanced homotopy runbook](../HCWDL_UNIFIED_BALANCED_HOMOTOPY_RUNBOOK.md).

The additive
[HCWDL unified-balanced full-data three-arm plan](HCWDL_UNIFIED_BALANCED_FULL_DATA_THREE_ARM_PLAN.md)
scales the same corrected balanced/uniform factorized path to every mapped row
with 20 passes and exactly `C25P75`, `C10P90`, and `C10P75G15`. It rebuilds
full-population assignments, couplings, roots, and targets under new contracts
and does not modify the running 300k six-arm campaign.

The additive
[HCWDL unified-balanced full-data coarse three-arm plan](HCWDL_UNIFIED_BALANCED_FULL_DATA_COARSE_THREE_ARM_PLAN.md)
reuses the authenticated completed FULL3 foundation and compares six-edge
factorized and joint paths for `C25P75`, `C10P90`, and `C10P75G15`. Its exact
thirds/sixths coordinates, paired seeds, 20-pass schedule, 36-fit registry,
and no-final-test boundary are new immutable contracts; it does not relabel or
modify the fine-grained FULL3 runs.

The implementation-authoritative
[HCWDL multi-horizon projection-ensemble full-data plan](HCWDL_MULTI_HORIZON_PROJECTION_ENSEMBLE_IMPLEMENTATION_PLAN.md)
defines a triangular teacher lattice over `U000`, `U050`, `U100`, `D066`,
`D033`, and exact-HLT `D000`. Historical teachers are projected independently
into each current student domain before uniform same-domain probability
ensembling; five exact-HLT specialists form `D000E`, which is compressed into
one HLT-only `M1`. It reuses the authenticated full-data foundation, fixes
`C25P75/T=2` for all 15 specialists and `C10P90/T=1` for M1, runs 20 full-data
passes, and records the user's explicit decision to proceed directly to the
all-mapped campaign after implementation and dry-run acceptance without a new
Slurm smoke or 300k pilot.

The implementation-authoritative additive
[HCWDL-MHPE C10P90 parallel plan](HCWDL_MHPE_C10P90_PARALLEL_PLAN.md)
changes only the 15 non-M1 specialists from `C25P75/T=2` to `C10P90/T=2`.
M1 remains `C10P90/T=1`; the foundation, graph topology, coordinates,
teachers, seeds, passes, ensembles, resources, and final-test boundary remain
paired. It runs in a distinct worktree/root/ledger with `hcwmhpe90_` job names
and does not modify the running primary campaign.

The implementation-authoritative
[paired 300k/60-pass MHPE study](HCWDL_MHPE_300K_60E_PAIRED_PLAN.md)
runs the same complete 16-fit/four-ensemble graph twice on the authenticated
300k/100k/100k population. It compares `C25P75/T=2` with `C10P90/T=2` for
specialists, keeps M1 at `C10P90/T=1`, and pairs all seeds across the two
independent 60-pass roots and ledgers.

The additive
[dense anchor-50 300k/60-pass MHPE campaign](HCWDL_MHPE_DENSE_ANCHOR50_300K60_PLAN.md)
uses 29 cold C10P90 fits across seven factorized horizons and six
predecessor-anchored probability ensembles. It reuses the authenticated 300k
foundation, keeps final test sealed, and has its own v5/v2 artifact family.

The paired
[dense C25P75 anchor-50 campaign](HCWDL_MHPE_DENSE_C25P75_300K60_PLAN.md)
repeats the same 29-fit graph, six exact anchor-weighted ensembles, stochastic
seeds, 300k/100k/100k population, and 60-pass schedule. Its only scientific
change is specialist loss from C10P90 to C25P75; M1 remains C10P90/T1.

The additive
[TRI60 five-seed CE ensemble reviewer study](HCWDL_TRI60_CE5_SEED_ENSEMBLE_REVIEWER_PLAN.md)
trains five independent full-data, 60-pass, exact-HLT CE models, averages all
five class-probability outputs uniformly, and compares C10P90/T1 compression
against an exactly seed-paired CE-only student. It has an isolated graph,
root, job namespace, ledger, and restart-from-zero recovery path.

The additive
[TRI60 standalone M1 compression screen](HCWDL_TRI60_M1_COMPRESSION_SCREEN_PLAN.md)
compares 20 exact-HLT LOGIT endpoint-compression conditions over cold, warm,
and polish initialization; C10P90/C25P75/C50P50 plus one predeclared ramp;
T=1/T=2; and three peak learning rates. It imports the completed source M1 as
one control, runs 19 independent full-data/60-pass fits, requires only the
already-complete LOGIT endpoint subset rather than source campaign completion,
and uses a separate nice-5000 job namespace with no standalone smoke.

The validation-only
[TRI60 M1 greedy ensemble diagnostic](HCWDL_TRI60_M1_GREEDY_ENSEMBLE_PLAN.md)
authenticates the completed 20-condition screen, evaluates its selected
checkpoints in five parallel four-model GPU shards, and performs deterministic
forward selection through five members for macro AUC, linear macro R50, and a
balanced source-M1-to-teacher recovery objective. It persists at most 2 GiB of
compact validation probabilities, never writes particle views or logits, and
has no final-test, automatic-finalist, or source-campaign mutation capability.

The additive
[D066 full-data optimization schedule screen](HCWDL_MHPE_D066_SCHEDULE_SCREEN_FULL_PLAN.md)
is the immutable 60-fit predecessor study. The additive
[D000 teacher-distance full-data screen](HCWDL_MHPE_D000_TEACHER_DISTANCE_SCHEDULE_SCREEN_FULL_PLAN.md)
instead trains 24 paired 80-pass exact-HLT students and preserves the best
checkpoint available by passes 20, 40, 60, and 80.
tests 20 pass/peak-LR schedules under three paired teacher horizons. It uses
all mapped full-data training rows, partitions the full validation role into
disjoint checkpoint-selection and schedule-scoring halves, queues all 60 fits
independently, and never accesses final test.

The additive
[HCWDL matching-free privileged representation-KD ascent plan](HCWDL_MATCHING_FREE_REPRESENTATION_KD_ASCENTS.md)
registers two nested representation strategies, each as a complete cold and
warm M1--M6 ascent. It preserves the implemented logit-only HCWDL graph and
recipe as controls, uses compact one-time privileged target sketches, compares
paired jet and unordered token-set structure without particle correspondence,
and adds a corrected latent-relation ablation whose optimized coordinates
remain differentiable with respect to the student encoder. It is an
implementation-grade plan only; no representation-ascent implementation or
live authorization currently follows from its presence.

The validation-only
[HCWDL common-schema architecture–input factorial](HCWDL_ARCHITECTURE_INPUT_FACTORIAL_PLAN.md)
separates HLT versus projected-offline particle information from unified
versus charged/noncharged split processing. Its four CE-only paired cells use
one common 21-channel schema; canonical native `TOFF` remains an explicitly
nonfactorial reference. Its reusable identities are frozen in the
[factorial contract](../contracts/HCWDL_ARCHITECTURE_INPUT_FACTORIAL.md).

The [PRAD implementation plan](PRIVILEGED_RELATIONAL_ATTENTION_DISTILLATION_IMPLEMENTATION_PLAN.md)
remains an implemented, separate JetClass campaign. It is not the active
scientific campaign in this conversation and does not define PMARD semantics.

The reviewed [HOSD implementation plan](HLT_OFFLINE_STRUCTURE_DISTILLATION_IMPLEMENTATION_PLAN.md)
remains a separate planned campaign. Its donor implementation-status
annotations are intentionally reset: the plan is authoritative for HOSD, but
its HOSD package is not implemented in this repository.

The repository-construction plan remains active through real miniature
acceptance:

```text
../../REPOSITORY_TRANSFER_PLAN.md
```
## HCWDL-MHPE endpoint teacher-mixture add-on

- [Implementation-authoritative 300k/60-pass endpoint mixture plan](HCWDL_MHPE_ENDPOINT_MIX_300K60_PLAN.md)

## TRI100 four-spine path-density study

- [JetClass2 Delphes 500k full-cardinality salience persistent-HLT three-spine plan](JETCLASS2_DELPHES_FULLCARD_SALIENCE_PERSISTENT_500K_PLAN.md)
- [JetClass2 Delphes 500k salience learned-fusion handoff plan](JETCLASS2_DELPHES_SALIENCE_LEARNED_HANDOFF_500K_PLAN.md)
- [JetClass2 Delphes 500k salience MT20 three-spine plan](JETCLASS2_DELPHES_SALIENCE_MT20_500K_PLAN.md)

- [Implementation-authoritative full-data four-spine LOGIT plan](HCWDL_TRI100_FOUR_SPINE_LOGIT_IMPLEMENTATION_PLAN.md)
- [Implementation-authoritative full-cardinality bottleneck-matching control](HCWDL_TRI100_FOUR_SPINE_FULL_CARDINALITY_BOTTLENECK_MATCHING_IMPLEMENTATION_PLAN.md)
- [Implementation-authoritative full-cardinality salience-matching control](HCWDL_TRI100_FOUR_SPINE_FULL_CARDINALITY_SALIENCE_MATCHING_IMPLEMENTATION_PLAN.md)
  Implemented under the separate
  [full-cardinality salience-matching contracts](../contracts/HCWDL_FULLCARD_SALIENCE_MATCHING.md),
  with a reusable [scientific and code guide](../HCWDL_FULLCARD_SALIENCE_MATCHING_CODE_GUIDE.md)
  for future campaign integrations.
- [Implementation-authoritative persistent-HLT all-prior MT20 four-spine campaign](HCWDL_TRI100_FOUR_SPINE_PERSISTENT_HLT_MT20_IMPLEMENTATION_PLAN.md)
- [Implementation-authoritative full-four-spine Phase-I attention re-optimization and deferred privileged-attention-oracle design](HCWDL_DISTILLATION_GUIDED_ATTENTION_REOPTIMIZATION_PLAN.md)
- [Implementation-authoritative offline+HLT concatenation, unrestricted fusion, and HLT-only withdrawal plan](HCWDL_OFFLINE_HLT_CONCATENATION_FUSION_WITHDRAWAL_IMPLEMENTATION_PLAN.md)
- [Implementation-authoritative adjacent-view output-fusion and learned-fusion handoff ladders](HCWDL_ADJACENT_VIEW_FUSION_HANDOFF_LADDERS_PLAN.md)
  Strategy A is implemented under the separate
  [adjacent output-fusion handoff contract](../contracts/HCWDL_ADJACENT_OUTPUT_FUSION_HANDOFF.md);
  Strategy B remains planning only.
