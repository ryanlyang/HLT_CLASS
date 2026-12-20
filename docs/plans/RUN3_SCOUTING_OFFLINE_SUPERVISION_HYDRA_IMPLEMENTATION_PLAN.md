# Run 3 Scouting on Hydra · implementation plan for 60 fits

**Design v2 · 15 December 2026 · local implementation, site qualification pending**

The deliverable is one six-class Scouting classifier per student fit. Its only inputs at prediction time
are the two Scouting collections, their four-vectors and validity masks. The experiment asks which use
of paired Offline information **during training** most improves this same classifier. Recovery measures
how much of the fresh M0HLT-to-OFFLINE gap it closes. There is no score mixing at inference.

This is the implementation companion to the
[accepted 60-fit design](RUN3_SCOUTING_OFFLINE_SUPERVISION_HYDRA_PLAN.md). Read this file first to build
it. See the [operator runbook](../RUN3_SCOUTING_HYDRA_RUNBOOK.md) and
[versioned implementation contract](../contracts/RUN3_SCOUTING_HYDRA.md).
The [fit registry](#2-fit-registry) is exhaustive. The
[release gates](#13-implementation-order-and-acceptance) distinguish a working unit test from a
qualified campaign. No fit, benchmark, cluster availability or launch approval is implied here.

| Fixed for the first screen | Decision |
|---|---|
| Population | Original 600,000 unique TRAIN pairs, 100,000 validation pairs, six classes. No test reader. |
| Exposure | 100,000 TRAIN draws per class with replacement per epoch, 15 full epochs, seed 12345. Original validation mixture. No pT flattening. |
| Fit count | 15 teachers or references and 45 DE000 students, all fresh. One scientific fit per ID. |
| Platform | One node with four identical GPUs per fit. Assign 30 fits to GTX 1080 Ti and 30 to RTX 2080 Ti. One process, one shared host population, FP32, one global AdamW update per 128 draws, final 64. |
| Deployment | Same native Scouting ParT and classifier as M0HLT. No extra learned components, observers, assignment or Offline input at prediction. |
| Primary outcome | Paired validation macro one-vs-rest AUC gain over R00, also expressed as recovery percentage points when defined. |
| Flavor outcome | X_bb and X_cc QCD rejection at 50% signal efficiency at the same checkpoint. Show all five classes at 50% and 30%. |
| Storage | Plan for 30 GiB free, verify before use. Keep three common target banks. Measure the benefit of a bounded additional cache. |
| Release | Separate registry, technical runs, evidence, immutable dry plan and explicit authorization. No in-place conversion of older studies. |

**Start with the smallest informative comparison.** Build the five fresh ladder fits, COMMON, FROZEN and
T02, then R14, T02_W10 and M01. These eleven fits include R00 once. R14 asks for the evidence the extra
branch learned and the change it made to the common representation. T02 supplies the splitting history
of the same Offline jet. M01 asks for both. Test M03 next in this family to see whether concrete vertex
targets add anything. Build and qualify the complete registry before releasing science. This ordering
controls engineering risk and execution priority, never which results get reported.

### Reading a fit end to end

The bank is keyed by jet identity. Only the Scouting input, native ParT and six-logit path in the
right-hand column survive deployment.

```text
  On unique TRAIN rows                   On sampled Scouting rows
  ─────────────────────                  ─────────────────────────────────
  OFFLINE ──┬─► embedding + logits ─┐                  C, N, p4, masks
            └─► contrastive keys    │                         │
  CONCAT ─────► embedding + logits ─┤                    native ParT
  DE050 ──────► embedding + logits ─┤                   tokens and h
                                    │                    │       │
  optional teacher ─► target slots ─┼─► losses ◄── heads ─┘       │
  measured Offline ─► set targets ──┘     │                 linear six logits
                                          └── training gradients     │
                                                        truth CE ◄──┘
```

For example, **M03** needs the three shared banks, selected T02 and FROZEN targets and measured
vertices. Its training graph has one native encoder, three base embedding heads, three auxiliary KD
heads, one contrastive query, one T02 head, two correction heads and a ten-query SV decoder. The frozen
teachers are gone by the first update. At full ramp the added loss is
`10 L_tree + 5 L_e + 5 L_D + 2 L_SV`. At epoch one the ramp is only 1/3 at the final step. Export
only C/N embedders, trimmers, native ParT and classifier. Verify the exported state has the same key set
and shapes as M0HLT. R00, R14, T02_W10, M01 and M03 make each increment interpretable.

### Navigation

[1. Code and boundaries](#1-code-and-boundaries) · [2. Fit registry](#2-fit-registry) ·
[3. Data](#3-data-and-views) · [4. Training](#4-shared-training-and-native-student) ·
[5. Teachers](#5-specialized-teachers) · [6. Student targets](#6-additional-student-targets) ·
[7. Reconstruction](#7-object-set-reconstruction) ·
[8. Comparisons](#8-what-each-comparison-can-establish) ·
[9. Artifacts](#9-artifacts-and-reproducibility) · [10. Four GPUs](#10-four-device-execution) ·
[11. Budgets](#11-storage-and-runtime-admission) · [12. Evaluation](#12-evaluation-and-selection) ·
[13. Acceptance](#13-implementation-order-and-acceptance) ·
[14. Operations](#14-operations-and-failure-recovery)

## 1. Code and boundaries

### What exists

The scientific reference is the
[balanced Run 3 Oscar implementation](RUN3_SCOUTING_CLASS_BALANCED_PLAN.md) at
`62dd01da73db59f1ff8a1ba75443644a32ebb92a`. The compressed paired data, sampler, original views,
single-device five-fit training and scoring already exist. The Oscar result on the earlier natural TRAIN
mixture is historical. Reuse neither those checkpoints nor their numbers as anchors.

The local [TD600K design](LUKA_TARGET_DIVERSITY_600K_HYDRA_IMPLEMENTATION_PLAN.md) and
[contracts](../contracts/LUKA_TARGET_DIVERSITY_600K_HYDRA.md) supply reference code for Hydra and target
diversity. At inspection, that package and several of its tests and documents were **untracked**. A
fresh checkout of the pilot commit alone will lack them. Before depending on any of them, record the
reviewed paths, exact bytes and a real committed source revision, or implement the specified behavior
independently and prove parity. Do not stage the whole workspace. Record migrated donors and commits in
[the source map](../LEGACY_SOURCE_MAP.md). Preserve the old campaigns and their tests. No runtime import
from Fresh_check, an arbitrary checkout or a donor repository.

### What changes here

* The pilot's BF16 training forward becomes FP32 on four replicas with local normalization and a common
  update. This can change optimization. Refit every reference with the same execution policy. Preserve
  the pilot's update clock, actual tail, view builders, trimming and loss semantics.
* Only T02, T06, Q07, their three W10 comparisons, B04 and six combinations transfer from the larger
  idea. The TD600K recipe, Run 2 inputs, 17-channel stem, seeds, target weights, eligibility cells, EMA,
  20-epoch schedule and selector do not transfer. No Multi3, U100, UE100, FUSION, extra seeds, auxiliary
  native-logit KD for DE000 or ensemble.
* Use an explicit join of common and extra measurements within **Offline**. Restrict Scouting-to-Offline
  particle matching to DE050 and the SCOUT_SV_MATCH teacher. All deployable students consume the same
  Scouting tensors. A spatial or set target can supervise a token without asserting that two particles
  are identical.
* This plan freezes previously open choices including widths, cuts, transformations, loss normalization,
  matching, restart granularity and selection. These are experimental hypotheses. A material change
  requires a new version, documented comparison impact and fresh qualification.

### Integration map

Implementation lives in `src/hlt_classification/run3_hydra/`. Keep the existing `run3_pilot` and `luka_target_diversity_600k_hydra` entry points
unchanged.

| New module | Responsibility and existing reference |
|---|---|
| `registry.py`, `registry.json`, `contracts.py` | Parse section 2, expand exact weights, validate graph and scope, hash records. Use [cache_contracts.py](../../src/hlt_classification/data/cache_contracts.py) for primitives. |
| `stage.py`, `population.py`, `views.py` | Verify the [portable bundle](../../src/hlt_classification/run3_pilot/transfer.py), reproduce [population identity](../../src/hlt_classification/run3_pilot/population.py) and [original views](../../src/hlt_classification/run3_pilot/views.py). Build only views required by the job. |
| `targets.py`, `statistics.py`, `sets.py` | Compute physical targets, masks, training moments, matching and losses. See the [earlier decoder](../contracts/LUKA_DIRECT_OFFLINE_RECONSTRUCTION.md) for implementation pitfalls. |
| `native.py`, `teachers.py`, `graphs.py` | Wrap [NativeTagger](../../src/hlt_classification/run3_pilot/model.py), expose aligned internal tensors, implement the teacher contracts in section 5. |
| `students.py`, `losses.py` | Compose training heads and objectives. Use the [pilot objective](../../src/hlt_classification/run3_pilot/objectives.py) with stage `DE000` for every student before additions. |
| `banks.py`, `artifacts.py`, `restart.py` | Canonical TRAIN export, immutable publication, cold replay, rolling state, selected native model and validation predictions. |
| `parallel.py`, `training.py`, `diagnostics.py` | Device layout, gradient sum, [sampling](../../src/hlt_classification/run3_pilot/sampling.py), [clock](../../src/hlt_classification/run3_pilot/training.py), probes and replay. |
| `metrics.py`, `reporting.py` | Reuse [metrics, selection and recovery](../../src/hlt_classification/run3_pilot/reporting.py). Replace the five-stage-only comparison loop. |
| `site.py`, `placement.py`, `host_memory.py`, `qualification.py`, `resources.py`, `campaign.py`, `scheduler.py`, `workflow.py`, `cli.py` | Environment and source locks, measured admission, Slurm DAG, restart and final audit. Keep `scripts/run3_hydra.py` and `sbatch/run3_hydra_*.sh` thin. |

### Implementation interfaces

`registry.compile_registry()` returns an ordered map of `FitSpec` instances. Register the pinned
population with `population.register(bundle, cfg)`. Build the required role using
`population.prepare(pop, spec, role)`. `HostStore.batch(indices, device)` separates the view, sidecars
and TRAIN targets. `artifacts.Run.execute` verifies parents, materializes banks, creates a fit and
calls `training.train`. Each `training.update` uses `parallel.forward` and `losses.objective`.
`Run.replay` performs a separate-process reload before publication. `reporting.publish` computes
the final report. Only `students.Deployment` accepts a stripped student for prediction.

## 2. Fit registry

The following JSON is the source fixture. Extract it unchanged into the design fixture and compare
parsed content to this block in CI. Build a fully expanded, hashed registry from it. Producer lists are
direct fitted parents. Every student implicitly needs OFFLINE, CONCAT and DE050 in that order, including
rows with no extra producer. Each student entry gives **additional producer IDs, then additional
losses**. Weights are exact rational strings, multiplied by the single ramp in section 4. No macro in a
combination launches a student fit. `S` denotes an object-set loss, `E` a representation, `D` a
correction, `Z` centered logits. `q0..5` and `four` expand in fixed order, dividing the displayed group
coefficient equally. Field targets are computed from TRAIN without another fit.

```json
{
  "design": "RUN3_SCOUTING_HYDRA_60/v2",
  "seed": 12345,
  "producers": {
    "M0HLT": [], "OFFLINE": [], "CONCAT": [],
    "DE050": ["OFFLINE","CONCAT","M0HLT"],
    "COMMON": [], "EXTRA": [],
    "JOINT": ["OFFLINE"],
    "FROZEN": ["COMMON","OFFLINE"],
    "MULTI": ["COMMON","OFFLINE"],
    "CONTEXT": ["COMMON","OFFLINE"],
    "SCOUT_SV": [], "SCOUT_SV_MATCH": [],
    "T02": [], "T06": [], "Q07": []
  },
  "student_base": ["OFFLINE","CONCAT","DE050"],
  "students": {
    "R00": [[],{}],
    "R01": [[],{"sv_summary":"10"}],
    "R02": [[],{"extended_summary":"10"}],
    "R03": [[],{"histograms":"10"}],
    "R04": [[],{"disk":"10"}],
    "R05": [[],{"annuli":"10"}],
    "R06": [[],{"S.sv":"2"}],
    "R06_W0p5": [[],{"S.sv":"1/2"}],
    "R06_W05": [[],{"S.sv":"5"}],
    "R06_W10": [[],{"S.sv":"10"}],
    "R06_W30": [[],{"S.sv":"30"}],
    "R07": [[],{"S.displaced":"2"}],
    "R07_W0p5": [[],{"S.displaced":"1/2"}],
    "R07_W05": [[],{"S.displaced":"5"}],
    "R07_W10": [[],{"S.displaced":"10"}],
    "R07_W30": [[],{"S.displaced":"30"}],
    "R08": [[],{"S.full":"2"}],
    "R08_W0p5": [[],{"S.full":"1/2"}],
    "R08_W05": [[],{"S.full":"5"}],
    "R08_W10": [[],{"S.full":"10"}],
    "R08_W30": [[],{"S.full":"30"}],
    "R09": [["EXTRA"],{"EXTRA.E":"10"}],
    "R10": [["COMMON"],{"OFFLINE_COMMON.Z":"10"}],
    "R11": [["JOINT"],{"JOINT.E":"10"}],
    "R12": [["FROZEN"],{"FROZEN.E":"10"}],
    "R13": [["FROZEN"],{"FROZEN.D":"10"}],
    "R14": [["FROZEN"],{"FROZEN.E":"5","FROZEN.D":"5"}],
    "R15": [["FROZEN"],{"FROZEN.Z":"10"}],
    "R16": [["MULTI"],{"MULTI.four":"10"}],
    "R17": [["MULTI"],{"MULTI.four":"5","MULTI.D":"5"}],
    "R18": [["SCOUT_SV"],{"SCOUT_SV.E":"10"}],
    "R19": [["SCOUT_SV_MATCH"],{"SCOUT_SV_MATCH.E":"10"}],
    "C01": [[],{"OFFLINE.duplicate":"10"}],
    "C02": [["CONTEXT"],{"CONTEXT.E":"5","CONTEXT.D":"5"}],
    "C03": [[],{"S.full_detached":"2"}],
    "T02_W10": [["T02"],{"T02.E":"10"}],
    "T06_W10": [["T06"],{"T06.E":"10"}],
    "Q07_W10": [["Q07"],{"Q07.q0..5":"10"}],
    "B04": [[],{"existing_embedding_increment":"10"}],
    "M01": [["T02","FROZEN"],{"T02.E":"10","FROZEN.E":"5","FROZEN.D":"5"}],
    "M03": [["T02","FROZEN"],{"T02.E":"10","FROZEN.E":"5","FROZEN.D":"5","S.sv":"2"}],
    "M06": [["T06","MULTI"],{"T06.E":"10","MULTI.four":"10"}],
    "M08": [["T06","MULTI"],{"T06.E":"10","MULTI.four":"10","disk":"10"}],
    "M13": [["Q07","FROZEN"],{"Q07.q0..5":"10","FROZEN.E":"5","FROZEN.D":"5"}],
    "M15": [["Q07","FROZEN"],{"Q07.q0..5":"10","FROZEN.E":"5","FROZEN.D":"5","S.sv":"2"}]
  }
}
```

Bind the term order during extraction by hashing the ordered pairs separately from the sorted-key
envelope. Preserve an explicit term-order vector in any normalized JSON.

Compiler invariants are 15 + 45 = 60 distinct fits, 35 original + 13 diversity additions + 12 weight variants, 900 fit-epochs,
540,000,000 draws and 4,219,200 updates. Reject duplicate JSON keys, unknown fields, cyclic graphs,
missing or extra parents, unbound target slots, aliases that create fits, or any student as a training
parent. Store list order explicitly in the expanded record. Canonically sorted JSON object keys must
never decide RNG order or floating-point reduction order. Use base order first, then added terms in the
order shown above, stored as arrays. Verify the six combination totals in order as
`20, 22, 20, 30, 20, 22`. A producer job includes its own export. CPU preparation,
qualification, reports, retries and later seeds are outside 60.

### Revised loss budgets

Use 10 for each new non-reconstruction family and 2 for each base reconstruction family.
R06, R07 and R08 each have four more students with suffixes W0p5, W05, W10 and W30.
Each suffix replaces the base coefficient with 0.5, 5, 10 or 30. The same decoder seed, targets,
parent states, draws, optimizer and loss reductions isolate the effect of changing the coefficient.
C03, M03 and M15 retain 2. R00 stays fixed. A future weight change requires another registry.

## 3. Data and views

### 3.1 Immutable input

Use `artifacts/run3_scouting_pilot_v1/bundle/`. Its 32 TRAIN shards, 11 validation shards and manifest
total 5,602,404,705 bytes. Bind all three roots.

```text
source     a3aa7f1008a2f0a6fa3429646b1185d7407903656e49f712bfe2386f78da7f28
split      d951fe9450d83433cf09bb6181a29065b9a7ae94732f8e4dff00b638f61b3465
manifest   0b46575fe616b8e4799a800f5dba03969dca41b0618d21f3b1ccb402af85b934
```

Use [data.py](../../src/hlt_classification/run3_pilot/data.py) and `transfer.inventory` locally with the
sibling split metadata. The current upload default points to Oscar. Provide a separate Hydra receiver
using a new destination. Check the manifest pin **before** following paths. Accept only the exact
selected manifest here even though `staged_manifest` also knows a repack. Validate source, tree, file
allocation, role, no final test, raw file parent hashes, expected basenames, exact sizes and SHA-256.
Reject links, path escape, duplicates or unexpected payloads. Transfer missing files to exclusive
temporary files on the destination filesystem, verify, fsync and publish without replacement, manifest
last. A same-name conflicting file stops staging. Recheck the complete set on Hydra. This authenticates
the subset relative to the registered manifests. It does not re-decode raw ROOT.

| Index | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Label | QCD | X_bb | X_cc | X_ss | X_qq | X_gg |
| Unique TRAIN | 400000 | 40000 | 40000 | 40000 | 40000 | 40000 |
| Validation | 75000 | 5000 | 5000 | 5000 | 5000 | 5000 |
| Epoch draws | 100000 | 100000 | 100000 | 100000 | 100000 | 100000 |

Iterate manifest order within role, then ascending original `source_entry` within shard. Check original
int64 entries, original int8 `class_id`, per-file quotas, `baseline_mask` and
`multiclass_labels == IDS[class_id]` before casting. Identity is lower-case SHA-256 hex of UTF-8
`source + "\0" + tree + "\0" + str(source_entry)`, stored as `S64`. Check uniqueness and role
disjointness by file and identity. Labels in host stores and banks are int64. Global row number is just
an index. Persist ordered identity and label digests. A join verifies all identities and labels row for
row before indexing. Never join by class, pT or a locally assigned batch position.

Read only permitted roles using `allow_pickle=False`. Check multiplicities before summing in int64.
Every flattened field must end exactly at the final offset. Unpack chunks of 256 rows. Use bounded
workers with ordered output and canonical, contiguous host buffers. Never run the pilot's four-view disk
writer against Hydra HOME. Prepare fixed training features, TRAIN-only loss targets and validation
classifier inputs separately. A student may open privileged TRAIN columns to construct targets, never
privileged validation columns to compute predictions. Validate metadata and truth in a separate reader.
For student validation use a Scouting-column-only loader with offsets from `n_scoutpfcands`. A
standalone deployment replay must succeed with the privileged files and code paths unavailable.

### 3.2 Actual TRAIN observations that determine implementation

On 15 December, local read-only passes checked the 32 pinned TRAIN shard payload hashes and inspected
the raw columns. Reproduce these as data tests for this exact population. They are not quality gates
applied to future samples.

| Observation | Consequence |
|---|---|
| 23,461,230 combined charged entries. 76,430 ordinary slots in 61,159 jets had `isLostTrack=1`. No appended slot had flag zero. | Membership is the [stored boundary](../../src/hlt_classification/scouting/particles.py). Retain the flag as a measurement. Never count, exclude or match using the flag. |
| 8,868 jets lose a total of 46,879 ordinary tracks from the top-90 selection when appended tracks compete. | Distinguish this from 9,556 jets with appended tracks and combined length above 90. Audit support by actual original slots, not length alone. |
| No jet lacked ordinary Offline charged entries. 77 jets lacked charged Scouting entries. | Keep neutral-only jets. Local charged supervision can be empty. |
| Applying raw signed `btagSip3dSig > 5` after the combined stable top-90 cut yields 4,851,716 targets, median 7, maximum 68 and 10,920 empty jets. | R07 uses this cut and 90 slots. Do not cap at the observed maximum or threshold the clipped model feature. |
| Before caps, 10,757 SV normchi2 and one SV mass value are negative. | Use the signed extension in section 7 for physical targets. The pilot feature scaling stays unchanged. |
| All inspected collections had positive vector pT and energy. All charged and neutral Offline four-vectors passed the `1e-6` relative squared-mass tolerance in section 5. | Check again during preparation. Keep explicit small-denominator and zero-length handling. |

A reproducible row check uses `N = n_cpfcands + n_lts`. For each raw charged slice set
`O = arange(N) < n_cpfcands`, `I = stable_argsort(-pt_nopuppi)[:90]`. Count `sum(O & (flag == 1))`
before capping. Sum `min(n_cpfcands,90) - sum(O[I])` for displaced ordinary tracks. Count
`sum(sip3dSig[I] > 5)` for R07. This last quantity is a proxy for positive displacement, not a
truth-level heavy-hadron tag.

### 3.3 Canonical field layout

Take [schema.py](../../src/hlt_classification/scouting/schema.py) and `run3_pilot.views` as executable
references. `C`, `N`, `F` and `V` below name ordered fields, prior to selecting any object. No extra
YAML variables may enter by wildcard.

```text
C  pt_log_nopuppi e_log_nopuppi etarel phirel abseta charge isEl isMu
   isChargedHad lostInnerHits normchi2 quality dz dzsig dxy dxysig
   btagEtaRel btagPtRatio btagPParRatio
N  pt_log_nopuppi e_log_nopuppi etarel phirel abseta isGamma isNeutralHad
A  VTX_ass btagSip3dVal btagSip3dSig btagJetDistVal
L  pixelBarrelLayersWithMeasurement pixelEndcapLayersWithMeasurement
   stripTECLayersWithMeasurement stripTIBLayersWithMeasurement
   stripTIDLayersWithMeasurement stripTOBLayersWithMeasurement
F  C[:9] + [isLostTrack,VTX_ass] + C[9:] + A[1:] + L
V  pt_log mass etarel phirel abseta ntracks normchi2 dxy dxysig d3d d3dsig
p4 px py pz energy
```

Match pilot scaling exactly. For a field present in `PARTICLE_SCALE` or `SV_SCALE` compute FP32
`clip((x-center)*factor,-5,5)`. Leave other channels unchanged. Read Scouting branch names without the
`_nopuppi` suffix. Use original p4 in GeV. Do not rebuild the four-vector from scaled or logged values.
Zero-fill empty collections, wrap existing values cyclically for padded slots as in `_pack` and mark
every padded slot false. This matters to the installed input normalization. Extra losses and graphs
always exclude padding. Use tensors `features[B,D,P]`, `vectors[B,4,P]` FP32 and `mask[B,1,P]` bool.
Maintain a sidecar raw slot map with `-1` padding. No slot, length scalar, provenance, generator label,
identifier or assignment score enters the classifier.

| View | Construct exactly once per unique row when needed |
|---|---|
| Scouting | Filter raw `scoutpfcand` in stored order by nonzero vs zero charge. First 90 C, first 60 N. Calls to `views.scouting` for M0HLT and **all 45** students must be byte-identical. |
| OFFLINE | Split the raw `cpfcandlt` at `n_cpfcands` before any permutation. Stable decreasing `pt_nopuppi` over the unified charged list, retain first 90 F. First 60 `npfcand` N and first 10 `sv` V in stored order. |
| COMMON | Exclude appended slots before sorting. Stable top 90 ordinary C, same first 60 N. Maintain the inverse ordinary raw-slot map. Every ordinary track retained by OFFLINE must occur exactly once here. |
| CONCAT | Pilot `views.concat`. Take capped Scouting and capped combined Offline charged and neutral rows, project to shared fields, concatenate within type, stable sort by decreasing vector pT and pack at 180 C and 120 N. No SV, source tag or separate view embedder. |
| DE050 | Delegate to unmodified `views.de050(a, identities)`. Preserve its native Scouting slot selection, merged original order, linear-salience matcher, ignored appended tracks, exact `1/2` shell repair, unclassified policies, normalization and charged/neutral repacking. Never interpolate unrelated feature columns or rematch after truncating Offline to the classifier cap. |

For local geometry use physical `eta=asinh(pz/max(pT,1e-8))` and `phi=atan2(py,px)` in a common frame,
`wrap(d)=atan2(sin(d),cos(d))`, distance squared `deta²+wrap(dphi)²` in FP64. For new Scouting-relative
features define the axis from the vector sum of all valid retained **pre-trim** Scouting p4, with the
highest-pT valid vector as fallback for transverse sum below `1e-8`. Break ties by C before N then
retained order. Use plain signed object-minus-axis eta and wrapped phi for these new features. Preserve
pilot stored coordinates inside the original five views. Do not use `fj_*` or `scoutfj_*` observers as
model inputs. T02 separately uses rapidity.

## 4. Shared training and native student

### 4.1 Paired random streams and optimizer

1. Begin with `sampling.recipe("pilot")` as the **sampling** reference, overlay the explicit Hydra
   recipe in a new record. `sampling.order` uses `Generator(PCG64([seed,epoch,2]))` for one-based epoch,
   samples each class in index order with replacement then shuffles the concatenation once. Generate
   globally before splitting. Recompute `sampling.evidence` and check the identity-order hash at resume.
   Keep counts, unique counts per class, maximum multiplicity and draw hashes. One QCD jet has 0.25
   expected exposures and each signal jet 2.5 per epoch. No repeat-dependent loss, pT sampling or
   validation balancing.
2. Initialize the Scouting native state exactly as a CPU `PilotFit("M0HLT")` seeded with 12345.
   Construct each student's base exactly as CPU `PilotFit("DE000")` after the same reset. Verify native
   equality to M0HLT and equality of all base heads to R00 before moving to GPU. DE050 uses its own
   `PilotFit("DE050")`. No fitted tensors cross into a fresh student. Create COMMON and the common part
   of JOINT with the same fresh native initialization. Use the pilot OFFLINE initialization for the
   comparable Q07 particle stack. Frozen modules always restore the selected parent.
3. Initialize new modules in isolated CPU RNG contexts. Use the low 63 bits of the first eight SHA-256
   bytes, big-endian, over canonical JSON `["r3h-v1",seed,component,semantic_slot,shape_signature]`.
   Save this table. Use the same slot across comparisons, e.g. R06/M03/M15, R08/C03, R14/M01/M13, the
   corresponding CONTROL and FROZEN widths, and each W10/combination pair. Distinct slots use distinct
   seeds. Build in the same order or load the verified initialization snapshot. Linear layers follow
   pinned PyTorch defaults unless specified. New learned tokens use truncated normal std 0.02. Added
   student heads have no dropout or batch normalization. Their construction and diagnostic probes cannot
   advance the native RNG.
4. At epoch start seed Python, NumPy legacy and CPU Torch with `seed+epoch`. Seed CUDA device ordinal
   `j` with `seed+epoch+104729*j`. Keep the separate `PCG64([seed,epoch,1])` negative generator. No
   per-rank samplers. Recreate the documented streams on each new epoch. Save and restore all states for
   replay, including nonpersistent trim counters. Start training only after target construction, device
   checks and an explicit RNG reset.
5. Use FP32 AdamW on all trainable parameters including biases and norms, one group,
   `betas=(0.9,0.999)`, `eps=1e-8`, decay 0.01, `foreach=False`, `fused=False`. No momentum reset,
   clipping, AMP, TF32, accumulation, early stop, EMA or class weights. A nonfinite total, required
   gradient or optimizer state stops the worker. Checking an infinite clipping threshold for finiteness
   does not authorize gradient clipping.

```text
S = ceil(600000 / 128) = 4688
u = (epoch - 1)*S + step                   # step starts at 1
r = min(1, u/(3*S))
lr = 3e-4 * u/(2*S)                       for u <= 2*S
lr = 1.5e-5 + (3e-4 - 1.5e-5)/2 * (1 + cos(pi*(u-2*S)/(13*S))) otherwise
```

Set LR before the step. First LR is `3e-4/9376`. Peak at 9,376, full ramp at 14,064, floor at 70,320.
Last batch size is 64. Each update takes a global mean over its actual batch. Epoch loss summaries
weight steps by draws and divide by 600,000.

### 4.2 Encoder and safe intermediate access

Use the [Scouting configuration](../../src/hlt_classification/models/scouting_particle_transformer.py)
through the pilot wrapper. Each collection gets its own Weaver `SequenceTrimmer(enabled=True)` and
`Embed(D,[128,512,128])`. Concatenate embeddings on the particle axis. Feed the common 128-wide ParT
with no second embedder or trim, four pair inputs, `pair_embed_dims=[64,64,64]`, eight heads, eight
particle blocks, two class blocks with zero class-block dropout, GELU and `fc_params=None`. The
normalized 128-vector `h` feeds one linear six-logit classifier. Freeze and hash the resolved Weaver
defaults, including dropout and pair configuration.

Use one native forward with access to intermediate tensors. Give each trimmer the vector list
`[p4,slot]` while keeping x untouched. `slot` is an int64 sidecar `[B,1,P]` with the original raw slot
number for each valid position, −1 for padding. The same permutation and slice must act on all three.
This uses the list-valued vector path of the pinned trimmer. Do not append a channel to x, infer slots
by comparing floats or call trim twice.

```python
x_trim, (p4_trim, slot_trim), keep, _ = trim(x, [p4, slot], mask)
require_equal(slot_trim >= 0, keep)
tokens = embed(x_trim)                   # No indices in the learned path
# Gather training metadata with slot_trim only where keep is true.
# Concatenate embedded tokens, p4_trim and keep in collection order.
```

Check per-row bounds and uniqueness. Map raw slots to packed target positions explicitly, never index a
90-slot array by an uncapped raw index. When applying an inverse map, mask invalid entries before
indexing. Forward only p4 to pair embedding. For the qualified batch-first Weaver implementation call
`_forward_encoder` once then `_forward_aggregator` once on the same tensors. Require no inserted global
particle token. Check real installed signatures and outputs. Final particle tokens are `[B,P,128]`
before class pooling with padding mask returned by Weaver. Position zero is a particle. R04/R05 need the
surviving charged positions only. Set decoders use all surviving valid tokens. Remove all taps and
sidecars for deployment.

**Why the vector list matters.** A synthetic local FP32 CPU comparison began to diverge on call six when
a temporary feature channel was added and the sliced features made contiguous. The maximum logit
difference on that call was `1.59e-6`. Using `[p4,slot]` preserved exact outputs, feature and parameter
gradients, buffers and Torch RNG through 16 calls per native Scouting and full Offline network at
production widths, including the change to eval on call 14. This was a design probe on local Weaver file
SHA-256 `44979aea4f53e48246eb1ada35be39d504e44f94b9f0bb69b946a79b4d14ae1d`. Convert it into an automated
test with seed 12345, two cloned native models, identical per-call RNG, B4 including a zero-length
collection, slot markers and a sum of squared logits backward. Recheck on the exact site installation
and GPU. It is not site qualification.

Preserve the installed five-call trimmer warmup, counters, train quantile/random permutation and
evaluation behavior. Never replace missing particles after trimming. Frozen COMMON runs in eval with
restored counters and no autograd. For JOINT's exact same-slot join use a separate COMMON-shaped encoder
with **lossless per-batch removal of trailing padding only** in train and eval. Call `eval()` on just
its trimmers after each mode change, leaving the encoder and its normalization trainable. Random trim
there could remove the track required by the exclusive branch. Restrict this difference to JOINT, record
it, and interpret R11 vs R12 with that limitation. Keep ordinary COMMON training unchanged. Validate
slot correspondence even after geometry sorting.

### 4.3 Base losses

Define `P_d(h) = Linear(128,128) → GELU → Linear(128,d)`. Use distinct parameters per named target. `SL`
is Smooth L1 with beta 1 averaged over coordinates and jets.
`KD(a,b) = 4 mean_i KL(softmax(b_i/2) || softmax(a_i/2))` with detached teacher logits `b`, stable
log-softmax and batchmean reduction. Centering is only used where explicitly specified. `CE` uses truth
and the original six logits without smoothing.

```text
M0HLT, OFFLINE, CONCAT, COMMON                          CE(z,y)
DE050    CE(z,y) + sum over OFFLINE, CONCAT, M0HLT of
                    [(10/3) SL(P_128(h),target) + (1/3) KD(Linear_6(h),teacher_logits)]
R00      same expression over OFFLINE, CONCAT, DE050 + 0.3 r InfoNCE
student  R00 + r * sum_j [registry_weight_j * L_j]
```

Each teacher has separate embedding and linear KD heads. Only truth CE directly supervises the six
native logits of DE050 and DE000. All auxiliary gradients reach the shared representation except where
explicitly detached. Core embedding and KD weights are constant from update one. B04 adds `10r/3` to each
existing embedding coefficient, ending at 20/3 each. C01 predicts OFFLINE again from a new head. Never
renormalize all losses by their scalar sum.

For contrastive matching use the
[actual OfflineMatching algorithm](../../src/hlt_classification/run3_pilot/objectives.py). Keys are
L2-normalized **standardized** OFFLINE embeddings, detached. Queries are normalized separate `P_128(h)`,
eps `1e-12`. Draw in global batch order, once per occurrence. Per positive, split 512 broad candidates
across all six classes, 4,096 proposals across other classes, randomizing remainders with the same
generator. One without-replacement draw per class supplies the broad prefix then either 256 same-class
or that class's proposal suffix. Skip the positive index before drawing. Stable sort proposals by
descending positive-key-to-proposal-key dot product, sample 256 distinct ranks 257 through 1,024
inclusive without replacement. Order logits as positive, same, broad, hard. Apply CE with index 0 on the
1,025 query-key cosines divided by 0.1. Repeated batch identities share one true key and never become
their own negatives. Distinctness is within each row. Preserve the reference's 16-row proposal chunks.
Do not substitute online query mining, in-batch negatives or another teacher.

## 5. Specialized teachers

### 5.1 One teacher for each question

Every producer uses the shared TRAIN draw order and checkpoint selector. For all producers export six
raw logits when a downstream loss needs them and the indicated TRAIN representations. Save selected
validation logits for every fit. Use **one** selected checkpoint for all slots from a producer. A
teacher with poor finite performance still exports.

| Producer | Classifier and purpose | TRAIN outputs used downstream |
|---|---|---|
| M0HLT | Native Scouting CE. Measures the achievable baseline and supplies the near endpoint to DE050. | h128 and logits for DE050 |
| OFFLINE | Native full Offline CE. Measures the upper reference and supplies the privileged representation and contrastive keys. | h128 and logits |
| CONCAT | Native two-collection CE on the unmarked union. Keeps information visible to both detectors. | h128 and logits |
| DE050 | Native midpoint with three auxiliary teacher pairs. Gives the student a target closer to Scouting. | h128 and native logits |
| COMMON | Native CE on shared fields measured Offline. Separates improved common measurements from extra features. | Selected frozen model, logits for R10 |
| EXTRA | CE with measurement groups and minimal context. Tests whether the extra sector alone gives a useful target. | E128 |
| JOINT | Both branches learn together. Tests whether adaptation helps. | E64 |
| FROZEN | Learn the change to a fixed COMMON classifier. The main experiment. | E64, D128, Z6 |
| MULTI | One branch per information family, same frozen COMMON. Tests competition between families. | Four E32, D128 |
| CONTEXT | Same frozen architecture as FROZEN with an ordinary-token-only auxiliary path. | E64, D128 |
| SCOUT_SV | Scouting plus vertex tokens. Tests a pure object addition. | E128 |
| SCOUT_SV_MATCH | Same with approximate track enrichment. Tests the incremental utility of cross-view association. | E128 |
| T02 | Splitting-tree CE with COMMON constituents. Supplies an independent description of radiation structure. | E128 |
| T06 | Dynamic-neighborhood CE with the full Offline measurements. Supplies local geometric and learned relationships. | E128 |
| Q07 | Shared particle encoder, six readouts, joint multiclass and pair discrimination. Makes every exported vector affect its corresponding score. | Six E128 |

### 5.2 One narrow correction, with particle identity preserved

Build an ordinary Offline context tensor `t[B,P,128]` from the last COMMON particle block. For an
ordinary charged particle retained by full OFFLINE, gather `t` by its **raw slot** through the COMMON
inverse map. Do this before jet pooling. Context is allowed to include the other common particles, never
the answer to the extra branch. Attach the 11 extra fields `[isLostTrack,A,L]` to that track. Keep
appended tracks as independent full F objects, SVs as independent V objects. No fabricated common
partner or nearest-neighbor duplicate.

Use one extra encoder with a common 128-wide token format. Its layout is fixed even when a family is
missing.

1. Form a raw vector of width `128+30+4+3=165` per valid slot. First 128 are the matching `t` or zeros
   for an independent object. The 30 measurement positions contain the 11 extras, F, or V in listed
   order followed by zeros. Apply pilot field scaling. Four coordinates are
   `log(max(pT,1e-6)), eta, sin(phi), cos(phi)` from that object's p4. The last three positions indicate
   ordinary, appended, or SV object type. This type is privileged teacher information only. Use one mask
   for real objects, upper bound 100. Do not use Scouting for any of these teachers.
2. Stem `165→128→128` with GELU between and terminal LayerNorm. Use two pre-LayerNorm Transformer
   encoder blocks, width 128, four heads, FFN 256, GELU, dropout 0, no positions. Prepend one learned
   readout token, exclude padded keys and zero padded outputs. Map the normalized readout through a
   linear layer and LayerNorm to `e[64]`. Set it to exactly zero on empty input after normalization.
   This permits association before reducing an unordered set. No direct skip from a privileged token to
   the classifier.
3. Use `g = sigmoid(G([h,e]))`, `D = g * W(e)`, `z0 = C(h)` and `z1 = C(h+D)`. `C` is the existing
   common linear classifier. `G` is linear to 128, weights initialized zero, bias −2. `W` is bias-free
   to 128 with Xavier uniform weights. Starting with a small gate limits disruption while keeping the e
   path differentiable. Do not apply a normalization after adding D. Require bitwise `z1 == z0` when e
   is explicitly zeroed in eval. Export `D` after gating and `Z = center(z1-z0)`, with
   `center(v)=v-mean_class(v)`.
4. Optimize `0.75 CE(z1,y) + 0.25 KD(z1, OFFLINE_logits)` for JOINT, FROZEN, MULTI and CONTEXT. This is
   KD on the **teacher's corrected classifier**. FROZEN, MULTI and CONTEXT load the selected COMMON
   weights once. Enforce eval mode again after each parent `train()`, use `requires_grad_(False)` and
   `no_grad` for COMMON feature extraction. Evaluate its final linear operation on `h+D` **with autograd
   enabled** and frozen weights. Otherwise the correction cannot learn. Verify nonzero gradient to W on
   a nondegenerate fixture, zero COMMON gradients and unchanged COMMON buffers. JOINT trains the entire
   fresh path with the same loss and no stop-gradient.
5. Select on `z1`. Report `z0`, corrected logits, corrected-minus-common scores, norm distributions of e
   and D, `||C.weight @ D||`, coordinate variances, fraction near gate saturation (<0.01 or >0.99), and
   performance on identical vs changed ordinary support with counts. Suppress undefined subgroup
   metrics. Never optimize the selector using subgroup results.

**CONTEXT** feeds only COMMON's retained ordinary charged tokens and their own p4. Zero all 30
measurement coordinates, use ordinary type throughout, no cap from full Offline, appended objects, SVs,
extra counts or occupancy flags. Keep the identical 165-wide stem, readout and gate. This tests residual
learning from information present in COMMON. Different token populations still limit causal
interpretation.

**EXTRA** uses the same set construction with zero context in all 128 positions. Ordinary rows carry
just extra measurements and their geometry. Independent objects retain their own full fields. Replace
the 64 readout with a normalized 128 readout and a linear six-class classifier, CE only. It is a
privileged control with kinematic information, not a measurement of isolated detector information.

**MULTI** uses four independent copies of the extra encoder with 32-wide outputs. In order feed (1)
ordinary `[isLostTrack,A]` and matching t, (2) ordinary L and matching t, (3) appended F alone, (4) V
alone. Keep geometry and type, zero unused channels. Each has its own readout and explicit empty mask.
Concatenate to 128, replace G with `256→128` and W with bias-free `128→128`, same gate initialization.
Ablate one unstandardized block at a time in validation by zeroing it before G and W. Log family
availability, performance changes and the all-zero identity check. A missing family is an actual zero
vector in the bank before standardization. Its standardized target remains supervised, since absence is
useful evidence.

### 5.3 Scouting with privileged objects

SCOUT_SV starts with Scouting C/N and appends a third `Embed(11,...)` for the first ten Offline SVs.
Preserve p4 and pilot-scaled V with only `etarel,phirel` replaced by SV-to-Scouting-axis offsets from
section 3. Use three trimmers, standard shared ParT and six-logit CE classifier. This teacher is never
deployable.

SCOUT_SV_MATCH shares those initial tensors. Obtain the exact `native_offline_index` returned before
midpoint repair in `views.de050` with
[linear salience](../contracts/HCWDL_FULLCARD_SALIENCE_MATCHING.md). Use the same raw order and full
ordinary-plus-neutral eligibility as the pilot, then undo the merged Scouting indexing. Require a real
charged Scouting row, `0 <= native_index < n_cpfcands`, matching nonzero charge and strict `ΔR² < 0.05²`
between the original p4 directions. A valid matched ordinary row need not be in the OFFLINE top 90.
Reject an unavailable pair without rematching. Keep original Scouting fields and p4 unchanged.

For accepted rows project scaled `[isLostTrack,A,L]` and a presence bit through `12→64→128` with GELU
between. Multiply by the acceptance mask **after** projection and add to the charged embedding before
the particle encoder. Initialize the last linear layer to zero for an exact SCOUT_SV starting function.
Align rows with the trimmer sidecar. There is no loss on the pairing. Log accepted/eligible counts,
unmatched reasons in check order, ΔR and Offline-to-Scouting pT ratio quantiles per class. Verify a zero
acceptance mask recovers the same particle features as the reference path. Both students R18 and R19
only regress the resulting 128-vector.

### 5.4 T02, T06 and Q07

Use the algorithms in the local
[tree code](../../src/hlt_classification/luka_target_diversity_600k_hydra/trees.py),
[graph models](../../src/hlt_classification/luka_target_diversity_600k_hydra/graph_models.py) and
[query teachers](../../src/hlt_classification/luka_target_diversity_600k_hydra/query_teachers.py) as
test references. Extract pure functions with provenance. Do not import the old campaign registry into a
production fit.

**T02.** Use all retained COMMON p4, at most 150 leaves. No lost tracks, vertices, grooming, beam
removal or angular cutoff. Build exclusive Cambridge/Aachen trees on CPU in FP64. Canonicalize signed
zeros and sort initial p4 lexicographically. Reject negative E or `m² < -1e-6 max(E²,|p|²,1)`. Clamp
smaller negative roundoff to zero. Use `y=0.5 log(max(E+pz,1e-12)/max(E-pz,1e-12))` and wrapped phi.
Merge minimum `Δy²+Δphi²`, E-scheme vector sum. Match the reference heap and lexicographic subtree keys
for ties, including duplicates. Put harder child a first by decreasing pT then key. For softer b let
`dy=y_b-y_a`, `dp=wrap(phi_b-phi_a)`, `d=hypot(dy,dp)` and `z=pT_b/(pT_a+pT_b)` or zero at zero
denominator.

Each of `n-1` internal nodes receives `[ln(pT_b*d), ln(d), ln(z), ln(m_parent), atan2(dy,dp)/pi]`, log
arguments floored at `1e-8` and zero orientation at coincidence. Standardize over all splits of unique
TRAIN jets with FP64 population moments, SD floor 0.001. Connect internal parent and internal child both
ways. Add a self-edge only for an isolated split. One-leaf jets use a learned 384-vector initialized to
zero. Build an array of offsets, features and child indices without dense pair relations. Require the
heap and slow reference to agree on ties and adversarial trees. Workers may parallelize across jets,
never reorder the final stream or merge moments in completion order.

For both graph teachers define EdgeConv messages on `[x_i, x_j-x_i]`. Each listed linear layer has
BatchNorm and ReLU on valid edges only. Use running stats without updating on a singleton, skip empty
inputs with connected zeros. Mean incoming messages, add identity or a trainable linear shortcut to the
final width and apply ReLU. Canonically sort edges by jet, center and neighbor for ordered reductions.
For T02 apply six blocks with two linears each at widths 32,32,64,64,128,128. Concatenate all outputs to
448, linear to 384, valid-node BN and ReLU, mean pool per jet. Head `384→256→128` with ReLU, dropout 0.1
after the first activation and final LayerNorm. Linear six-class CE from this E128.

**T06.** Use every valid F, N and V object in full OFFLINE, no random trimming. Embed each collection
separately with `D+5→64→64`, GELU and final LayerNorm. Use the four p4-derived coordinates from section
5.2 plus `log(max(E,1e-6))` so the stem can also see measured energy. Keep the different collection
stems. Canonical order is charged, neutral, vertex and retained order within each. First kNN graph uses
`Δeta²+Δphi²` with wrapped phi, next two use squared Euclidean distance on the preceding detached
learned vectors. Per jet set `k=min(16,n-1)`, exclude self, use self for a singleton and stable ties by
canonical rank. Edge features still carry gradients. Use three blocks with three linears per block at
widths 64,128,256, concatenate to 448, merge to 1024 using valid-node BN and ReLU, mean pool and use
T02's head with input 1024, CE. This replaces the donor's 17-field stem. Differences from T02 reflect
inputs as well as architecture.

**Q07.** Keep the full OFFLINE particle stack through the eighth block. Replace the single class token
with six independently initialized learned 128-vectors. For each, run the same two class blocks with
only that query and the shared particle memory, same padding and final norm. Batch queries by folding
them into the batch axis if equivalent. Each normalized `q_k` has a separate linear scalar readout
`z_k`. Remove unused original classifier, query and duplicate pool parameters. All six queries are
computed for every jet. No truth-conditioned attention or inter-query mixing.

```text
I_k = {i | y_i in {0,k}}
b_k = mean_{i in I_k} BCEWithLogits(z_ik - z_i0, 1[y_i=k])
loss = CE(z,y) + (b_1+b_2+b_3+b_4+b_5)/5
```

If `I_k` is empty, use a connected zero for that term. If one label is present, use its rows. This
resolves "missing pair" to match the
[actual pair loss](../../src/hlt_classification/luka_target_diversity_600k_hydra/losses.py). Compute
conditional sums and counts globally. Preserve a six-by-128 export in class order. No query trained only
on the ground-truth class and no reduction to a single average vector.

## 6. Additional student targets

### 6.1 Reductions and transforms

For non-set scalar/vector/distribution targets use independent `P_d` heads on h, one named output slice
per logical field in a group. For R04/R05 use a shared per-token MLP on `[final_token,h]` with
`256→128→d`, GELU, no dropout. R09–R19, C01, C02 and all diversity slots use a distinct `P_d` per
exported vector. Each of Q07's six heads predicts its own vector from h even for QCD.

* Use beta-1 SL for real targets, BCE with logits for binary targets and CE on logits for categorical or
  normalized histograms. For counts use SL on standardized `log1p(count)` except discrete set fields in
  section 7. Use `asinh(x)` for signed impact or significance scalars and `log1p(x)` for nonnegative
  masses and pT sums. Extend the mass transformation to negative values with the same sign convention as section 7. Ratios/fractions in [0,1] use unscaled SL. No parameter of these transforms is
  learned from validation.
* Standardize transformed regression coordinates with FP64 mean and population SD over valid unique
  TRAIN observations, floor 0.001, then cast to FP32. For new **physical** regression coordinates only,
  clip z to [−5,5] and record the clipped fraction. Never clip learned embedding targets. Per-slot
  validity excludes absent values from moments and losses. Missing all observations yields neutral stats
  (0,1), a disabled field with count zero and explicit status. Keep constant targets with the floor. An
  unexpected nonfinite real measurement is an input error.
* Average coordinates within a field, then valid fields within a named group, then valid groups per jet,
  then all jets. Equal group weight prevents dozens of layer bins from dominating a count. Binary
  absence is a valid target when specified. Omit undefined values via masks, never multiply NaNs by
  zero. Empty groups give a connected zero if no group remains. Repeated exposures use the original
  row's targets. A term's coefficient is applied once, after reduction.

### 6.2 R01–R05 and the local component of M08

Always construct these from the **retained** OFFLINE rows before stochastic trim. Threshold unscaled
stored quantities. In particular `sv_d3dsig` and `cpfcandlt_btagSip3dSig` must be read before pilot
scaling and clipping. Treat a track as displaced for these targets if **signed** `btagSip3dSig > 5`.
This emphasizes the positive tail. The negative tail remains represented in R03.

| Row | Exact groups | Reason for the choice |
|---|---|---|
| R01 | One group for any SV, count, counts at `d3dsig > 5,10,20` and second-SV presence. One group for each of the two largest d3dsig vertices with significance, mass and ntracks, masked if absent. Stable ties by original slot. | Gives precise decay evidence without reconstructing a full set. Empty jets still teach absence. |
| R02 | Average four groups. R01 as one nested group. Appended-track count, any and fraction of scalar charged pT. Ordinary-track counts above signed Sip3dSig 3,5,10, maximum significance and a VTX_ass histogram. Mean of each of the six L fields and fraction with zero total pixel layers on ordinary tracks. | Asks if missing tracking details add information beyond vertex counts at the same total weight. |
| R03 | Charged and SV multiplicities together, then one group per histogram below. | Keeps tails, correlations and abundance distinct. |
| R04 | Per valid charged Scouting token, one disk with `0 <= ΔR < 0.1`. Predict any SV, count of displaced F objects and sum of appended-track vector pT in GeV. | No identity assignment, only local evidence from original directions. |
| R05 | As R04 in three disjoint rings [0,0.05), [0.05,0.1), [0.1,0.2). | Tests whether separating the core from its neighborhood improves transfer. |

For R02 use `sum pT_appended / sum pT_F` on retained vector pT, mask when the denominator is zero. Use
raw integer VTX_ass categories 0 through 7 and one other bin. Empty ordinary support masks fractions,
maxima and means. Count zero stays valid.

R03 uses the following fixed interior edges with implicit underflow and overflow bins,
`searchsorted(side="right")`. Divide each histogram by its own valid object count. No density-by-width
weighting, pseudocounts or bin tuning. Mask an empty histogram. Use all F objects for track histograms.

| Histogram | Edges or construction |
|---|---|
| SV d3dsig | 0, 2, 5, 10, 20, 50, 100 |
| Signed track Sip3dSig | −20, −5, −2, 0, 2, 5, 10, 20, 50 |
| Sum of all six measured layer counts | 1, 4, 7, 10, 13, 16, 20 |
| Joint track vector pT in GeV × signed Sip3dSig | pT edges 1, 2, 5, 10, 20, 50 and the same signed edges. Flatten with significance varying fastest, 70 cells. |

For both local rows use the SV **momentum** direction. Sum qualifying objects independently per token.
The same object may inform multiple tokens. Use FP64 squared distances before rounding with inner
inclusive and outer exclusive bounds. Compute targets once for retained Scouting slots, gather by
post-trim sidecar, average three fields then rings then valid charged tokens per jet. A jet with no
surviving charged tokens contributes zero, with a reported count. Local moments are over valid pre-trim
TRAIN tokens separately for each ring and quantity. No p4 target or residual enters attention. Test that
disk counts/sums equal the sum of the first two rings before transforms and that presence equals their
logical OR.

### 6.3 R09–R19 and learned-target controls

For every learned E or D normalize each coordinate using its own TRAIN moments as in
`objectives.standardize`, generalized to the registered width. Z is different. Center each six-way
difference across classes, scale it by the single `max(0.001,sqrt(mean_i,k(Z_ik²)))` computed in FP64 on
unique TRAIN, without further mean subtraction. This preserves relative logits. Predict centered output
for Z by subtracting its own class mean. Apply averaged SL in all cases.

| Row | Required prediction and comparison |
|---|---|
| R09 | EXTRA E128. Compare with C01 for a focused target vs another ordinary Offline prediction. |
| R10 | `center(z_OFFLINE-z_COMMON)`. The models were fitted independently. Check CE and logit scale differences before interpreting. Never subtract unrelated hidden coordinates. |
| R11 | JOINT e64, learned in a system free to repartition common and extra information. |
| R12 | FROZEN e64, the missing-information bottleneck. |
| R13 | FROZEN D128, how the frozen representation was corrected. |
| R14 | FROZEN e64 and D128 with weights 5 each. The same teacher and total weight as R12/R13 isolate the target choice. |
| R15 | FROZEN Z6 from its own corrected and common logits. Test whether retaining only score-relevant directions suffices. |
| R16 | MULTI measurement, layer, appended and SV vectors in that order, 2.5 each. |
| R17 | Same four vectors at 1.25 each plus MULTI D128 at 5. Test whether predicting the fused effect helps. |
| R18 | SCOUT_SV E128. Test learning from vertices in the Scouting frame. |
| R19 | SCOUT_SV_MATCH E128. Compare directly with R18, including match coverage diagnostics. |
| C01 | New independently initialized E128 head on the existing standardized OFFLINE bank. Controls the effect of an extra target head with an already familiar target. |
| C02 | CONTEXT e64 and D128, 5 each. Pair predictor initialization with R14. Any gain could come from another encoding of ordinary context. |

## 7. Object-set reconstruction

**Question.** Can a removable decoder force useful information into the native representation without
imposing a false one-to-one correspondence between detectors? The matching here is between predicted
slots and Offline objects. It never pairs a Scouting input track with an Offline answer.

| ID | Targets and queries | Interpretation |
|---|---|---|
| R06 | One set, all retained SVs, 10 queries. | A small, directly useful object set. Reuse exactly this decoder in M03 and M15. |
| R07 | All F objects with positive raw Sip3dSig > 5 after top-90, including qualifying appended tracks, 90 queries. | Prefer displaced evidence over numerous uninformative particles. |
| R08 | Three sets, F 90, N 60 and V 10. Include every field and p4, with separate assignments. | Measures whether reconstructing the full retained Offline view helps beyond focused reconstruction. |
| C03 | R08 with both jet and particle memory detached **before** any trainable decoder projection. | A same-cost negative control for the effect of decoder gradients. The decoder still learns. |

### 7.1 Decoder and target representation

Use one shared decoder per fit, memory `[h, final_valid_particle_tokens]`, width 128. Prepend h as a
valid token. Add learned jet/charged/neutral type embeddings to **decoder memory only**. Use three
pre-norm decoder blocks, each self-attention over the active learned queries, cross-attention over
masked memory, FFN 128→512→128 GELU, eight heads, residuals, LayerNorm eps `1e-5`, no dropout. Learned
slot queries and type embeddings have std 0.02. For R08/C03 concatenate F,N,V queries, allow cross-type
self-attention, and split after a final LayerNorm. Use type-specific linear heads for presence, p4 and
the named field outputs. No target count, truth ordering, reference axes derived from Offline, original
slot ID or target field is a decoder input. A native student may have no charged tokens. The prepended h
keeps memory nonempty.

Each real target has an independent presence label after assignment and two regression groups.

1. **Four-vector group**. Regress
   `[ln(max(pT,1e-6)), eta-eta_scout, sin(dphi), cos(dphi), ln(max(E,1e-6))]`. Use the section 3
   pre-trim Scouting axis. Standardize the two logarithms and relative eta with TRAIN population
   moments. Keep sine and cosine unscaled. For audit invert the transform with `atan2(sin,cos)`,
   `px=pT*cos(phi)`, `py=pT*sin(phi)`, `pz=pT*sinh(eta)` and predicted E. Record invalid norm and
   spacelike rates. Do not impose a massless constraint or feed a reconstructed jet into the classifier.
2. **Measured-field group**. Reconstruct every named field in F, N or V from the retained raw columns.
   Use BCE for isEl, isMu, isChargedHad, isLostTrack, isGamma, isNeutralHad, and a positive-charge bit
   for F. Use CE for `lostInnerHits={−1,0,1,2}`, `quality={0,1,5}`, `VTX_ass=0..7`, each L count `0..9`
   and SV ntracks `0..35`, each with an additional other category. These are distinct categorical heads,
   not a one-hot particle species assumption. Verify integer coding and report other-bin occupancy. Use
   sin/cos for stored phirel with one mean over the two components. Keep the stored relative directions
   as measured features, distinct from the p4 group. For signed displacement and significance fields
   `dz,dzsig,dxy,dxysig,d3d,d3dsig,btagSip3dVal,btagSip3dSig,btagJetDistVal` apply asinh. Use `sign(x) log1p(abs(x))`
   for normchi2 and mass. Standardize all other real fields including already logged
   channels directly. Never log a log. Use per-set moments over all valid TRAIN targets after cuts.
   Section 6 physical z clipping applies to standardized coordinates. Record saturation, including p4
   tails. Inverting a clipped coordinate gives the clipped value.

All ordinary stored field values on real target slots count, including legitimate zeros and
`lostInnerHits=-1`. No generic zero/sentinel imputation. Validate branch presence, ranges where declared
and finiteness prior to scaling. A missing required branch or unexpected encoding is a schema issue. No
label-based veto. Weight coordinates equally within p4, named fields equally within their group, CE
fields by their per-object CE without summing categories. Never compute field losses on padded objects.

### 7.2 Assignment whose cost matches the training loss

For one jet and one type, S slots, N targets, N ≤ S, slot presence logit `a_i`. Define
`p_i = softplus(-a_i)` and `q_i = softplus(a_i)` as positive and absence BCE losses. Let
`d_ij = 0.5 mean_SL(p4_i,p4_j) + 0.5 mean_field_loss(i,j)`. Use natural logs. Let `A = 1[N>0]+1[N<S]`.
Give matched and unmatched presence groups equal total weight when both exist so a rare target is not
overwhelmed by unused slots.

```text
Lpres = ( sum_{i matched} p_i / N  +  sum_{i unused} q_i / (S-N) ) / A
Lobj  = sum_{(i,j) matched} d_ij / N
Lset  = Lpres + Lobj
cost_ij = d_ij/N + p_i/(A*N) - q_i/(A*(S-N))
```

**Omit terms with zero denominator before division.** For N=0 skip matching, use mean absence BCE and
zero object loss. At N=S there is no q term. The negative q term removes the cost of declaring a matched
slot absent. All other terms are assignment-independent. This is a rectangular minimum-sum problem, one
distinct slot for every target. As a unit example, S=2, N=1, a=(0,0), d=(0.25,1) selects slot 0 and
gives `ln(2)+0.25`. For N=0 with the same logits the loss is `ln(2)`.

Canonicalize target order by the lexicographic numerical tuple of original p4 then all raw fields,
signed zeros normalized. Use predicted query order for rows. Exact duplicate columns are
interchangeable. Build detached pair costs in FP32, copy once per bounded chunk to contiguous CPU FP64
and solve with pinned `scipy.optimize.linear_sum_assignment`. No random jitter. For deterministic ties
require identical solver version and row/column order. Test exhaustive enumeration at S≤5, with
reordered truth, equal costs, N=0,1,S and mixed lengths. If multiple optima differ by tiny FP32
rounding, compare the objective to the reference tolerance and require repeatable selection in the
pinned runtime.

Use chunks of at most eight jets per replica. Accumulate pair costs over fields without a
`B×S×N×all_categories` tensor. Gather log probabilities for categorical targets. Solve only real
columns. Validate cardinality, uniqueness, finite cost and membership. Recompute selected losses on the
original differentiable outputs with indices fixed, then average types equally per jet including empty
sets. The decoder sees gradients through its presence and matched fields. No gradient passes through the
solver. Keep R00 once and add `2*r*mean_jet(Lset)`. Log presence, matched fields, p4, target
multiplicities, predicted count `sum sigmoid(a_i)`, solver time and peak workspace by type. Never
silently drop a slow jet. The [prior reconstruction results](../LUKA_RECONSTRUCTION_RESEARCH_HANDOFF.md)
motivate an explicit gradient control instead of assuming that easier reconstruction improves tagging.

## 8. What each comparison can establish

### 8.1 Diversity, strength and combination rows

Each combination reads teacher exports directly, never another student's outputs. The additional
coefficients below are peak values. All reach the same endpoint at update 14,064.

| ID | Added objective on top of R00 | What a gain would suggest |
|---|---|---|
| B04 | `(10/3) sum` of the three existing SL terms with no new head | Stronger existing representation supervision may suffice. |
| T02_W10 | 10 × splitting E128 | A hierarchy of splittings supplies information absent from a conventional pooled target. |
| T06_W10 | 10 × neighborhood E128 | Dynamic relationships can transfer beyond a global attention target. |
| Q07_W10 | `10/6` per class vector, six heads active on every jet | Training the teacher for QCD separation may improve rejection at the relevant thresholds. |
| M01 | T02_W10 increment + R14 increment, 20 | Radiation and missing tracking evidence may complement each other. |
| M03 | M01 increment + R06, 22 | Check the marginal value of explicit vertex reconstruction after learning the correction. |
| M06 | T06_W10 increment + R16 increment, 20 | A neighborhood teacher may organize the four specialized measurements. |
| M08 | M06 increment + R04, 30 | Spatial supervision may put that evidence in the right tokens. |
| M13 | Q07_W10 increment + R14 increment, 20 | Class-specific decisions may focus the correction on confusing flavors. |
| M15 | M13 increment + R06, 22 | Determine whether explicit vertices add value to heavy-flavor decisions. |

For the first comparison publish `m(M01)-m(R14)`, `m(M01)-m(T02_W10)` and the interaction
`m(M01)-m(R14)-m(T02_W10)+m(R00)`. Repeat with M06/T06_W10/R16 and M13/Q07_W10/R14. Use macro AUC and
separately log R50 where finite. A combination can beat both singles even when the interaction is
negative. M03−M01, M08−M06 and M15−M13 isolate the additional decoder or local task conditional on those
bases. Compare every W10 with B04. Coefficients do not equalize effective gradient norms or parameter
counts. B04 does not control for the larger predictor capacity of six query targets. Treat explanations
as hypotheses.

### 8.2 Diagnostics that discriminate between failure modes

On the first 128 TRAIN draws of epochs 1, 3, 8 and 15, use the state **before** the first update and the
actual step's ramp. Run a disposable replay with the same stream snapshots, negative indices and inputs.
Compute gradients of the weighted CE, each teacher embedding and logit KD, contrastive term, each extra
family, joint extras and total. Compare on the native encoder excluding classifier and heads. Accumulate
true summed gradients in global parameter order, compute FP64 dot products/norms, `||g||/||gCE||` and
cosine. Mark zero norm unresolved. Do not sum individual norms. Also record norms for particle vs class
blocks. Never update the optimizer, running stats, original trimmers or persistent RNG. Use a fresh
model copy per probe component if needed to avoid retaining 20 gradient graphs. Verify a subsequent
training step is unchanged. Diagnostics are measured work in the time budget.

Save loss sums, active counts, weighted contributions, LR, ramp, class exposures, gradient finiteness,
realized trim lengths, cadence, peak memory and timing each epoch. For extra vectors include
constant-coordinate fraction, standardized SL and mean cosine on nonzero targets. For Q07 include
per-slot errors. For summaries, sets and neighborhoods include active support and a unique-TRAIN
constant predictor reference. For C03 compare state hashes against R00 at initialization and the
deterministic full/tail fixture. If a detached decoder changes native updates, investigate RNG
consumption, global clipping, update ordering or accidental shared parameters. A statistically weak real
result alone is no reason to suppress a comparison.

## 9. Artifacts and reproducibility

### 9.1 Identity and publication

Use the new namespace `SCOUTING_RUN3_HYDRA_<KIND>/v2`, schema_version 2, content-hashed canonical JSON
(sorted keys, compact separators, ASCII escapes, no NaN or infinity, exclude `content_hash` itself).
Required envelope fields are `contract, schema_version, scope, parents, source, content_hash` plus the
strict kind-specific body. `scope` is one of `technical, development_validation`. Enforce
`final_test_accessed=false`, `final_test_sealed=true` and `event_independence_verified=false`
throughout. Require exact version and parent inventories. Use full lowercase SHA-256 strings, bind
payloads by relative path, length and byte digest. Separately hash semantic arrays with name, dtype,
shape, axis interpretation and contiguous little-endian bytes in declared order. Always recompute
digests on reuse. Reject object arrays, metadata duplicates, path traversal, links and foreign scopes.

| Kind | Bound parents and minimum body |
|---|---|
| SOURCE, ENVIRONMENT | Git commit and tree, runtime allowlist and hashes including shell/registry/donor code, clean status, executable and library roots, package and installed Weaver hashes, driver/device/Slurm evidence. Keep observed node/job IDs out of scientific identities. |
| REGISTRY, RECIPE | Exact design and expansion, input/target layouts, ordered weights, initialization streams, selector, clocks, precision, algorithm versions and dependency graph. |
| POPULATION, STATISTICS | Registered source/split/bundle, roles, file and row counts, ordered identities and labels, view hashes, transforms, validity counts and moments. Teacher-derived moments also bind selected model. |
| QUALIFICATION, RESOURCES | Exact released code/environment, fixture population, representative cases, parity and restart evidence, admission calculations, quota receipt and proposed concurrency. |
| SPEC, TASK, APPROVAL | Freeze input, recipe, code, environment, qualification, resource profile, roots, graph, literal job argv templates, allowed execution scope and dry-plan digest. Approval separately binds the complete plan. |
| SUBMISSION, ATTEMPT | Job ID, expanded dependency IDs and command digest, attempt predecessor, task and root locks, submission journal and reconciled scheduler state. |
| EPOCH, STATE, SELECTED | Previous epoch digest, task and realized parent receipts, sample proof, metrics, state digest, current winner and ordered update index. Selected payload binds its winning epoch and readout. |
| BANK, PREDICTIONS, FIT | Producer, selected state, bank slots and statistics, row proofs, selected validation payload, history tip, export and replay evidence. FIT is the completion marker. |
| REPORT | Ordered registry and all 60 FIT hashes, anchor lineage, metrics and paired comparisons, uncertainty settings, caveats and shortlist. Partial reports have separate kind and explicit missing IDs. |

Avoid cycles. SPEC refers to recipes and the logical DAG, never future jobs or result hashes. Tasks name
required producer IDs and output slots. At execution bind the actual published FIT and slot hashes in a
realized parent record **before** initializing the model. A child's resume must verify those same
parents. An immutable epoch may reference the digest of a state blob. The blob embeds the prior epoch
and step, never its own digest or the new epoch's receipt.

Single-writer, same-filesystem publication only. Create an exclusive temporary blob, flush/fsync, verify
and install with no-replace semantics, then publish the canonical receipt last, sync the parent
directory. A reader ignores partial blobs and mutable hints. An existing identical record may be
verified idempotently. A conflict is evidence of a different attempt or corruption. Never overwrite it.
Verify filesystem behavior on the actual shared mount before release.

### 9.2 Target and prediction formats

* Core raw selected TRAIN export uses the
  [pilot format](../../src/hlt_classification/run3_pilot/training.py) `identities[N] S64`,
  `labels[N] int64`, `logits[N,6] float32`, `targets[N,128] float32` standardized plus
  `mean,scale[128] float64`. Archive with `allow_pickle=False` on load. M0HLT has the same export for
  DE050, with a shorter cache lifetime. Retain the model and verification receipt.
* For extra banks store or regenerate the named outputs in section 5. Raw outputs are FP32, slots
  `[N,d]` in row-major order. Keep per-slot moments and semantic digests for pre- and post-normalization
  arrays. For Z compute from paired raw logits in FP64 before final FP32 scaling. Store FROZEN's own
  z0/z1 or sufficient lossless columns to verify their difference. R10 requires the exact selected
  COMMON and core OFFLINE logits. Never replace `h` by a predicted embedding. R16 and R17 consume the
  same MULTI outputs.
* Validation saves `identities[N]`, `labels[N]` and raw native `logits[N,6]` in canonical order. No
  predictions per epoch beyond the current winner are required. Use FP64 for scoring. Keep selected
  model weights on CPU with explicit trim buffers and input/architecture hash. Only the native tagger
  state is deployable. Teachers with frozen submodules bind their selected parent states and reconstruct
  exactly.
* Evaluate in eval/no-grad, global 128 contiguous rows divided across four devices in order, final 64
  TRAIN and 32 validation. Require exactly one output per unique row. Export in the **same** dtype,
  library stack, device profile, batching, masking and normalization order on regeneration. Compare
  semantic hashes for regenerated values and actual file hashes for reused files. A digest mismatch
  never licenses a relaxed tolerance or a replacement bank. If exact regeneration is infeasible, revise
  the measured cache profile to persist that producer first and requalify **before** dependent science.
* Producers emit every registered target once from the winner. Stream values into preallocated RAM,
  compute FP64 moments in canonical row order, record raw/output hashes and atomically publish the
  designated persistent files. A child loads each bank once, or reconstructs the needed producer once
  over unique TRAIN in host RAM and verifies it before training. It releases the temporary teacher and
  its view, then gathers by sampled indices for all epochs. Consumers never race to publish new
  variants.

### 9.3 Restart without a library of optimizer files

Commit epochs transactionally. Two rolling state generations per live fit plus a selected snapshot
suffice. Keep the full small epoch receipt chain. Save network including all trainable auxiliaries,
optimizer, local master BN, every trim counter, Python/NumPy/Torch CPU and four CUDA RNGs, seed tables,
update index, sampler and negative generator state, active recipe, parent proofs and best record.
Serialize simple arrays/tensors and validated primitive values for restricted loading. Initialize the
next process with the same device ordering and use `copy_` into existing counters, never a replacement
CPU attribute.

1. Evaluate validation and compute the candidate winner at the end of each epoch. Write new
   content-addressed STATE, new best weights if needed and EPOCH in that order. Only an unbroken
   verified EPOCH chain commits work. Update the live index last.
2. Under the writer lock retain the latest and preceding committed restart states and the best weights
   referenced by each. Garbage-collect only obsolete campaign-owned **scratch generations** under a
   declared retention policy with exact hashes and an audit receipt. Do not require retired state files
   for history verification. Verify their historical digests in the chain. Immutable selected outputs
   remain available. If retirement cannot be done safely, stop admitting more writes.
3. Resume from the highest committed boundary. Recompute sampler proof and best selection over the
   prefix. Rebuild any lost disposable bank before restoring training RNG. A crash during epoch j
   replays j from the prior boundary. Never splice half an epoch. A corrupted committed state is a hard
   error requiring an audited recovery attempt, not an automatic fallback. If all 15 epochs are
   committed and export failed, reload the recorded winner, verify full validation replay, then finish
   export **without retraining**.
4. Reopen the standalone winning model in a fresh process. Require identical validation identities,
   logits and recomputed metrics in the locked execution profile. Publish FIT last. Only after a
   verified FIT may live optimizer generations be retired by policy. A model's `selected.pt` path alone
   never makes it eligible.

## 10. Four-device execution

### 10.1 Locked process and traffic

Use the [Hydra workspace record](../LUKA_HYDRA_WORKSPACE_HANDOFF.md) as a starting inventory. Verify the
actual checkout, compute node and allocation. Target
`/cs/home/rlyang/hlt_u100_pairs/environment_pair_hydra_v1/venv/bin/python` on the managed Python 3.10.21
base, Torch 2.5.1+cu118, Weaver 0.5.3, NumPy 2.2.6, SciPy 1.15.3 and scikit-learn 1.7.2. These are
candidate pins from the workspace record. Lock actual installation roots, versions, Python ABI, compiled
extensions, model source hashes, CUDA runtime and driver on the compute node. Verify the pilot's
dependencies including the salience matcher. Confirm the installed wheel supports the allocated devices
with a real kernel test. A mismatch needs a newly reviewed environment record. Never repair the shared
runtime from a worker.

Use a clean worker environment. Before Python set `PYTHONNOUSERSITE=1`, `PYTHONDONTWRITEBYTECODE=1`,
`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMEXPR_NUM_THREADS=1` (each variable separately),
`NCCL_P2P_DISABLE=1` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Prepend the verified managed base `lib` to
`LD_LIBRARY_PATH`. In a Conda qualification environment prepend `${CONDA_PREFIX}/lib`. A venv is not a
Conda prefix. Use the exact absolute interpreter with `-I -B -u` and insert only the verified project
`src` in the thin CLI. Set deterministic Torch algorithms with errors enabled, disable cuDNN
benchmarking, TF32 and AMP. Pin attention to the FP32 math backend. Log effective settings. Reject
incompatible silent dispatch.

Adapt the pure mechanics in
[parallel.py](../../src/hlt_classification/luka_target_diversity_600k_hydra/parallel.py),
[transport.py](../../src/hlt_classification/luka_target_diversity_600k_hydra/transport.py) and
[activation_storage.py](../../src/hlt_classification/luka_target_diversity_600k_hydra/activation_storage.py).
Copying the whole TD600K worker would impose its science. Use a new execution contract.

1. One Python process owns one CPU store and one master module/optimizer on logical cuda:0. Enumerate
   exactly four visible allocated GPUs. Before data preparation on **every allocation**, run byte-exact
   broadcast, host-staged point-to-point forward/backward and fixed-order gradient tests on all four.
   Test noncontiguous tensors, empty branches and idle parameters. Any mismatch stops the attempt. The
   NCCL environment setting alone cannot check ordinary CUDA copies.
2. Replicate from the master each step. Broadcast registered parameters through the tested autograd
   wrapper, including frozen and unused parameters correctly. Preserve master device-0 storage for
   in-place running buffers. Local BN uses its own shard. Only replica 0 running buffers and trim
   counters persist. Do not average BN across ranks, fit with four independent optimizers or accumulate
   substeps. Record this dependency on layout. Check the first five trim counter transitions after
   initialization and restart. Frozen components must stay in eval on every replica.
3. Split **draw indices**, in order, 32/32/32/32 or 16/16/16/16. Index each CPU buffer once for that
   shard. Build geometry, graph edges and masks per replica, rebasing edges to local offsets and
   preserving repeated examples as distinct graphs. Retain the original global row order. Stage
   CPU-to-local-device directly. No generic scatter of flat nodes, no cross-jet neighbors. Stage every
   direct cross-device transfer through blocking GPU→CPU→GPU copies preserving autograd. No direct peer
   `.to(other_gpu)`. Use exactly the same guarded transport on backward.
4. Return ordered small tensors for native logits, core embedding/logit predictions, query and vector
   heads. Run set and local losses on the owning replica, returning `[b]` differentiable per-jet losses
   and detached diagnostics so unequal trimmed lengths never need gathering. Gather via the host to
   cuda:0. Compute global Q07 and core objectives once. Keep the three core banks and OFFLINE
   contrastive keys on master for lookup if admitted by the measured master budget. Fix this placement
   on admission. Added target arrays stay in host memory with only required rows copied. No replicated
   giant negative bank.
5. Differentiate the one global objective. Flatten FP32 parameter gradients in the registered order. Add
   in device order 0→1→2→3 on the master with host staging. No further division by four. Preserve the
   distinction between a locally unused gradient and a tensor unused everywhere. Frozen parameters stay
   excluded. Check finite required gradients, step once and release replicas. Keep no live tensors in
   the progress tracker.
6. For **CONCAT training only**, install the lossless saved-tensor hooks inside each replica thread
   during forward. Move CUDA storage spans synchronously to unpinned host memory. Preserve shape, dtype,
   strides and offset semantics on restore. No recomputing blocks or changing BN, trim or RNG. Require
   three-step installed-CUDA reference parity on a fitting support fixture and a separate
   production-size peak test. No reactive precision, activation or batch fallback.

### 10.2 Update pseudocode

```python
for epoch in range(committed + 1, 16):
    reset_epoch_streams(seed, epoch)
    order = sampling.order(train_index, recipe, epoch)
    rng = Generator(PCG64([seed, epoch, 1]))
    for step, ix in enumerate(ordered_chunks(order, 128), 1):
        clock = Clock(epoch, step, steps=4688)
        set_lr(optimizer, pilot_lr(recipe, clock.update, clock.steps))
        optimizer.zero_grad(set_to_none=True)
        # Collate and compute ragged auxiliary losses locally within forward.
        out = four_replica_forward(fit, store, ix)
        base, terms = base_objective(out, ix, banks, rng, clock)
        additions = ordered_group_means(out, ix, supplemental_targets)
        total = base + clock.ramp * weighted_sum(additions, spec)
        require_finite(total)
        total.backward()  # ordered broadcast backward sums gradients
        check_required_gradients(fit)
        optimizer.step()
        record_detached(terms, additions, draws=len(ix))
    scores = evaluate_once_in_order(fit, validation)
    commit_epoch_with_winner(scores, fit, optimizer, clock)
```

The loop describes students. B04 reads the three **unweighted** base SL values for its increment.
Producer dispatch uses its own loss and no student extras. Eval selects the native path and never
executes a decoder. A literal Python sum over a float zero for an entirely empty auxiliary batch is
unsafe. Use a connected zero, with training-only dummy connectivity confined to the corresponding head.
Empty tasks must have the same reduction semantics across replicas.

## 11. Storage and runtime admission

### 11.1 One bounded store

Bind a fresh `/cs/home/rlyang/hlt_u100_pairs/run3_hydra/campaigns/<scope>_<design-input-prefix>_r<attempt>/` under an
authenticated, non-symlinked parent, with full hashes checked on every abbreviated path. Keep only one
verified bundle under `run3_hydra/datasets/<manifest-prefix>/`. Put compute-only arrays in host memory.
Do not copy the environment or any Oscar or Run 2 data. No cleanup of another study is part of this
workflow.

| Item | Capacity estimate or planning limit | Lifetime |
|---|---:|---|
| 43 compressed shards and manifest | 5.22 GiB measured locally | Shared |
| OFFLINE, CONCAT, DE050 core banks | 1.02 GiB estimated | Shared, each feeds all 45 students |
| **Core subtotal** | **6.24 GiB** | Known before artifacts and concurrency |
| Extra shared cache pool | ≤2 GiB initially, including transactions and metadata | M0HLT for DE050, then reusable optional targets |
| Selected weights, predictions and small history | 6 GiB planning allowance for 60 fits | Durable, replace allowance with a measured upper bound |
| Source snapshot, technical evidence, reports and logs | 2 GiB planning allowance | Count actual existing use separately |
| Free safety reserve | max(4 GiB, 15% of initial available capacity) | Never allocate |
| Live state and publication allowance | About 9.26 GiB at 30 GiB initially free under these assumptions | Share across admitted writers only |

These are science estimates. Technical profiling separately reserves 7 GiB for producer
benchmarks plus temporary writer headroom. Review and retire the technical benchmark files
after acceptance if needed. Measure actual unreserved capacity again before registration.
In v2 M0HLT stays inside the 2 GiB additional pool through science closure for replay.

Use `GiB = 2^30`. A core file has `600000*(64+8+6*4+128*4)+2*128*8` payload bytes before headers. With a
private identity and label vector per layout, dense Scouting and DE050 are each about 7.26 GiB, OFFLINE
10.24 GiB and CONCAT 14.48 GiB across both roles. The bare buffers cost 7.22, 7.22, 10.20 and 14.43 GiB
respectively. Share one verified index when possible. Holding all four on HOME plus the bundle would
take about 44.5 GiB. Avoid materializing unused views even on the host. T02 and T06 E128 data each cost
293 MiB, Q07 1.72 GiB and FROZEN E+D+Z about 453 MiB before identities and metadata. R08 uses the
existing retained feature buffer as its source plus typed targets. Do not store per-epoch training
predictions or a second copy of every bank per run.

Initial allowances are allocation ceilings for planning, not asserted artifact sizes. Budget source,
dataset ingestion temporary bytes, immutable exports, prior commitments, state rollovers and interrupted
attempts. Define `free_now` from the smaller verified user headroom and available filesystem space with
other reservations subtracted exactly once. Reconcile a reservation as its bytes become occupied. Never
count a committed file twice. Measure inode headroom too. If the site lacks a trustworthy user quota
query, require a recorded operator measurement with units and headroom before submitting. A directory
size alone is insufficient.

```text
live_i = 3*max_state_i + 3*max_selected_i + max_unpublished_output_i + log_bound_i
free_now >= outstanding_durable + outstanding_cache + sum(live_i still unwritten)
            + outstanding_helpers + safety_reserve
```

Three generations cover two committed copies plus the replacement before retirement. Bound live output
copies by the actual streaming implementation. Use a single locked reservation ledger to admit jobs,
including pending writers, and cap concurrency by both storage and node capacity. A shared file is
charged once only when its publisher and validity are known. Preserve a failed writer's reservation
until reconciled. Check the inequality before staging, before each admission wave and at publication.
Stop new jobs before running out of room. Do not count space the user might free later.

### 11.2 How to avoid paying for repeated inference

1. Core OFFLINE, CONCAT and DE050 banks are durable. Keep M0HLT through DE050's verified handoff, then
   make its cache eligible for the explicit retention policy. Keep selected weights and export proofs
   regardless. M0HLT has no other training consumer.
2. Use **one cold build per missing producer per attempt** over unique TRAIN, in evaluation mode before
   student initialization or restoring RNG. Share slots among all uses within the job. In particular a
   FROZEN E+D request should not trigger two passes. Never compute teacher targets in the minibatch loop
   or rebuild them per epoch. TRAIN matching, tree construction, summary and spatial targets are also
   computed once per needed view. Stream raw shards and free temporary producer views before allocating
   the student. No per-rank data copies on disk.
3. Default Q07 to host regeneration. Evaluate cache candidates at qualification with measured
   generation, view building, normalization, validation of digests, write and warm load costs. T02 gets
   first attention because reclustering all pairs every time can dominate its forward. FROZEN has eight
   consumers (R12–R15, M01, M03, M13 and M15). MULTI has four, T02, T06 and Q07 each have three. CONTEXT
   and each Scouting side teacher have one. Include the cost of reconstructing any frozen COMMON
   dependency.
4. Rank candidates by `(n_consumers*(cold_seconds-warm_seconds)-write_seconds)/peak_GiB`, tie by
   producer ID. Only positive savings qualify. Within the pool choose the feasible subset that maximizes
   **total seconds saved** by enumerating the small candidate list, ranking ties by smaller peak then
   sorted IDs. Model the actual DAG lifetimes. Enforce the per-job overhead rule below first. If
   required, promote Q07 into the same bounded pool for its three users. Freeze choices and planned
   lifetimes in RESOURCES before science. An evicted cache can be regenerated only using its qualified
   path and hashes. Do not silently switch policies when a file disappears.
5. For each profile compare the same student training with all optional targets warm vs its planned
   storage path. Use `extra_fraction=(T_planned-T_warm)/T_warm`, including cold input and target
   reconstruction, verification and transfer. Aim for ≤10%, require projected **≤15% per student** for
   release of this resource design. At five warm hours that permits 45 additional minutes. A pure
   illustration is one extra pass costing one student training epoch, about 6.7% of 15 epochs. This is
   no runtime promise. Slow CPU clustering, full-width set matching and network contention can dominate.
   If over budget, recalculate cache placement and concurrency and remeasure. This is an engineering
   target chosen here. If the measured minimum exceeds it, present the best feasible point and its
   impact for review during release. No loss, feature or exposure cuts to meet the budget.

### 11.3 Measured four-card admission

Use
[the existing resource logic](../../src/hlt_classification/luka_target_diversity_600k_hydra/resources.py)
for the initial profile. Verify site values with live inventory, including actual eligible nodes and
limits. Candidate Slurm settings are `gpus`, account `default`, QoS `normal`, one node, one task, 8
CPUs and either `gpu:geforce_gtx_1080_ti:4` or `gpu:geforce_gtx_2080_ti:4` by registered task. A CPU-only metadata or
reporting job has no GPU request and must have a separately verified site profile. Never substitute an
Oscar or Tigris account.

**Execution amendment, 2026-12-15.** The new placement policy supersedes the single-family
request and the old memory floor for fresh campaigns. No old registration or partial technical
result can be promoted under these rules. Use the 60 unchanged fit definitions and the fixed
assignment in [placement.py](../../src/hlt_classification/run3_hydra/placement.py).

* Keep OFFLINE, M0HLT, CONCAT, DE050, R00, R08 and its detached control C03 on Pascal.
  All six combination models use Turing with their added learned teachers. Keep the
  entire weight scan for each of R06, R07 and R08 on its respective family. Profile and
  replay each fit on its assigned family. Never assign an individual fit based on queue
  speed. Turing's Slurm label contains `gtx` while its CUDA device name contains `RTX`.
* **Hydra placement amendment, 2026-12-16.** Jobs 366598 and 366599 showed that
  driver versions can change on the same hosts. Placement v4 supersedes
  the v3 survey and exact driver groups. Request typed four-card resources
  without host exclusions. Keep at most three jobs per family in each wave.
  Record the NVIDIA driver per allocation. Verify the actual GPU family,
  capability, four-card transport, CUDA runtime and deterministic FP32 behavior
  in every GPU process. Compare the fixed Scouting forward and backward
  [numerical check](../contracts/RUN3_SCOUTING_HYDRA.md#hydra-qualification)
  to the original mechanics reference for the assigned family, including
  profiles, retries and independent replays. Check each result again at
  acceptance or science closure. Only the synthetic check uses its new
  tolerances. All scientific replay and lineage requirements remain in force.
  Use a fresh registration and approvals for this release.
* Only persistent ladder banks may cross families. Load recorded TRAIN arrays with the
  original population, raw export and normalization bindings. An uncached teacher must
  regenerate on the family's qualified hardware and reproduce its hashes. Reading COMMON
  weights for a frozen branch stays within Turing. Do not require identical arithmetic
  across architectures. An apparent small recovery gain against a different-family
  reference needs confirmation on matched hardware before a causal interpretation.
* Request 96 GiB for mechanics and miniature fits, 112 GiB for the 48 full-layout profiles.
  Both fit on a node advertising 128000 MiB when the other required resources are free.
  Use the measured rule below for science. A request of 128 GiB or larger requires a
  larger node. A profile that cannot finish within its request needs separate review
  before admission. The 192 GiB approval ceiling is never the default request.
* Bound loader scratch space by writing each 256-row chunk into a single preallocated
  shard, freeing returned buffers after copying, and joining the four loaders before
  the next pool. Keep existing FP64 moments and normalize teacher arrays in blocks of
  8,192 rows into FP32 storage. Preserve exact row order, shapes and byte hashes.

* Prefer the allocation's hierarchical cgroup peak including child processes and charged cache.
  **Hydra operational amendment, 2026-12-15.** On gpu1702, probe 364915 showed the v1 memory
  and unified controllers both under `/system.slice/slurmd.service`. The freezer alone carried
  the Slurm job ID. For that layout only, require the exact local node, user ID, job ID and
  batch step in the freezer path, then use `SCOUTING_RUN3_HYDRA_PROCESS_BOUND/v2` in the
  reviewed plan. Never count a daemon peak as a job peak. No fallback for a damaged job
  counter, unrecognized membership or missing measurements.
  **Loader measurement amendment, 2026-12-16.** Jobs 365050 and 365051 each reported the
  same high-water RSS for the parent and largest reaped child. Version 1 multiplied that
  child value by four. Linux [getrusage](https://man7.org/linux/man-pages/man2/getrusage.2.html)
  covers children of any kind and can reflect memory before a new interpreter starts.
  Version 2 counts the larger of the parent and all-child high-water readings once.
  Each spawned loader records its own [VmHWM](https://man7.org/linux/man-pages/man5/proc_pid_status.5.html)
  in KiB at shutdown after serializing its results. Verify the readings after joining the
  pool. Budget four times the largest such reading across all sequential pools, in addition
  to the single parent/child maximum. Missing worker readings fail qualification. These
  approximate process counters cannot establish how much memory the failed jobs used
  simultaneously. Retain the 32 GiB file and runtime allowance. The allowance
  covers the 5.22 GiB staged bundle rounded to 6 GiB, 7 GiB of technical benchmarks, 2 GiB for
  additional banks, 9 GiB for checkpoints and other outputs, and 8 GiB for runtime, kernel
  and process overhead. Add the existing 2 GiB replay allowance and any cold rebuild charge.
  This is an engineering estimate. Shared RSS and peaks in different phases may be counted
  more than once. The allowances do not measure actual charged page cache. Requalify the rule
  if the process model, data volume or allocations change. Keep the same 85% utilization,
  192 GiB cap, four-GPU placement, qualifications and fresh release approvals.
* Measure process RSS, pinned and
  unpinned buffers, CUDA allocated and reserved peaks and independent device free-memory samples for
  **each** GPU. Include allocation startup, full/tail steps, diagnostics, validation, export, cold
  rebuild, simultaneous old/new state and process teardown. Missing peak evidence is unknown. Record
  per-phase wall time with GPU synchronization at timing boundaries. Bound full-size arrays using their
  actual layout. Do not extrapolate a miniature's memory by multiplying its entire peak by the row
  ratio.
* For each role use a conservative bound P equal to measured fixed and transient peaks plus any missing
  full-scale arrays and concurrent workers, without double-counting resident buffers. Require
  `P <= 0.85 * requested_host_bytes`. Request at least 98304 MiB, otherwise round `P/0.85` up to the
  next 16384 MiB as in the existing policy. Require measured device peak including non-Torch use ≤90% of
  available dedicated memory on every card. Test cuda:0 separately with the full negative bank. Require
  an eligible node, four-card placement and tested CPU/RAM request. No automatic OOM retry at smaller
  batch or support.
* Run one cold and two warm controlled measurements per distinct cost profile. Exercise at least 256
  timed full updates in aggregate per profile after 16 warmup calls, real tail steps, complete
  validation/export batches and representative occupancy extremes. Include measured costs for input
  hashing, building trees, graph collation, CPU assignment, transport, probing and restart. Measure one
  representative multi-job read burst for the planned concurrency. If unavailable, qualify one
  simultaneous writer and reader job first. Increase concurrency only after measurement.
* Forecast seconds as
  `startup + build + 15*(4687*t128+t64+validation+commit) + probes + selected_replay + export + teardown`.
  Use conservative warm-block seconds per step (maximum of four consecutive 64-step block averages),
  measured full/tail counts and full-scale rate bounds for bulk phases. Report cold and warm estimates,
  requested GPU-hours `4*time` per fit and their sum, and the DAG critical path without queue waits.
  Admit only if `ceil_minutes(1.25*forecast+900 seconds)` fits the verified site limit and the 48-hour
  design ceiling. If a fit cannot fit, engineer and qualify explicit epoch-boundary segments under a new
  execution profile before launch. That must preserve the same scientific fit, clock and result
  identity.
* Disk or runtime failures are technical issues. A low-AUC teacher, negative recovery, weak gradient
  alignment, finite constant representation or censored rejection **never** fails admission.

### 11.4 Scoped recovery of the 18 December qualification

The optional `SCOUTING_RUN3_HYDRA_PAIRED_RECOVERY/v1` execution profile applies only to
`tech_0a8b1b0a5fb6_r1` at `bb97dc556a5637290e6986b6a66ea8f2f1b522ba`.
CPU acceptance 368670 failed the historical cross-node R00 versus C03 comparison.
This root stays failed. A new registration may use the original measurement receipts
only through the [recovery contract](../contracts/RUN3_SCOUTING_HYDRA.md#paired-recovery-v1).
This is the sole exception to repeating all technical work on a changed release.
The new acceptance must authenticate the original evidence, run both families' mechanics,
compare both controls in one four-card allocation with the original miniature teachers,
and demonstrate an exact CONCAT continuation. A mismatch still stops admission.

For this profile, train CONCAT through epoch 8, then restore the same run for epochs 9–15.
Keep the full scientific clock, one selection over all 15 epochs and one final teacher bank.
Use measured per-segment limits. Keep both CONCAT allocations and both control fits on the
Pascal host that passed the paired diagnostic. This limits scheduling flexibility for four
allocations. It avoids deliberately comparing different hosts when requiring exact
weights. The other fits retain family placement v4. Require the original exact
R00/C03 native equality again on science outputs. No teacher, score, selection or
optimizer state moves from qualification into science. Separate approval is required.

## 12. Evaluation and selection

### 12.1 One checkpoint per fit

Use `run3_pilot.reporting.metrics` on CPU with FP64 log-softmax of six raw logits. Select by
lexicographic maximum `(macro_ovr_auc, -cross_entropy, -epoch)` without rounding, over all 15 epochs.
Every epoch scores all 100,000 unique validation jets once, no augmentation, dropout or training-time
losses. For each fit publish the full validation history, selected epoch, native predictions and
independent metric replay. Report all producer results in a privileged/reference table and all 45
students in a separate Scouting-only table. Distinguish the two roles even if a producer is worse than a
student.

**Cross-host verification amendment, December 16, 2026.** The writer and independent replay
must reproduce the original metrics exactly. Keep the selected epoch's metrics identical to its
journal, including the unrounded selection tuple. A later reader of an authenticated FIT may
encounter different FP64 softmax rounding on another CPU. Apply
`SCOUTING_RUN3_HYDRA_METRIC_REPLAY/v1` only to this later recomputation. Accept a finite,
nonnegative ECE15, Brier or truth CE difference up to
`8 * 2^-52 * max(1, abs(saved))`. Log every such difference and retain the saved value.
The allowance covers the one-step differences seen in miniature scores on gpu1901 and the
same softmax calculation in CE. Keep all AUCs, efficiencies, accuracy, counts, thresholds,
rejections, identities, payload hashes and replayed logits exact. Neither the selector nor
the reported recovery uses this allowance. A prior qualification cannot authorize a new
source or recipe.

* Macro AUC is the unweighted mean of the six probability-based one-vs-rest ROC AUCs, including QCD.
  Also show each AUC, argmax accuracy, per-class efficiency, mean truth CE, Brier as mean summed squared
  probability error, and ECE15 from equal-width top-confidence bins. Validation contains 75% QCD. No
  post-hoc prior adjustment or temperature fit.
* For signal k rank `logit_k-logit_QCD`. For efficiency f use the descending signal value at one-based
  rank `ceil(f*Nsig)`. Include scores tied at the cut. With 5,000 signals these ranks are 2,500 and
  1,500. Count **only** the 75,000 QCD jets in the denominator population. Report threshold, both
  passing counts, realized efficiency, QCD total, and `R_f=Nqcd/Npass`. A count of 75 gives 1,000
  rejection. Zero passing means censored with a null numeric value. Keep the raw counts even when
  censored. Do not interpolate the cut, add pseudocounts or reselect by flavor.
* For any finite higher-is-better metric m show M0HLT H, OFFLINE O, R00 B, student X, `X-B`, `O-H`,
  `100*(X-H)/(O-H)` and `100*(X-B)/(O-H)`. The last two are recovery percent and change in percentage
  points. Require positive measured gap for ratios. Keep negative and >100% values. A raw difference can
  still be measured when the ratio is unavailable. Provide reason codes
  `censored, missing_class, nonpositive_gap, unstable_gap`. Never print a null as zero. No recovery on
  losses or ECE. Rank finite raw AUC even if the anchor gap is unresolved.
* A numeric regression fixture uses `H=.90, O=.94, B=.91, X=.92`. Expect 50% recovery and +25 percentage
  points over R00. Independently vary the rejection scores. AUC recovery does not imply the same R50
  recovery.

### 12.2 Uncertainty and confirmation

Use deterministic paired validation resampling for R00 and the shortlist plus their named comparisons.
Keep the original selected epochs fixed. Use 2,000 stratified bootstrap replicates,
`PCG64([12345,replicate,91])` for zero-based replicate, drawing each class's original validation size
with replacement in class order. Use the same multiplicities for every model and flavor. Recompute AUC,
thresholds, passing counts, raw gains, gaps, interaction contrasts and recovery each time. For speed
pre-sort discriminants once, handle tied scores as groups and work with multiplicities. Cross-check the
optimized scorer against explicitly expanded bootstrap rows.

Report the central estimate and empirical 16th–84th percentiles with linear quantile interpolation,
valid count, censored fraction, nonpositive-gap fraction, and raw gap interval. For a recovery interval
require a measured central value, ≥95% valid paired replicates and a strictly positive 16th percentile
of the finite gap. Otherwise report the point when available and mark its interval unstable or
unresolved, showing raw intervals. Never silently drop problematic replicates. These thresholds are
reporting conventions for this study. Resampling measures finite validation sample variation conditional
on the trained models. Physical event independence is unverified. It cannot measure seed variance,
correct for checkpoint/strategy selection or justify a discovery claim.

The following rule prevents selecting 45 different special cases after seeing scores.

1. Rank the 42 non-C students (including B04 and R00) by macro AUC, then smaller CE, then lexicographic
   ID. Keep R00 in contention. C01–C03 are mandatory controls, reported even if a control beats the
   leaders. If a C control wins overall, explicitly flag it and include it as a diagnostic in
   confirmation. Never infer that the proposed information helped when its control did as well.
2. Select one distinct candidate by maximum `0.5*(ln(R50_bb/R50_bb_R00)+ln(R50_cc/R50_cc_R00))` among
   the remaining non-C rows with all four rejections measured. Break ties by the AUC order. If none are
   eligible, say so. Keep all five classes and R30 visible, without class-by-class model selection.
3. Before any repeat, publish candidate IDs, rationale, interaction comparisons and the deduplicated
   repeat set. Always include R00. For combinations add the lower-order combination if any, both singles
   and the increment-only comparator (R06 or R04 where applicable). Include B04 for diversity,
   R12/R13/C02 for R14, R16 for R17, R18 for R19, C01 for extra representation rows, C03 for R08, R01
   for R02/R03, R04 for R05, R06 for R07/R08, R12 for R11, R14 for R15 and R10 for the centered-logit
   comparison. Include the highest control if it beats the primary candidate. Apply the mapping until no
   new IDs appear. Do not schedule this inside the screen.
4. A separately authorized follow-up repeats K distinct students at seeds 12346 and 12347 with the same
   frozen teachers and anchors, costing 2K fits. Match draws, negatives and initialization within seed.
   Show all three paired gains, sample SD and mean, plus the two unseen-seed gains separately. Prefer
   the primary candidate over R00 only if its mean AUC gain across the two new seeds is positive and
   neither new seed regresses. Otherwise retain R00 as the conservative recommendation. Report
   heavy-flavor results independently. Any further evaluation on final test needs new finalist and
   execution locks and separate authorization.

## 13. Implementation order and acceptance

Use [the repository test ladder](../TESTING.md). Each stage ships with tests, evidence paths and a
handoff update. Preserve source maps and existing behavior. A stage may be developed in isolation. Do
not admit its scientific work until the dependent gates are met.

| Stage | Build | Evidence required to exit |
|---|---|---|
| 0 · Freeze | New package, design extraction, expanded spec, donor map, separate CLI and technical/science roots | Exact 60 IDs, acyclic parent and slot closure, rational coefficient checks, stable source fingerprints, no dependency on untracked code. Natural and balanced Oscar recipes unchanged. |
| 1 · Data | Local inventory, separate Hydra transfer, scalar and particle loaders, offset maps, original five views and COMMON | Verify 43 payloads, 700k distinct identities and class quotas, first/last entries per shard, exact pilot view parity on a stratified real fixture, complete TRAIN audit in section 3. Demonstrate no student validation access to Offline fields. |
| 2 · Native baseline | Sampler, objective, tapped and untapped ParT, renderer, toy CPU chain M0HLT/OFFLINE/CONCAT→DE050→R00 | Match pilot sample evidence, all LR endpoints, reference negatives and loss gradients. Native standalone replay passes. A synthetic CPU fixture with reduced negatives has separate technical scope. |
| 3 · Hydra mechanics | Deterministic four-replica execution, state and bank publication, live reservations, exact restart | CPU partition reference, injected broken transport and process death, full/tail mechanics, counter restore, scope rejection and idempotent publication pass. Installed hardware checks pending until stage 8. |
| 4 · Focused comparison | COMMON, FROZEN, R12–R15, CONTEXT, C02, T02, T02_W10, B04, M01 | Raw-slot joins, e=0 identity, frozen-state integrity, reference tree, centered-logit identity, R14 split and M01 additivity all pass. Reuse exactly the same producer hashes across consumers. |
| 5 · Other targets | R01–R05, EXTRA, JOINT, MULTI, SCOUT_SV variants, R09–R11, R16–R19, C01 | All transform, presence, angular, membership and paired-head tests below pass. No training-time target becomes a classifier input. |
| 6 · Sets and diversity | R06–R08, C03, T06, Q07, remaining W10 and five combinations | Exhaustive assignment tests, detach parity, Q07 global conditional means, graph isolation, all 60 forward/backward and export contracts exercised. |
| 7 · Reporting and operations | Full report, uncertainty, frozen seed rule, CLI and worker scripts, submission journal, recovery tests | End-to-end synthetic DAG including negative controls, interrupted jobs, exact dry argv and nonmutation. One deliberately awful but valid teacher still releases all children. All 45 models stripped and reloaded. |
| 8 · Qualification | Installed-Weaver parity on Hydra, four-GPU mechanics and real Run 3 miniatures through the Hydra production workers on the exact release source | Evidence below for every required shape/profile, measured storage and walltime, full dry plan, scientific task inventory, no technical artifact reusable as science. |
| 9 · Release and audit | Separate operator-authorized scientific launch, monitor, verified closure and report | 60 unique accepted FIT receipts, 900 contiguous epochs, 45 Scouting-only prediction replays, exact registered parents and audited data access. Unavailable metrics retain counts and reasons. |

### 13.1 Minimum automated tests

Keep fixtures small, with exact numerical expectations. Test both the simple reference and optimized
implementation. Tolerances for FP32 arithmetic between different implementations start at
`atol=1e-6, rtol=1e-5`, for FP64 formulas `1e-10` absolute and relative. Integer identities, bins,
masks, ranks, sample order, RNG states and payload digests require exact equality. Test ill-conditioned
ties separately. A failed tolerance requires root-cause review, never automatic widening.

| Proposed test group under `tests/test_run3_hydra_*.py` | Required adversarial cases |
|---|---|
| `registry`, `source` | Mutate a weight, stage, source file, fit ID, candidate alias, parent, order, observer, version and scope. All fail closed. Validate known subset and DAG totals by independent construction. |
| `population`, `views` | Cross-shard label swaps, duplicated entries, reordered source, wrong role, path escape, length overflow, corrupt shard. Test exactly 90, 91, neutral-only, tied pT, flag/boundary disagreement, lost track displacing an ordinary track, and cap-before-filter bug. |
| `trimming`, `native` | Pinned installed Weaver vs untapped and tapped native logits, h, input and parameter gradients, BN, counters and RNG at calls 1,5,6 and after restart. Inject a permutation and verify token IDs with unique test markers. Check wrapping/padding matches the pilot. Mutate Offline data while holding Scouting fixed and require identical deployed scores. |
| `sampler`, `matching` | Epoch 1,2,15 proofs, tail indices, duplicate draw in two replicas, rank ties at 256/257/1024, exactly 1,024 unique negatives without self. Compare to the pilot under a fixed seed. Never use the same row as a negative via a second occurrence. |
| `teachers` | Change one extra field and trace the exact pre-pool ordinary row, verify no mutation of COMMON. Check zero gate path, frozen BN, absent MULTI family, JOINT gradients, no CONTEXT access to occupancy. Validate corrected-logit difference equals `C.weight @ D` within tolerance. |
| `geometry`, `summaries` | Wrapped ±pi crossing, two jet axes, exact ring boundaries, duplicate points, zero and two SVs, missing second rank, large pre-clip significance, signed negative tail and saturated bins. For SV significances 24,13,2 expect count 3, counts 2,2,1 above 5,10,20. Test unequal charge, boundary-lost and exactly 0.05 match rejection. |
| `sets` | Permuted targets, all-empty, full capacity, singleton, huge finite logits, padding poison, category other, multiple optimal assignments. Compare detached cost and recomputed loss to brute force. Matched field gradients only on selected slots. Check C03 and R00 native updates, including AdamW state, with all decoder weights still trainable. |
| `graphs`, `queries` | Analytic two-leaf and three-leaf trees, symmetric ties, repeated p4, no SV energy, exact root closure. Zero split, singleton, wrapped angle, k=16 cutoff and no cross-jet neighbors. Verify Q07 outputs all six on each row, each affects its own logit, concentration of one class on one GPU and a globally empty pair. |
| `banks`, `restart` | Corrupt file vs corrupt semantic hash, changed trim state, changed export order, cold regeneration and reindexing, identical names from different teachers, partial state, lost response after publish, missing best state, replay after export-only failure. |
| `parallel`, `budget` | Full and tail, known different gradients per rank, locally empty heads, scaling once, master buffers, byte and backward corruption, silent direct copy, missing resource counters, boundary of disk reserve, independent concurrent leases, no free-space double counting. |
| `metrics`, `workflow` | True ROC ties, zero passing, negative and above-100 recovery, invalid anchor, threshold ties, paired bootstrap, selector ties, complete all-poor run, no final-test path. Interrupt before and after every scheduler journal write. No duplicate accepted job on restart. |

### 13.2 Evidence sequence before scientific release

For this 60-fit Run 3 campaign only, the approved Hydra qualification replaces the general
Tigris miniature requirement in the repository transfer plan and agent instructions. The
Hydra workers exercise the actual Scouting inputs, Pascal and Turing transport, training, export and
replay used for this study. Tigris access, data and job IDs have no role in this campaign.
The original transfer blocks and other studies retain their own requirements.

1. Run focused tests with bytecode disabled, plus all affected pilot, Scouting, graph, transport, loss,
   state and reporting regressions. In the qualified environment run
   `python -B -m pytest -q -p no:cacheprovider` and `git diff --check`. Document failures by scope.
   Validate the machine registry and shell syntax separately. Test from a clean detached checkout to
   catch untracked imports.
2. Prove native FP32 parity against the installed Hydra Weaver build with production feature widths
   and real masks. Review site inventory and, for multiple concurrent fits, a read test at the
   intended concurrency or higher. Bind these checks to the exact commit using
   `SCOUTING_RUN3_HYDRA_SITE_EVIDENCE/v3`. This evidence permits technical registration only.
   The technical phase itself runs the production-worker miniatures. Require all 60 miniature
   fits, all 48 profiles and a successful matching acceptance job before science registration.
3. On Hydra perform full/tail synthetic four-GPU mechanics independently on both families first.
   Require both jobs to pass before releasing any miniature. Deliberately use branch-asymmetric
   labels, long sequences, an empty SV population on one device and a checkpoint reload. Compare against
   a **serial emulation of the same four local shards**, local BN, identical device RNG and reduction
   order. A single global-BN forward is a different estimator. Log known bytes, local gradients, master
   sums, buffers, optimizer, RNG and next-step outputs. Include the dedicated CONCAT offload check.
4. Use the authenticated pilot miniature selection across all shards via `population._plan` and
   `sampling.recipe("mini")`, never a prefix of the signal shards. 3,072 QCD + 1,024 per signal give
   8,192 unique TRAIN rows. 704 QCD + 64 per signal give 1,024 validation rows. Draw 12,288 exposures
   (2,048 per class, 96 updates) with **full** negative quotas. Minimum per-class support 1,024 exceeds
   `86 + max(257,820)=906`. Use one technical epoch per fit at the pilot warmup clock with S=96.
   Exercise full ramp and LR floor independently by injecting clock endpoints **only** in mechanics
   tests. Since 12,288 divides 128 exactly, explicitly add a disposable 64-draw tail fixture.
5. Run the entire 60-ID real-data technical DAG once using the production worker functions, separate
   roots and no science-eligible outputs. Use separate jobs per mini fit to test every producer→student boundary
   on the shared mount and test an interrupted epoch-boundary continuation with two technical
   epochs against the uninterrupted fixture. Require matching actual device IDs/order policy,
   deterministic outputs and identical parent hashes within that technical scope. Test cold replay in a
   new process with no persistent optional banks. Verify all 45 stripped exports from Scouting alone.
6. Profile full layouts and worst support in a distinct technical allocation. Include at least CONCAT,
   DE050 preparation, FROZEN/MULTI, T02 construction, T06 neighborhoods, Q07, R00, R08, M03, M08 and M15
   and any unbounded distinct path. Match the planned read concurrency. Record observed and projected
   peaks separately. Require actual four-card resource admission, exact pushed commit, full dry run and
   independent authorization before any science. A successful miniature cannot certify that a 600k host
   store fits.

## 14. Operations and failure recovery

### 14.1 Command contract

The [runbook](../RUN3_SCOUTING_HYDRA_RUNBOOK.md) gives the complete command sequence. `ROOT`
is a new campaign directory. `PROJECT_DIR` is a clean detached checkout of the exact pushed source. `PY`
is the absolute managed-venv interpreter. `BUNDLE` is the verified shared Hydra directory. `TECH` is an
isolated technical root. Use separate typed approvals for paid technical jobs and science. Read-only
commands never submit, create missing scientific roots or obtain a live claim.

Run `design` and `preview` for a disconnected review. Use `qualify-plan` with site evidence,
`dry-run`, then `qualify` with distinct technical approval. Only a completed technical receipt allows
`register`, a new science dry review and a separate `submit` approval. No default submission exists.

**Conditional launch for the December 15 operator request.** The operator may
give two approvals in one session, as introduced for `fc40c91c9b45`.
The current controller uses the v4 placement and numerical policy. Each release needs new evidence,
fresh roots and new approvals bound to the pushed commit.
The second typed approval binds the digest of a conditional science plan
(`RUN3_HYDRA_CONDITIONAL_RELEASE/v4`). This changes when the operator can
authorize the training scope. It cannot authorize an arbitrary later plan.
Freeze the tool hash, user, technical spec and dry plan, registry, source,
environment, dataset, science root, DAG, recipe, six-writer bound, joint
storage allowance and all Slurm templates. Allow only the exact computed
admission, reduced remaining disk allowance and resulting spec identifiers
to resolve after qualification. Cap each fit at four cards of its assigned family, 192 GiB
and 48 hours. No changes of scope, test reads, cleanup or retries are included.

An external CPU action follows each successful technical release. Only after
all technical jobs and the last release succeed on their first attempts,
verify full closure, refresh remaining space, register, then produce and
compare the entire science dry plan against that authorization. Persist
the conditional digest, acceptance and concrete science plan binding before
the existing exact-token submission. Any discrepancy stops promotion.
The ordinary manual procedure remains available unchanged.

`design` prints the expanded registry, parent counts and resource assumptions. `register` is exclusive,
always verifies the qualification's source, device profile and input pins. Build `ROOT` from a prefix of
the **design and input lock hash** plus an explicit attempt suffix. Bind that path in SPEC afterward.
Never derive the path from an object that includes its own path. No timestamps as identities. `dry-run`
renders all logical tasks, deterministic attempt paths, dependencies by task, planned cache policy,
output roots, requested resources, concurrency and exact argument vectors with typed future-ID
placeholders. Return a digest of this plan. It performs no live submission, claim, training or
inference. Registration publishes a plan. Save the review output separately. Authorize its
exact hash, permitted tasks, reservations and source, not a directory glob.

```text
ROOT/
  spec.json  design.json  source.json  environment.json  evidence.json  plan.json
  approval.json  submission/<reservation-or-recovery-hash>.json
  attempts/<id>/<attempt>/intent.json  response.json  accepted.json  slurm-<job>.out  result.json  outcome.json
  fits/<id>/dependencies.json  parents.json  epochs/  live/  retired/  selected.pt  validation.npz
            selected.json  bank.json  bank.npz (when cached)  fit.json
  report/<report-hash>/results.json  fits.csv  rejection.csv  comparisons.csv
                      uncertainty.csv  interactions.csv  epochs.csv  gradients.csv
                      shortlist.json  results.md
```

Use a detached launcher with flushed, line-buffered logs, exclusive process claim and a terminal status
receipt. Keep a verified launch ledger outside the compute worker. A broken `tail` or network disconnect
has no authority to submit again. Recovery and status read that ledger first. The launcher must not rely
on a permanent interactive SSH shell or a job polling forever on the login node.

### 14.2 Schedule and worker protocol

Use an idempotent **wave submitter**. Produce the whole logical plan before the first wave. Limit each
wave to tasks whose external predecessors have verified FIT receipts and successful accounting, and whose
combined outstanding reservations fit. Take at most three fits per GPU family and six total,
subject to the approved writer limit. Skip an already full family while scanning the ready list.
Never fill an unused slot with a fourth job of the other family. A CPU-only release task with `afterany` on the wave reconciles outcomes and advances
eligible independent work under the same signed plan and single release lock. Never hold GPUs waiting
for a parent. Qualify compute-node submission permission in the miniature. If unavailable, stop the
release service and use an explicitly reviewed operator-driven resume of the same frozen wave algorithm.
No background infinite retry.

For equal readiness prioritize the ladder and section 1 comparison, then R12, R13, C02, B04, then
remaining producer tasks and ready students grouped by shared inputs, then lexicographic ID. Priority
never adds a scientific edge. For example M03 may start as soon as OFFLINE, CONCAT, DE050, T02 and
FROZEN are published. It does not require R06 or M01 to finish. A final CPU report task requires
verified closure of all 60 FITs. Partial status is available independently.

* Build `sbatch --parsable --export=NONE` argv without shell interpolation. Specify verified
  partition/account/QoS, CPUs, memory, time, nodes, tasks, typed GPU count for CUDA tasks only, absolute
  working directory, job-specific log path, exact command and a unique comment from spec hash, task and
  attempt. Use `--kill-on-invalid-dep=yes` where supported and tested. Source helpers only through
  absolute verified `PROJECT_DIR`, never the Slurm spool path. See the local
  [submission reference](../../src/hlt_classification/luka_target_diversity_600k_hydra/submission.py).
* Acquire exclusive campaign and task-attempt claims. Write and sync intent **before** calling the
  scheduler. Record stdout, stderr, exit, resolved dependencies and exactly one numeric accepted ID with
  optional cluster suffix. Do not assume failed communication means rejection. A worker that starts
  before its acceptance file may wait a bounded 120 seconds for it, then stop with a recoverable journal
  error. Validate task, attempt, comment, job ID, allocation, environment, source bytes and input
  lineage inside the worker. Producer completion requires the scientific receipt and successful
  scheduler outcome.
* Append progress at phase transitions, every 256 updates and after each validation and durable
  checkpoint. Log epoch, step, elapsed training and validation separately, losses and class exposure
  digest, current best, measured memory and I/O, export rows and final completion. Keep live provisional
  metrics separate from published results.
* `status` merges ledger, scheduler state, epoch chain and disk reservations. Show latest durable
  boundary, winning epoch, parents missing and recovery vs published anchors. Missing accounting is
  unknown. Do not report a queued estimate as actual runtime or a partial result as selected.
  `verify --complete` independently walks all parents, counts, prediction bytes and recomputed metrics
  and checks every deployable export. `report` is immutable and idempotent by inputs and reporting
  contract.

### 14.3 Failure decisions

| Situation | Required behavior and recovery evidence |
|---|---|
| Ambiguous submit or lost launcher | Keep the intent and reservation. Reconcile exact comment, owner, plan, command and task against live queue and accounting. Exactly one matching job can complete the journal. Zero or multiple matches remain blocked until reviewed evidence resolves them. |
| Parent failure or impossible dependency | Keep independent branches eligible. Reconstruct affected descendant closure by task and accepted attempt. Reject stale dependencies. After reviewed recovery, submit only missing/failed tasks against the replacement IDs. Never cancel jobs by name. |
| Worker termination mid-epoch | Verify prior job terminal and no competing writer. Read the committed prefix, restore the last good state and replay only interrupted work under an approved attempt. Record lost time and new ID. |
| Completed training, failed validation publication or export | If epoch 15 is committed, replay the winning native/teacher state and publish missing artifacts only. If the last validation was uncommitted, resume from the prior boundary. Never repeat all training solely for a failed file write. |
| Insufficient storage, OOM, timeout or wrong hardware | Retain diagnostics, stop the affected release, recalculate reservations and requalify affected profiles. Preserve batch, masks, numerical profile and losses. A scientific change starts a new study identity. |
| Digest, input, version, authorization, identity or source mismatch | Stop before consuming the affected artifact. Preserve conflicting evidence. Restore the exact verified bytes or register a new lineage. No permissive schema reads or missing-file defaults. |
| Nonfinite required quantity, invalid matching, missing gradient or deployment mismatch | Stop with phase, fit, update, tensor and minimal reproducible identity hashes. Replay the smallest technical fixture. Requalify corrected source. Never skip jets or use test data to diagnose. |
| Low score, constant finite target, high reconstruction error, nonpositive anchor gap or zero QCD passing | Publish the actual result with diagnostic flags, preserve descendants, report raw values and unavailable ratios accurately. |

### Completion definition

A future agent is done implementing when the separate package, manifests, tests, source map, contracts,
command help, runbook, dry-run example and recovery fixtures exist, and the release gates have explicit
evidence or named external blockers. Keep separate status labels for **locally implemented**,
**site-qualified**, **authorized**, **submitted** and **scientifically complete**. A research result
requires the last one. Record the commit, environment and input hashes, stage-specific pass/fail
evidence, remaining resource uncertainties and exact next action in [the handoff](../HANDOFF.md). The runbook describes the current implementation and site gates.
