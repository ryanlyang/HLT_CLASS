# Run 2 CMS supervision on Hydra with 3M training jets

**Scope on 2027-01-02.** Hydra holds the development index, verified 4M
particle bundle, three Oscar teachers and three verified 3M TRAIN banks.
Both four-GPU qualification jobs passed all 13 paths. See
[the handoff](../HANDOFF.md) for execution evidence.
The [release operator](../RUN2_CMS_HYDRA_3M_RUNBOOK.md), rolling scheduler
and validation report are implemented locally. The [release contract](../contracts/RUN2_CMS_HYDRA_3M_RELEASE.md)
defines resource projections, approvals, reconciliation and report artifacts.
Release publication, the exact pushed-source dry run and resource review remain pending.
No submission is authorized by this document.

## Scientific comparison

Repeat the 60-fit [Run 3 design](RUN3_SCOUTING_OFFLINE_SUPERVISION_HYDRA_IMPLEMENTATION_PLAN.md)
on the [audited paired Run 2 CMS sample](../RUN2_FULL_DATASET_AUDIT_RESULTS_2026-12-15.md).
Compare each HLT student with a new Run 2 M0HLT, OFFLINE and R00 on
identical validation jets. The previous
600,000/100,000 study used Run 3 Scouting. Changes in detector era, feature
conventions, mixture and optimizer exposure prevent interpreting cross-study
differences as a data-size effect alone. Keep the existing
[Oscar study](RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md) and its artifacts separate.

### Approved Oscar supervision design

Use `RUN2_CMS_HYDRA_3M_OSCAR3/v1` for **3M students with three larger
pretrained teachers**. This replaces the earlier proposal to train all
60 models from scratch. Preserve the development index and its 60 logical
definitions. The separate [import manifest](../../src/hlt_classification/run2_hydra/oscar.py)
resolves each parent for the 58 fresh fits. Never submit the underlying
60 definitions directly. There are 61 distinct physical models including
two OFFLINE models with different roles.

| Source | Purpose |
|---|---|
| OSCAR_OFFLINE | All OFFLINE supervision, including the OFFLINE target in JOINT, FROZEN, MULTI and CONTEXT, and the student contrastive reference |
| OSCAR_CONCAT, OSCAR_DE050 | Other two base teachers shared by R00 and the variants |
| Fresh OFFLINE and M0HLT | Upper and lower recovery anchors trained on the selected 3M |
| Fresh R00 | HLT-only DE000 reference with the same three teachers as every student variant |
| Other fresh rows | 11 additional producers and 44 other students, including controls |

The fresh OFFLINE fit exports validation predictions for reporting. No
training dependency may resolve to this anchor. Oscar M0HLT remains part
of the historical DE050 lineage. Neither its weights nor Oscar DE000 enter
this execution. Each imported fit ran a 20-epoch selection history on a
4,507,526-jet TRAIN pool with the same 1M validation split. Every selected
RAW checkpoint is from epoch 3. This pool includes 1,507,526 additional
TRAIN identities. Report teacher exposure separately from student exposure.
The R00 comparison keeps supervision fixed. Comparisons with a pure 3M
study would confound method and teacher exposure. The common validation
set also served for checkpoint selection.

Use the exact `execution.fresh` map in `teachers.json`. The original GPU
placements leave 28 four-card GTX 1080 Ti fits and 30 four-card RTX 2080 Ti
fits. Preserve both node exclusions, `gpu1701` and `gpu1902`. The two
removed training jobs are CONCAT and DE050. Allocate their frozen forward
passes separately from the 58 fits when measuring time and disk.

The frozen [membership](RUN2_SIXCLASS_MEMBERSHIP_PLAN.md) has 4,507,526
TRAIN, 1,000,000 validation and 2,000,000 final-test jets. Run 2 uses
simulation and has genuine paired HLT and Offline branches. Exact ntupler
revision and event-level independence are unverified. The final test stays
sealed. No test particle export, selection by test metrics or test inference.

| Class | Earlier Run 3 train | New Run 2 train | Earlier Run 3 validation | New Run 2 validation |
|---|---:|---:|---:|---:|
| QCD | 400,000 | 2,537,231 | 75,000 | 845,744 |
| X_bb | 40,000 | 91,742 | 5,000 | 30,581 |
| X_cc | 40,000 | 91,888 | 5,000 | 30,629 |
| X_ss | 40,000 | 91,728 | 5,000 | 30,576 |
| X_qq | 40,000 | 91,941 | 5,000 | 30,647 |
| X_gg | 40,000 | 95,470 | 5,000 | 31,823 |
| Total | 600,000 | 3,000,000 | 100,000 | 1,000,000 |

**Subset decision.** Keep the natural TRAIN class proportions, rounded by
largest remainder. Within each class take the lowest SHA-256 priorities over
the TRAIN candidates. Hash the bytes of `RUN2_CMS_HYDRA_TRAIN_SUBSET/v1`,
one NUL, the 32-byte raw file SHA-256 and the unsigned little-endian 64-bit
entry. Break ties by file digest and entry. Persist selected rows in that
canonical source order. The split is independent of the training seed.
Retain every original validation identity. There is no pT cut, flattening,
second balancing weight or resampling of validation jets.

**Exposure.** Reuse the Run 2 equal-class sampler. Each epoch draws 500,000
jets per class with replacement and shuffles globally. A signal jet therefore
appears about 5.2–5.5 times per epoch on average. Report unique counts too.
This is a real cost of matching the old sampling recipe on a QCD-heavy
population. Use one common draw order for all fits per epoch. Seed 12345,
15 epochs, 128 global batch, 23,438 updates per epoch, final global batch
64, four equal splits, FP32. Preserve AdamW, two warmup epochs, peak
0.0003, floor 0.000015 and the original update clock through restarts.
Each fresh fit has 351,570 updates. A restart must preserve the ramp.

## Registered paths

[development.py](../../src/hlt_classification/run2_hydra/development.py)
records every name, dependency, target, rational weight, seed, GPU family
and output slot from the [ordered registry](../../src/hlt_classification/run3_hydra/registry.json).
The registry digest is
`7dc77f8f90fe380dfe35e9ec6f0920ebc0ed223e1317d000571952da20482208`.
The Run 2 adapter resolves historical SCOUT names to native HLT. The
implementation must use the Run 2 sampler and inputs rather than invoking the
Run 3 CLI, which authenticates a different dataset.

| Fits | What they test |
|---|---|
| M0HLT, OFFLINE, CONCAT, DE050 | HLT and Offline anchors, concatenation and midpoint teachers |
| COMMON, EXTRA, JOINT, FROZEN, MULTI, CONTEXT | Ordinary Offline PF, extra evidence, joint or frozen correction, four evidence groups and a context control |
| SCOUT_SV, SCOUT_SV_MATCH | Training-only HLT plus Offline vertices, optionally matched ordinary-track measurements |
| T02, T06, Q07 | Ordinary PF radiation tree, dynamic graph over full Offline objects, six class queries |
| R00 | HLT-only DE000 reference with OFFLINE, CONCAT and DE050 supervision |
| R01–R05 | SV summary, extended summary, histograms, disk and annuli |
| R06–R08 and 12 weight variants | Reconstruct vertices, displaced tracks or full sets with budget 2, plus 0.5, 5, 10 and 30 for each |
| R09–R15 | EXTRA, Offline/common contrast, JOINT, FROZEN embedding, difference, both, and logit correction |
| R16–R19 | MULTI, MULTI plus difference, SCOUT_SV and SCOUT_SV_MATCH targets |
| C01–C03, B04 | Duplicate, context and detached controls, plus extra weight on the existing embedding heads |
| T02_W10, T06_W10, Q07_W10 | Individual diversity targets with total increment 10 |
| M01, M03 | T02 plus R14, then add R06 |
| M06, M08 | T06 plus R16, then add R04 |
| M13, M15 | Q07 plus R14, then add R06 |

The registry has 15 producer definitions and 45 students. Exclude C01–C03
from the 42 ranked rows.
All students retain DE000 truth CE weight 1, mean logit KD weight 1 at
temperature 2, mean standardized embedding Smooth L1 weight 10 and OFFLINE
contrastive weight 0.3. The three KD and three embedding terms divide each
respective budget equally. Preserve the three-epoch ramps for contrastive
and new terms. The ordered registry is definitive for increments. R14
splits 5+5. M01 adds 10+5+5. M03 also adds a vertex-set loss at 2.
Keep the original producer losses, including the Q07 pairwise term and the
0.75 CE / 0.25 KD corrections.

## Data path and boundaries

1. Read the scalar manifest pinned to
   `1ccf434338c32af9202699361b84f4a72cdea4c7a859f3765c06198ebad6de19`.
   All 30 membership payloads were authenticated. Oscar checked each ROOT
   SHA-256 before and after packing. Repeat both checks on every rebuild.
   The new TRAIN identity digest is
   `a8775d92893cea52cd0c621a218ba17f7fe62a119be4cdca222d29aab9938210`.
   Validation is exactly
   `2a082bd7aaff082b5f0c57eb2737eeda77c6c406b758c18e5cab89718066e466`.
2. [bundle.py](../../src/hlt_classification/run2_hydra/bundle.py) reads
   32,768-entry source blocks in 1,024-row tiles with frozen membership cuts
   inside Uproot. Save native physical values unpadded with one length vector
   per collection. Keep labels and entries separate. Publish immutable files
   and a final manifest. Transfer only this bundle, metadata and selection to
   Hydra. [verify.py](../../src/hlt_classification/run2_hydra/verify.py)
   checks a pinned bundle hash, expected inventory, lineage, payload digests,
   roles, row order, labels, fields and lengths. A failure blocks reuse.
3. [views.py](../../src/hlt_classification/run2_hydra/views.py) accepts a
   bounded tile of unpacked columns and returns input and target dictionaries.
   Use [Run 2 v3](../contracts/RUN2_EXTRA_FEATURES_INPUTS.md) throughout.
   Students and M0HLT use native HLT charged 19×90 and neutral 7×60.
   For inference pass only `unpack(..., hlt_only=True)`. No teacher, truth,
   matching, identity, parent representation or source index enters the
   classifier. Masks, vectors and internally generated packed positions
   stay aligned through trimming. Offline uses 30×90, 7×60 and 11×10.
   Merge charged PF and lost tracks before stable pT capping. Keep the
   signed SV mass convention, Run 2 SV track-count scaling and native axes.
4. COMMON caps ordinary PF independently. For corrections the surviving
   ordinary rows are a prefix of the same sorted PF list. Join by rank in
   that subsequence and check four-vectors. Lost tracks have no common
   index. T02 uses ordinary PF four-vectors only. Fit tree moments on TRAIN.
   DE050 uses the existing Run 2 midpoint on PF endpoints, excluding lost
   tracks. For SCOUT_SV_MATCH restore matched charged objects to HLT pT order
   and require ordinary PF, identical charge and ΔR below 0.05.
5. [physical.py](../../src/hlt_classification/run2_hydra/physical.py)
   keeps finite measured fields before normalization and clipping. Convert
   dxy to −0.1 times d0 and dz to +0.1 times dz. Use signed significance.
   For nonfinite 3D significance only, record the existing v3 diagnostics,
   impute NaN to zero and saturate infinities at ±10 in raw coordinates
   (±5 normalized). This is an explicit Run 2 target convention. Preserve
   larger finite values for thresholds. Fit target statistics on TRAIN only.
   Validation for students constructs no privileged targets.

## Preparation commands

The teacher package is independent of the particle bundle. The source
snapshot needs `campaign_spec.json`, the later T02 campaign specification
as `t02_spec.json`, and for each of OFFLINE, CONCAT and DE050, the original
`training_report.json`, `epoch_01.json` through `epoch_20.json`,
`selected.pt` and `validation.npz` under its stage name. The two pinned
specifications authenticate the original and recovered FIT hashes. For
source verification and immutable packaging run

```bash
python -I -B scripts/prepare_run2_hydra_teachers.py --membership "$members" \
  --selection "$work/index" --snapshot "$snapshot" --output "$package"
```

Use the matching source and environment. The recorded package on Hydra
has the following independent digest. Verify it before loading any model.

```bash
pin=9dee94e2f716e3332abb789274ec611a9ce313f138232bd3dcfe4c2105ed4015
package=/cs/home/rlyang/hlt_u100_pairs/run2_hydra_3m_v1/imports/$pin
python -I -B scripts/prepare_run2_hydra_teachers.py --output "$package" --verify "$pin"
```

The destination command checks the source, manifest, execution map and
file bytes. Source preparation also re-derives the 3M/1M selection, checks
the exact validation identities, labels and saved metrics, reloads native
weights and restores trimmer buffers. GPU predictions still require a
separate replay on the actual inputs. Only use the registered package
digest from outside the copy being checked. New inputs or importer source
require a new receipt and review.

### TRAIN export after staging the particle bundle

1. Verify the bundle and require its development parent to equal
   `teachers.json.parents.development`. Check the identity digests for both
   roles. Drive batches from source SHA-256 and entry in the index. Recreate
   Oscar keys with `run2_campaign.data.identity_keys`. Use them only for
   joins and deterministic midpoint preparation. Reject duplicate, missing,
   unregistered or reordered rows. Never index the original TRAIN banks by
   offsets from the new population.
2. Load each frozen teacher once with `oscar.load_teacher(package, pin, stage)`.
   For each tile use `views.build` with the exact role and native stage.
   DE050 needs decoded identity strings. Pass only the ordered feature,
   four-vector and mask triples to the native model. Use eval mode, FP32
   and inference mode. Check the new validation pass against the saved
   predictions by identity. Record numerical differences separately from
   the CPU metric check. Derive the GPU replay tolerance from qualification.
3. On TRAIN export `z = native.encode(*groups)` and `native.classifier(z)`
   once per unique jet. Retain six FP32 logits and 128 FP32 embedding
   coordinates. Use the original
   [standardization](../../src/hlt_classification/run3_pilot/objectives.py)
   on all 3M unique rows, before replacement sampling. Compute the mean
   and population standard deviation in FP64, floor scale at 0.001 and
   cast standardized targets to FP32. No validation values enter these
   statistics. The Oscar banks use full-population statistics and stay on Oscar.
4. Publish separate immutable TRAIN banks bound to the teacher digest,
   selected checkpoint, native view, development index, bundle, ordered
   identities, labels, source and moments. Validate finite shapes and hashes
   before activating each bank. Release R00 and the other students once
   their actual parent banks are ready. Fresh anchors can run concurrently
   with export. Require both anchors before computing recovery.

### Frozen teacher export on Hydra

The three data-preparation jobs share the following source digest. This
isolated snapshot contains the import closure, registry and two shell
helpers. Keep it separate from the eventual pushed training source.

```bash
base=/cs/home/rlyang/hlt_u100_pairs/run2_hydra_3m_v1
source_pin=cc683c287ac894e4e882bf0fd21f6665e23b5f0cee28c36ad371ff255d57271d
run="$base/bank_runs/$source_pin"
banks="$base/banks/$source_pin"
sacct -X -nP -j 424240,424241,424242 --format=JobID,JobName%24,State,ExitCode,Elapsed,NodeList
tail -n 6 "$run"/*-*.log
```

| Teacher | Slurm job | Card | Walltime limit |
|---|---:|---|---:|
| DE050 | 424240 | RTX 2080 Ti | 36 h |
| CONCAT | 424241 | RTX 2080 Ti | 16 h |
| OFFLINE | 424242 | GTX 1080 Ti | 12 h |

These are frozen forward passes. Each uses one card, eight CPUs, 48 GiB
of RAM, seven CPU readers and a 64-row inference batch. DE050 depends on
CPU midpoint reconstruction. On a local 2,048-row sample its input builder
took 68.5 s of the 70.16 s measured. These limits are provisional. The 58
fresh fits retain the four-card design. Both excluded nodes apply here too.
No export launches a training job or retries automatically.

The operator can run `python -I -B artifacts/run2_hydra_3m_v1/bank_ops.py status`
from the original PowerShell workspace. This helper and its logs are local
operating records. Status reads Slurm and the three output directories.
Never reissue start to check progress. If the connection drops, match the
intent, exact Slurm comment, job and log before any repair.

The [snapshot CLI](../../scripts/export_run2_hydra_bank.py) and
[worker](../../sbatch/run2_hydra_bank.sh) run
[export.py](../../src/hlt_classification/run2_hydra/export.py).
[Study.open](../../src/hlt_classification/run2_hydra/study.py) authenticates
the external pins and rederives the two role tables. Each reader verifies
the shard bytes it decodes. Only native feature, vector and mask triples
reach the model. Offsets and identities bind every output to the canonical
row exactly once. The validation pass covers all 1M rows and checks the
saved metrics independently. The local GPU pilot's worst absolute difference
was 0.00000498 and worst RMS was 0.00000106 or less across three teachers.
The CPU port check had seen up to 0.000713 on a different sample.
Before Hydra execution we fixed limits of 0.01 maximum absolute logit
error, 0.00005 RMS and 0.0001 at the 99th percentile. These provisional
engineering limits allow sparse cross-device rounding outliers and constrain
bulk drift. They are not an accuracy criterion. Inspect any outlier against
the actual inputs and original replay. Do not widen limits on the fly.

Require a successful Slurm exit, the corresponding `BANK_VERIFIED` digest
in each log, and a matching immutable `OSCAR_<stage>/bank.json` before use.
Record all three digests separately in the training lock, keyed by physical
teacher name. [storage.py](../../src/hlt_classification/run2_hydra/storage.py)
requires those external digests and the export source pin, verifies file
hashes, shapes, row order and slot proofs again on load, and resolves the
logical teacher keys in the original KD order. Keep the source pin fixed
when importing into a later training release. A partial directory is never
accepted. Inspect it before an explicitly reviewed recovery. Keep the old
evidence and use a new destination for changed inputs or code.

The three `RUN2_CMS_HYDRA_OSCAR_TRAIN_BANK/v1` banks store 5,040,000,000
array bytes including one shared TRAIN identity and label pair.
`RUN2_CMS_HYDRA_VALIDATION_LOGITS/v1` stores one selected logit matrix for
each fresh fit and a separate shared validation table, 1,464,000,000 array
bytes in total. Both figures omit headers, manifests and block rounding.
The worker stages the selected validation array with `publish_predictions`
before replay so replay also checks the serialized bytes. This changes the
original write order. The array is provisional until the independent
checkpoint replay and signed-off FIT record agree. Neither a validation
file nor its digest alone releases a child. Its parents bind the selection,
epoch chain, execution spec and source.

[transient.py](../../src/hlt_classification/run2_hydra/transient.py)
implements the RAM path for extra producer slots. Verify each selected
parent and construct its matching frozen model and TRAIN input store before
calling `batches`. Give `prepare` the remaining memory allowance after
inputs, runtime and model reservations. It retains only required slots,
records FP64 moments and hashes in a `RUN2_CMS_HYDRA_TRANSIENT_TRAIN_TARGETS/v1`
proof, and expects that proof again on restart. Persist the proof with the
fit journal. Merge the returned arrays with `imported_targets` for the
original `banks.attach`. No persistent cache is allocated for those extra
slots. Bound real memory use in qualification before choosing any fallback.

### Particle bundle

Run the two Python scripts from a reviewed checkout. For a local replay use
`artifacts/run2_hydra_3m_v1/membership` and `artifacts/run2_hydra_3m_v1/index`.
The commands below illustrate the CPU packing step on Oscar with an isolated
output root and a Python environment containing the project dependencies.
They submit no jobs.

```bash
set -euo pipefail
members=/oscar/home/rlyang/hlt_classification/foundations/run2_extrafeatures_sixclass_v1
raw=/oscar/scratch/rlyang/hlt_classification/datasets/luka_run2_extrafeatures_20261214_v1/raw
work=/oscar/scratch/rlyang/hlt_classification/run2_hydra_3m_v1
python -I -B scripts/prepare_run2_hydra.py --membership "$members" --output "$work/index"
python -I -B scripts/pack_run2_hydra.py --membership "$members" --selection "$work/index" \
  --raw "$raw" --output "$work/bundle"
```

At the destination rerun the first script with `--verify-only` and the second
with the local paths and `--verify <reviewed-content-hash>` in place of
`--raw "$raw"`. Bind the digest from the source receipt externally. Never
obtain the expected digest from the copy under review. Use the same checkout
and pinned environment for both. A changed source requires a fresh root.
Keep ROOT and the 2M sealed population off Hydra.

**Verified deployment on 2027-01-01.** Oscar CPU job `11808383` packed
the following bundle. Hydra CPU job `423950` rederived the index, verified
the ordered identities and labels, checked the inputs and read every shard.
Use the external pins below. The scalar membership records describe the
original split. The particle shards contain only TRAIN and validation.
The separate teacher import already contains the required index.

```bash
base=/cs/home/rlyang/hlt_u100_pairs/run2_hydra_3m_v1
pin=a577c9e8c6c3156dd8a96bb46608d680d615cd3ce21fc6c75779f1073d363523
bundle="$base/datasets/$pin"
members="$base/membership/1ccf434338c32af9202699361b84f4a72cdea4c7a859f3765c06198ebad6de19"
index="$base/imports/9dee94e2f716e3332abb789274ec611a9ce313f138232bd3dcfe4c2105ed4015/index"
verifier="$base/pack_code/da3896e0be30d4072bc942103db2de3e50302d977647992886094de8cd1b5f86"
```

For a subsequent audit on an allocated Hydra CPU node, export
`PROJECT_DIR="$verifier"`, source
`"$PROJECT_DIR/sbatch/run3_hydra_environment.sh"` and run
`"$PY" -I -B scripts/pack_run2_hydra.py --membership "$members" --selection "$index" --output "$bundle" --verify "$pin"`.
Require the verified bundle digest and the development parent in the
training specification. The verifier snapshot is for data preparation only.

## Space and throughput decisions

- The measured 532 compressed shards contain 19,096,158,154 bytes.
  The manifest adds 201,640 bytes. TRAIN accounts for
  14,317,244,182 bytes across 266 shards and validation accounts for
  4,778,913,972 bytes across 266 shards. Hydra allocated 17.785 GiB to
  the directory, 17.93 GiB including separate scalar membership and
  verifier code. The index is already counted with the teacher package.
  This supersedes the two-file projection of 15.23 GiB and fits the
  original 22 GiB input allowance.
- Budget 6 GiB for three shared TRAIN banks with one identity table, 2 GiB
  for final validation logits, identities and labels, 2 GiB for selected
  states and records, 6 GiB for active journals and atomic replacements, and
  2 GiB for staging overhead. Reserve 8 GiB free beyond this 40 GiB envelope.
  These are planning allowances. Before staging and each release, subtract
  other projects' outstanding commitments from current available space,
  count already staged bytes once and admit only the remaining peak.
  Recalculate with actual files. Stop before any overwrite or partial publication.
- On January 1, `artifacts/run2_hydra_3m_v1/storage_check.py` instantiated
  all 58 registered architectures on CPU, including the common state for
  frozen corrections. Serializing their selected modules and trim buffers
  used 524,272,267 bytes. Combining this local proxy with the two array
  totals above gives 6.55 GiB before logs, journals, headers and filesystem
  overhead. The six largest concurrent live states, three per GPU family,
  would use about 1.22 GiB for two generations plus an atomic replacement.
  That estimate includes network state, two FP32 Adam moments per trainable
  parameter, winning model and its validation logits. It excludes interrupted
  writes and optimizer metadata. Retain the larger admission allowances
  until measured on Hydra. The largest RAM-only target allowance is 19.97 GiB
  for M13/M15, in addition to input storage and runtime. This is a model of
  allocation costs, not a measured peak.
- Keep durable OFFLINE, CONCAT and DE050 supervision. Store each validation
  identity once and each model's six FP32 logits once. Generate other teacher
  targets once per fit, in bounded chunks, using node-local scratch only
  after a capacity check. A single 3M × 6 × 128 FP32 query bank alone takes
  8.58 GiB. Rebuild ephemeral targets on migration from the exact selected
  parent and check the digest and TRAIN statistics. Reuse the current node's
  validated data while allocated. No permanent bank per extra teacher.
- A padded HLT array over both roles already needs about 41 GiB for features
  and vectors, before copies or targets. Use resident valid-particle arrays
  with offsets, pack only needed groups, gather the shuffled batch by index
  and pad just that batch. Stream validation in source order. Profile the
  largest packed representations and startup peaks. Never multiply shared
  pages by a guessed process count or use a system-wide Slurm daemon peak.
- The local `artifacts/run2_hydra_3m_v1/packed_estimate.py` checked the
  bundle and all 532 shard digests and counted valid, capped objects. The
  estimated TRAIN plus validation array payloads including offsets are
  11.63 GiB for HLT, 20.82 GiB for OFFLINE, 28.12 GiB for SCOUT_SV_MATCH,
  28.55 GiB for HLT plus the full TRAIN object set, and 32.63 GiB for
  corrections with an ordinary PF join. These estimates exclude identity
  tables, imported banks, generated targets from other models, validation
  output slots, model and optimizer, temporary arrays, spawned readers and
  Python/CUDA runtime. Measure the combined peaks before production release.
- The old CONCAT used two allocations totaling 54h25m. Reusing the native
  checkpoint eliminates that fit. Measure validation and export separately.
- **Default to one job per fit.** The 2,880-minute ceiling comes from
  [the Run 3 launcher](../../src/hlt_classification/run3_hydra/resources.py).
  On 2027-01-01 Hydra reported `MaxTime=UNLIMITED` on `gpus` and accepted
  14-day `sbatch --test-only` requests for four GTX 1080 Ti and four RTX
  2080 Ti cards separately with 8 CPUs, 96 GiB and both node exclusions.
  This establishes request feasibility for those shapes at that time.
  Queue latency, actual runtimes and other resource shapes remain uncertain.
  Set each walltime from its measured full cost including setup, validation,
  export and replay plus a safety margin. Check the actual requests in
  the dry run. Avoid carrying the old cap into the Run 2 launcher.
- Save an atomic checkpoint each epoch even inside a single job. Preserve
  optimizer, RNG and negative-sampling stream, best state, global update
  and epoch chain. Use continuation jobs only for recovery, an actual site
  limit or a demonstrated scheduling benefit. Release children only after
  final replay and export.
- Request four identical GTX 1080 Ti or four RTX 2080 Ti per fit. Keep the
  28/30 fresh fit assignment and at most three allocations per family. Exclude
  `gpu1701` and `gpu1902`. Target 96 GiB host memory for ordinary jobs.
  Validate GPU model and FP32 behavior at runtime and record driver versions.
  Refill free slots with ready fits instead of waiting for the longest sibling.
  Use one campaign lock, durable per-attempt intent and Slurm reconciliation.
  Never duplicate a pending allocation or automatically retry a failure.

## Training worker

The [qualification CLI](../../scripts/train_run2_hydra.py) and
[Slurm entry point](../../sbatch/run2_hydra_train.sh) run one allocation.
Neither invokes a scheduler. For full training use the
[campaign operator](../../scripts/run2_hydra_campaign.py) and its Slurm
entry point. The original full-fit wrapper copies the population mapping
and trips the production identity check. The campaign operator checks all
row objects and their order, then passes the original mapping to the same
qualified worker. The isolated snapshot remains unchanged.
Build the isolated worker with
`python -B scripts/train_run2_hydra.py snapshot artifacts/run2_hydra_3m_v1/worker_code`
in the project environment. The manifest covers 119 files, including
the lazy physical-target import and the registry. Current qualification pin
`9ed0c081e5d5e8c43edeab7af88141ca257662863e5e9c4fd44c19c83847fe08`.
The scientific worker additionally checks the same files in an exact
clean detached release reachable from origin/main. Do not change either
snapshot in place.

[loader.py](../../src/hlt_classification/run2_hydra/loader.py) verifies
each shard before decoding and joins its entries and labels to the
authenticated index. It holds the valid prefixes of particle groups,
correction objects, trees and object sets. Native Run 2 physical fields
wrap cyclically, including masked slots. Empty groups stay zero. Masks,
joins and targets never wrap. Slot indices are internal to the trimmer.
The worker retains packed validation data and streams padded batches in
order, then frees the stores and independently reconstructs validation for
the selected model. Only the selected HLT module is restored for deployable
replay. All normalization moments come from unique TRAIN rows. No per-epoch
input cache or persistent extra teacher bank is written.

[engine.py](../../src/hlt_classification/run2_hydra/engine.py) uses the
Run 2 sampler and the existing four-replica objective and optimizer. Only
the normalized contrastive keys need persistent GPU memory. Gather the
other targets on CPU before each update. Every committed epoch binds its
predecessor, update count, draw proof, diagnostics, winner and complete
optimizer and RNG state. Recompute draws for all committed epochs before
resuming. At most two committed live generations remain during training.
Retire the final generations only after rechecking the selected state,
prediction join, exact logit digest, reported metrics and ancestry.

[worker.py](../../src/hlt_classification/run2_hydra/worker.py) defines
`RUN2_CMS_HYDRA_TRAINING/v1`, `RUN2_CMS_HYDRA_INPUTS/v1` and
`RUN2_CMS_HYDRA_FIT/v1`. The Run 3 epoch envelope is reused unchanged
under a Run 2 spec and input hash, with Run 2 sampling receipts.
The execution spec binds the source, ordered registry, index, bundle,
population proofs, teacher package, export source and three external
supervision pins. Every fresh dependency is rechecked recursively.
Transient exports require the same selected state and producer inputs,
and exact target regeneration on continuation. The allocation records
the driver, numerical probes, versions and Slurm job. A changed driver
alone does not reject a new job. A failed replay or broken lineage does.

For recovery inspect the failed attempt and the last epoch file first.
After resolving the cause, use the same reviewed source and training
spec, one new Slurm attempt, the same family and the original fit ID.
The fit lock excludes simultaneous writers. A verified completed fit
is reused. Never promote an orphan checkpoint or overwrite a conflicting
receipt. A mismatch needs investigation, not a score cut or automatic retry.

## Short qualification and launch boundary

The aim is one integrated on-site qualification round and no 60-job miniature
grid or 48-job full-size profiling grid.
On 2027-01-02 the project adopted both real Hydra qualifications as the
production-worker miniature for this Run 2 study. This scoped exception
to the general Tigris rule in `AGENTS.md` and `REPOSITORY_TRANSFER_PLAN.md`
is recorded in [the testing ladder](../TESTING.md). Require both families,
installed-Weaver parity, all 13 paths per family and the exact worker
source. One family alone cannot qualify the campaign. A separate Tigris
run is unnecessary for this study.

1. **Off-cluster.** Check all 60 parent graphs and tensor routes on real
   rows. Then exercise losses, finite gradients, role separation, sampler,
   slot joins, matching, set masks, restarts and release failure cases in
   local tests. Verify installed Weaver parity. Keep coverage without
   separate Slurm allocations per case.
2. **One short real round.** Use two concurrent four-GPU allocations, one
   per family, on fixed TRAIN and validation subsets with the production
   loader and workers. Include an anchor-to-student chain with export and
   independent replay. Check R00/C03 together on the same hardware with
   identical draws, no encoder gradient from the detached head, and exact
   resumed trajectories. Exercise 128 and 64 batches, worst-case CONCAT,
   set decoding, graph teachers and six queries. Sample build, validation,
   export, cold I/O, peak host/device memory and per-step time for the
   distinct expensive paths. Extend only an unbounded path if needed.
3. **Release.** Require a clean pinned and pushed release, approved
   site evidence, real miniature, measured conservative per-fit budgets,
   current storage/inode allowance, exact full dry run covering every fit,
   dependency, exclusion and report, and explicit submission authorization.
   Require all lineage and integrity checks. Accuracy never controls admission.

### Qualification procedure

[runtime.py](../../src/hlt_classification/run2_hydra/runtime.py) runs
[miniature.py](../../src/hlt_classification/run2_hydra/miniature.py) once
per family. Each job requests four matching cards, eight CPUs, 96 GiB
and a two-hour ceiling. Exclude gpu1701 and gpu1902. Each uses the first
960 TRAIN rows and 32 validation rows of each class in canonical order.
These deterministic subsets test engineering only. They do not estimate
the natural validation distribution or recovery. Replay all three actual
Oscar checkpoints, compare their 192 validation logits with the saved
Oscar rows and regenerate TRAIN targets in memory. The 5,760 TRAIN rows
support the full production negative pool. No miniature can supply a 3M
bank. CONCAT is a frozen forward pass only.

Each short epoch draws 160 times per class with replacement and uses seven
128-jet batches and one 64-jet batch. Keep the optimizer and original ramp
and decay formulas on this abbreviated clock. Run M0HLT, OFFLINE, R00,
C03, COMMON, FROZEN, T02, T06, Q07, SCOUT_SV_MATCH, R08, M03 and M15.
M0HLT exercises the spawned reader. Other small reads use its serial path.
R00 and C03 each run two epochs. Repeat epoch two from a disk restart and
compare the shared network, gradients, optimizer, RNG and negative stream
at every update. Check C03's detached gradient and exact selected replay.
Other rows run one epoch. M03 and M15 exercise regenerated targets from
two fresh parents alongside all three imports. Check the per-class R50
and R30 recovery calculation, including undefined and censored cases.
No bootstrap or ranking is inferred from these rows.

For the live scope use `python -I -B artifacts/run2_hydra_3m_v1/training_ops.py status`
in the original PowerShell workspace. Use status after any disconnect.
The local operator is separate from the pinned worker. Under
`$base/qualification/<source>/`, inspect the two intents, job receipts
and allocation logs. Require successful Slurm exits and a matching
`RUN2_CMS_HYDRA_QUALIFICATION/v1` in each family's `qualified.json`.
Check the hashes, source, family, Slurm job, all 13 verified results
and paired controls. No automatic release follows these jobs.
Use measured build, export, step, validation and replay timings with
conservative headroom. Loader workers, packed store size, cold I/O,
GPU peaks with all 3M contrastive keys and full-size query banks still
need budgeting. Process high-water marks are not simultaneous job peaks.

## Interpretation and completion

Select by maximum validation macro one-vs-rest AUC, then lower cross-entropy,
then earliest epoch. Recompute rejection at 50% and 30% signal efficiency
against QCD for each signal. Keep ties together, report counts and censor
zero passing backgrounds. Report absolute values, paired deltas against R00
and recovery of the positive OFFLINE minus M0HLT gap. Define recovery as
`100 × (student − M0HLT) / (OFFLINE − M0HLT)`. Mark nonpositive gaps
undefined. Highlight X_bb and X_cc, and compare T02_W10 to M01 and M03
directly. Use the same 2,000 stratified paired bootstrap resamples at fixed
checkpoints, processed in bounded blocks. More validation rows improve
tail resolution but do not quantify seed variation or selection bias.
A complete report requires 58 fresh selections, 870 new epochs, all three
verified teacher selections and TRAIN bank receipts, class exposures and
all controls. Report the imported teacher metrics in a separate table.
Keep any finalist confirmation and test release separate.
