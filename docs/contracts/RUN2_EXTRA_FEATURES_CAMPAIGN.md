# Run 2 extra-feature campaign contracts v1

The [active plan](../plans/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md) governs
scientific meaning. Reusable code is `src/hlt_classification/run2_campaign/`.
Native inputs remain `RUN2_EXTRA_FEATURES_INPUTS/v3`; frozen membership remains
`RUN2_SIXCLASS_MEMBERSHIP_MANIFEST/v1`. Neither historical contract is rewritten.

All new metadata envelopes are `RUN2_EXTRA_FEATURES_CAMPAIGN_<KIND>/v1`,
schema_version1, with canonical SHA-256 content hashes and explicit parents.
Kinds are SPEC,PLAN,REQUEST,JOB,LEDGER,CACHE_SHARD,POPULATION,SAMPLING,EPOCH,FIT,
RESULTS,RESTART,QUALIFICATION and LOCAL_REAL_MECHANICS. These are distinct from
Run3 metadata, even when generic model/loss/reporting primitives are reused.
The parallel observation kinds are EMA_POLICY,EMA_EPOCH,EMA_FIT and EMA_RESULTS,
also explicitly versioned v1. Existing RAW and input-cache semantics stay v1.

## Scientific recipe

`contracts.recipe('full')` is closed:20epochs,B128,AdamW peakLR3e-4,floor1.5e-5,
two warmup epochs and cosine decay ending at epoch20. Seed12345 is shared across
fits. Each epoch has4,507,392 replacement draws, exactly751,232 per class,
using PCG64[12345,epoch,2] and global shuffle. The draw budget is the nearest
multiple of LCM(6,128)=384, yielding35214 full batches with no short final batch.
This uses every available TRAIN
identity as a candidate and introduces no pT reweighting or loss class weights.
`RUN2_SIXCLASS_EQUAL_CLASS_SAMPLING/v1` identifies this algorithm. Every epoch
records exact exposures, unique identities per class, maximum repeat count and
ordered identity SHA-256. Resume recomputes and compares prior sampling evidence.

Five stages are M0HLT,OFFLINE,CONCAT,DE050,DE000. The native128-wide ParT and
removable embedding/logit/query heads are the Run3 implementation at donor base
f1a62b56ebb7963830cacea246858a7eb3bfa349. Native CE remains1. Embedding weights
are10/3 per teacher, auxiliary logit KD1/3 per teacher at T2 with T-squared
scaling. DE050 teachers are OFFLINE/CONCAT/M0HLT; DE000 teachers are
OFFLINE/CONCAT/DE050. DE000 adds pure-OFFLINE contrastive matching ramped to0.3
over three epochs. Classifier weights are not directly supervised by logit KD.

The local Run2 raw-field bridge is `RUN2_NATIVE_MIDPOINT_VIEWS/v1`. It applies
the v3 impact sign/unit rules before the existing exact salience matcher and
rational half-endpoint repair. Lost tracks/SVs never enter midpoint matching;
native Offline still consumes them. The identity used for coherent discrete
switches is SHA-256 of UTF8 `RUN2_JET/v1`,NUL,32 payload-hash bytes and the
uint64 little-endian raw entry. Paths, timestamps and labels are excluded.

## Packed input cache

SPEC binds the exact membership hash, native-input hash, recipe, clean pushed
commit/tree, runtime/package/installed-Weaver hashes, root/cache/foundation paths
and scheduler graph. Miniature and full source/environment must match.

Preparation authenticates each membership payload and ROOT SHA-256, then applies
frozen TRAIN/validation masks inside Uproot before builders receive rows. Shared
ROOT basket decompression may touch neighboring physical bytes, but final-test
rows are never returned to application builders, cached, normalized or evaluated.
See the plan's explicit logical-access definition.

Each immutable CACHE_SHARD covers a source-hash/raw-entry interval and contains
only ordinary roles. `rows.npz` holds S64 identity keys, int64 six-class labels,
raw entries and Offline pT/eta observers. Observers/source indices never enter
`Population.batch`. Per view/collection, `offsets<i>.npy` has int64 offsets and
`values<i>.npy` has FP32 rows of feature channels followed by native px,py,pz,E.
Only valid capped objects are stored, in the original order; no quantization.
Empty collections have zero entries. Batch reconstruction reproduces wrapped
padding for nonempty collections, zeros for empty collections and exact boolean
masks. Duplicate sampled identities receive identical inputs and teacher targets.

Every file has name,bytes,SHA-256. CACHE_SHARD parents are SPEC/membership;
POPULATION parent is SPEC and it inventories all completed shard records,
per-class byte counts and measured preparation time. Publication uses atomic
no-overwrite links. Resume authenticates completed shards rather than treating
existence as success. The loader rejects final-test role, schema/finite/offset/
class/count/identity/hash mismatches. Full model host memory is bounded by the
actual packed footprint before training begins.

## Teacher banks, checkpoints and results

Selected native checkpoints and epoch optimizer/trimmer states are durable HOME
artifacts. All20 epoch metadata/checkpoint records remain available. Full jobs
stop after epochs5,10,15 and resume at the next epoch;
these boundaries add no optimizer updates and do not restart the schedule.
Only epoch20 finalization selects/exports the AUC-best native checkpoint.

Four teacher banks live at `<scratch-cache>/targets/<stage>/train_targets.npz`.
They contain each unique TRAIN identity exactly once, six FP32 logits,128 FP32
standardized features and FP64 coordinate means/scales. Statistics use the
natural unique population, not repeated balanced exposures. ID/label joins,
dimensions, values, normalization and bytes/hashes are checked before reuse.
DE000 exports no outgoing teacher bank.

EPOCH records chain from SPEC/POPULATION/teacher FIT hashes, then previous EPOCH.
States include model, optimizer and nonpersistent SequenceTrimmer counters.
Epoch RNGs are derived from seed+epoch, making process-boundary restart explicit.
FIT binds the complete epoch chain, selected native payload, paired validation
predictions, outgoing bank and resource evidence. Native-only replay must match
exact logits and selected metrics. No auxiliary head enters `selected.pt`.

Selection is max validation macro-OVR AUC,min CE,earliest epoch. RESULTS recomputes
saved paired predictions and reports accuracy,AUC,CE,Brier,ECE,class efficiencies,
class AUC,R50,R30 and linear recovery against the new selected anchors. Zero-QCD
passing is censored. Nonpositive anchor gaps give undefined recovery. Such
scientific outcomes never fail an experiment or suppress a registered row.

## EMA companion observations

New executions require `SPEC.ema` to equal `run2_campaign.ema.policy()`, a hashed
`RUN2_EXTRA_FEATURES_CAMPAIGN_EMA_POLICY/v1`. The optimizer/data/loss recipe is
unchanged. Historical specs without this field remain RAW-only and cannot be
silently resumed as EMA executions. Production registration/worker/qualification
checks require the complete new policy and matching source.

All five stages maintain a separate native EMA, initialized by a deepcopy that
consumes no RNG and has no connection to the optimizer or losses. After every
optimizer update, copy the first native state; thereafter average floating
parameters and buffers with decay0.999 and copy integer buffers. The snapshot
includes nonpersistent SequenceTrimmer counters. Native parameter flags are
preserved, with every EMA forward under eval/no-grad: freezing those flags can
select a numerically different Weaver inference path. No auxiliary predictor
averages, BatchNorm recalibration, altered teacher targets or extra TRAIN pass
is introduced.

Each full epoch snapshot adds `state['ema']`: policy, completed update count and
all native tensors/counters. Resume requires exactly
`epoch * ceil(draws_per_epoch / batch)` updates, matching tensor inventory,
shape/dtype and finite values. EPOCH adds a separately hashed EMA_EPOCH record
with the same parents/epoch/stage/checkpoint, validation metrics and matched-EMA
recovery. Its checkpoint reference authenticates the joint RAW/EMA snapshot.
Original RAW metric fields keep their original meaning.

FIT adds a hashed EMA_FIT child binding its own AUC-selected epoch, native
`selected_ema.pt`, paired `validation_ema.npz`, policy, update count and exact
standalone replay evidence. Selection is independent of RAW, with the same
AUC/CE/earliest tie rule. RAW `selected.pt`, `validation.npz` and outgoing
TRAIN teacher banks continue to use the RAW selection. No outgoing EMA bank
is produced. No auxiliary heads enter either selected native checkpoint.

RESULTS remains the RAW comparison. `results_ema.json` is an EMA_RESULTS record
whose parents bind the same SPEC/POPULATION and all complete FITs. It recomputes
paired saved predictions and uses EMA M0HLT/OFFLINE anchors. `results_ema.txt`
contains accuracy, AUC, CE, R50/R30 and recovery for that readout. Epoch reports
can display both readouts using their matching anchors. Final-test access stays
sealed. Poor EMA performance never prevents publication or continuation.

## Whole-model ECC continuation execution

The separate WHOLE_RECOVERY_SPEC,WHOLE_RECOVERY_PLAN,WHOLE_RECOVERY_REQUEST,
WHOLE_RECOVERY_JOB,WHOLE_RECOVERY_LEDGER,WHOLE_RECOVERY_CLAIM and
WHOLE_RECOVERY_CONTINUATION envelopes are v1 under the existing prefix.
They bind an existing full scientific SPEC/POPULATION to a new clean execution
source, authenticated original qualification and terminal scheduler ledger.
Initial progress is completed M0HLT/OFFLINE,15 committed CONCAT epochs and no
student epochs. The recorded CONCAT_e20 failure is job10651108 on gpu3105 with
the uncorrectable ECC exception. The worker excludes that node and checks CUDA
before costly cache loading; it does not alter training arithmetic.

Each new allocation calls unchanged training.fit on the original scientific
SPEC with no stop_after_epoch, preserving optimizer/EMA/trimmer/sampler state
and the existing20-epoch schedule. Original source byte equality and original
qualification remain required. New EPOCH/FIT records retain their scientific
parents and record the replacement job; CONTINUATION binds its FIT to the new
execution SPEC/job. A separate exclusive claim prevents duplicate continuation
controllers; requests are journalled before sbatch and worker IDs validated
against those exact commands. Dry review checks48-hour timing,remaining storage,
actual host memory and Slurm acceptance. No original SPEC or journal is edited,
no completed fit is retrained and final test remains sealed.

Miniature timing includes the EMA update and second validation pass, both
selected native replays and joint checkpoint serialization. Peak GPU memory
includes the EMA native shadow. HOME projection includes20 joint checkpoints
per model and both selected checkpoints/prediction files, with25% margin and
2GiB headroom (minimum8GiB). Scratch target-bank semantics are unchanged.

## Oscar release and retries

Miniature:one CPU-prepare job then one L40S job,1024unique TRAIN and128validation jets per
class,two epochs,12288balanced exposures/epoch. A separate Python/CUDA process
commits M0HLT epoch1 and exits; the main miniature resumes it. RESTART binds that
committed checkpoint. QUALIFICATION binds the complete five fits, exact native
replays, independent restart, accepted Slurm job and resource projection.
No accuracy/quality threshold is applied.

Full registration requires the matching completed genuine Oscar miniature.
Projection scales training by exposures, validation by natural row count,
exports by unique TRAIN count and storage by per-class packed bytes. It adds
resident full-size GPU teacher banks/contrastive keys and explicit margins.
CPU preparation is projected from measured builder time and conservative I/O
allowances, with a24-hour gate and immutable shard resume if an allocation fails.
The full DAG has CPU preparation followed by four five-epoch jobs per model,
serialized across stages; each GPU chunk requests one L40S,6CPUs,192000MiB,24h.
Miniature GPU requests64000MiB/8h; CPU preparation32000MiB/24h. Preparation uses
four bounded workers. Full HOME/scratch headroom is checked at operator launch.

Queue without `--execute` writes an immutable PLAN and runs scheduler estimates
only. Execution requires that exact PLAN digest. REQUEST/JOB/LEDGER records bind
commands, dependencies, attempt and Slurm IDs. An exclusive attempt claim blocks
duplicate submission. Ambiguous or partial journals stop for exact-job inspection.
Resume uses `--attempt N` only after prior jobs are terminal; completed chunks
are authenticated and omitted. Cancellation is by exact ledger-bound IDs only.

Every worker rechecks source/runtime/recipe, expected path/site/user/job name and
the accepted request. Full workers reauthenticate miniature acceptance. Final-test
inference remains sealed and event independence remains unverified. Local real
mechanics use only authenticated TRAIN rows, make zero optimizer updates, and
explicitly cannot grant Oscar qualification.

## Prepared miniature reuse after the descriptor-limit repair

Packed population loading eagerly reads and closes each NPY file before moving
to the next; it does not retain one memory mapping per array per shard. Joined
arrays remain identical FP32 values. Shard arrays are released before adding
the empty-collection sentinel. This is an I/O-lifetime repair with no cache,
input, sampling, loss or scientific schema change.

`RUN2_EXTRA_FEATURES_CAMPAIGN_PREPARED_REUSE/v1` permits reuse only from the
completed miniature preparation at commit
4044535263d988bef313fafb7e3e8c3a7b607028, run r1. Its proof binds the original
SPEC and POPULATION content/file hashes, exact source tree, accepted completed
prepare job, terminal old job journal, recipe, raw/foundation locations, runtime
and producer equivalence inventory. Cache dependencies must match byte-for-byte;
`data.py` must have the same AST after excluding only the consumer `load`
function. Changed builders require fresh preparation.

The CPU recovery worker authenticates every shard/payload and checks each native
view's TRAIN/validation coverage, identities, dtypes, offsets and finite values.
It hardlinks the identical bytes into the new commit's scratch cache, then
publishes new shard and population envelopes with the new SPEC parent and old
artifact/proof hashes. No symlinks, replacement of conflicting paths, ROOT
particle decoding, model fitting or final-test access is involved. Partial links
are reusable only after checksum verification. Original builder and preparation
timings remain the inputs to full resource projection; recovery time is separate.

The new SPEC adds a `prepared_reuse` parent. This does not grant qualification:
all five miniature fits and independent restart still run under the new clean
pushed source. Full registration authenticates that proof and requires the
genuine new qualification. Full preparation remains fresh. Preserve the original
source, immutable metadata and cache while this recovery lineage is needed.

## Separate dense preparation probe

`PREP_PROBE_PARENT`, `PREP_PROBE_SPEC`, `PREP_PROBE_PLAN`,
`PREP_PROBE_REQUEST`, `PREP_PROBE_JOB`, `PREP_PROBE_SOURCE` and
`PREP_PROBE_REPORT` are additional explicit v1 kinds under the campaign prefix.
They cannot serve as a science SPEC, POPULATION or QUALIFICATION. The parent is
the immutable completed-fit miniature at1c5b3dd5873dd6752b3093a8729966195c504db2;
the registrar verifies its source/runtime, RAW/EMA FIT payloads and results,
independent restart and terminal Slurm receipts. Its failed final budget check
is not represented as successful qualification.

The probe freezes deterministic raw-window selection stratified by source and
present coarse class. It includes all ordinary TRAIN/validation rows within
those windows and records source/class counts, starts and actual builder batch
sizes. The existing hash-authenticated `_source_task`/`_block` apply the frozen
role cut and create unchanged native packed payloads. Probe shards bind their
own probe SPEC, not a model-training population.

Per-source records bind original measured builder timings, packed hashes and
the exact registered window plan. Resume validates metadata, payloads and source
coverage before retaining those timings. A missing per-source completion record
may reuse complete shard timings, but a cache-hit walltime never replaces a
builder measurement. Corruption/lineage/window mismatches fail closed.

The estimate takes the worst measured shard builder seconds per ordinary row
within each source, multiplied by that source's full ordinary count. It predicts
packed bytes by source/class and reports dense-batch representativeness. It
retains the original fixed-cost floor, registered worker count,1.5x builder factor,
50MiB/s raw/output allowance,1.3x scheduling factor and1200seconds. Over-budget
or unrepresentative technical measurements are reported, not silently approved.
The report always has `qualification_granted=false`.

The CPU-only four-hour submission has exact clean pushed source,
runtime and reviewed PLAN guards, exclusive attempt claims and REQUEST/JOB
journals. Terminal retries preserve original per-source measurements. Its scratch
bound uses the frozen sample count and worst capped per-jet storage with atomic
headroom. No input/model payload, existing job or final-test state is modified.

`PREP_PROBE_SPEC.policy.workers` supports the explicit execution profiles4and8.
Four workers reserve six CPUs/32000MiB; eight reserve12CPUs/64000MiB. The
canonical command, actual process pool and estimate denominator all derive from
that same registered value. Invalid or changed values fail closed. Each profile
uses its own immutable SPEC and cache/report lineage; four-worker measurements
are never relabeled as an observed eight-worker speedup. Source/window selection,
native arrays, timing margins and the `qualification_granted=false` meaning are
unchanged, so the existing probe contract meanings remain v1.

## Dense execution bridge

New explicit `DENSE_POLICY/v1`, `DENSE_BASIS/v1` and
`DENSE_QUALIFICATION/v1` kinds use the campaign prefix. Existing SPEC/v1 adds
`dense_policy`, `execution_phase`, `recovery_basis` and `recovery_root` for this
execution profile. Recipes, input/cache/target schemas and old envelope meanings
are unchanged. A SPEC without that profile keeps its original scheduler commands.

`recover` is an execution phase with the old miniature scientific recipe, one
new L40S replay task and no training population of its own. Its basis binds the
original1c5b3dd5 miniature and the eight-worker CPU report with content/file hashes,
exact source/runtime, producer equivalence and authenticated scheduler receipts.
Source/class window selection, coverage, payloads and timing estimate are
recomputed/verified before reuse. Both four-worker evidence and an unrepresentative
or over-budget measurement are inadmissible for this release.

The new GPU qualification stores exact RAW/EMA replay bindings for all five
native models, independent epoch1 optimizer/trimmer/EMA restore and replay,
zero optimizer updates, the new job ID/attempt and measured resource projection.
Only a successfully completed, accepted `requalify` job can qualify full execution;
the old failed miniature job is never relabeled. Scientific source equivalence
covers full loader/builders, model, sampling, training, EMA and metrics plus the
GPU precision function. Benchmark source and its production payloads remain bound.

Full SPEC parents include membership, basis and new qualification. Full CPU
preparation uses eight workers,12CPUs,64000MiB,24hours. Native GPU chunk commands
and scientific teacher graph are unchanged. CPU projection comes from the
authenticated dense report; per-view storage/host estimates use the larger of
miniature and dense estimates. Original resource margins remain enforced.
Qualification does not supply initial weights to any full fit. Operator PLAN
review, exact pushed clean source, immutable attempts and fail-closed retries
apply to both phases. No final-test access is authorized.
