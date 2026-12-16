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
