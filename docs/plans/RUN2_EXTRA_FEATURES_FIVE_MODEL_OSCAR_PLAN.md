# Run 2 extra-feature five-model Oscar campaign

This is the active implementation plan for the user-requested full Run 2
comparison. It follows the completed v3 native-input audit and the frozen
six-class membership, rather than rebuilding a split. The user explicitly chose
20 epochs, batch128 and peak LR3e-4 on15 December2026. The older balanced Run3
pilot used15 epochs; that duration is historical and does not override this plan.

## Population and training objective

Bind manifest `1ccf434338c32af9202699361b84f4a72cdea4c7a859f3765c06198ebad6de19`
under `/oscar/home/rlyang/hlt_classification/foundations/run2_extrafeatures_sixclass_v1`.
TRAIN has4,507,526 unique jets and validation1,000,000. The2,000,000 final-test
jets remain sealed. Keep all six classes, the existing raw-label mapping and
no pT cut or flattening. Recovery uses fresh matching M0HLT/OFFLINE anchors.

Each full epoch draws4,507,392 examples with replacement:751,232 per class,
followed by a common global shuffle. This is the nearest multiple of384
(LCM of six classes and batch128) to the unique TRAIN size. It is134 fewer
exposures, not134 removed jets, and avoids a four-example final batch. Every eligible
TRAIN jet stays available. All fits use PCG64 seed[12345,epoch,2] and identical
identity-ordered class pools. No class weights are added to any loss. Teacher
statistics and exports use every unique TRAIN jet once, with natural unique
population weighting. Validation is evaluated once per pass with natural class
proportions and no resampling.

## Fits, views and losses

| Fit | Inputs | Auxiliary teachers |
|---|---|---|
| M0HLT | Native HLT charged19x90, neutral7x60 | None |
| OFFLINE | Charged PF plus lost tracks30x90, neutral7x60, SV11x10 | None |
| CONCAT | Capped native HLT and Offline union in common19/7 fields,180/120 tokens | None |
| DE050 | Half-strength paired common-field view | OFFLINE,CONCAT,M0HLT |
| DE000 | Exactly the M0HLT HLT builder | OFFLINE,CONCAT,DE050 |

Reuse the Run3 native128-wide eight-block Weaver ParT architecture and removable
auxiliary heads. Native logits use CE with coefficient1. Each DE stage has three
128-dimensional SmoothL1 predictions with weights10/3, and three separate
temperature2 logit-KD heads with weights1/3 and the usual T-squared scaling.
The native classifier receives no direct logit KD. Standardize embeddings using
FP64 TRAIN mean/std with a0.001 std floor.

DE000 also has an independent Offline query head with contrastive weight0.3,
ramped linearly over three epochs, temperature0.1. Keep512 class-balanced broad
negatives,256 additional same-class negatives and256 other-class semi-hard
negatives sampled from ranks257..1024 of4096 proposals. Exclude the positive
identity and duplicate candidates. Repeated training draws index one frozen
target per unique jet. No subclass or per-particle reconstruction target is added.

DE050 reuses the exact SALIENCE_PT_LINEAR full-cardinality matcher and rational
half-strength endpoint repair. Adapt Run2 raw PF fields to the common endpoint
record with the v3 sign/unit mapping before interpolation/clipping. Select the
same native HLT charged/neutral caps before matching. Exclude lost tracks from
matching; preserve unmatched HLT slots. Coherent identity/quality/hit-category
switches use stable jet identity. The field bridge is new and separately tested;
it does not reinterpret the native Offline v3 inputs or claim physical matching.

AdamW uses betas0.9/0.999, eps1e-8, weight decay0.01, two warmup epochs and cosine
decay to1.5e-5 at the last update of epoch20. Use BF16 native-network training on
qualified CUDA hardware, FP32 auxiliary losses/evaluation/export. Start all fits
fresh at seed12345. Select by highest validation macro-OVR AUC, then lowest CE,
then earliest epoch. Retain poor scientific outcomes and report undefined recovery
for nonpositive anchor gaps. R50/R30 use the same AUC-selected checkpoint.

## Parallel EMA observations for all five fits

The user additionally requested saving EMA results for every model on15December.
Keep the registered optimization, RAW selection and RAW teacher banks unchanged.
Track a separate native-classifier EMA at decay0.999 after every optimizer step,
copying the first post-update state. Average floating parameters/buffers, including
BatchNorm statistics; copy integer buffers and nonpersistent trimmer counters.
Keep the EMA outside the optimizer and loss. Use native eval/no-grad inference
with the original parameter flags so standalone replay follows the same numeric
path. No BatchNorm recalibration or additional TRAIN forward pass is added.

Evaluate RAW and EMA on the same natural validation jets at every completed
epoch. Save all EMA native states inside the existing epoch checkpoints, restore
their update count exactly across five-epoch jobs, and independently select the
best EMA epoch by the same AUC/CE/earliest rule. Save its native checkpoint and
paired validation predictions separately. EMA is an additional readout, not a
replacement for the RAW models supplying embeddings/logits to later fits.

Publish RAW recovery against RAW anchors and EMA recovery against independently
selected EMA M0HLT/OFFLINE anchors. Never mix readouts in the recovery denominator.
The SPEC binds a versioned EMA observation policy; new EMA-specific envelopes
version the additional metrics/selection/results without redefining old RAW
artifacts. The genuine miniature measures both validation passes, EMA update and
checkpoint costs, memory and durable storage before full release.

## Data access and execution

Keep source ROOTs and input/teacher caches on scratch, durable model reports and
checkpoints in HOME. Store only valid capped particles as FP32 packed records,
plus offsets; reconstruct exactly the original wrapped padding/masks per batch.
No FP16 cache or changed feature normalization is authorized. Bounded ROOT reads
use the frozen TRAIN/validation mask as an Uproot cut before exposing rows to the
application's builders. ROOT may internally decompress shared baskets containing
neighboring entries; no final-test row is returned, transformed, cached, fitted
or evaluated. This clarifies physical basket I/O versus logical role access in
the membership plan. Final-test inference and application-level particle access
still require a later locked evaluation path.

Version new campaign/packed-cache/target/sampling contracts and bind membership,
native-input contract, exact source, runtime, identities and parent results.
Source existence is insufficient for reuse. Cache preparation and exports resume
from immutable completed shards; training resumes at committed epoch boundaries,
including optimizer and trimmer state. No historical root is overwritten.

Full fits use four five-epoch allocations per model, preserving the one20-epoch
schedule, sampler seeds, optimizer and trimmer states. Only epoch20 finalization
exports the selected teacher. Each chunk has a24-hour ceiling and the entire DAG
is serialized. This bounds individual allocations and supports exact epoch-boundary
recovery without repeating earlier epochs; it adds no optimization updates.

The queue workflow first prepares and runs a genuine five-fit Oscar miniature
using only authenticated TRAIN/validation rows and production workers. It must
check selected native replay, teacher exports, restart mechanics and measured
GPU/RAM/storage/time margins before scientific registration. Use a clean, exact
pushed commit for Oscar execution. Full jobs request one L40S and are serialized
to avoid multiplying host caches; M0HLT/OFFLINE/CONCAT precede DE050 then DE000.
The miniature is a technical gate, never a quality threshold. Local CUDA checks
are useful evidence but cannot substitute for Oscar qualification.

The implementation request authorizes development and technical validation. It
does not by itself submit the five full scientific fits. Provide an exact dry
review and concrete operator launch workflow when ready. Additional Offline-only
field reconstruction remains deferred. Event independence and exact producer
revision remain unverified provenance, inherited from the frozen foundation.

The first Oscar miniature failed before training because the consumer retained
too many shard memory mappings. Repairing file lifetimes leaves the scientific
recipe and packed bytes unchanged. The completed original miniature cache may
be authenticated and rebound to the repair commit under the explicit
PREPARED_REUSE contract. Genuine miniature training, independent restart and
resource qualification must still pass before full registration.

## Dense CPU timing after the completed miniature

Source1c5b3dd5 miniature10644348 completed all five RAW/EMA fits and result
publication, then failed the full CPU-preparation budget gate. Its sparse
per-jet extrapolation is97.71hours before output I/O,127.35hours with margin.
Before changing workers, allocation lengths or scientific preparation, measure
normal dense production batches with the separate
[CPU benchmark](../RUN2_PREPARATION_PROBE_OSCAR_RUNBOOK.md).

The benchmark uses source/class-stratified raw windows, includes every ordinary
frozen TRAIN/validation row in each chosen window, and calls unchanged production
workers. It does not retrain the completed models, modify sampling/losses, access
final-test logical particles or grant qualification. Its source-weighted timing
keeps the original conservative margins. Full registration remains blocked
pending measured resource review and an explicit execution recovery.

The completed four-worker benchmark10645941 sampled101,897ordinary jets across
all30sources, with median batch128 and89.7%of rows in full batches. Its new
projection is18.89hours,24.89hours with scheduling margin, still above the current
24-hour allocation. The next technical comparison is the same source/class
window plan using eight workers with12CPUs/64000MiB. Measure this concurrency
before assigning its resources to full preparation; do not assume linear speedup
or change the existing scientific/full-registration gates from this estimate.

## Eight-worker execution recovery

The user supplied successful benchmark10648440 (8m43s): the same101,897ordinary
jets across30sources, projected9.87hours and13.16hours with scheduling margin.
This supports eight production preparation workers with12CPUs/64000MiB and a
24-hour allocation. It is a projection, not a completed full preparation.

Use an explicit execution bridge rather than rerunning the completed miniature
fits. Authenticate the old1c5b3dd5 mini SPEC, cache, all RAW/EMA FIT/checkpoint/
prediction/teacher payloads, results, independent restart and terminal scheduler
journal. Authenticate the eight-worker report, source/window selections, every
probe shard and its successful bound CPU job. Require unchanged scientific
builders, loader, model, sampler, training, EMA, metrics and GPU precision policy
between the original mini and current source; orchestration may change.

A new one-hour L40S technical job replays all ten selected native RAW/EMA
checkpoints on their original miniature validation rows and restores/replays
M0HLT epoch1 with optimizer/trimmer/EMA state. It makes zero optimizer updates.
The old failed budget-check job remains failed. Full release requires this new
job to complete successfully and publish a separate DENSE_QUALIFICATION proof.

The proof replaces only the sparse CPU extrapolation with the authenticated
dense measurement. Keep existing GPU/chunk, host-memory and storage gates;
take the larger miniature or dense packed-byte estimate per view. Full fits
remain fresh20-epoch fits with unchanged recipes and RAW teacher readouts.
Freeze the eight-worker full CPU request in an explicit DENSE_POLICY and retain
the existing serialized five-epoch GPU requests. Both recovery and subsequent
full submission require their exact reviewed PLAN hashes. Existing legacy
SPECs retain their original commands and interpretation. Final test stays sealed.

## Whole-fit continuation after the December 18 GPU ECC failure

The user requests one job per remaining model after CONCAT_e20 job10651108
failed on gpu3105 with an uncorrectable CUDA ECC error while placing the model
on CUDA, before any new optimizer step. Keep the completed full population,
M0HLT/OFFLINE fits and committed CONCAT epochs. Resume CONCAT through epoch20,
then run DE050 and DE000 through epoch20 in one allocation each. Save the same
RAW/EMA observations and complete restart state every epoch. No scientific
recipe, original SPEC identity, selected teacher readout or training code changes.

A separate WHOLE_RECOVERY_SPEC/PLAN/REQUEST/JOB/LEDGER/CONTINUATION v1 journal
binds the original SPEC, population, qualification, exact old ledger/job failure,
committed epoch prefix and new clean pushed execution source. Require every
original job to be terminal and no competing continuation claim. Authenticate
the old qualification in its original clean checkout and prove scientific-source
byte equality to the new worker. Only orchestration changes. A new early CUDA
allocation/synchronization catches device errors before loading the large host
cache; exclude gpu3105 explicitly. This is not a claim that every ECC failure
can be repaired in software or a change to the numerical training path.

Use the same L40S,6CPUs,192000MiB, with 48-hour single-model requests, after
conservative timing review and sbatch --test-only acceptance. Check remaining
HOME/scratch publication headroom, actual packed host footprint and existing
checkpoint/prediction/bank checksums. The old records remain immutable; new
epoch/FIT records keep the original scientific parents and carry job IDs bound
by the new execution journal. A recovery-wide exclusive claim prevents duplicate
continuations. Jobs depend afterok in CONCAT -> DE050 -> DE000 order. No job is
cancelled or submitted until the exact reviewed new PLAN is executed. Final test
remains sealed. The unchanged trainer's existing chunk-versus-uninterrupted
equivalence test and focused scheduler failure/retry tests cover this change.
