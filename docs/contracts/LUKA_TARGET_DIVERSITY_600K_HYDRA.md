# TD600K versioned contracts

Authority: [implementation plan](../plans/LUKA_TARGET_DIVERSITY_600K_HYDRA_IMPLEMENTATION_PLAN.md).
Prefix: `LUKA_TARGET_DIVERSITY_600K_HYDRA_<KIND>/v1`, except
`ENVIRONMENT/v3`, `RECIPE/v2`, `RESOURCES/v3` and `SPEC/v2`.
Historical Luka artifacts
retain their original contracts. No implicit upgrade or cross-campaign reuse.

The executable registry, common envelopes, physical/tree/model/loss primitives,
training/publication workers, resource/storage admission and execution guards
described below are implemented and locally tested. Measured real Hydra
acceptance remains required. This document is not queue authorization.

Every envelope has a canonical SHA256 content hash, schema version, exact parent
hashes, explicit scientific or disposable technical scope, and fixed development
validation flags. Technical artifacts cannot satisfy scientific validators.
Neither poor metrics nor degenerate finite targets invalidate an artifact.
Malformed/nonfinite inputs, scope changes and changed source bytes fail closed.

## Registry, recipe and source

`SCIENCE_REGISTRY` embeds the frozen design fixture: 24 teacher/reference fits,
49 student configurations at seeds 10/11, 122 scientific fits. `registry.json`
equals the machine-readable appendix of the active plan. Aliases T12/Q09/Q10
resolve to O/Q01/Q01. True producer dependencies have no student-to-student or
artificial family serialization. Rational weights preserve additional budget
10 or the eight selected budget-5 configurations. Main Multi3+C remains present.

`RECIPE` binds the exact population, six classes, 120 sampling cells, full support,
B128 with tail64, 20 epochs, draw endpoint LR/ramp/EMA clocks, RAW teacher targets,
RAW primary and EMA05 companion. Deployment remains native six-output HLT ParT.
`RECIPE/v2` additionally binds `TD600K_FOUR_PASCAL_EXECUTION/v3`: four typed
GTX1080Ti GPUs on one node, one process/shared host caches, master AdamW on
cuda:0, four autograd-linked replicas, local32/full128 and local16/tail64.
Task-specific index collation preserves ragged graphs and paired inputs.
Ordered gathered outputs enter the original global loss, including Q07's
global conditional means. Parameter gradients sum into one master step;
no learning-rate or draw-clock scaling is introduced.
Gradient addition uses a fixed FP32 device order0,1,2,3 after flattening; it
does not inherit a different reduction order from another node's topology.

Execution profile v3 retains NCCL_P2P_DISABLE=1 before the first Python/CUDA use.
NCCL broadcasts must pass exact known-byte checks on every allocated card.
Direct inter-GPU Tensor.to copies are separately forbidden: output gathering
and fixed-order gradient transfers stage through CPU, preserving autograd and
FP32 values. The flag does not govern these ordinary CUDA copies. No automatic
transport fallback is permitted. Core qualification and every scientific
allocation check synthetic broadcast/copy bytes and copy-backward gradients
before particle preparation; those checks cannot replace real-data acceptance.

Profile v3 adds TD600K_SAVED_ACTIVATIONS/v1: each CONCAT training replica enters its
own saved-tensor hooks. CUDA physical storage spans move synchronously to
unpinned CPU memory and back, preserving dtype, shape and strides with offset
rebased to zero. This changes storage only: no recomputation, BN partition,
batch/support, precision, objective or draw-clock change. Existing FUSION inner
pair hooks remain authoritative; other teachers and HLT students retain their
established storage policy. This fixed scope is not a reactive OOM fallback. Host/GPU memory and
transfer costs are measured with the new policy. Core admission requires exact
installed-CUDA three-update native storage parity, including features/parameter
gradients, BN, RNG, weights and AdamW state. CPU/synthetic proof cannot replace it.

Nonpersistent trimmer counters restore by copy into their existing destination
buffer, preserving its device and registration. An early synthetic full/tail
check includes actual CPU snapshot restoration. A separate qualify-mechanics
command adds conservative synthetic support probes without jet reads. No result
of that command admits science. Preprocessing emits bounded row-count progress;
failed task traces are retained and Python/CUDA caches are cleared between rows.
Old profile v2 receipts are not upgraded or reused under profile v3's new hash.

`TD600K_MECHANICS_MEMORY/v1` is an observational contract within technical
PROGRESS/v1 envelopes. Each immutable sample binds source, environment and its
previous observation hash, with a sequence number, phase and nonidentity elapsed
time. Process/node/cgroup/GPU allocator values are observations only; unavailable
values are unknown. Sparse samples never satisfy resource peaks, role parity or
acceptance. Completed conservative probe receipts publish independently before
the next probe. A signal9 can leave a valid incomplete observation chain without
any successful overall receipt. The diagnostic fails if required publication
fails; existing evidence namespaces cannot be overwritten.
`qualify-mechanics --task` accepts only all or the four registered synthetic
paths. A selected subset remains acceptance-ineligible. Full qualification
explicitly selects all before particles. These controls do not change recipe,
numerics, execution profilev3, scientific registry or batch/support.

TD600K_MECHANICS_PROCESS_BOUNDARY/v1 records successful exit of a separate
all-probe Python child before parent CUDA initialization or real preparation.
It binds source/runtime/mechanics hashes and the same positive Slurm job,
node, CPU/RAM/GPU identity and execution profile. All four restored-tail probes
are mandatory. Failure or partial/foreign evidence stops preparation. This
releases process-owned pinned/host/CUDA allocator caches; it is not a new Slurm
job or scientific acceptance. The current technical request is196608 MiB
(192 GiB); smaller qualification allocations fail before model/data work.

Training BN uses local replica statistics and only master-replica running
buffers. Padding is local while constituent support is complete. This revised
policy is not interchangeable with the historical full-batch single-GPU
trajectory. EMA BN calibration consumes every declared8192 TRAIN row in
consecutive32-row batches on the isolated master copy. Four independent CUDA
dropout generators are restored on exact resume. Temporary hooks and offload
metadata are isolated across replicas. Validation, bank export and direct
witness replays use the same ordered four-replica layout.

`RESOURCES/v3` requires four cards and separate measured peak allocated/reserved
VRAM for every card. Admission applies85% to each actual per-card capacity,
never aggregate VRAM. TD600K_HOST_RAM_REQUEST/v1 derives host RAM from the
measured role peak plus authenticated full-input/bank/state bounds at85%, with
a128000 MiB floor and16 GiB upward rounding above that floor. It records
per-profile placements from known sufficient node RAM and four typed cards.
An unknown node-memory value cannot prove capacity. Scientific workers check
the exact accepted RAM request against positive Slurm environment and ReqTRES
budgets on one node. Host85% admission and working-payload75% limits remain.
RESOURCES binds the successful child-exit boundary hash. `SPEC/v2` binds the
revised recipe/resources. Old RESOURCES/v2 and single-GPU v1
recipe/resource/spec envelopes cannot satisfy the revised execution. Fresh
four-device production qualification is required for all architecture/objective
paths; CPU references and old A6000 evidence cannot qualify it. The four cards
must be co-located (`--nodes=1 --ntasks=1`); CPU release/report helpers remain
GPU-free. Scheduler capacity uses floor(typed GTX1080Ti count/4) and host RAM.

`SOURCE` inventories transitive internal imports and campaign entry files.
Execution requires exact consumed bytes committed at the bound commit. A
development snapshot explicitly reports uncommitted consumed paths and cannot
qualify a scientific execution. A clean checkout must also authenticate pushed
source and the exact installed runtime before Hydra acceptance. Source inventory
does not imply that a new architecture has passed runtime qualification.

`ENVIRONMENT/v3` retains the v2 inventory of canonical interpreter site directories plus the
resolved Torch/Weaver installation roots. Records are identified by installation
root, package name and version; duplicate finder results for the same installation
are collapsed. Lazy imports can expose bundled distribution metadata through
`sys.path` without changing an installation, so that mutable search path is not
the inventory boundary. Interpreter identity, package roots/origins/versions,
Torch binary/init hashes, Weaver source hashes and licenses remain pinned.
It additionally records the actual transport environment; missing/drifting
NCCL_P2P_DISABLE fails closed. Every worker, including CPU authentication helpers,
and operator preflight explicitly export1. Old ENVIRONMENT/v1/v2 artifacts and
execution-profile/v1 cannot satisfy this repaired execution.

The data-free `runtime-preflight` constructs native/AdamW objects, restores RNG
state and revalidates the runtime without optimizer updates or particle reads.
It runs before population binding/preparation, and can run separately on the
login CPU before submitting qualification. Its deterministic receipt permits
the allocated job to recheck the same fresh root. It is not GPU qualification.
Failures retain exact expected/observed fingerprints and changed fields; guard
failures in per-task qualification also receive durable failure records.
The allocated qualification command also runs an explicitly synthetic,
eight-constituent native full128/tail64 GPU mechanics check before real particle
preparation. Its generated inputs and weights are discarded, RNG is restored,
and its receipt has real_original_roles=false and acceptance_eligible=false.
It catches transport/driver errors cheaply and cannot replace production-path
qualification, real-data replay, resource admission or scientific initialization.

## Population, physical inputs and trees

`POPULATION_BINDING` replays the original population hash
`21175a03adc3d847e62d84a447b04525fc813207685a37d0b0dcb630acafd1f1`
and parent `5092ce94a5e32fac10bdbd5b91b1becddc3fe9123affc41a93a0b312db2ea616`.
Only TRAIN/validation ordered identities, labels, pT and original parent indices
are exported. Validation is natural; test and unused particle reads are sealed.

The ROOT reader authenticates source bytes before and after reading, checks
particle counts against scalars, reads contiguous single-role spans, discards
reduced-out rows before physical construction, and authenticates selected order.
Native 17-feature bytes and positive-pT physical conversion are tested against
existing adapters. TD600K uses its own physical container to retain zero-pT and
zero-energy constituents; it never changes the historical container or filters
such particles. Negative energy, mass beyond the declared roundoff tolerance,
invalid charge/PID or tracking applicability fail closed.

C/A trees use all supplied leaves, FP64 physical distances, E-scheme additions,
canonical physical multiset tie keys, and exactly N-1 splits. Heap candidate
maintenance is checked against the exhaustive reference and hand calculations.
Tree/graph descriptors are teacher-only. Tree collation prepares flat edges on
CPU to avoid per-node CUDA synchronization. Empty split graphs use learned
readouts with explicit connected zero gradients for conditional parameters.

## Teachers, students and losses

New model implementations are campaign adaptations of the cited mathematical
architectures, not ports claiming upstream benchmark parity. Every exported
slot lies on the teacher's classifier path. Class query slots never receive
the true class in forward. The Lorentz adaptation keeps six defined coordinate
updates; the last coordinate MLP is explicitly frozen because no later scalar
block reads that update. It remains available to coordinate diagnostics.

Students have independent slot predictors, isolated construction RNGs, and
unchanged native classifiers. Q10/B07 add removable query pools reading the last
particle block once. Q09 labels affect the loss mask only. B06/Q01 and B07/Q10
share the corresponding initial auxiliary tensors. Mixtures average losses in
each target's own coordinate space. All auxiliary parameters vanish on export.

Six-class contrastive sampling uses the new `TD600K_CONTRASTIVE_SAMPLER/v1`
domain, full 4096 proposals and 1024 distinct negatives, identity/group
exclusions, deterministic hard ranks and sufficient per-class capacity 820
after worst exclusions. The independent reference uses slow membership and
CPU lexicographic ranking; production uses vectorized filtering and stable
batched ranking. All-zero finite keys remain a scientific observation.

## Banks and immutable publication

`BANK` binds exact source/population/checkpoint/selection/architecture/input
parents, producer, TRAIN role, RAW/eval mode, ordered IDs/labels, semantic slots,
FP32 payloads and FP64 population moments. Moments include each unique TRAIN
jet once; std floor is 0.001. Export batches are 128, retained shards 8192 rows.
Witness selection ranks full batch starts by the specified SHA256 domain and
retains up to sixteen full batches, with direct checkpoint re-forward parity.

Normalized shards, moments and witnesses are completely published before a
bank manifest becomes reusable. Scientific publication uses a durable
`BANK_RECIPE`: the full expected bank manifest and every expected payload hash,
selected RAW checkpoint lineage, exact moments, ordered IDs/labels and direct
RAW/normalized witnesses. Dense normalized shards are working data. A recipe
cannot supply embeddings until regeneration from the selected RAW teacher
matches the complete frozen manifest, including all shard hashes. Only
builder-owned authenticated raw staging is retired, with plan and receipt.
A partial root is not reusable. Consumers authenticate every payload and exact
ordered population before use. Labels and construction IDs are joins/metadata,
never deployable inputs. Aliases do not duplicate arrays or re-fit moments.

OFFLINE additionally retains temperature-one RAW six-logit shards for U100.
Teacher publication strictly reloads selected RAW weights, reproduces the saved
validation predictions and exports the TRAIN bank. Finite target degeneracy
and poor teacher scores are non-gating diagnostics.

`NPY_BYTESHUFFLE4_ZLIB/v1` is an optional lossless array encoding, alongside
uncompressed NPY. Stored bytes and decoded NPY bytes each have independent
SHA256/length bindings. Decoded working copies authenticate before mmap/reuse;
the stored FP32 values, moments and direct witnesses are unchanged. Raw staging
may use a separate fresh owned working root and is retired by exact references.
Working physical/tree caches rebuild from original roles and must match the
complete retained metadata and hashes. Student forwards use only HLT views;
producer-specific TRAIN caches may be reconstructed to regenerate authorized
supervision, without exposing them to the student forward.

The default working backend is `process_owned_ram/v1`: immutable bytes owned by
the allocated Python process, with zero-copy read-only NumPy views. Large arrays
are not named RAM files and disappear on process exit or kill. Each allocation
uses a fresh job/PID/source/population namespace, a payload cap of 75% of actual
allocated RAM, and full measured RSS admission at 85%. Small JSON metadata may
remain in the namespace. No unreserved cross-job RAM cache is assumed. Cold
input and target regeneration are included in measured whole-fit bounds.

`EPOCH` retains the exact restart state and embedded selections. Two committed
generations remain while incomplete. `RETENTION_PLAN`/`RETENTION_RECEIPT` may
retire the last full restarts only after a complete verified FIT and durable
TASK. Retained selections, reports, predictions, teacher banks and epoch lineage
are reauthenticated before retirement or subsequent retained-output verification.
Published fits with retired restart states cannot resume optimizer updates.
An interrupted owned epoch is preserved under a new explicit attempt; unknown
or corrupt partial directories fail closed.

## Read-only planning and current limits

The CLI provides registry, describe, dry-run, retained-metadata progress/results,
full retained-payload verify, paired saved-prediction uncertainty and explicit
resume-plan. Design-only dry runs lack source/runtime/resource/Hydra admission;
admitted dry runs authenticate SPEC/COMMAND_PLAN. Saved progress is distinct
from live scheduler accounting. Exact resume admission requires fresh terminal
accounting for every accepted prior attempt and authenticated same-source epochs.
Progress and results authenticate saved epoch hash chains and stage/job lineage,
carry actual epoch costs and best provisional readouts, and distinguish startup,
training and export failures from finite poor results. A valid published outcome
remains visible after a later cleanup failure. All are saved observations rather
than live scheduler telemetry. Describe exposes exact coefficient schedules.

SPEC binds all 122 rows and recipe/source/runtime/input/resource/storage/Hydra
acceptance hashes. Submission requires a separate exact authorization grant,
exclusive intent, `--parsable` acceptance journal and true producer IDs.
Ambiguous responses preserve their claims until exact accounting reconciles
them. The durable CPU release and afterany report are separately counted helpers.
Actual-parent startup probes are disposable and all trajectory state is reset.
Qualification uses all 73 distinct model/objective paths, maximum-support
witnesses, warmed sampled full/tail updates, interrupted optimizer resume,
exact cold bank regeneration, installed-Weaver parity and fresh-process CPU
helper probes that exclude retained GPU-miniature RAM.
Those helpers include actual source/runtime authentication and explicit scaling
to all122 rows,20 epochs and both readouts. Their measured wall request can grow
within the site ceiling; the exact final request is checked with scheduler
test-only, and Python metadata growth is charged to the host RAM bound.
Disposable payloads are authenticated while RAM remains live; a sealed
source/runtime/receipt-bound qualification proof survives their release and
cannot initialize scientific fits. Admission requires that proof, measured
resources and fresh filesystem plus explicit operator allocation evidence.
The persistent estimate includes selected outputs and three active restart
generations per admitted simultaneous fit, with at least max(1 GiB, 5% of
available bytes) headroom. These guards do not imply that any real Hydra
receipt or admitted SPEC exists. See the [operator runbook](../LUKA_TARGET_DIVERSITY_600K_HYDRA_RUNBOOK.md).
