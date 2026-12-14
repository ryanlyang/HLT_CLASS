# TD600K implementation evidence

Status on 2026-12-14: bounded synthetic passes include FUSION; host peak141.76 GiB;
qualification request increased to192 GiB with isolated synthetic child;
genuine four-device Hydra qualification and admission outstanding. Not queue-ready.
Authority: [active plan](plans/LUKA_TARGET_DIVERSITY_600K_HYDRA_IMPLEMENTATION_PLAN.md).
Contract: [TD600K contracts](contracts/LUKA_TARGET_DIVERSITY_600K_HYDRA.md)
(ENVIRONMENT/v3; RESOURCES/v3; RECIPE/SPEC v2; other envelopes remain v1).

## Measured FUSION host peak and RAM allocation repair

Operator362209 at6f20e5af5ce413f0664e0589688a71c146a4cfd8 COMPLETED/0:0
in00:06:51 on gpu1703 with125G requested. The FUSION280/316 synthetic probe
passed two updates and CPU snapshot restoration in212.5s. Process peak RSS/HWM
was141.76 GiB. GPU0 allocated/reserved7.13/9.67 GiB; GPUs1-3 allocated/reserved
7.08/9.58 GiB. This is bounded synthetic success, not real-role admission or
proof that the smaller scheduler budget was enforced. The prior signal9 cause
remains unknown; host pressure is consistent with the measurements, not proven.
Synthetic reservations do not replace actual required role/shape measurements.

The authorized repair raises technical requests to196608 MiB (192 GiB), runs
the synthetic guard in a child that must exit before parent CUDA/data work, and
derives scientific profile RAM from measured/full-input/state bounds at85%.
The125 GiB floor,16 GiB upward rounding, known per-node eligibility, exact
Slurm/worker budgets and separate-process receipt are checked fail-closed.
No models, targets, losses, precision, support or batch sizes changed.
RESOURCES/v3 rejects old v2; ENVIRONMENT/v3, RECIPE/v2, SPEC/v2 and profilev3
retain their meanings. All277 runtime donor pins remain unchanged.

Baseline before this repair:4 passed,100 deselected in11.97s. The TD600K suite
passed383 tests, with the long122-row matrix deselected, in724.99s. After the
final known-memory inventory guard,124 focused RAM/execution/parallel tests
passed in288.96s. They cover a real CPU child whose16 MiB working payload does
not survive in the parent, failed/partial/foreign children, allocation drift,
insufficient requests before inputs, exact Slurm budgets, upward RAM sizing,
node eligibility, per-card admission and unchanged four-GPU submission.
These CPU tests do not prove GPU allocator behavior on Hydra.
Static audit:349 consumed files,277 unchanged donor pins,4 worker scripts,
5 runbook Bash blocks,17 local document links and the unchanged122-fit dry run.
Actual192 GiB Hydra qualification remains pending; no new job or scientific
result is claimed. Full preparation remains expensive and is not benchmarked
again locally. The122-row20-epoch matrix is historical evidence only.

## Job362009 and durable FUSION memory observations

Supplied accounting:362009 FAILED/0:9 after00:09:53 on gpu1905,125G requested,
02:00:00 limit; batch step CANCELLED/0:9; MaxRSS unavailable. The log became
readable after the operator renewed filesystem credentials with kinit. The
credential error does not establish the signal9 cause. At sourcebbc7fa61 it
reports passes for B00/280, OFFLINE/316 and CONCAT/596, then starts FUSION/280+316
without a pass or traceback. By program order, the exact storage/transport and
small checkpoint-restore checks passed first. That is a log-supported inference,
not a retained final receipt; no original-role capacity or scientific result is
established. It supersedes older pending-synthetic statements only for those
bounded paths. FUSION host/pinned-memory pressure is plausible but unconfirmed.

The new FUSION-only diagnostic retains the exact model/profilev3/batches/shapes
and125G request. TD600K_MECHANICS_MEMORY/v1 samples process VmRSS/VmHWM/VmLck/
VmPin, whole-node memory/swap, available cgroupv1/v2 usage/limits/events (including
job ancestors) and per-card allocator usage. Samples are immutable, source/runtime
bound and hash-chained, published every2s and at update/restore/tail boundaries.
Missing fields are unknown, not zero. Parent/node counters may cover other work;
zero kernel lock/pin counters do not establish absence of CUDA host allocations.
These sparse samples cannot replace measured peaks or identify a kill unaided.
Completed probe receipts now publish before proceeding to the next shape.

The CLI can select teacher_FUSION_s10 without jet reads or other shape probes.
The full qualification still explicitly requests all, and every synthetic
receipt remains ineligible for science. No numerical or allocation policy
changed. Initial baseline:1 passed in11.05s. Corrected focused tests:32 passed
in43.92s, including abrupt child exit with durable prefix observations,
cgroup ancestor limits, unavailable counters, failed writes and shape isolation.
Expanded runtime/source/CLI/admission checks passed **57 tests in131.53s**.
The final observation-window correction starts sampling before construction;
**23 memory/storage checks passed in34.35s**, including retained constructor
failure and abrupt child exit without finalization. The old broad353-test result
is historical; the full suite was not repeated for this observational revision.
No new Hydra run or scientific submission is claimed.

## Job361115: preparation completed; restart and memory failures

Latest operator accounting:361115 RUNNING/19:54:15 under7c2e7ceb. Synthetic
mechanics passed; full registered input preparation took63523.2s. OFFLINE_s10
and_s11 reached two miniature epochs, then failed after interrupted epoch1 on
resume. Source inspection identifies restore_trimmers replacing Weaver's
registered nonpersistent CUDA _counter with its CPU snapshot. No accuracy
criterion caused this failure. The copy-in-place repair preserves registration,
dtype/shape and destination device and guards all model buffers before broadcast.

CONCAT failed CUDA allocation:10.17GiB allocated,1.36GiB requested,409.25MiB free
on a10.90GiB card. This is GPU capacity, not HOME storage. Whether previous failed
paths retained memory is unresolved; failures now retain tracebacks and caches
are released between rows. Profile v3 adds exact synchronous CPU saved-tensor
storage within CONCAT replica threads, preserving physical spans and strides and the
same operations, BN populations, precision and full batches/constituents.
Other models retain their existing storage; this is a fixed task policy.
New CUDA parity must establish exact logits/loss, feature/parameter gradients,
BN/RNG/weights and AdamW for three native updates. The synthetic shape tests
precede preparation and are also accessible through qualify-mechanics, with
no jet reads or admission. They stress endpoint upper bounds280/316, conservative
CONCAT596 and FUSION280/316; joint attainment of both endpoint maxima is not
asserted. No memory success is claimed until the genuine GPU test runs.

The older360741 at33de89df FAILED/10:01:33 after its one-visible-GPU predicate
rejected all independent paths. The supplied log alone cannot distinguish
unavailable CUDA from unexpected count. No new single-GPU qualification is
planned; these old observations cannot qualify the four-GPU source.

Baseline:4 passed in56.60s. Initial repair coverage:10 passed in13.70s. The broad
suite passed **353 tests in690.16s**, with the long122-row cycle matrix deselected.
After the final CONCAT-only scope correction, **24 storage/transport tests passed
in71.37s**. These cover exact native three-step optimizer/gradient/BN/RNG parity,
both SDPA and Pascal-style manual attention, view spans/strides, replica threads,
training/eval scope and registered CPU/meta buffer ownership on restore.
All local model evidence remains CPU-only. The final source audit covers348
consumed files,277 unchanged runtime donor pins, one storage semantic adaptation,
four workers, four Bash blocks,17 document links and the122-fit dry run.
No user job was canceled or modified. No scientific fit has been submitted.

## Job360805 and repaired transport

Operator accounting reports FAILED/1:0,00:01:31,125G,gpu1702 for360805 under
source3ac52c79. The runtime check passed; the first synthetic forward hit the
six-class logits/labels guard before jet preparation. Shapes had already passed
replica validation and labels were explicitly long, so nonfinite logits are
the likely predicate; the invalid tensors themselves were not retained.

The new worker omitted the established Hydra NCCL_P2P_DISABLE=1 setting.
Historical tests219050/219051 returned incorrect tensors with default peer
transport;219052 passed with it disabled on gpu1905. See the historical
[transport evidence](LUKA_BALANCED_RECONSTRUCTION_HYDRA_VALIDATION.md). This
is not proof of the cause on gpu1702 or acceptance of the new execution.

Profile TD600K_FOUR_PASCAL_EXECUTION/v2 exports/pins that flag before Python
and additionally stages ordinary GPU-to-GPU Tensor.to operations through CPU;
the NCCL setting does not govern those peer copies. Known-byte checks include
multiple sizes/dtypes, all four broadcasts, host copies and their gradients.
They precede model/particle work and repeat on scientific allocations. ENV/v3
records the actual flag; core acceptance requires genuine CUDA transfer proof.
No model/loss/target/population/clock setting changed. Nonfinite errors now
identify affected rows, and architecture metadata records the installed
attention-backend choice.

Three baseline cases passed in 5.37s; 40 focused transport/runtime checks passed
in 41.79s, including deliberate corruption rejection, host staging, autograd,
flag propagation and the Pascal manual-attention CPU branch. The complete
focused suite passed **341 tests in 481.37s**, with the long 122-row synthetic
cycle matrix deselected. The audit covers 346 consumed files, 277 unchanged
runtime donor pins and one separately recorded historical policy reference.
All four Bash workers and the operator block pass syntax checks; 17 current
document links resolve. All local model evidence remains CPU-only. Failed
executions are retained; no job was submitted or canceled by this agent.

## Four-Pascal execution revision

The user requested switching all scientific fits to four GTX1080Ti GPUs. The
new one-process/four-replica path shares host caches and gathers logits, teacher
slots, student predictions and contrastive queries before computing the exact
global loss. Q07 conditional means are global. Ragged graphs and paired views
are collated per ordered index shard. Full/tail rows split32/16 per card.
Temporary hook maps and offload metadata are isolated between replicas.

The revised profile explicitly uses local training BN/master running buffers,
32-row EMA BN calibration covering every one of8192 TRAIN rows, and independent
CUDA dropout generators saved/restored for all four cards. This differs from
single-GPU batch normalization; old A6000 trajectory equivalence is not claimed.
New recipe/resource/spec schemas and source-bound parents prevent silent reuse.
VRAM admission checks every card individually. Scientific submission requests
four typed cards on one node; CPU helpers remain GPU-free.
Gradient reduction is an explicit fixed-order FP32 sum, independent of
collective topology. Empty graph paths enumerate replica broadcast tensors as
well as ordinary Parameters, retaining required connected zero gradients.

Before edits,13 baseline tests passed in63.98s. The final complete focused suite
passed **327 tests in496.95s**, excluding the long122-row synthetic matrix.
One additional repeated-component-gradient regression passed in6.97s. All73
real model/objective paths passed full128/tail64 replica-reference updates.
Coverage includes non-leaf broadcast tensors, threaded hook isolation, empty
graphs, ragged/paired inputs, global conditional means and component gradients,
fixed floating-point addition order, exact miniature continuation/publication/
bank regeneration, one-node typed GPU requests and separate VRAM admission.
All four Bash workers and the operator block pass syntax checking;18 current
documentation links resolve. The source audit covers345 consumed files.

These are installed-Weaver0.5.3 CPU references. The CPU continuation trajectory
disables dropout and fixes CPU execution order because its threads share one
CPU generator; genuine CUDA qualification retains dropout and four independent
generators. No CPU fixture may satisfy production admission. The long122-row
synthetic matrix was not rerun for this execution revision; its earlier pass
is historical evidence.

An early synthetic mechanics guard was then added before full real-particle
preparation, using the actual native model and four-replica full/tail updates.
Eleven focused mechanics/runtime/production-miniature checks passed in73.42s.
It restores RNG, writes no weights, reads no jet data and stops before population
preparation on failure. Its synthetic receipt cannot satisfy real-role,
resource or scientific acceptance. The four-device CUDA check still has to run
on Hydra; these new checks used the explicit CPU replica reference.

There is no new donor port. New replica code uses installed PyTorch replicate/
parallel_apply; the277 existing legacy byte pins remain unchanged at inspection
commit `e1ec5184f9d4ee7b315590a04cde03096017c0f5`. Real four-device peak memory,
timing, full-support behavior, exact continuation and all-method qualification
remain outstanding. No job has been submitted or canceled for this switch.

## Qualification failure and repair, 2026-12-12

The user authorized publication and qualification; the branch was pushed and
source `3b449fe207215956d71213ebb4b18995609e4c57` ran as job354759 in
`runs/td600k_3b449fe2_r1`. Accounting reported FAILED,1:0,09:04:11,gpu2201,
125G requested. The retained summary contains1 completed check,24 technical
failures (`Qualified installed runtime drift`) and48 dependent blocked checks.
These are not measured scientific failures. No repaired job is claimed here.

The operator's CPU probe matched the saved fingerprint before constructing the
native model/AdamW. After construction, only the distribution hash changed:
12 additional metadata records became discoverable, with no removals. All
Torch/Weaver/interpreter/source/binary/license fields remained equal. The old
inventory searched mutable sys.path, so imports could change its apparent
package list without an installation change. The login-node RTX5060 warning
does not describe the A6000 used by job354759.

ENVIRONMENT/v2 inventories explicit interpreter installation roots, records
canonical package origins, and ignores import-created discovery paths.
Pinned core sources, libraries, licenses and real installed-package drift
remain checked. Old v1 fingerprints fail validation. The new data-free CPU
preflight constructs the native model/AdamW, verifies the inventory and restores
RNG state before any population/particle preparation. It performs no optimizer
step. Runtime failures retain exact expected/observed fingerprints and changed
fields. The preflight is idempotent within a new source-bound execution.
Rechecking an existing environment validates its original pinned fingerprint;
it cannot replace that fingerprint with the currently observed runtime.

Ten focused cases passed in29.52s. The complete focused suite passed
**233 tests in294.66s**, excluding only the separately passed122-row synthetic
cycle. Tests reproduce lazy vendor metadata discovery, reject actual package,
Weaver-source and Torch-library mutation, reject old v1 fingerprints, preserve
preflight RNG, forbid updates/data reads, retain failure evidence and recheck
the same new root. After adding the saved-environment recheck regression, the
final runtime/production-qualification subset passed12 tests in56.07s, including
the new no-rebinding case and the disposable training/resume/bank lifecycle.
All four shell workers and the new operator block pass Bash syntax checking;
18 direct links in current documentation resolve.
No objective, training, dataset or sampling change occurred.
The344-file source audit and277 original donor pins remain intact; no new
external or legacy donor code was ported. Genuine GPU requalification is still
required using a fresh root; the failed root remains preserved.

## Original implementation history

The initial prepared source was the clean isolated commit
`1b704837150b0927f814950807ac59f64957f691` on
`codex/td600k-campaign-qualification`:101 files,15878 inserted lines including
the active plan and required research context. Its344 consumed files match
committed bytes exactly. Main remains at the original inspection commit and
its unrelated dirty work/index are preserved. The initial source push was
blocked pending explicit publication authorization. The user subsequently
authorized it, the branch was pushed, and real qualification was attempted as
recorded above. Admission has not occurred. A local
follow-up adds the audit tests and read-only reporting/resource fixes below.
Its refreshed isolated-source suite passed224 tests in291.27s, excluding only
the separately completed whole-matrix case. The branch's current HEAD is the
follow-up execution candidate; use its exact commit, not the initial freeze.

## Implemented components

The new package `src/hlt_classification/luka_target_diversity_600k_hydra/`
contains the frozen 122-fit registry/DAG, independent artifact envelopes,
draw-endpoint schedules, exact losses for all 49 student configurations,
full-cardinality C/A with exhaustive reference, graph/set/Lorentz teachers,
class-query teachers, six-output foundation adapters, native student export,
six-class contrastive sampling with reference, normalization and sharded target
banks with directly reproduced RAW witnesses. Population binding and the bounded
ROOT reader replay the original membership. Ragged physical caches and full
tree caches, with cached relations and TRAIN-only node moments, are implemented
and tested. The production update/whole-fit loop, exact committed restart,
RAW/EMA selection, TRAIN BN copies, publication/native export, retained-payload
verification, gradient/teacher diagnostics and paired sample uncertainty exist.
Compact storage, qualification and measured admission paths are implemented;
genuine Hydra qualification and execution admission remain outstanding.

Read-only CLI: `scripts/luka_target_diversity_600k_hydra.py` supplies registry,
describe, design-only/admitted dry-run, retained metadata progress/results,
retained-payload verify, paired uncertainty and explicit resume-plan. Scientific
workers require source/runtime/resource/storage/Hydra acceptance and exact
accepted Slurm journals. Release requires a separate authorization grant.
No admitted execution, authorization grant or accepted job exists.

`donors.json` records 277 transitive internal inspection pins at repository HEAD
`e1ec5184f9d4ee7b315590a04cde03096017c0f5`, with actual consumed SHA256 values
and byte-match flags. It is an explicitly technical inspection record, not a
claim that the dirty worktree is clean or that execution source is pushed.
The new mathematical models are implementations of the plan equations; no
external model source or pretrained weights have been ported.

## Local checks so far

The four existing baseline recipe/scaffold checks passed before edits.
The current focused suite has exercised:

- Exact registry agreement with the Markdown appendix, counts, aliases, true
  dependencies, rational weights, all 49 objective values and label-only masks.
- Hand-calculated trees, all-leaf conservation, exhaustive-reference parity,
  permutations, physical ties, wrapped angles, zero-pT leaves and roundoff.
- FP64 unique-row normalization, cross-shard gather, RAW witness reproduction,
  ordered joins, corruption, incomplete publication and no-overwrite failures.
- Full 1025-candidate/six-class sampling, 4096 proposals, independent membership
  and ranking reference, all-equal ties, repeat anchors and diagnostic streams.
- Every new physical/query teacher's classifier-connected slots and finite
  gradients; strict reload; single-leaf graph paths; PFN/EFN/Lorentz properties;
  six-output FUSION with nonzero injections and context gradients.
- Native installed-Weaver forward, feature-gradient, parameter-gradient and
  stripped-deployment equality; Q10 gradient routing and B06/B07 paired starts.
- Actual synthetic TTree reads through the production reader, sealed spans,
  reduced-out NaN rows, legacy physical/frontend/hybrid/union byte parity,
  and zero-pT retention by the independent physical container.
- Read-only CLI behavior and source-guard corruption/uncommitted-source rejection.

Local model testing uses Python 3.10.19, Torch 2.5.1 and an isolated, pinned
Weaver 0.5.3 installation under ignored workspace scratch, matching the operator's
Hydra report. Earlier checks also passed with Weaver0.5.5. Existing environments
were not modified. Weaver 0.4.17 was inspected separately and has the older
sequence-first interface; it does not qualify these adapters.

The final isolated-source focused suite passed **213 tests in262.53s** against
Weaver0.5.3. This includes all73 distinct teacher/reference and student
model/objective paths through actual B128/tail64 updates. Conda Torch license
discovery was fixed using its exact matching installed package/cache evidence;
the runtime fingerprint also records actual Torch shared-library hashes.
Subsequent focused checks passed bounded-spawn/serial tree-byte parity (six
tests in8.85s), the full process-RAM training/publication/verification/retirement
lifecycle (four in36.94s), coherent admission/Slurm/CLI controls (seven in12.42s),
and the complete disposable qualification worker (one in40.30s), including
interrupted optimizer resume and exact cold target regeneration. Two later
fresh-process CPU-helper tests passed in15.67s; helper measurements exclude
the parent's live GPU-miniature payloads and include fresh-process startup.
The full isolated-source refresh includes both helper tests. All four Bash
workers pass `bash -n`; 16 direct local plan/contract/runbook/evidence links
resolve. The source audit covers344 consumed files, verifies all277 internal
donor bytes, and finds no forbidden `Fresh_check` runtime imports. The CLI
design-only dry run reports exactly122 nodes and explicitly remains unadmitted.

The post-commit requirement audit identified missing twenty-epoch whole-matrix
coverage. `test_luka_target_diversity_campaign_cycle.py` adds tiny test-only
model factories, a scaled disposable draw denominator and uninformative inputs;
all scientific validators remain unavailable to these synthetic artifacts.
Three additional checks passed in83.41s: baseline, Q10 and OFFLINE reference
resume at epochs3 and17 reproduce model/AdamW/EMA states, independent selections,
late16-20 statistics and predictions exactly. The separate122-row whole-cycle
test passed in2514.17s: every registered row completed20 disposable epochs,
publication, strict native export where applicable, verified teacher-bank reuse
and completed-restart retirement despite chance-level AUC. The production
architecture/training recipe did not change. These are not Hydra measurements.

The audit also fixed metadata reporting: results retain startup/export failures
and true dependency failures, preserve published outcomes after cleanup errors,
report actual saved epoch costs and parameter counts, and distinguish best
provisional readouts from the latest epoch. Stage/job/hash-chain mismatches fail
closed. Describe exposes exact base/increment/new-target coefficient schedules.
Six new reporting cases passed; all122 completed synthetic fits also passed a
replay through the revised metadata-only report, without inference.

CPU helper qualification now includes fresh-process source/runtime verification,
20/2 epoch and two-readout scaling, a checked Python-metadata RAM bound, adaptive
measured wall requests with exact scheduler test-only checks, and preservation
of measurements before rejection. Scientific time bounds include measured
authentication. Seventeen focused source/helper/reporting cases passed in30.92s;
the subsequent complete non-matrix suite passed224 tests in291.27s. Together
with the separately passed whole-matrix case, all225 current focused cases have
passed. The long matrix's architecture/training/publication code was unchanged;
the revised reporting was additionally replayed over all122 outcomes. No
broader repository suite or real Hydra resource acceptance is claimed.
Exact Git blobs are queried through one `git cat-file --batch` operation. Fresh
confined workspace test roots avoid the existing Windows TEMP directory's
permission problem; existing temporary directories were not removed or changed.
No full repository test result or real-Hydra acceptance is claimed.

## Compact storage and operator evidence

The operator's read-only population summary matches the frozen hash exactly:
600k TRAIN /150k natural validation; HLT/OFFLINE maxima280/316 and221/247.
Total HLT/OFFLINE constituent counts are40484204 /47961828 over those roles.
The original four-view physical/native array layout alone requires33475945272
bytes, about31.18 GiB; full trees add more. That layout cannot fit26 GiB HOME
free, independently of the18.02-GiB dense target lower bound.

The operator requested less persistent saving. Default dense target banks,
inputs/trees, raw staging and disposable technical models now use immutable
buffers owned by the allocated Python process. NumPy views share buffers;
the OS releases large data on exit/kill. Only small JSON metadata can remain
in a working namespace. Scientific HOME stores small BANK_RECIPE archives,
selected weights, moments, witnesses, IDs/labels, RAW O logits and results.
Required dense targets are regenerated from the exact selected RAW teacher;
all expected shard/moment/witness/full-manifest hashes must match before use.
Read-only verification authenticates retained recipes without performing model
inference. Lossless byte-shuffle/zlib is an optional independently tested encoding.
Two full restarts remain while incomplete. After complete verified FIT/TASK,
an own-root plan/receipt can retire full optimizer restarts. Selected states,
predictions, banks, moments, witnesses and journals remain protected.

Actual tensor-value inventory, before serialization overhead or hard links:
183982376 bytes selected teachers;1680444416 bytes student native RAW/EMA;
1782092032 bytes additional student full RAW/EMA states. The maximum estimated
restart tensor-value inventory is95135024 bytes. These are local architecture
measurements, not measured Hydra filesystem totals. Real compression, active
restart counts, publication, quota and node working storage still need admission.
No FullStat population, raw dataset replacement or deletion is involved.

## Remaining requirements

Publication approval and exact pushed execution source; actual Hydra runtime/license qualification;
full-support GPU/RAM/time and compact persistent
storage measurement; genuine Hydra production-worker miniatures; and the
complete source-bound admitted dry run remain outstanding. Optional target
compression is not assumed in admission. The [operator runbook](LUKA_TARGET_DIVERSITY_600K_HYDRA_RUNBOOK.md)
prepares these checks without scientific release. No final-test reader exists.

Hydra SSH was attempted read-only using the repository's documented key and
`rlyang@ssh.cs.brown.edu`; authentication failed with `Permission denied
(publickey)`. The user can run technical qualification from their existing
password-authenticated terminal when the complete commands are ready. No
password was requested or stored. No remote artifact, queue status, job,
environment or source availability has been directly authenticated by this task.
Operator-provided probes report Torch2.5.1+cu118, Weaver0.5.3, typed
nvidia_rtx_a6000 availability and the capacity above. These are pasted operator
observations, not installed-Weaver GPU parity or a genuine miniature.

There has been no scientific submission, cancellation, existing-job mutation,
Tigris acceptance or real Hydra model miniature. Operator storage probe354375
reported gpu2201 with seven A6000s and515700 MiB RAM, /ltmp22 GiB available and
/dev/shm252 GiB available. Its read-only filesystem workload does not qualify
models or exact resource profiles. The next implementation work is
finishing compact-storage/resource/qualification integration and revalidation.
