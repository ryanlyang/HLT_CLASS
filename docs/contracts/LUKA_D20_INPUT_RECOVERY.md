# Full D20 targeted input recovery contract

The owned `LUKA_D20_INPUT_RECOVERY_*` namespace is an execution adapter
for the immutable `d20_full_5af66449_r1` study. It preserves original science
source, runtime, recipe, population, starts, teachers, target normalization,
selection, batch256, FP32 and restart state. Deployable inference remains
HLT-only and final-test inference stays sealed.

Current SPEC/v4 binds exact clean pushed repair source, original spec/qualification/task
references, the successful qualification job, explicit failed root task/job IDs
and POLICY/v4, including PROBE_POLICY/v2 and EMA_POLICY/v1. It never mutates an old spec or source.
A completed qualification can be reused only after a real CPU READER_PARITY/v2
job finishes successfully. Journal and EXECUTION_OVERRIDE schemas remain v1;
their parent hashes bind the current execution version. v1 input-recovery specs/proofs are
rejected by current source, and the failed c09f3f92 probe remains immutable evidence.

The explicit previous-repair option accepts a SPEC/v2 only as historical
evidence: its reader probe must be COMPLETED/0:0 and release FAILED/1:0, with
no accepted replacements or released receipt. Its exact first submission must
have exit nonzero, empty stdout, and the precise Slurm dependency-rejection
diagnostic. Check intent/response/plan/repair/source bindings and retain their
bytes. A process-local journal adapter skips only that checksummed rejection;
unrecognized missing receipts remain ambiguous and block default recovery.
The original immutable campaign module and journals are not modified.

Numeric reader/decode/probe/donor hashes and the old reader-policy fields must
match current source. The new SPEC explicitly references the old parity proof;
it is neither rewritten nor claimed to have the new repair as its owner.
Only a new release job is queued in this case. A changed reader requires a
new actual CPU proof. Standard v4 registration without a prior repair still
queues its own probe and release.

## Fresh-fit EMA companion

SPEC/v4 freezes `future_ema_fits` at creation, restricted to non-teacher fits
in the replacement closure with no epoch commits or published result. Release
rechecks zero history while holding the original submission lock. There are15
such fits in the confirmed snapshot; teachers retain their original EMA05.
The version3 draft is not reusable as a v4 execution. The reader/probe itself
retains v2 and unchanged numerical source, so the explicit prior-v2 proof can
still be reused. The added training/readout helpers have separate5af66449 donor
pins in `ema_donors.json`; original reader donor records remain byte-identical.

EMA_POLICY/v1 fixes native floating-parameter averaging from position3,
half-life0.5 TRAIN draw epoch, fixed8192 balanced TRAIN BN recalibration on
copies, independent existing selection ordering and RAW primary. Decoder and
predictor parameters are not averaged or deployed. Native copies preserve live
buffers and CPU/CUDA RNG. Original losses, draws, LR/AdamW, RAW states, checkpoint
selection, teachers and old artifact schemas stay unchanged.

Recovery-owned EMA_EPOCH/v1 binds each original epoch reference/job and companion
metric. The full original restart gains a checksummed `future_ema` field binding
execution, policy, fit parents, latest EMA, selected native state and full history.
An old partial checkpoint without that field is refused. Native-only EMA_RESULT,
EMA_METRICS and EMA_REPORT/v1 publish atomically, before final original RAW RESULT
and retirement. Export retry can reuse an authenticated companion or reconstruct
it from epoch20 state without updates. Completion validates publisher binding,
payload hashes, full history/selection, RAW report identity and scientific scope.

Actual EMA_ACCEPTANCE/v1 inside each affected allocation validates copy/reload,
serialized next-update equality, training buffer/RNG isolation and the measured
complete-validation overhead plus CPU/GPU margin under the registered48h bound.
Existing numerical GPU qualification/startup and real-bank miniatures remain;
the new checks occur after input preparation and before new scientific epochs.
No scientific score threshold can reject a fit. EMA checkpoints/predictions and
epoch summaries add outputs but no durable particle cache or HOME recheck.

EMA_RESULTS/v1 leaves primary RAW results unchanged. It computes same-readout
recovery only with both EMA anchors; missing anchors stay unresolved. Secondary
comparisons with RAW anchors are explicitly labelled. Reports include class
R50/R30/passing counts at EMA's AUC-selected checkpoint, without reselection.
The original final report remains valid; a companion report is published under
the new recovery root.

The probe first completes authenticated full scalar population replay, then
compares both readers on all four previously stalled QCD files' authorized
TRAIN spans. It fills any remaining QCD/signal TRAIN/validation coverage from
other files. Roles are selected independently: no individual file must contain
both roles. Contiguous spans contain at most four authorized retained rows and
never cross into test, unused or reduced-out rows. Each span covers D000,
OFFLINE and U100, with TRAIN-only D000 reconstruction targets:21--30 cases.
Missing global family/role coverage or a missing required QCD TRAIN span fails
before any particle-source read/hash. READER_PARITY/v2 binds the authenticated
population and exact probe policy; each file/role group has all three views.
Native arrays, identities, mixed targets, validity, frames and aggregates must
match exactly; no model is updated. Source bytes are hashed before and after.

Default failure roots are M0HLT_s20_p03, U100_s20_p03, OFFLINE_s21_p03,
M0HLT_s22_p01 and U100_s22_p03. The November30 snapshot contains5 failed and67
downstream-cancelled science segments. Their union schedules72 replacement
segments plus a report, preserving20 completed science segments and setup.
Three newly inspected failures are input-worker timeouts; U100_s22_p03 passed
early GPU checks, then terminated with SIGSEGV during scalar identity replay. Its underlying
cause is unresolved. CPU replay acceptance and per-allocation startup gates
remain mandatory; passing this repair's local tests does not diagnose that
segmentation fault. Core dumps are disabled in the CLI; fatal traces remain.

The replacement Reader changes only construction of the physical ROOT source:
one native Uproot local file handle with threads disabled. Original bounded
basket-cache and numeric interpretation methods remain inherited from the
original source. No full-file particle arrays or durable particle cache is added.

The owned decoder preserves each accepted prefix and canonical accept order.
A timeout or explicitly listed transient I/O errno can restart only its owned
pool, at most twice. It replays the failed and outstanding unaccepted batches,
with source-checksum verification inside the monitored worker before each
replayed batch. No row is skipped, duplicated in published data, or reassigned.
Invalid data, nonfinite values, checksum mismatch, missing files and permission
failures are never retried. A pool that cannot be reaped within15s aborts the
allocation instead of attempting more work; OS/Slurm still owns process cleanup.

Scheduling uses exact immutable root jobs and the original DAG. Completed
afterok edges are replaced only by successful accounting plus authenticated
task/payload receipts with matching IDs. Terminal afterany edges are replaced
by terminal accounting. The plan retains these satisfied dependencies as
evidence, while active and new dependencies remain actual scheduler edges.
This avoids passing old completed IDs that Slurm rejects to new submissions.
Only failed
roots and their unfinished descendants are replaced; completed receipts and
unrelated active jobs remain. Active scientific descendants block recovery.
Only exact campaign-bound PENDING descendants may be cancelled, after a fresh
scontrol check and using `scancel --state=PENDING ID`. A started job is preserved.
The report is rebound to new replacement IDs and original unrelated IDs.
Every actual batch script is dry-reviewed before live actions. Writer locks,
intent-before-action and response/accepted journals reject duplicates and
uncertain submissions. No broad job-name cancellation is allowed.

Replacement submissions are appended in original accepted-journal format,
carrying `execution_recovery` and a checksummed `execution_spec`. Original worker
allocation guards still validate task/job/comment/resources and original WorkDir.
Each replacement also publishes EXECUTION_OVERRIDE/v1 binding the repair policy
and parity proof. Scientific epoch parents remain unchanged to allow exact
restoration of existing committed model/decoder/AdamW/RNG state; the accepted
job ID links every new epoch to the explicit technical override. No earlier
artifact is silently relabelled or rehashed.

The bootstrap probe uses4 CPUs/32,000MiB/4h; release uses1 CPU/4,000MiB/1h.
Replacement science retains4 GTX1080Ti/12 CPUs/96,000MiB/48h. This repair does
not reserve a second full scientific-output allowance or add automatic HOME
checks. Existing full-support GPU startup, per-allocation miniature and source/
payload checks remain active. Persistent filesystem failures can still abort
the bounded retries; a local test does not prove Hydra filesystem availability.
