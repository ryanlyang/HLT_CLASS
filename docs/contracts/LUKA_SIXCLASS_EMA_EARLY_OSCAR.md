# Manual CONCAT early-finalization recovery contracts

Authority: [active plan](../plans/LUKA_SIXCLASS_EMA_EARLY_OSCAR_PLAN.md).
Original science: [EMA ladder v1](LUKA_SIXCLASS_EMA_LADDER_OSCAR.md).
Implementation: `src/hlt_classification/luka_sixclass_ema_early_oscar/`.

New artifacts use `LUKA_SIXCLASS_EMA_EARLY_OSCAR_<KIND>/v1`, canonical content
hashes, parent hashes and the original development-validation/sealed-test flags.
Partial CONCAT reports are deliberately incompatible with the original
twenty-epoch training-report contract. Original source and artifacts stay intact.

| Kind | Meaning and required binding |
| --- | --- |
| SPEC | Exact pushed recovery source, parent spec file/hash, original six accepted job IDs, completed OFFLINE/M0HLT result references, frozen cut, unchanged recipe/population/runtime, four-task DAG and resource reservation. |
| CUT | All contiguous committed parent CONCAT checks at registration, fewer than40; exact receipt/state paths and hashes, accepted job, original cursor, independent RAW/EMA selections and tensor hashes. Later parent commits are preserved but excluded. |
| EARLY_TRAINING_REPORT | Frozen history, actual half-epoch duration, planned20 epochs, original selection policy, selected raw/EMA checks, zero finalization optimizer updates. Never relabeled as a completed20-epoch fit. |
| EXPORT_ACCEPTANCE | Installed-Weaver parity, maximum-support finite forward checks, measured export timing and memory, selected tensor identities, zero scientific optimizer updates. |
| CHECK_COMMIT | Recovery student state published before its canonical completion marker; bound task/job/spec/teachers and original absolute draw/update cursor. No new CONCAT checks permitted. |
| BANK | Same numerical target definition as original v1, but new campaign/report/checkpoint identity. Only selected EMA native tensors; eligible TRAIN rows, FP32 embeddings/unique-row normalization and BF16-forward T2 probabilities. |
| RESULT | Completion-last stage receipt; exact raw/EMA selections, metrics/predictions, report, checkpoint, view/startup evidence, outgoing EMA bank and accepted publishing job. |
| PLAN / SUBMISSION_INTENT / SUBMITTED | Complete dry review, exact sbatch arguments and resolved afterok dependencies. Missing acceptance receipt after intent is ambiguous and blocks automatic resubmission. |
| STOP_INTENT / HOLD_INTENT / CANCEL_INTENT / STOP_COMPLETE | Exact old IDs and cut; hold only pending descendants, record cancellation intents before issuing scancel, confirm terminal cancellation. A running/started descendant blocks the operation. |

New UE100/DE050/DE000 training reports retain the original
`LUKA_SIXCLASS_EMA_LADDER_OSCAR_TRAINING_REPORT/v1`: they really execute all40
checks/20 full epochs with the unchanged objective and schedule. Their spec,
teacher-result parents and enclosing recovery RESULT have new identities.
The reused view/metric/startup artifacts similarly retain their original
numerical semantics with recovery parent bindings. This does not make the
early CONCAT teacher interchangeable with a full-duration parent teacher.

Selection uses in-range macro AUC, then lower CE, then macro log R50, then
earliest update. RAW and EMA select independently. Recovery uses RAW M0HLT
and OFFLINE for RAW results and EMA M0HLT and OFFLINE for EMA results, with
matching validation populations. No test access or checkpoint reselection.

Authentication before cancelling includes anchor checkpoints, predictions and
EMA bank payloads, selected CONCAT state hashes and the frozen prefix. On the
GPU, reload summaries for both in-range and combined validation must match
saved selected checks exactly before publication. Reuse validates hashes,
lineage, ordered target identities and readout semantics; path existence is
never acceptance. Negative/poor metrics do not trigger stopping or rejection.

Retry preserves failed attempts. CONCAT retries reload the same frozen states
and perform no training. Student retries restore original absolute counters,
optimizer/RNG/draw state and independently selected raw/EMA weights. Completed
student fits can retry export without further optimizer updates. Storage
credit counts only committed recovery payloads, never abandoned attempts or
parent files. No persistent particle cache or duplicate raw dataset is created.
