# RUN2_T02 artifacts, version 1

Authority: `docs/plans/RUN2_T02_GRAPH_TEACHER_OSCAR_PLAN.md`.
All metadata have `contract=RUN2_T02_<KIND>/v1`, schema version 1, canonical
SHA256 `content_hash`, explicit parent hashes, and immutable publication.
Files use byte count and SHA256. Identity is the original Run2 S64 jet key;
labels are int64, class order QCD, X_bb, X_cc, X_ss, X_qq, X_gg.

SPEC binds source checkout/tree/file hashes, runtime, the authenticated old
SPEC/POPULATION/FITs, original and whole-recovery execution evidence,
membership, policy, recipe, mode, root/cache and optional qualification.
Only train/validation roles are legal in this package. Source and parent
replay precede worker operations. Observers and role/source indices never
enter either network.

Registration and each dry review authenticate the complete historical
checkpoint chains and original/continuation source and job evidence. Workers
recheck the sealed metadata identities and scientific implementation, then
hash each consumed ROOT, membership, HLT shard, target bank or prediction
payload immediately before use. They do not repeatedly hash unused old
optimizer snapshots. A metadata receipt alone never authenticates a consumed
payload.

The reused Run2 FIT/EPOCH and WHOLE_RECOVERY_CONTINUATION artifacts store
`job` as the original `SLURM_JOB_ID` string. Validate it against the exact
submission journal job; validate the attempt separately from that journal.
New T02 worker records use `{id, attempt}`. These formats belong to different
artifact contracts and must not be interchanged or rewritten in old files.

TREE_SHARD binds source SHA256, raw interval, role, selected identities and
labels, FP64 nodes [N,149,5], int16 children [N,149,2] (leaf/padding=-1),
int64 counts [N]. Rows are canonical source SHA then raw entry. TREE_CACHE
binds all shards, canonical row order, TRAIN-only node moments and resource
evidence. Normalized padded nodes may be nonzero; counts define validity.
ONE-LEAF count=0 is valid; zero PF leaves is invalid.

BANK binds selected RAW teacher FIT/checkpoint and TREE_CACHE. Payloads:
identities S64[N], labels int64[N], logits FP32[N,6], targets FP32[N,128],
mean/scale FP64[128]. Moments combine canonical FP64 chunks using the
population variance with standard-deviation floor 0.001. Unlike the donor's
dense reduction, floating point reduction grouping is explicitly versioned
here; tiny roundoff differences are allowed in parity fixtures, no per-shard
normalization is allowed. All TRAIN identities appear exactly once.

EPOCH is a contiguous parent chain, containing task/epoch/job, complete
optimizer/model/trimmer/EMA checkpoint, unchanged sampling evidence,
RAW/EMA metrics, timings and loss/gradient diagnostics. FIT authenticates
all epochs, selection, selected checkpoints and predictions; native exports
omit all teacher/auxiliary projections and replay exactly. Graph teacher
export retains its graph network. Restart seeds each new epoch as in Run2;
optimizer/BN, nonpersistent trim counters and EMA are restored.

BENCHMARK is technical CPU evidence only. MINIATURE binds exact current
source, parent/caches, all six FITs, frozen bank and independent restart
proof. QUALIFICATION binds benchmark and genuine Oscar miniature with
resource projections/headroom; no scientific quality thresholds. REVIEW,
REQUEST, JOB, LEDGER and COMPLETION bind exact commands/attempts/job IDs.
No timestamp is a scientific key; ambiguous partial submission stops for
reconciliation instead of resubmitting blindly.
