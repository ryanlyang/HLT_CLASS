# Run 2 T02 ECC execution continuation, version 1

This is an execution-only addendum to the active
[Run2 T02 plan](../plans/RUN2_T02_GRAPH_TEACHER_OSCAR_PLAN.md). Scientific
meaning, the original SPEC and qualification, teacher/bank identities,
HLT views, sampling, objectives, initialization, RAW/EMA selection and
training workers remain unchanged. Full test remains sealed.

The authorized original campaign is source
`4e435357d161151d8706f59a8c6c4ff5c36ec9fd`, SPEC
`cd883901d6bdde841ab8d4c355e0d4d4536ab480d5caf83a94fb484b73804864`.
Its W5 job 11389546 reported an uncorrectable ECC error on gpu3003 in the
CUDA health probe, before a started marker, data loading or training.
T02 11389543, bank 11389544 and W1 11389545 completed. The journal must
authenticate those exact bindings and all original jobs must be terminal.

New records use `RUN2_T02_ECC_RECOVERY_*/v1`, schema 1, canonical content
hashes, immutable publication and parent hashes. SPEC binds the original
SPEC, tree cache, graph bank, completed T02/W1 FITs, original ledger,
failure log payload, original pushed source and new execution source.
All old Python/shell payloads in the original source inventory must match
the new checkout exactly. Existing scientific-source fingerprints also
match. Added files implement only the continuation protocol. The original
qualification validator runs in its original clean pushed checkout before
registration and dry review. No modified scientific worker inherits old
qualification merely because its paths exist.

The only resource change is adding gpu3003 to the existing gpu3105 node
exclusion. Reuse the original per-fit GPU type, CPU count, memory and
qualified walltimes. Submit W5, W10, W20, W50 and report in order, each
whole fit in one job. Never submit source preparation, seal, T02, bank or
W1 again. A completed remaining fit may be authenticated and skipped by
the existing trainer on a later retry. Committed incomplete epochs restore
the original optimizer/trimmer/EMA state. Orphan or corrupt artifacts stop
recovery rather than being deleted or overwritten.

New execution journals live in a separate source-bound recovery root.
Remaining scientific outputs retain their original locations and original
scientific parents. The continuation COMPLETION binds new job/attempt,
original SPEC, new recovery SPEC and the resulting scientific FIT/report.
This explicitly records the second execution source without falsifying
the original campaign's source or journals. T02, bank and W1 remain
read-only, including their reports, checkpoints and predictions.

REVIEW binds exact commands, linear dependencies, quota budget and attempt.
REQUEST precedes sbatch; JOB confirms its exact ID; LEDGER closes a complete
submission. Ambiguous partial submission must be reconciled. Retrying
requires all previous exact-bound jobs terminal. No automatic cancellations
or messages to cluster administrators are performed.
