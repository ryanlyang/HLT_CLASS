# Manual EMA student completion contracts

The active [plan](../plans/LUKA_SIXCLASS_EMA_MANUAL_OSCAR_PLAN.md) authorizes
operator-selected training endpoints for UE100, DE050 and DE000. This additive
namespace is `LUKA_SIXCLASS_EMA_MANUAL_OSCAR_* /v1`. Original ladder and early
CONCAT v1 artifacts retain their original meanings.

- `SPEC`: immutable early-recovery parent reference, exact source/runtime,
  population, recipe, resources, unchanged upstream finalizer and three pending
  student job bindings. The parent's commit is
  `ac354a14189541c9eaa6d368e3a064444c57c8a4`.
- `FINISH_REQUEST`: campaign, stage, accepted requesting job, last committed
  check and its content hash, policy, and operator reason. It is immutable.
  Request and checkpoint publication share a per-stage lock. The endpoint is
  exactly `after_check + 1`; no performance threshold is evaluated.
- `TRAINING_END`: stage, actual check count/cursor, boundary receipt hash,
  boundary publishing job, policy, request and reason. Reasons are
  `operator_request` or `budget_complete`. The latter requires all 40 checks.
  The endpoint is written before selection/export; committed checkpoint state
  permits recovery from an interruption between checkpoint and endpoint writes.
- `TRAINING_REPORT`: complete committed history through that endpoint, actual
  duration, planned 20 epochs, independently selected RAW/EMA checks and tensor
  hashes, and the embedded endpoint. Partial reports cannot pass the original
  full-duration report validator. Finalization has zero scientific updates.
- `CHECK_COMMIT`, `FIT_BINDING`, `RESULT`, `BANK`: separate manual identities;
  checkpoint, population, accepted attempt, dependency receipt and report hashes
  are validated before reuse. Published target banks use selected EMA native
  weights, unique-TRAIN FP32 embedding normalization and BF16 T=2 probabilities.
  OFFLINE/M0HLT banks retain original identities; CONCAT retains early-recovery
  identity. Deployed DE000 remains HLT-only.
- `STOP_INTENT`, `HOLD_INTENT`, `CANCEL_INTENT`, `STOP_COMPLETE`: upgrade of
  only the three pending students. The finalizer is never held/cancelled.
  Fresh job name/workdir/comment/account/partition/QOS bindings and absence of
  any descendant run, check or result are required. All three cancellation
  intents precede the first cancellation, allowing Slurm's automatic dependency
  cancellation to be reconciled. A running student stops the upgrade.
- `PLAN`, `SUBMISSION_INTENT`, `SUBMITTED`: full dry review before mutation;
  durable exact commands and job IDs. Ambiguous submission is not retried.
  New UE100 uses `afterok` on the preserved finalizer unless its successful
  publication and terminal `0:0` have already been authenticated. New DE050 and
  DE000 depend on their new predecessor.

Every artifact carries the canonical content hash and the original development
validation flags. Final test remains sealed. A manual finish request never
calls a scheduler mutation. A successful worker exits only after selected
predictions/metrics and outgoing teacher targets are published.

Numerical training, sampler, EMA, schedules, validation, architecture and
acceptance probes are imported from frozen original modules. The worker uses
a callback exception only after the endpoint is durable, then reloads selected
states from authenticated checks. A retry with an endpoint performs no more
scientific training. Startup acceptance still conservatively budgets the
unused portion of the original schedule, even for an export-only retry.

See [runbook](../LUKA_SIXCLASS_EMA_MANUAL_OSCAR_RUNBOOK.md) for commands.
