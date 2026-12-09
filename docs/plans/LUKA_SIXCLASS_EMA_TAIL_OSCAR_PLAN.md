# Complete the uncapped EMA ladder on Oscar

Authorized 2026-12-08: reuse the completed EMA-ladder OFFLINE/M0HLT and
early-finalized CONCAT; train fresh UE100 -> DE050 -> DE000. This is an
additive continuation, not an upgrade of pending jobs. Preserve the mixed
EMA/RAW DE000 (10243899), the cancelled earlier tails and all parent artifacts.
Do not retrain anchors or CONCAT, and do not initialize students from old rungs.

The parent is the immutable early-CONCAT campaign at
`ac354a14189541c9eaa6d368e3a064444c57c8a4`. All three reused stages must have
authenticated completed publications, selected EMA states and TRAIN banks.
No historical RAW UE100/DE050 targets are accepted. Parent scheduler records
need not remain available: authenticated publication/job journals establish
provenance; the new jobs have no dependencies on old scheduler IDs.

## Unchanged science

Retain the [original EMA ladder](LUKA_SIXCLASS_EMA_LADDER_OSCAR_PLAN.md):
new Run 2 dataset, QCD plus five hadronic classes, uncapped TRAIN
200 <= offline pT < 2600 GeV, 2,488,148 replacement draws per full epoch,
equal class/100-GeV-bin sampling, batch 256, LR 1e-4, two-epoch warmup and cosine
decay to 5e-6, maximum 20 full epochs. Validate RAW/EMA every half epoch.

| Fresh stage | Frozen selected-EMA auxiliary teachers |
| --- | --- |
| UE100 | OFFLINE, CONCAT, M0HLT |
| DE050 | OFFLINE, CONCAT, new UE100, M0HLT |
| DE000 | OFFLINE, CONCAT, new UE100, new DE050 |

This preserves the original registered campaign's M0HLT auxiliary teachers
for UE100 and DE050. Separate manuscript revisions describing other teacher
graphs do not redefine this execution or its frozen parent artifacts.

The deployed main classifier receives true-label CE only. Separate embedding
Smooth-L1 heads have total coefficient 10, separate T=2 KL heads total 1, each
divided by the registered teacher count. DE000 adds pure-OFFLINE contrastive
matching 0.3 with the existing ramp and negative policy. No subclass objective.
Outgoing embeddings and softened logits use the same selected native EMA
checkpoint; normalization is fitted on unique eligible TRAIN rows. Keep
EMA 0.999, floating/integer-buffer policy and no BN recalibration.

Independent RAW/EMA checkpoint selection uses in-range macro AUC and existing
ties. Matching-readout M0HLT/OFFLINE remain recovery anchors. In-range,
outside-range and pooled full metrics keep identical original membership;
final-test inference stays sealed. Historical linear recovery is explicitly
labelled and is not silently replaced by the separate manuscript convention.

Retain [manual finish controls](LUKA_SIXCLASS_EMA_MANUAL_OSCAR_PLAN.md): an
operator request takes effect at the next committed half-epoch boundary;
publish both selections and outgoing EMA banks before successful exit releases
the next afterok job. No automatic patience or performance gate. Durable
endpoints survive retry without additional scientific updates. Default 20-epoch
learning-rate/EMA clocks are never compressed by early completion.

## Execution and acceptance

New namespace/root and three jobs only: train_UE100, train_DE050, train_DE000.
Do not hold, cancel, requeue or claim ownership of any parent or mixed job.
The first stage has no scheduler dependency; subsequent stages depend on their
new predecessor. Intent-before-submit journals and a per-root lock prevent
duplicates and reject ambiguous submissions. Retry requires all previous own
jobs terminal, authenticates saved continuation state, and reuses only successful
published stages. Normal re-entry preserves running/pending own jobs.

One L40S, 6 CPUs, 192000 MiB, 48 hours per stage. Reserve 16 GiB additional HOME for the
three fits and two new EMA banks; reuse parent banks without copying. Dataset
stays on scratch; particle inputs are rebuilt in allocation RAM. No persistent
particle cache. Exact pushed source, runtime/backend, population, upstream bank
payloads and all three Slurm test-only requests precede submission.

The original Oscar-specific acceptance policy applies: focused tests and real
installed-Weaver synthetic CPU/CUDA production-worker miniatures locally, then
full-data parity, memory, support and timing acceptance inside each allocation.
This inherits the explicit Oscar alternative to generic Tigris acceptance.
Queue readiness is not evidence of remote execution or scientific improvement.
