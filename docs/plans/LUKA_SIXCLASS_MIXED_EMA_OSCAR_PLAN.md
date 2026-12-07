# One DE000 fit with new EMA and historical RAW teachers

Authorized 2026-12-07. The user confirmed replacing the pending EMA student
ladder with one fresh DE000 fit to obtain results sooner. This additive plan
supersedes only the three-fresh-student requirement of the manual EMA plan.
Existing source, scientific results and the running CONCAT finalizer remain
unchanged. Queue tooling is implemented locally; remote execution is separate.

## Teacher and anchor policy

| Role | Immutable source | Readout |
|---|---|---|
| OFFLINE embedding/logit/contrastive target | Completed original EMA ladder | Selected EMA |
| CONCAT embedding/logit target | Early finalizer job 10233735 | Selected EMA |
| UE100 embedding/logit target | Uncapped WIDE-B256 job 9636338, epoch 7 | Selected RAW |
| DE050 embedding/logit target | Uncapped WIDE-B256 job 9636339, epoch 7 | Selected RAW |
| M0HLT/OFFLINE recovery anchors | Completed original EMA ladder | RAW for RAW; EMA for EMA |

Historical teachers come from
`luka_sixclass_wide_long_b94cb3d2_r1`, commit
`b94cb3d23c4fee6c05dbf6d1401d44474366e119`, not the capped campaign.
The manual-upgrade parent is commit
`a033d715df31d9d58c98f60b6656a1526509ea33`. Its accepted job journal binds
10235559/10235560/10235561 in the user-provided snapshot. These IDs are freshly
checked against live scheduler identity and state before replacement.

This is explicitly a mixture of RAW and EMA teachers. The old rungs were
trained against their original teachers; they are not represented as having
been retrained with the new EMA OFFLINE/CONCAT. Each frozen teacher retains
its own source, checkpoint, report, bank contract and normalization. No teacher
checkpoint initializes the new student. M0HLT is not a DE000 target.

## Unchanged numerical fit

Use the identical new Run 2 six-class population and uncapped equal class/pT
sampling at 200 <= offline pT < 2600 GeV. All 2,488,148 eligible TRAIN jets
remain available; draw 2,488,148 times per full epoch with replacement. Batch
256 gives 9,720 updates, including the last 84-row batch. Train for at most
20 full epochs, peak LR 1e-4, two full epochs warmup, cosine to 5e-6. Preserve
sampler/model seeds, feature construction, architecture and precision.

The HLT-only main head uses CE coefficient 1. Four independent auxiliary
embedding heads have total Smooth-L1 coefficient 10 (2.5 per teacher); four
auxiliary logit heads have total KL coefficient 1 (0.25 each, T=2 with T^2).
OFFLINE contrastive matching remains 0.3 with the existing three-epoch ramp,
keys derived only from the new selected-EMA OFFLINE embedding bank. There is
no main-head KD or subclass loss. Keep every teacher's unique-TRAIN
standardization rather than fitting normalization on resampled draws.

Keep native EMA decay 0.999 and the existing buffer policy. Validate RAW/EMA
twice per epoch (40 checks), independently select by in-range macro AUC and
existing ties, retain matching-readout anchors. Validate on 497,954 natural
in-range and 68,078 outside-range jets; full metrics pool 566,032 jets. No
outside/full diagnostic reselection. Final test remains sealed.

Keep manual finish at the next committed half-epoch boundary, no automatic
patience, durable endpoint before publication, and no more scientific updates
after that endpoint on retry. Selected RAW and EMA validation must reproduce
saved metrics. DE000 has no outgoing teacher bank. Its original absolute LR
and EMA clocks are not compressed by an early finish.

## Execution and acceptance

Register a separate immutable campaign and one `train_DE000` job. Authenticate
the old RAW target files, checksums, original metadata lineage and exact TRAIN
identity/label order before any queue mutation. Preserve original bank formats;
the new spec records the readout of each teacher. Validate the same joins again
inside the allocation. Missing or corrupt targets fail closed, before replacing
pending work. Never silently substitute a capped teacher or regenerate targets.

Review the new job with Slurm test-only, then hold/cancel only the three
pending, unstarted manual-upgrade students. Refuse any started student or
existing descendant output. Preserve finalizer 10233735. DE000 depends on its
successful exit; if it already completed, authenticate its publication and
terminal 0:0 instead. An exclusive parent claim prevents two recovery roots.
Intent-before-submit journals prevent duplicate ambiguous submissions.

One L40S, 6 CPUs, 192000 MiB, 48 hours; reserve 6 GiB additional HOME for one set of
40 continuation states, selected RAW/EMA predictions/reports and margin. Reuse
all teacher banks without copying them. Dataset remains on scratch; resident
HLT inputs are rebuilt in RAM inside the job. No persistent particle cache.

The inherited Oscar acceptance policy applies: focused tests, real installed-
Weaver CUDA and synthetic production-worker miniatures locally, then actual
allocation parity/full-support memory/objective/timing checks before science.
This is the same explicit Oscar alternative to the generic Tigris miniature
used by the parent plan. Scientific underperformance never fails acceptance.

The donor numerical loop is unchanged. Its technical startup and metric
records retain their schema; the new spec/report explicitly bind the mixed
supervision recipe. No original all-EMA scientific report is published for
this follow-up.
