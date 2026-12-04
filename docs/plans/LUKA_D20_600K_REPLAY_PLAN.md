# Controlled 600k D20 replay and mechanism study

Authority: the user's2026-12-04 request for a larger, understandable replay
study after the seed10-only RAW gain. Existing Hydra jobs/files remain intact.
This plan defines a new owned experiment, not a resume or rewrite of old fits.

Preserve the old600k/150k population21175a03...,600<=pT<2600GeV,120-cell
replacement sampler,600000 draws/epoch, global128 including final64,20epochs,
four GTX1080Ti/FP32/SyncBN, original from-scratch native/predictor/decoder graph,
original optimizer and RNG formulas. No graph recomputation, clipping or
accumulation. Core peak LR3e-4/floor1.5e-5/warmup2/cosine20 explicitly restores
the original recipe despite the later general preference for lower LR.

Freeze both original U100_s10/U100_s11 EMA05 standardized TRAIN banks. Do not
retrain teachers, refit their standardization or use validation/test targets.
Reuse original canonical starts for seeds10/11, verifying native/predictor/
decoder components. Only these two student seeds are used. Each always uses
its own U100 teacher bank; no crossed banks or newly trained teachers.

The26 fits are13 configurations/executions at each original seed:

| Group | Fits per seed | Purpose |
| --- | ---: | --- |
| Original D20 encoder ON/OFF | 2 | Literal replay and causal reconstruction control |
| Exact second execution of that ON/OFF pair | 2 | Execution repeatability at fixed RNG seeds |
| Embedding0 encoder ON/OFF | 2 | Reconstruction without embedding supervision |
| Embedding2.5 encoder ON/OFF | 2 | Reduced embedding competition |
| Peak LR1e-4 encoder ON/OFF | 2 | Optimization stability at otherwise original settings |
| Earlier encoder reconstruction ON | 1 | Delay0/cosine ramp3, prepared decoder unchanged |
| Stronger encoder reconstruction ON | 1 | Encoder max1.0, decoder coefficient remains.3 |
| Shuffled TRAIN reconstruction targets ON | 1 | Aligned information versus auxiliary regularization |

ON uses original D20 decoder coefficient.3 from the first update. Unless
explicitly varied, encoder delay3/cosine ramp6/max.3 is unchanged. OFF retains
the complete decoder, loss/backward/optimizer and RNG isolation; only decoder
VJPs into the native encoder are multiplied by zero. Do not substitute a
decoder-free W5 model for this control. Repeat index never changes model,
dropout, decoder or sampler seeds.

Embedding0 forbids teacher target access and predictor gradients; native/token
capture remains active for reconstruction. Lower LR scales the original draw-
clock schedule by one third. Earlier and stronger configurations each change
the named encoder schedule parameter only; original ON/OFF controls remain the
reference. They do not alter decoder preparation strength.

The negative control uses one frozen deterministic no-self-pair permutation
of selected TRAIN targets within each of the120 class/pT cells. It preserves
all target rows, support, TRAIN normalization and conditional target population;
only per-jet correspondence changes. Target identity/permutation is recorded,
never supplied to the deployable model. No validation/test target permutation,
new statistics or target-derived deployed input is authorized.
This retains class/pT-conditioned offline information. Similar gains after
shuffling would show that per-jet correspondence is unnecessary, not that
offline structure contains no useful information.

All fits preserve RAW,RAW_BN,EMA05,EMA10 with independent AUC selection and
copied TRAIN-BN recalibration. The replay study predeclares RAW as its main
causal comparison because the motivating historical signal was RAW; this
does not redefine the original campaign's EMA05 primary. Record every epoch,
fixed late epochs16..20, selection rule and selected class R50/R30. Never select
the best readout/seed/teacher after seeing results as a primary claim.

Keep exact draw-order, model-component, optimizer-moment and rank-RNG hashes
at every committed epoch and the first update. Repeated trajectories report
first divergence; numerical differences are observations, never scientific
failures. ON/OFF equality before the first nonzero encoder coefficient is a
technical local/remote acceptance test, not a metric-quality requirement.
Original replay comparisons use old full curves and saved predictions only;
no old model inference or final-test evaluation is introduced.

Report paired ON-minus-OFF AUC and class R50 at each stream's AUC-selected
checkpoint; also same-epoch curves and fixed late summaries. Separate repeated
executions, student seeds and explicit interventions. Repeated executions are not additional initialization seeds. Same-seed and
same-readout historical OFFLINE/M0HLT anchors may be displayed explicitly; no
new baseline is inferred from another seed or readout. AUC/class tradeoffs and negative effects remain rows.
Because teacher banks stay fixed per seed, remaining between-seed differences
include the original teacher realization as well as student initialization.
Within-seed intervention comparisons remain paired; this study does not
separate student initialization from teacher-bank quality by crossing banks.

Own source/spec/storage/submission/worker/report namespace. Preserve old source,
population, teacher banks, starts, results, active jobs and writer locks. All
parent access is authenticated and read-only. No persistent particle cache;
allocation RAM scratch is removed with exact own-path/ownership checks. One
uninterrupted20-epoch job per fit. Teacher-independent fits have no serial
edges after a bounded real four-GPU acceptance stage. Actual script dry runs,
measured resource admission and real-input miniatures precede full release.
Poor AUC/rejection/gradient quality never blocks release or discards a row.
All final-test capabilities remain sealed. No remote readiness is inferred
from local single-GPU tests.

Retain full state at epochs3/7/9/20 for the original ON/OFF cells and their
repeats,32 milestone files in total. Other cells retain compact state hashes,
selected native checkpoints and reports. The initialized316-support inventory
measures142007988 bytes per conservative restart,8573696 native bytes and a
17GiB output allowance plus2GiB initial spare (19GiB initial admission). It
accounts for all26 jobs staging checkpoints concurrently. No automatic HOME
recheck or runtime output cap is introduced. Parent banks/scalar population
are reused read-only; no duplicate full dataset or persistent particle cache.
