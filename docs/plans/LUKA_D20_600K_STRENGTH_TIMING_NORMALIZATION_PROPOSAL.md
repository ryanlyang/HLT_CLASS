# D20 600k follow-up: reconstruction strength, timing and normalization

Status: implemented with local validation, 2026-12-06, under the separate
[follow-up v1 contract](../contracts/LUKA_D20_600K_FOLLOWUP.md) and
[Hydra runbook](../LUKA_D20_600K_FOLLOWUP_RUNBOOK.md). No science jobs have
been submitted. Local checks and remaining remote acceptance are recorded in
[validation](../LUKA_D20_600K_FOLLOWUP_VALIDATION.md). Additional calibration
variants remain provisional. The registered design includes strength/timing sweeps,
two checkpoint-mixing evaluation jobs, delayed EMA companion streams and a
focused solution block that changes encoder-update magnitude/direction,
encoder learning rate and decoder preparation.

The implemented [26-fit replay plan](LUKA_D20_600K_REPLAY_PLAN.md), its
[v1 contract](../contracts/LUKA_D20_600K_REPLAY.md) and every existing immutable
execution remain unchanged. This proposal must receive its own execution
namespace and frozen specification; the new implementation provides both
without modifying an existing execution.

## 1. Motivation and evidence

The current replay is
`/cs/home/rlyang/hlt_u100_pairs/runs/d20_replay600k_c4889444_r1`, implemented at
`c488944490fbd169e2d8b000745553e9655f0e8a`. It reuses original canonical
untrained starts and frozen same-seed U100 EMA05 TRAIN banks from
`balanced_reco_600k_dc5920f0_r1`; original source is
`dc5920f0ed95beeb288816276beb36c485332561`.

The user supplied completed-result output for jobs 297958 (B5_ON seed 10),
297960 (B5_OFF seed 10) and 297961 (E0_ON seed 10). The RAW/EMA05 report's
attachment SHA-256 is
`11db12b083af52f6ef40bb9cf5626d40a5c49e227d1e57988fe6bd13f742bd55`.
These are user-supplied saved-metadata observations, not a new remote payload
audit by this agent.

| Seed-10 result | RAW best AUC | Selected epoch | EMA05 best AUC | Selected epoch |
| --- | ---: | ---: | ---: | ---: |
| B5_ON: original D20 | 0.89355746 | 9 | 0.89267219 | 4 |
| B5_OFF: encoder reconstruction disabled | 0.88751194 | 3 | 0.89114360 | 5 |
| E0_ON: zero embedding, reconstruction enabled | 0.88367065 | 4 | 0.88782711 | 5 |

RAW B5_ON improves on paired B5_OFF by 0.00604552 AUC; its historical
same-seed/readout M0HLT-to-OFFLINE gap comparison is 72.70%, versus 23.45%
for OFF. EMA05 improves AUC by 0.00152859, but its AUC-selected R50 values
are lower than OFF in all five signal classes. AUC and rejection must remain
separate outcomes.

The ON/OFF RAW curves agree through epoch 3, separate when the encoder
reconstruction coefficient becomes nonzero, dip around epochs 5--7 and show
a sustained ON advantage during epochs 8--20. B5_ON reproduces the original
seed-10 RAW curve to the displayed precision. That supports a repeatable
conditional effect; it does not establish generalization across seeds,
teachers, datasets or readouts.

## 2. Common scientific settings

Keep the original 600k regime so the new interventions answer the observed
seed-10/11 question:

- Dataset: `luka_qcdrun2com_higgs2p_sb_v1`; original selected 600,000 TRAIN
  and 150,000 natural in-range validation jets, `600 <= pT < 2600 GeV`.
- Population hash:
  `21175a03adc3d847e62d84a447b04525fc813207685a37d0b0dcb630acafd1f1`.
- Equal sampling over the original 120 class/pT cells, with replacement;
  600,000 draws per epoch, global batch 128 and 20 epochs.
- Core peak LR `3e-4`, original warmup/cosine schedule, optimizer, FP32,
  SyncBatchNorm and four GTX 1080 Ti GPUs. This is an explicit historical
  replay exception to the general future-run preference for LR `1e-4`/B256.
  The existing LR1 paired runs separately test LR `1e-4`. Block D's ELR33
  pair explicitly overrides only the encoder LR after warmup; its other
  parameter groups retain the original schedule.
- Seeds 10 and 11 only, each with its own original teacher bank and canonical
  native/predictor/decoder initialization. No teacher crossing or retraining.
- Frozen TRAIN reconstruction normalization:
  `c06fa2b1d349e0a8615d0ef14132975bd6f1b543a46d3df3ebe2c455da9ffc59`.
- Main CE weight 1, embedding weight 5, no main-head logit KD; offline targets
  remain training-only. Deployable inference consumes HLT inputs only.
- Decoder training coefficient stays **0.3 from the first update**, including
  encoder-OFF periods. Change the encoder reconstruction multiplier only.
- Preserve RAW as primary and RAW_BN/EMA05/EMA10 as separate companion streams.
  Preserve all original records and keep final-test inference sealed.

Within each seed, pair initialization, teacher, draw order, dropout streams,
input views and numerical implementation. Across-seed differences still
combine student initialization, sampling/dropout and teacher realization.
Repeated execution is not an additional scientific seed.

## 3. Block A: reconstruction-strength sweep

Question: is the original encoder reconstruction strength poorly matched
across seeds, and is there a useful range rather than a single favorable value?

Let `t` denote continuous draw-epoch position. Define
`C(u) = (1 - cos(pi * clamp(u, 0, 1))) / 2`.
Use `w_encoder(t) = lambda * C((t - 3) / 6)` throughout this block.
The decoder coefficient remains 0.3 independently of `lambda`.

| Encoder maximum lambda | Seed 10 | Seed 11 | Work required |
| ---: | --- | --- | --- |
| 0 | B5_OFF | B5_OFF | Read existing registered controls |
| 0.03 | W003 | W003 | Two new fits |
| 0.10 | W010 | W010 | Two new fits |
| 0.30 | B5_ON | B5_ON | Read existing original D20 fits |
| 1.00 | STRONG_ON | STRONG_ON | Read existing registered stronger fits |

**Four additional whole-fit jobs**, giving ten distinct seed/strength cells
when combined with the six existing cells. Existing repeats remain execution
checks and do not increase that count.

Report each strength's ON-minus-same-seed B5_OFF effects, full curves and late
window, plus the curve of performance against lambda for each seed. Seek a
region with useful effects in both seeds; report narrow or opposite responses
explicitly. A sweep alone cannot identify gradient conflict or distinguish
student-seed effects from teacher-bank effects.

Add bounded TRAIN-only probes at declared milestones to measure CE, embedding
and reconstruction encoder gradients, per-group norms/cosines and the change
to an actual cloned-state AdamW step. Preserve optimizer moments and rank RNG
before every alternative. Scalar weighted losses are not gradient measurements.
The [existing encoder probe](LUKA_D20_ENCODER_UPDATES_HYDRA_PLAN.md) targets the
full-population campaign; using the 600k milestone states requires a separate
adaptation and population/batch/teacher binding, not a silent substitution.

## 4. Block B: timing and persistence of the reconstruction effect

Question: when is the encoder reconstruction update useful, and does the
benefit need continuing reconstruction after a favorable representation forms?

The current campaign already contains B5_ON/OFF, EARLY_ON, SHUFFLE_ON and LR1
ON/OFF at both seeds. Keep those results as separate existing comparisons.
EARLY changes both delay and ramp; it is not a pure onset-only comparison.

Add the following five schedules at **each of seeds 10 and 11**. All retain
embedding 5, original LR/batch, exact target pairing, decoder training at 0.3
and the full 20-epoch horizon. Define the original schedule
`b(t) = 0.3 * C((t - 3) / 6)`.

| Proposed cell | Encoder schedule | Main question |
| --- | --- | --- |
| STOP9 | `b(t)` through `t=9`, then zero | Does the benefit persist when encoder reconstruction stops after epoch 9? |
| FADE9_15 | `b(t) * (1 - C((t - 9) / 6))` | Does gradual withdrawal preserve performance better than an abrupt stop? |
| DELAY6 | `0.3 * C((t - 6) / 6)` | Does starting at epoch 6 avoid the original early disturbance? |
| DELAY9 | `0.3 * C((t - 9) / 6)` | Can reconstruction improve the later trajectory after extended embedding training? |
| SLOW12 | `0.3 * C((t - 3) / 12)` | Does a gentler turn-on from the same epoch 3 reduce the dip while preserving a useful advantage? |

**Ten additional whole-fit jobs.** These tests are exploratory: choosing
epoch 9 was motivated by the observed seed-10 curve. Keeping the same schedules
for seed 11 tests whether that choice transfers. They do not create a fresh
independent confirmation sample.

Compare STOP9/FADE9_15 with the unchanged B5_ON trajectory after epoch 9, and
DELAY6/DELAY9 with B5_OFF and original B5_ON at the same epochs. Inspect R50,
CE, embedding loss, reconstruction loss and actual encoder update effects.
Stopping encoder gradients must not stop decoder training, change shared RNG
or reset AdamW/EMA state. Preserve all averages across schedule transitions.

Interpretation limits:

- Persistence after STOP9 supports an enduring benefit from earlier training.
  Loss of that benefit supports a role for continued reconstruction under this
  schedule. Neither observation alone identifies which learned features matter.
- DELAY6/DELAY9 alter onset, total reconstruction exposure, decoder maturity
  at onset and the LR phase when it acts. Report those together; do not label
  differences a pure timing effect at equal integrated update strength.
- SLOW12 keeps onset at 3 and final maximum at 0.3, reaching that maximum at
  epoch 15 instead of 9. It also reduces integrated coefficient exposure over
  20 epochs. Compare against both B5_ON and the weight sweep, and record actual
  encoder gradient/update effects; smoother dynamics alone do not establish
  that ramp shape, rather than lower exposure, caused a gain.
- If SHUFFLE keeps the benefit, exact per-jet pairing may be unnecessary in
  that setting. Its class/pT-conditioned targets still carry offline information.
- A higher peak accompanied by worse late behavior or class rejection is a
  tradeoff, not an unqualified improvement.

Default implementation should train each new cell from the canonical start
in one uninterrupted allocation. Exact checkpoint-prefix reuse could save
work, but would need explicit model/decoder/AdamW/averages/RNG/draw-clock
lineage and authenticated prefix history in a new spec. It is not the default
and must never overwrite or resume the old fit in place.

## 5. Block C: focused EMA diagnostics and remaining normalization choices

### C0. Inspect existing metadata first

No new training or inference is needed to compare saved RAW, RAW_BN, EMA05
and EMA10 at the same epochs, initially 3, 4, 6, 7, 9, 12 and 20.

- RAW versus RAW_BN holds native parameters fixed and changes the inference
  BatchNorm statistics using the existing fixed balanced TRAIN calibration.
- RAW_BN versus EMA05/EMA10 uses the same calibration procedure with different
  native parameter states. It does not rule out every interaction between an
  averaged state and calibration quality.
- Use same-epoch AUC/class R50 for mechanism checks. Separately report each
  stream's predeclared independently AUC-selected checkpoint. Do not compare
  different selected epochs and call that an isolated normalization effect.

The current calibration uses 8,192 fixed balanced TRAIN draws, global batch
128, dropout disabled and copies of native states. Evaluation must not change
live training weights, buffers, RNG, averages or selection.

### C1. Checkpoint-mixing evaluation: two proposed GPU jobs

Add one bounded evaluation job for each original seed, reading its completed
B5_ON and B5_OFF milestone states. Use the existing saved full states at epochs
3, 7 and 9. Do not substitute the full-population campaign or mix parameters
between seeds or ON/OFF models.

For each ON/OFF trajectory, evaluate linear interpolation of native parameters
between epochs 3 and 7, and between epochs 7 and 9, at fixed coefficients
`alpha = 0, 0.25, 0.5, 0.75, 1`. Interpolate all native floating parameters,
including classifier and BN affine parameters, in FP32. Reset and recalibrate
BN buffers for every point with the same existing fixed 8,192 TRAIN draws and
global batch 128. Do not interpolate integer counters or reuse endpoint BN
running statistics as the interior state's normalization.

Also evaluate the authentic EMA05/EMA10 states at epoch 7, reconstructed from
that milestone's saved averages and compatible native state. Epoch-6 EMA
weights must not be assumed available merely because its scalar metrics exist;
the current retention policy preserves the full epoch-7 state, not every state.
Any missing required payload remains an explicit missing observation.

Using the aligned endpoint predictions, calculate the corresponding mixtures
of predicted probabilities on the same validation identities. This needs no
additional model forward after endpoint predictions are available. It is a
diagnostic ensemble, not a new single-model deployment candidate.

Record validation CE, AUC and class R50/R30 along both parameter and probability
mixtures. Endpoint results should reproduce the matching saved RAW_BN procedure
within a frozen technical tolerance. Preserve all bad interior values as valid
scientific results. Parent model/optimizer/RNG/averages and reports stay read-only.

If parameter mixtures deteriorate while probability mixtures retain useful
performance, that supports studying sensitivity to parameter averaging through
the transition. These straight-line mixtures do not recreate the actual
per-update EMA path and cannot by themselves prove why EMA dipped. A flat or
favorable interpolation curve is also a valid result.

**Two evaluation jobs; zero new trained models.** They perform TRAIN-only BN
calibration and existing development-validation inference, never test access.
Exact payload bindings, GPU time, memory and output allowance must be measured
and registered before queue readiness. Run only after the required matched
milestone payloads are complete and authenticated, regardless of metric quality.

### C2. Delayed EMA: companion streams on the new training fits

Add `EMA05_START9` and `EMA10_START9` to all 26 proposed new training cells,
while retaining the original RAW/RAW_BN/EMA05/EMA10 streams and primary RAW.
Initialize the new averages from native parameters immediately after the last
update of epoch 9. Use the existing draw-count half-lives 0.5 and 1.0 epochs,
updating from the next batch onward. Do not reset or otherwise change the old
averages, native model, optimizer, sampler or rank RNG.

The epoch-9 initialization equals an unaveraged endpoint, so it must not be
presented as an averaging gain. Use epochs 10--20 as the shared diagnostic
selection/comparison window for original-start and delayed-start EMA; also
report the fixed late mean over 16--20 and same-epoch class R50. Preserve each
original stream's full-history selected result separately. No preferred EMA
variant becomes the new primary after looking at results.

This tests whether including the early transition in the average affects the
later readout. It adds evaluation/serialization cost and new readout contracts,
but **no separate training fit**. Acceptance must prove that additional averaging
and copied-state evaluations leave RAW parameters, optimizer state, RNG and
sampling trajectory unchanged, and that resume retains both delayed streams.
Measure the extra overhead in each complete-fit resource projection.

These streams operate on the new strength/timing/solution cells. Reconstructing delayed
EMA for the original B5 trajectories would require a separately declared copied
epoch-9 continuation at each seed/ON-OFF cell; those four possible replays are
deferred and are not included in the proposed job count.

### Remaining candidate normalization jobs: TBD

Keep the following as a menu, not a finalized job matrix:

| Candidate | Work type | What must be fixed before registration |
| --- | --- | --- |
| Larger calibration population | Bounded GPU evaluation of saved states | Nested fixed TRAIN memberships, e.g. 8,192 versus 32,768; exact states/tasks/readouts |
| Calibration-membership sensitivity | Bounded GPU evaluation | Declared alternative TRAIN membership seeds, count and matching ON/OFF checkpoint selection |
| Further EMA-window or original-B5 restart control | Additional declared readout trajectory or copied-state replay | Window grid or continuation positions, half-lives, native-trajectory parity and sufficient retained state; beyond the C2 addition |
| Training-time BN intervention | Additional matched training fits only if evidence motivates it | Exact momentum/freeze policy and ON/OFF controls; current production BN remains unchanged |

Do not fit calibration on validation/test particles or choose a preferred
normalization result as the new primary after viewing outcomes. Sparse
milestone checkpoints cannot recreate an exact new per-update EMA trajectory;
that may require a controlled continuation with original optimizer/RNG and
native-trajectory parity. Do not describe it as free metadata analysis.

C1 proposes two evaluation jobs; C2 adds streams within the planned fits.
Their resource budgets still need measurement. Counts and settings for the
remaining calibration/training-BN menu stay TBD. Use the existing C0 evidence
and C1/C2 results to prioritize any further training intervention.

## 6. Block D: candidates intended to stabilize useful reconstruction gains

These are training interventions intended to improve robustness, not merely
explain a readout. They are hypotheses: none has established 65% RAW recovery
on this population. Add six cells at each original seed, **12 additional fits**.
Retain the same canonical start, same-seed U100 bank, TRAIN membership and
20-epoch horizon. Do not combine all interventions into a single unexplained
recipe at the outset.

| Cells, each at seeds 10/11 | Additional fits | Intended failure mode | Reference |
| --- | ---: | --- | --- |
| BAL10, BAL30 | 4 | One fixed loss coefficient causes very different encoder-gradient magnitudes across trajectories | Same-seed B5_OFF; original B5_ON and static sweep |
| ELR33_ON, ELR33_OFF | 4 | Reconstruction perturbs learned native features too rapidly after warmup | New matched ELR33 OFF, plus original ON/OFF pair |
| BAL30_PROJ | 2 | Reconstruction's gradient opposes the classification/embedding base direction | BAL30 and same-seed B5_OFF |
| CATCH2 | 2 | A decoder adapting too slowly supplies unstable gradients as the encoder changes | Original B5_ON; unchanged B5_OFF |

### D1. BAL10/BAL30: adapt reconstruction strength in both directions

Use globally sample-weighted encoder parameter gradients, excluding the native
classifier head: `b = g_CE + 5*g_embedding`, and unweighted reconstruction
gradient `r`. Decoder gradients stay at the original independent coefficient
0.3. Classification/predictor gradients retain their original treatment.

Let `f(t) = C((t-3)/6)`, and target ratios `rho=0.1` or `0.3`. Track EMA norms
`B` and `R` with half-life 0.1 draw epoch, initialized from the first active
globally reduced norms. With `eps=1e-12`, use

`alpha(t) = min(rho*f(t)*B/(R+eps), 1.0*f(t), rho*f(t)*||b||/(||r||+eps))`.

Inject `b + alpha*r` into the encoder. If either current gradient norm is zero,
use zero auxiliary injection and retain the zero-norm observation. Before
position 3, perform the original zero-encoder-reconstruction update and do not
change the training RNG. Norms/dot products are accumulated in FP64 after
global reduction, not independently capped on each GPU.

This controller can amplify a weak reconstruction contribution above the
original coefficient 0.3, up to the declared 1.0 ramped coefficient ceiling,
as well as reduce a large one. The instantaneous norm guard bounds the injected
gradient relative to the current base; it does not impose a floor that forces
amplification of a zero gradient. Log effective coefficients, ceiling/guard
frequency, per-group norms and periodic actual cloned-state AdamW-step effects.

This is a proposed bounded ratio controller, not a literal implementation of
[GradNorm](https://arxiv.org/abs/1711.02257). Gradient ratios do not guarantee
bounded AdamW parameter increments or improved validation. Weak gradients can
also reflect a solved or uninformative target, so amplification may be harmful.

The [older reconstruction journey](../LUKA_RECONSTRUCTION_JOURNEY.md) already
reports G30 RAW recoveries of 34.7%, 33.3% and 37.8% on a different, smaller
dataset. Its cap-only controller could not amplify above the scheduled original
weight. BAL10/BAL30 are explicitly different new-population tests; G30 is not
evidence that they will succeed. Preserve this distinction in contracts and
technical parity tests.

### D2. ELR33 ON/OFF: preserve warmup, slow only the encoder afterward

Keep the original native, classifier, predictor and decoder updates through
draw position 3. For `t > 3`, multiply only the encoder LR by

`m(t) = 1 - (2/3)*clamp(t-3, 0, 1)`.

Thus the encoder transitions over epochs 3--4 to one third of its original
scheduled LR and remains there. Keep classifier/predictor/decoder LR, AdamW
moments, weight-decay rules, batch and base loss coefficients unchanged.
The ON arm uses the original encoder reconstruction schedule `b(t)`; OFF
retains decoder training with encoder injection zero. Use the identical LR
partition/schedule in both cells and prove complete, nonoverlapping parameter
ownership.

This differs from existing LR1, which lowers all groups' LR from the beginning.
It tests whether preserving the same early representation, followed by gentler
native updates with a normally adapting predictor/decoder, retains the benefit.
Lower-LR variants in the older study did not establish consistently high RAW
recovery; this proposal does not relabel them as demonstrated fixes.

### D3. BAL30_PROJ: constrain conflicting reconstruction directions

Use BAL30's coefficient controller, computing its norm statistics from the
unprojected reconstruction gradient. When `dot(b,r)<0` and `||b||^2>1e-20`,
replace `r` by `r - dot(b,r)/||b||^2 * b` before auxiliary injection. Keep the
base gradient unchanged and do not renormalize the remaining auxiliary vector
upward after projection. Zero base gradients receive zero auxiliary injection.

This asymmetric intervention is related to
[gradient surgery](https://arxiv.org/abs/2001.06782); it is not a claim that
negative gradient cosine always harms generalization. Useful regularization
can oppose the current TRAIN objective. Removing that component may eliminate
the desired effect. Report projection frequency, removed norm, all gradients
and actual AdamW increments; make no non-increasing validation-loss claim.
This paired comparison tests the practical projection procedure, not an
isolated direction change at identical auxiliary magnitude.

### D4. CATCH2: let the decoder adapt faster during the transition

Keep the original single native forward and native/predictor update per batch.
During `3 < t <= 9`, do two additional decoder-only AdamW steps on the same
batch's detached native jet/tokens and complete offline targets before the
ordinary joint update. Each extra step uses decoder coefficient 0.3 and its
original scheduled LR. Recompute assignments with the current decoder.

The final joint reconstruction VJP uses the freshly updated decoder and the
original live native graph. Native BN updates once, and native/predictor
parameters, optimizer moments and RNG must not advance during extra steps.
Use isolated decoder RNG and explicit optimizer ownership. Outside the
declared interval, use ordinary D20 updates. Reconstruction encoder delay,
ramp and maximum remain unchanged.

This intervention changes decoder preparation/update count. A better TRAIN
reconstruction loss alone is insufficient evidence of a better native update;
inspect encoder gradients and validation effects. Extra decoder work must be
included in admission timing and memory rather than assumed to fit the
original request. The old DEC2 results were incomplete in the journey snapshot;
the mechanism is not claimed globally untested or previously successful.

### Research target and confirmation

For each original seed `s`, define the practical target from fixed historical
same-seed RAW anchors:

`target_AUC(s) = AUC_M0HLT_RAW(s) + 0.65*(AUC_OFFLINE_RAW(s)-AUC_M0HLT_RAW(s))`.

Aim for one declared recipe reaching approximately 65% recovery at **both**
seeds, with paired-control gains and class-rejection tradeoffs reported. Do not
average a strong seed and a failing seed into a consistency claim, choose a
different recipe per seed, mix EMA/RAW anchors, or redefine the target's
denominator after viewing results. Undefined/nonpositive anchor gaps produce
unavailable recovery, not a failed training job. Record raw AUC beside recovery.

This target is not established performance and never a scientific release,
cancellation or artifact-validity threshold. AUC-selected RAW remains primary;
same-epoch effects, neighboring epochs and the fixed late window diagnose
stability. Meeting the AUC target does not establish useful R50 for every class.

These two seeds are development seeds, including their teacher realizations.
If one recipe looks promising, freeze it before any optional third-seed
confirmation. That would require separately scoped matching M0HLT/OFFLINE/U100
and control evidence, with at most three total seeds as the user requested.
No third seed or its supporting fits are added by this proposal revision.

Priority for learning a robust RAW solution: BAL10/BAL30 and the paired ELR33
test first. BAL30_PROJ and CATCH2 test additional explanations. Existing
embedding2.5 and LR1 results inform interpretation without silently changing
any newly registered recipe. Combining successful interventions should be a
later named experiment with its own reference, not a mid-run modification.

## 7. Reporting and execution boundaries

The concrete extension is **26 new training fits**: four strength, ten timing
and twelve solution fits, plus **two checkpoint-mixing evaluation jobs**.
Delayed EMA adds streams within the 26 fits, with no separate training jobs. Other Block C
possibilities remain uncounted and TBD; do not silently add the deferred four
original-B5 continuations to this matrix.
No new baseline teacher fits or third seed are proposed. The existing
embedding0/2.5/5 pairs already test static embedding interaction; an annealed
embedding follow-up is deferred until those results arrive.

Use one uninterrupted four-GTX1080Ti job per new training fit. Preserve the
current jobs, source worktrees, locks, datasets, runtime and result artifacts.
New jobs may compete for shared resources, so execution isolation does not
promise zero effect on queue wait or filesystem throughput. Add no serial
five-epoch segments and perform no cancellation of existing jobs.

At the observed roughly 19 hours per completed original replay fit, twenty-six
similar jobs would be about 494 allocation-hours or 1,976 GPU-hours before queue
waits, extra delayed-EMA/gradient-transform/decoder-update overhead and the two
evaluation jobs. This is a planning extrapolation, not a measured
resource admission for the new schedules. Source/contracts and an initialized
serialization inventory are now implemented. The required real four-GPU
qualification and measured per-method resource admission remain pending;
local tests do not substitute for that cluster execution.

Report:

1. Per-seed, same-readout paired effects; independently selected peak AUC,
   same-epoch curves and fixed mean AUC over epochs 16--20.
2. Per-class R50/R30 at the declared AUC-selected checkpoint, QCD passing
   counts, and paired prediction-based uncertainty where saved predictions
   permit it. R30 is not available at every epoch from scalar history alone.
3. Historical recovery only against matching seed/readout M0HLT and OFFLINE.
   Keep raw values beside percentages; mark unavailable/degenerate gaps.
4. Missing, failed, unfinished, zero and negative results. Do not compare a
   completed model's peak with an early partial control as a causal result.
5. Sweep/timing effects across both original seeds, without counting exact
   execution repeats as additional independent seeds or picking only seed 10.

Existing results used as references must pass source, recipe, population,
teacher, canonical-start, normalizer and execution-lineage validation.
Consolidate comparisons into new owned reports; never rewrite old artifacts.
Before queue readiness, add versioned contracts, focused numerical/continuation
tests, installed-Weaver parity, actual four-GPU miniatures, measured resources
and Slurm dry runs through the new production workers. Poor scientific metrics
must not block or cancel any registered experiment.

## 8. Current normalization inspection

The user supplied RAW_BN/EMA10 saved-metadata output on 2026-12-06 after
refreshing an expired Hydra filesystem credential. Compare that output with
the earlier RAW/EMA05 report above. The numbers below are calculated from the
displayed eight-decimal epoch AUCs, not new model inference or a remote file
reverification. All three originally completed fits are still reported as
20/20; other newly visible rows include partial fits.

### Independently selected seed-10 B5 checkpoints

| Readout | ON best AUC | ON epoch | OFF best AUC | OFF epoch | ON minus OFF |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAW | 0.89355746 | 9 | 0.88751194 | 3 | +0.00604552 |
| RAW_BN | 0.89341726 | 9 | 0.88687210 | 3 | +0.00654516 |
| EMA05 | 0.89267219 | 4 | 0.89114360 | 5 | +0.00152859 |
| EMA10 | 0.89311023 | 4 | 0.89124730 | 6 | +0.00186293 |

RAW_BN's ON selected AUC is only 0.00014020 below RAW at the same epoch 9.
Across all 20 displayed epochs, the maximum absolute RAW-to-RAW_BN AUC
change is 0.00070430 for ON and 0.00063984 for OFF. Recalibration preserves
the original large dip and the subsequent ON advantage.

### Same-epoch ON AUC: dip, recovery and late training

| Epoch | RAW | RAW_BN | EMA05 | EMA10 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.88682166 | 0.88692254 | 0.89267219 | 0.89311023 |
| 6 | 0.86980005 | 0.86979517 | 0.83910704 | 0.86247686 |
| 7 | 0.87994690 | 0.88005178 | 0.86772169 | 0.85090742 |
| 9 | 0.89355746 | 0.89341726 | 0.89017581 | 0.88824187 |
| 20 | 0.87747216 | 0.87747810 | 0.87762919 | 0.87859700 |

The epoch-6 RAW_BN-minus-RAW difference is -0.00000488, while EMA05 is
0.03068813 below RAW_BN there. EMA10's larger disturbance occurs later,
at epoch 7 in the displayed curve. EMA05/EMA10 initialize at draw position 3,
coinciding with reconstruction's encoder turn-on, and use half-lives 0.5/1.0
draw epochs. Sensitivity to averaging during a changing representation is a
plausible hypothesis; this table does not prove it or exclude calibration
interactions specific to averaged weights.

### Fixed late-window means, epochs 16--20

| Readout | Mean ON AUC | Mean OFF AUC | Mean paired advantage |
| --- | ---: | ---: | ---: |
| RAW | 0.87871186 | 0.83629202 | +0.04241983 |
| RAW_BN | 0.87854049 | 0.83622471 | +0.04231579 |
| EMA05 | 0.87971310 | 0.83940879 | +0.04030431 |
| EMA10 | 0.88117983 | 0.84330150 | +0.03787833 |

Each mean/difference is computed before rounding the displayed final value.
The persistent paired advantage supports studying continued-training dynamics;
ON still declines after its own best epoch. It does not establish that the
reconstruction benefit comes exclusively from regularization or will transfer
to seed 11.

### Rejection and incomplete-control qualifications

RAW_BN selected R50 improves ON versus OFF in all five classes, including
bb 378.75 versus 313.95 and cc 101.26 versus 81.93. This preserves the RAW
R50 pattern. RAW_BN selected R30 is not uniformly better: bb is 1182.54 versus
1209.42. EMA10, like EMA05, improves selected AUC but has lower selected R50
in every signal class than its own OFF control. Selection epochs differ;
these are selected-model tradeoffs, not same-state normalization comparisons.

The new table displays E0_ON 20/20 versus E0_OFF 2/20 and an apparent RAW_BN
delta of +0.01509632. That is **not a completed paired effect**: the control
has not reached the ON model's selected epoch 4 or the full training horizon.
E25 ON/OFF equality at epoch 1 is expected before the encoder schedule starts;
LR1 at epoch 1 also cannot establish the eventual result.

### Consequence for the proposal

The hypothesis that ordinary live BatchNorm running statistics explain the
seed-10 RAW gain is substantially weakened. Blocks A/B retain priority;
SLOW12 specifically tests a gentler turn-on. C1/C2 now define focused proposals
for checkpoint mixing and delayed averaging. Further calibration variants or
training-time BN changes remain TBD. These are additions to the research
proposal, not new implementations or selected primary readouts.
