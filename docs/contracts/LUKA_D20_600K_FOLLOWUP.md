# D20 600k follow-up contract v1

Authority: [active scientific plan](../plans/LUKA_D20_600K_STRENGTH_TIMING_NORMALIZATION_PROPOSAL.md).
Runtime: hlt_classification.luka_d20_followup_hydra.
Artifact prefix: LUKA_D20_600K_FOLLOWUP_HYDRA_ followed by kind and /v1.
Old scientific contracts, executions, source and jobs remain unchanged.

## Matrix and population

Each cell runs once at original student seeds 10 and 11:

| Cells | Change | Fits |
| --- | --- | ---: |
| W003, W010 | Encoder maxima 0.03, 0.10 | 4 |
| STOP9, FADE9_15 | Stop after 9; fade from 9 to 15 | 4 |
| DELAY6, DELAY9, SLOW12 | Later starts or 12-epoch ramp | 6 |
| BAL10, BAL30 | Adaptive auxiliary/base gradient ratios | 4 |
| ELR33_ON, ELR33_OFF | Matched encoder-only LR reduction | 4 |
| BAL30_PROJ | Remove conflicting auxiliary component | 2 |
| CATCH2 | Two extra decoder-only transition updates | 2 |

Total: **26 whole-fit jobs**, no segments/new teachers/third seed.
MIX_s10 and MIX_s11 are two evaluation jobs with zero optimizer updates;
two CPU helpers authenticate their late-bound parent milestones.
Deferred normalization variants/original-B5 delayed continuations are excluded.

Original 600,000 TRAIN /150,000 natural development-validation jets,
600 <= pT < 2600 GeV. Population:
21175a03adc3d847e62d84a447b04525fc813207685a37d0b0dcb630acafd1f1.
Normalization:
c06fa2b1d349e0a8615d0ef14132975bd6f1b543a46d3df3ebe2c455da9ffc59.

Twenty balanced epochs, 600,000 replacement draws from 120 class/pT cells,
global batch 128, final batch 64, 4,688 updates/epoch. Preserve original peak
LR 3e-4, AdamW, starts and native dropout/sampler seeds; FP32/TF32-off on four
GTX1080Ti. This historical exception does not change later campaign defaults.
CE1 plus same-seed original U100 EMA05 TRAIN embedding5, no main-logit KD.
Offline particles are TRAIN targets only. Inference is HLT only. Validation
reconstruction targets/final-test access are forbidden.

## Updates

C(u)=(1-cos(pi*clamp(u,0,1)))/2; original b(t)=0.3*C((t-3)/6).
Exact schedules/boundaries are in contracts.weights. Decoder coefficient is
always 0.3 including encoder-OFF. STOP9 has b(9)=0.3, zero afterward.
CATCH2 applies at 3<t<=9.

BAL uses globally sample-weighted encoder gradients before FP64 norms/dots;
encoder excludes mod.fc.*. b=gCE+5*gEmb; r is unweighted reconstruction.
Norm EMAs B,R have half-life 0.1 epoch, initialized at the first active update.
With f=C((t-3)/6), rho=0.1/0.3:

    alpha = min(rho*f*B/(R+1e-12), f, rho*f*||b||/(||r||+1e-12))

Zero current b or r gives zero injection. Unlike cap-only G30, this can amplify
a weak auxiliary gradient above 0.3. BAL30_PROJ uses unprojected norms, then if
b.r<0 and ||b||²>1e-20 sets r=r-(b.r/||b||²)b, without renormalizing.
Classifier/predictor/decoder retain their original gradient treatment.
Gradient ratios do not bound AdamW increments or guarantee validation quality.

ELR33 scales encoder LR alone by 1-(2/3)*clamp(t-3,0,1), preserving warmup.
CATCH2 uses detached cached native features, fresh decoder assignments and
decoder-only moment updates with isolated RNG. Native forward/BN/dropout,
sampler and joint native update advance once.

## Readouts, probes and restart

RAW remains primary. Companions: RAW_BN, EMA05, EMA10, EMA05_START9,
EMA10_START9. Original half-lives 0.5/1 epoch start at position 3.
Delayed averages initialize after epoch 9's last update and update from the
next batch; epoch 9 is never selected as an averaging gain.
Compare EMA over shared epochs 10--20; retain original full-history selections,
same-epoch class R50 and late means over 16--20 separately.

Evaluation copies recalibrate on original 8,192 balanced TRAIN draws,
global128/dropout off. Readouts cannot change live parameters, buffers,
optimizer, sampler or RNG. Export native HLT weights, aligned validation
predictions and R50/R30 at AUC-selected checkpoints, without rejection reselection.

TRAIN probes at epochs 1,4,8,10,16,20 record per-group component norms/cosines
and discarded AdamW counterfactuals from copied current moments. Scalar losses
are not norms. Record coefficients, guard/ceiling frequency, projection,
removed fraction, decoder steps and encoder LR.
Record the absolute removed norm and zero-base/zero-reconstruction frequencies
alongside normalized quantities. Four-GPU miniatures also hash optimizer,
controller, averages and calibration membership around evaluation, and verify
unchanged sampler draws.

Publish state before hashed epoch commit. Restart validates model, moments,
controller/counters, four averages, rank RNG, history and selected states against
trajectory hashes. Retire only authenticated obsolete states inside this exact
fit: one committed restart plus staged replacement, then native exports.
Original milestone states remain read-only.

## Checkpoint mixtures

Read B5_ON/OFF r1 epochs 3/7/9 from d20_replay600k_c4889444_r1 at
c488944490fbd169e2d8b000745553e9655f0e8a, validating full trajectory/report
hashes and accepted jobs. No cross-seed/ON-OFF parameter mixing.
Each trajectory uses pairs (3,7),(7,9), alpha 0,.25,.5,.75,1. Mix native FP32
parameters including classifier/BN affine; reset/recalibrate BN; never interpolate
integer counters. Include authentic EMA05/10 at 7, not assumed epoch-6 weights.

Probability mixtures are diagnostic ensembles. Decode only unique original
TRAIN calibration identities and all validation HLT jets, without offline targets.
Each job publishes 50 points. Endpoint tolerances: AUC5e-6, accuracy1e-4,
CE1e-4. Bad interior scores are valid science; parents stay unchanged.

## Orchestration and admission

Exact clean pushed source, frozen runtime Git blobs and immutable SPEC bind
workers. Durable plan/intent/response/accepted-ID journals precede publication.
Uncertain submission blocks blind retries. Explicit retry permits one terminal
owned task, preserving active/completed fits. No requeue or sibling chains.
Submit BAL10/BAL30 and the matched ELR33 pair first at both seeds, followed by
projection/catch-up and the strength/timing cells. This submission order leaves
Slurm's scheduling authority intact.

Reports authenticate the existing replay's source against all 29 pinned donor
files, its accepted epoch jobs and completed reports. Include all22 first-run
reference cells, excluding execution repeats, without scheduling extra fits.
The five-strength grid per seed is 0/0.03/0.1/0.3/1.0 using B5_OFF, W003,
W010, B5_ON and STRONG_ON. Keep EARLY, SHUFFLE, LR1 and embedding controls
as explicit existing comparisons. Missing references keep the consolidated
report provisional. Same-epoch curves include original ON and matched OFF;
paired/common-window comparisons of partial fits use only their shared prefix.

Production release requires discarded actual four-GPU acceptance: installed-Weaver
parity, 13 methods at positions2/8/10/16, original pre-injection control/RNG,
global128/partial64, six readouts/native reload, cloned AdamW probes, largest
TRAIN HLT/offline supports, mixing miniature, PSS/GPU memory and phase timings.
Full prospective Slurm dry run precedes submission; successful acceptance
accounting is mandatory before science. Technical-only acceptance is available.
After acceptance, science-plan performs the full measured Slurm dry run without
any live submission and accepts no execution flag.

Requests use measured conservative whole-fit times rounded up plus an hour,
within a seven-day ceiling and actual Hydra limits; no 48-hour segments.
Mixing is measured within a 12-hour request. Serializer allowance is 16 GiB
outputs plus 2 GiB initial spare, without persistent particles. HOME checks
run at registration only, never periodically. Other campaigns' growth is extra.

Poor AUC/rejection, negative recovery/cosine never gates/cancels/omits a fit.
Invalid roles, nonfinite quantities, source drift, corruption and lineage fail closed.
