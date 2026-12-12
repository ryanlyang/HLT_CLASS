# Reconstruction research handoff: experiments, setbacks and current conclusions

Recorded **2026-12-10**, updated **2026-12-11** for a future research chat.
Latest numerical snapshot: **24/26 published fits**, all 20 epochs; no active
follow-up fits in the supplied progress table. W003_s10 and ELR33_ON_s11 remain
zero-epoch startup failures. Both checkpoint-mixture evaluations completed.
The [final observed results](results/LUKA_D20_600K_FOLLOWUP_HYDRA_RESULTS_2026-12-11.md)
contain all six readouts and class rejections. Refresh status before acting;
report completion does not make the planned 26-fit matrix complete.

For the overall scientific goal and training/inference boundary, start with
the [HLT/offline research premise](HLT_OFFLINE_RESEARCH_PREMISE.md).

This account combines operator-supplied Hydra reports with the repository's
plans, contracts and saved retirement evidence. It is not a new remote payload
audit, significance analysis or final-test evaluation. The important tables
are included here so the conclusions do not depend on having the conversation.

## Read this first

We repeatedly found individual reconstruction runs with useful gains, but
have **not established a reliable additional benefit over embedding
distillation across seeds**. The strong 600k result was **seed 10**, not seed 20.
It reproduced in repeated execution of that setting. It did not transfer to
seed 11 or to the full-data D20 recipe.

The user's current view is that reconstruction may mainly be changing the
optimization trajectory rather than consistently extracting useful additional
offline information. That is a reasonable concern, not a proven mechanism.
Matched ON/OFF comparisons still establish a conditional reconstruction effect
in seed 10. We cannot honestly call it either a dependable method or a proven
learning-rate-only fluke.

The latest discussion favors stepping back, using W5 as the baseline to beat,
and reconsidering the supervision objective. The previously running fits have
now finished without establishing the desired cross-seed gain. Decide with
the user how to handle the two missing cells before proposing another broad
sweep. This document submits, cancels and authorizes no jobs.

For the earlier R8/R24 history, read
[the November retrospective](LUKA_RECONSTRUCTION_JOURNEY.md). It contains the
older campaign tables and their evidence limitations. This handoff extends
that account through the later 600k and full-data experiments.

## 1. The question we were trying to answer

The ordinary HLT-only student learns classification and predicts a frozen
U100 teacher embedding. Reconstruction adds a training-only decoder that
predicts offline particle structure from the student's HLT representation.
The hope was that this would teach useful information beyond the embedding
target and improve the deployed HLT classifier.

The deployed classifier still consumes HLT inputs only. Offline particles,
the U100 predictor and the reconstruction decoder do not become extra inputs
or stages in deployed classification. Teacher and reconstruction information
are explicitly declared training supervision or richer-information controls.
Final-test inference remains sealed.

For the later D20 studies:

```text
Base student objective: CE_HLT + 5 * teacher_embedding_loss

Encoder update also receives: lambda_encoder(t) * reconstruction_gradient
Decoder training coefficient: 0.3, including encoder-OFF periods

Original D20 encoder schedule:
lambda_encoder(t) = 0.3 * (1 - cos(pi * clamp((t - 3) / 6, 0, 1))) / 2
```

The decoder uses the pooled HLT representation and block-8 particle tokens,
predicts a complete particle set, and uses assignment-based matched losses.
The full field, presence, count, masking and normalization semantics are owned
by the [reconstruction contract](contracts/LUKA_DIRECT_OFFLINE_RECONSTRUCTION.md)
and each later versioned execution, not by this shorthand.

In the controlled replays, **encoder OFF still trains the decoder**. It removes
reconstruction's gradient contribution into the encoder. That is a stronger
causal comparison than comparing two independently implemented workers.
The historical W5 run and this matched OFF control need not be bitwise
identical; always use the control attached to the experiment.

## 2. Keep the experimental regimes separate

| Regime | TRAIN / validation | Range and duration | Relevant settings |
| --- | --- | --- | --- |
| Older R8/R24 investigations | 299,234 / 74,895 | 30 epochs; see historical contracts for cuts | Older data and fixed historical anchors; AUC around .962 |
| New-data 600k screen, replay and follow-up | 600,000 / 150,000 | 600 <= pT < 2600 GeV; 20 epochs | Global B128, core peak LR 3e-4, balanced replacement draws, seeds 10/11 |
| Full-data D20 and separate EMB0 extension | 2,488,148 / 497,954 in-range | 200 <= pT < 2600 GeV; 20 epochs | Global B256, peak LR 1e-4, seeds 20/21/22 |

The new data are `luka_qcdrun2com_higgs2p_sb_v1`: QCD
`output_20261028_fullsim_fullstat_qcdrun2com` and signal
`output_20261111_fullsim_fullstat_higgs2p_sb`. Hydra holds a copy under
`/cs/home/rlyang/hlt_u100_pairs/datasets/luka_qcdrun2com_higgs2p_sb_v1`;
the Oscar dataset location discussed was
`/oscar/scratch/rlyang/datasets/luka_qcdrun2com_higgs2p_sb_v1`.
Actual source identity and split membership come from authenticated manifests.

The 600k population hash is
`21175a03adc3d847e62d84a447b04525fc813207685a37d0b0dcb630acafd1f1`;
its frozen reconstruction normalization hash is
`c06fa2b1d349e0a8615d0ef14132975bd6f1b543a46d3df3ebe2c455da9ffc59`.
It draws 600k examples per epoch with replacement across 120 class/pT cells;
that does not imply 600k distinct examples are seen each epoch.

Changing population size also changed the pT range, batch, LR and seed/teacher
settings. The full-data comparison cannot isolate dataset size as the cause
of the different behavior. Likewise, the older 55.4% R24 result and newer
72.70% D20 result use different populations and denominators.

### Metrics that repeatedly caused confusion

- Macro AUC is multiclass one-vs-rest AUC. Class R50 instead measures
  rejection of QCD at 50% efficiency for a particular signal class.
- Linear recovery is `100 * (metric - matched_M0) / (matched_OFFLINE - matched_M0)`.
  Use the same seed, readout and validation population for both anchors.
  Negative recovery is a valid outcome, not a failed metric calculation.
- AUC recovery, accuracy recovery and Hbb R50 recovery are different outcomes.
  A negative U100 accuracy recovery did not mean its AUC was below M0HLT.
- Log-R50 recovery uses a different formula and must be labelled separately.
- RAW uses live parameters and their BN state. RAW_BN recalibrates BN on fixed
  TRAIN rows. EMA05/EMA10 average parameters with half-lives 0.5/1 epoch and
  use TRAIN-only BN recalibration. They are separate readouts, not new seeds.
- In the replays, ordinary EMA starts at position 3. The follow-up's START9
  averages initialize after epoch 9; their first eligible selection is epoch
  10. Historical matched START9 anchors are unavailable.
- Checkpoints were selected by AUC. The reported class rejections belong to
  those checkpoints; they were not reselected to maximize Hbb.
- Best validation score, late-window retention and performance across seeds
  are separate claims. Repeated searches on development validation are not an
  independent test. Small passing-count differences need uncertainty analysis.

The original 600k screen predeclared EMA05 primary. The controlled replay and
follow-up explicitly use RAW primary. Do not retroactively relabel the original
screen because its RAW seed-10 outcome became the focus of later investigation.

## 3. Earlier reconstruction experiments: what motivated the later work

The [older retrospective](LUKA_RECONSTRUCTION_JOURNEY.md) records these stages:

| Stage | Registered fits | Main lesson or limitation |
| --- | ---: | --- |
| Original R1-R12 | 12 | R8 stood out; many alternatives stayed near their U100-w5 controls |
| R8 follow-up | 18 | R24 reached 55.4% historical AUC recovery, while fresh R8 replicas did not beat their controls |
| R24 curriculum D01-D20 | 20 | Timing and decoder preparation produced promising individual runs; late behavior varied substantially |
| R24 worker/randomness diagnostic | 14 | Order, precision and worker settings changed outcomes; not interchangeable seed replicas |
| Repeatability at seeds 4/5/6 | 18 | Gains did not consistently transfer; some seed-4 comparisons also had a real initialization mismatch |
| Stability at seeds 7/8/9 | 42 | Gradient limits/projection, encoder LR, decoder catch-up, accumulated batches, soft assignment and EMA were tested; some outcomes remained incomplete |
| Separate CE/U100/R24 EMA controls | 9 | Necessary to distinguish averaging gains from additional privileged-supervision gains |

These counts describe registered fits, not a claim that all final metrics were
available in the retrospective. Do not label unreported or failed slots as
scientific losses.

Two especially useful historical observations:

1. Changing training order moved one diagnostic reconstruction result from
   roughly 41.4% to 54.0% recovery, while the controls were roughly 39.4/39.1%.
   This supported investigating training dynamics without identifying a cause.
2. In the three-seed stability snapshot, U100-w5 EMA05 averaged 55.6% historical
   recovery and R24 EMA05 averaged 55.5%. The reproducible high EMA result was
   already present in the control. It did not establish an added reconstruction
   benefit. Both could still deteriorate late.

The old initialization mismatch was an actual comparison defect, not a generic
explanation for all seed dependence. Later canonical-start checks were designed
to prevent repeating it. Other historical problems included Slurm queries,
solver convergence, predictive storage guards and qualification envelopes;
their records are linked from the retrospective.

## 4. The new 600k screen: the strong seed was 10

Original root: `runs/balanced_reco_600k_dc5920f0_r1` under the Hydra base.
Source: `dc5920f0ed95beeb288816276beb36c485332561`.
The screen registered 18 fits: OFFLINE, M0HLT, U100, W5, R24, D20, R20, R22
and R28 at seeds 10 and 11. See its
[plan](plans/LUKA_BALANCED_RECONSTRUCTION_HYDRA_PLAN.md).

At seed 10, W5 and D20 were essentially equal through epoch 3. D20 became
erratic when encoder reconstruction entered, then reached RAW AUC .89355746
at epoch 9, while W5's selected RAW AUC was .88750603 at epoch 3.
By epoch 20 the gap favored D20 strongly, partly because W5 deteriorated much
more. D20 itself did not maintain its selected peak.

At seed 11, W5 and D20 stayed close through nearly the whole trajectory.
Their original selected RAW AUCs were .88727658 and .88716914 at epoch 7.
The apparently dramatic negative RAW recovery arose relative to that seed's
strong M0HLT anchor; it did not mean the classifiers had near-random AUC.

EMA05 did show positive matched AUC recovery in seed 11:
W5 .89121883 / 19.14%, D20 .89121929 / 19.15%. Those two students were still
almost indistinguishable. Their U100 teacher had EMA05 AUC .90236311 /
98.19% recovery. A broken or poor EMA teacher was not established as the cause.

### What we checked before blaming a seed

An operator-run audit checked saved metadata and payload hashes, validation
identities/labels, recomputed RAW macro AUC, canonical native/predictor starts
for M0HLT/W5/D20 at both seeds, and each student bank's binding to its seed's
U100 EMA05 checkpoint. Those checks passed. RAW_BN also did not remove the
seed-11 discrepancy, so BN recalibration alone was not the explanation.

This rules out the particular mismatches tested. It is not proof that every
implementation detail is correct or that we know the mechanism. Across seeds,
teacher realization, student initialization, dropout and sampling change
together. No teacher-bank crossing was performed.

## 5. Full-data D20: most of the student gain followed W5

Root: `runs/d20_full_5af66449_r1`.
Source: `5af66449d2b56ae37b01a642c7246027db94b097`.
The [full results record](results/LUKA_D20_FULL_HYDRA_RESULTS_2026-12-09.md)
contains the complete tables, class recoveries and retirement boundary.

| Model | Seed 20 RAW AUC recovery | Seed 21 | Seed 22 |
| --- | ---: | ---: | ---: |
| U100 W5 | 51.08% | 33.45% | 34.73% |
| D20 | 49.15% | 32.63% | 32.54% |
| D20_EMB0, separate extension | 1.12% | 3.34% | 0.81% |

D20 minus W5 RAW AUC was -.00025330 / -.00010494 / -.00027632. Their EMA05
differences were -.00001716 / +.00003995 / +.00006397. RAW W5 selected epoch
7 in every seed; D20 selected 7/7/8. Both selected EMA05 epoch 8 in every seed.
This was not simply a comparison of an early D20 checkpoint to a finished W5.

Eight seed-20 variants changed strength, delay, ramp, decoder preparation or
embedding weight. Their selected RAW AUC recoveries were mostly around
50-53%; the highest, NO_PREP, was only +.00031576 above W5 AUC at that seed.
EMB25 reached 37.11%, and removing embedding entirely left the three-seed
extension near M0HLT. We did not demonstrate that reconstruction could replace
the teacher embedding or consistently add to it in this recipe.

There were 23 full-data fits, all with 20 epochs committed, but only 22 final
publications. R3's strict EMA native-reload export failed, including its retry.
Its curve is evidence of training, not certification of the final EMA export.
The three separate EMB0 fits completed. Their primary root is
`runs/d20_emb0_507a96ac_r1`.

### Hbb and validation range

For seed 22 in-range EMA05, W5/D20 had Hbb R50 460.89/458.73 and linear
recovery 24.04/23.41%. Only four passing QCD jets separated those estimates.
Missing M0HLT EMA anchors at seeds 20/21 prevent matching their EMA recoveries;
RAW anchors are not substitutes.

The separate seed-22 W5 EMA audit reused in-range predictions and added the
68,078 outside-range original validation-role jets, giving 566,032 total.
At the same selected checkpoints, full-validation Hbb R50 was 411.71,
linear recovery 19.87%, log recovery 26.46%, compared with in-range
460.89 / 24.04% / 30.56%. These are different validation populations and
thresholds, not evidence of new training. No final-test inference occurred.

## 6. Controlled 600k replay: a real conditional effect, weak transfer

Root: `runs/d20_replay600k_c4889444_r1`.
Source: `c488944490fbd169e2d8b000745553e9655f0e8a`.
All **26 fits completed and published** in the latest replay evidence,
including the repaired LR1_OFF seed-10 fit. Read the
[plan](plans/LUKA_D20_600K_REPLAY_PLAN.md),
[contract](contracts/LUKA_D20_600K_REPLAY.md) and
[runbook](LUKA_D20_600K_REPLAY_RUNBOOK.md) for exact cells.

There were 13 fits per seed: B5 ON/OFF, E0 ON/OFF, E25 ON/OFF, LR1 ON/OFF,
a second B5 ON/OFF execution, EARLY, STRONG and SHUFFLE. The execution-repeat
index does not change scientific seeds. Both seed-10 and seed-11 repeat pairs
matched their original trajectories through all 20 epochs in the supplied
state comparisons. Repeating a seed is not adding an independent seed.

| Replay configuration | RAW AUC recovery s10 / s11 | EMA05 AUC recovery s10 / s11 |
| --- | ---: | ---: |
| B5 OFF, encoder reconstruction disabled | 23.45 / -18.27% | 18.49 / 19.13% |
| B5 ON, original D20 | 72.70 / -18.61% | 28.64 / 19.15% |
| STRONG, encoder maximum 1.0 | 65.45 / -15.95% | 17.13 / 19.14% |
| EARLY | 19.32 / -15.56% | 19.12 / 19.41% |
| SHUFFLE | 23.45 / -16.45% | 18.49 / 19.14% |
| LR1 OFF, all optimizer groups at lower LR | 44.76 / -6.96% | 8.06 / 4.77% |
| LR1 ON | 45.87 / -7.37% | 8.04 / 4.74% |
| E25 OFF, embedding weight 2.5 | 7.69 / -8.66% | 16.94 / 15.58% |
| E25 ON | 8.35 / -9.26% | 16.73 / 15.57% |
| E0 OFF, embedding removed | -9.08 / -2.51% | -0.64 / -4.52% |
| E0 ON | -7.84 / -2.82% | -3.54 / -2.18% |

Percentages in this table are AUC-gap recoveries, not Hbb rejection recovery.
Displayed AUC subtraction can differ in its last digit from effects computed
using the saved unrounded values.

### What each intervention actually told us

- **Original ON/OFF:** seed 10 selected RAW AUC .89355746 versus .88751194,
  a +.00604552 effect. Seed 11 gave .88716914 versus .88721809, -.00004896.
  We reproduced the favorable setting; we did not reproduce it across seeds.
- **LR1:** all optimizer groups use peak LR 1e-4 from the original schedule,
  rather than 3e-4. Seed-10 ON/OFF AUCs .89026373/.89012770 differ by only
  +.00013603. Most of this lower-LR recipe's approximately 45% recovery was
  already present without reconstruction. Do not credit it all to reconstruction.
- **STRONG:** encoder maximum rises from .3 to 1.0; decoder training stays .3.
  RAW Hbb recoveries improve to 38.72/26.32%, versus OFF 14.91/18.83%.
  That is interesting for Hbb, while seed-11 macro AUC recovery remains negative
  and EMA does not show a consistent additional gain. It did not solve the
  broader consistency problem.
- **SHUFFLE:** TRAIN reconstruction targets are deranged within class/pT.
  Seed 10 loses the original strong gain. This is evidence that the paired
  target matters in that setting, but shuffling also changes gradient behavior
  and retains class/pT-conditioned information. It does not prove the gain
  comes from learning specific offline physics features.
- **EARLY:** changes both delay and ramp, not only onset. No transferred large
  AUC gain was established. Seed-11 EMA Hbb improved in that particular recipe,
  illustrating that macro AUC and class rejection can disagree.
- **Embedding removal/reduction:** did not expose a consistently strong hidden
  reconstruction-only student. Compare each ON cell to its matching OFF;
  changing embedding weight also changes the base problem.
- **EMA/BN:** the seed-10 difference persists with RAW_BN, but parameter EMA
  can be poor during the reconstruction transition. At epoch 7, ON EMA05/EMA10
  AUCs were .86772169/.85090742 versus OFF .88964592/.89062299. Averaging is
  not guaranteed to interpolate a good classifier through this trajectory.

## 7. The 26-fit strength/timing follow-up: December 10 interim record

This section preserves the 15-fit snapshot reviewed on December 10. Its
running counts and open trajectory questions are historical. The
[December 11 results record](results/LUKA_D20_600K_FOLLOWUP_HYDRA_RESULTS_2026-12-11.md)
supersedes those completion statuses and contains all 24 published fits.
FADE improves seed-10 late retention (.88275325 RAW mean versus original
D20 .87871186), while DELAY6/DELAY9/SLOW12 do not improve its selected RAW
peak. None of the completed timing variants produces the large desired
seed-11 AUC gain. ELR33_ON_s11 is still unavailable.

Root: `runs/d20_followup600k_6d3eb20e_r1`.
Source: `6d3eb20e18dc48172f8e4d2400d9a034fe69a6cd`.
Authority: [scientific plan](plans/LUKA_D20_600K_STRENGTH_TIMING_NORMALIZATION_PROPOSAL.md),
[contract](contracts/LUKA_D20_600K_FOLLOWUP.md),
[runbook](LUKA_D20_600K_FOLLOWUP_RUNBOOK.md).
The plan header's no-submission statement describes the implementation stage;
the operator later authorized and launched the campaign.

| Cell, at both seeds | Intervention | Committed epochs s10 / s11 |
| --- | --- | ---: |
| W003 | Encoder maximum .03 | failed 0 / 20 |
| W010 | Encoder maximum .10 | 20 / 20 |
| STOP9 | Original schedule through 9, then zero encoder reconstruction | 20 / 19 |
| FADE9_15 | Gradual withdrawal from 9 to 15 | 11 / 10 |
| DELAY6 | Start at 6, six-epoch ramp | 8 / 4 |
| DELAY9 | Start at 9, six-epoch ramp | 4 / 2 |
| SLOW12 | Start at 3, twelve-epoch ramp | 2 / 0, running |
| BAL10 | Adaptive auxiliary/base encoder gradient ratio .1 | 20 / 20 |
| BAL30 | Corresponding target ratio .3 | 20 / 20 |
| ELR33_ON | Encoder-only LR reduction, reconstruction ON | 20 / failed 0 |
| ELR33_OFF | Matched encoder-only LR reduction, reconstruction OFF | 20 / 20 |
| BAL30_PROJ | BAL30 plus removal of conflicting auxiliary component | 20 / 20 |
| CATCH2 | Two extra decoder-only updates during positions 3 < t <= 9 | 20 / 20 |

There are 26 registered fits, plus two mixture evaluations and two preparation
helpers. Helpers and different readouts are not extra scientific fits.
Do not confuse this campaign with the complete 26-fit replay.
Additional normalization/calibration variants discussed in the proposal were
deferred; they are not completed negative results from this 26-fit matrix.

BAL controls operate on global component gradients relative to CE + 5*embedding;
they can amplify weak reconstruction up to their ceiling, unlike the older
cap-only controller. They do not directly bound AdamW parameter increments.
ELR33 reduces only encoder LR from multiplier 1 to 1/3 over positions 3-4;
it is different from LR1, which lowers all groups from the start.

### Hbb results at AUC-selected checkpoints

Linear R50 recovery; cells are **seed 10 / seed 11**, in percent. These use
matching historical seed/readout anchors. A dash denotes an unavailable fit,
not a zero effect. STOP9 seed 11 is provisional at 19 epochs.

| Configuration | RAW | EMA05 | EMA10 |
| --- | ---: | ---: | ---: |
| Existing B5 OFF reference | 14.91 / 18.83 | 21.51 / 10.85 | 20.95 / 11.66 |
| Existing D20 reference | 37.77 / 19.89 | -2.13 / 11.29 | 5.58 / 11.66 |
| Existing STRONG reference | 38.72 / 26.32 | 12.25 / 11.29 | 22.96 / 10.34 |
| W003 | - / 18.83 | - / 10.85 | - / 11.66 |
| W010 | 14.91 / 21.71 | 22.67 / 11.29 | 19.97 / 11.66 |
| STOP9 | 37.77 / 19.89 | -2.13 / 11.29 | 5.58 / 11.66 |
| BAL10 | 14.91 / 20.61 | 21.51 / 11.29 | 21.45 / 10.77 |
| BAL30 | 14.91 / 22.45 | 20.36 / 11.74 | 19.00 / 10.34 |
| BAL30_PROJ | 14.91 / 25.13 | 21.51 / 11.74 | 19.97 / 11.21 |
| ELR33 OFF | 33.68 / 22.83 | 13.81 / 14.94 | 16.17 / 11.66 |
| ELR33 ON | 37.77 / - | 14.33 / - | -4.76 / - |
| CATCH2 | 31.52 / 22.08 | 8.74 / 11.29 | 13.02 / 11.66 |

### Interpretation of the completed and running cells

**Weakening reconstruction:** W010 seed 10 selects the pre-injection epoch-3
RAW peak, .88751194 / 23.45% AUC recovery, rather than original D20's 72.70%.
Its late mean .85625763 is still above OFF .83629202, so absence of a selected
peak gain does not mean it had no training effect. W003/W010 seed-11 selected
AUC recoveries are -18.86/-17.46%, with little extra EMA gain.

**STOP9:** asks whether continued encoder reconstruction is needed after the
favorable epoch-9 state. Classification, embedding and decoder training continue
to epoch 20; this is not early stopping. Seed-10 late RAW AUC means are:

| Setup | Mean AUC over epochs 16-20 |
| --- | ---: |
| B5 OFF | .83629202 |
| Original D20 | .87871186 |
| STOP9 | .87602164 |
| ELR33 OFF | .86545552 |
| ELR33 ON | .88026209 |
| CATCH2 | .88676356 |

STOP9 retains much of the conditional late advantage after withdrawal.
It does not preserve the .89355746 peak or improve the original late curve.
The weights and optimizer history already differ from OFF at the switch;
this does not isolate learned physical features from optimizer-memory effects.
Its selected peak precedes withdrawal and is not evidence of an improved recipe.

**ELR33:** seed-10 ON/OFF selected RAW AUCs .89203690/.88882852 differ by
+.00320837 using unrounded saved metrics. A reconstruction effect remains
under this matched LR schedule. Seed-11 ON failed before training; that missing
cell prevents the most important consistency comparison. Delayed EMA gives
seed-10 ON Hbb R50 401.62, but lacks historical matching delayed-EMA anchors.

**CATCH2:** seed 10 reaches a lower peak .89103062 at epoch 13, with much
better late retention than ordinary D20. Seed 11 stays close to OFF. This
helps one trajectory but does not establish a robust solution.

**BAL/projection:** selected seed-10 RAW peaks remain at the pre-injection
epoch 3. Seed-11 effects are small relative to the desired gain. Do not call
this proof that there was no reconstruction gradient; inspect the recorded
coefficients, norms, projections and AdamW probes before diagnosing why.

**Timing cells:** FADE has 11/10 epochs and its selected peaks precede withdrawal.
DELAY6 seed 10 drops to RAW AUC .83763537 at epoch 8; later recovery is unknown.
DELAY6 seed 11, both DELAY9 fits and both SLOW12 fits have not yet committed
validations after reconstruction turns on. Their preliminary baseline-like
scores cannot be credited to the intervention or declared final failures.

## 8. Checkpoint mixing: useful gains also occur with reconstruction OFF

MIX_s10/MIX_s11 evaluate the existing replay's ON and OFF epochs 3/7/9.
Each has 50 registered points: endpoints, parameter mixtures over pairs 3/7
and 7/9 at five coefficients, prediction ensembles, and authentic EMA at 7.
Both evaluations completed. There are no optimizer updates or cross-seed
parameter mixtures.

Parameter mixtures recalibrate BN on registered TRAIN-only rows. Probability
ensembles combine endpoint predictions; they are a distinct diagnostic method,
not a single parameter-averaged classifier. These are not the separate Oscar
five-student FullStat ensemble sweep shown in another IDE tab.

Using the **same 50/50 epoch-3/7 mixture** at both seeds:

| OFF diagnostic | Seed 10 AUC | Seed 11 AUC | Hbb R50 s10 / s11 | Hbb recovery s10 / s11 |
| --- | ---: | ---: | ---: | ---: |
| Original AUC-selected native endpoint | .88687210 | .88724146 | 313.95 / 346.67 | 17.49 / 20.77% |
| Parameter average | .89033541 | .88980507 | 362.00 / 364.48 | 34.80 / 26.39% |
| Prediction ensemble | .89009343 | .89065464 | 351.25 / 377.41 | 30.92 / 30.46% |

These percentages use RAW_BN anchors. They are exploratory validation grid
comparisons, not newly locked finalists or independent confirmation.
The prediction ensemble improves Hbb in both seeds without reconstruction.
Its seed-11 AUC recovery is still only about 5.51%, not the desired large
seed-10 macro-AUC recovery.

For seed 11, ON/OFF parameter midpoints have AUC .88979960/.88980507;
ON/OFF prediction ensembles have .89065498/.89065464 and Hbb 373.44/377.41.
The averaging gain is almost the same with reconstruction OFF. In seed 10,
the ON parameter midpoint is poor: AUC .86514958, below both endpoints.
This is evidence that the straight parameter path crosses poor validation
performance even after the registered BN calibration; it is not a complete
explanation of the original instability. None of the tested seed-10 ON mixtures
or ensembles exceeds its original epoch-9 AUC endpoint.

## 9. Encoder updates: what was measured versus what was only suspected

We explicitly considered whether embedding supervision was washing out the
reconstruction signal. A separate
[encoder-update diagnostic](LUKA_D20_ENCODER_UPDATES_RUNBOOK.md) was implemented
to measure CE, embedding and reconstruction gradients and cloned-state AdamW
counterfactuals on copied full-data states. The observed root was
`runs/d20_encoder_updates_6e7636ad_r1`; inventory showed snapshots and
measurement files. This handoff does not contain a retained numerical probe
table, so no gradient-ratio conclusion is asserted here.

The 600k follow-up also registers TRAIN probes at epochs 1/4/8/10/16/20.
The scalar loss tables we repeatedly viewed are not substitutes for them:

- A small weighted reconstruction loss is not proof of a negligible encoder
  gradient or AdamW update.
- Zero scheduled encoder reconstruction before its onset is intentional.
- Identical selected AUCs do not prove identical weights or zero updates.
- A gradient norm ratio is not the same as the change in an AdamW step;
  optimizer moments and clipping can matter.
- The full-data probe cannot recover the original 600k seed-10 optimizer
  trajectory from selected native weights alone.

Before proposing another gradient-control sweep, inspect the measurements
already produced. Do not describe an uninspected probe as a successful causal
diagnosis or silently substitute a new population/checkpoint.
Old readers can depend on parent payloads now archived by the full-data
retirement. Preserve the original bindings and consult the retirement record
before attempting to restore dependencies or rerun an analysis.

## 10. What we learned, and where our interpretation changed

The recurring pattern was: a strong individual result created hope; a wider
comparison exposed seed dependence or a strong control; another sweep tried
to explain it. The user repeatedly asked for an explanation rather than having
the weak seed dismissed as noise. By the latest discussion, the accumulating
experiments had become frustrating because the central reliability question
remained unresolved.

Several interpretations needed correction:

| Tempting interpretation | More defensible interpretation |
| --- | --- |
| Repeating seed 10 recreates a general method | It establishes execution repeatability in that specific setting |
| Positive recovery means reconstruction helped | Compare to the matched embedding-only control; substantial recovery can preexist reconstruction |
| Lower-LR ON still gets about 45%, so reconstruction is robust | Lower-LR OFF already gets about 45% in seed 10 |
| SHUFFLE losing the gain proves useful offline features were learned | Paired targets matter there, but target changes also change update behavior |
| STOP9 is a stability solution | It retains much late advantage but does not hold the peak or improve late AUC |
| Full-data D20 just needs more epochs | Completed trajectories peak early and mostly follow W5; late training often worsens validation |
| Every failed job is a bad scientific result | Startup, solver and export failures are missing outcomes with specific technical causes |
| One high Hbb value proves the best method | Preserve readout, anchor, selected epoch, population and uncertainty context |

Our current assessment is that reconstruction changes training dynamics and
can yield genuine conditional gains. We have not established whether useful
additional offline structure, optimization regularization or both explain
those gains. Matched same-LR seed-10 effects prevent claiming that changing the
nominal LR alone explains everything. Strong OFF averaging/LR baselines and
poor transfer prevent claiming a dependable reconstruction advantage.

Do not promise that another nearby weight, longer training or larger dataset
will recover 55/65/70% across seeds. Do not declare reconstruction intrinsically
useless either. The practical decision is to reconsider the premise and require
a clear hypothesis and matched controls before expanding the search again.

## 11. Operational failures and storage lessons

These issues cost time and sometimes obscured which results were complete.
They are separate from scientific underperformance.

| Issue | Known outcome / lesson |
| --- | --- |
| Full campaign segmented into five-epoch jobs | A completed segment is not a finished 20-epoch fit. The user prefers one whole-fit job in future; replay/follow-up follow that preference |
| Partial recovery submission/dependencies | An early release failed on a stale dependency. Slurm test-only output printed apparent job IDs, while durable accepted replacement records were empty. Do not treat test-only messages as accepted science jobs |
| EMB0 launcher missing from a fetched commit, then parent-path admission failure | Early attempts never queued science. The later 507a96ac execution is the completed three-seed extension |
| Filesystem `Key has expired` | Refresh Kerberos with `kinit rlyang </dev/tty`; enter secrets only in the user's terminal. This error says nothing about model quality |
| LR1_OFF seed-10 startup segfault | Original job 297966 had zero committed epochs; replacement 314444 completed |
| Full-data R3 EMA export | Original 250467 and retry 314445 failed strict export verification after training. Keep its unpublished stream explicit; do not relax checks to make a result look complete |
| Follow-up startup segfaults | W003_s10 job 329986 on gpu1708 and ELR33_ON_s11 job 329979 on gpu1802 failed with zero scientific epochs. Root cause is unresolved; different nodes do not establish one bad GPU |
| Five-minute `Timeout` stack text | A scheduled non-aborting faulthandler diagnostic. In those startup failures the fatal event was signal 11, not a Slurm timeout |
| Full-validation cache-role bug | Job 332974 passed an outside-validation partition label as a split role and hit the shared sealed-cache guard. The adapter was repaired without weakening that guard; replacement 341316 completed |
| Space growth | Data copies, training states, target banks and test fixtures accumulated. Archive and dependency checks are required before deleting research artifacts; completed local test fixtures need routine cleanup |

The full-validation repair and retirement finish jobs 341316/341318 completed.
The main full-data payloads were archived locally and retired from Hydra,
reclaiming about 6.40 GiB while retaining about 21.6 MiB of JSON/locks.
The original full-data root is therefore **not a live complete checkpoint store**.

Preserve this local archive:

```text
reports/d20_full_retirement/remaining_full_campaign.tar.gz
bytes: 5749612851
SHA256: b459609b59cdf9cb5e1408f98c05ee6b5e786a61417c8c94c27c86a2a877a17f
final receipt: reports/d20_full_retirement/final_retirement_receipt.json
```

It contains the remaining pre-retirement campaign files, not payloads removed
by earlier authorized cleanups. Do not promise that every historical file can
be restored from this archive. The full-data cleanup preserved the 600k parent,
replay, follow-up, shared runtime/data/source and separate EMB0 execution.

The user also authorized deleting local `.tmp`, `tmp` and `artifacts/testing`.
Those exact roots were removed, with about 198.92 GiB observed disk-space
recovery. A 2.4 MiB ZIP preserved their top-level helpers/logs under
`reports/local_test_cleanup_380475a0ceb349a89f41ca15bb987b6d/`.
The dataset and D20 research archive were preserved. Old runbooks referring to
temporary patch files under those deleted folders need fresh source-based
instructions; they are not evidence that a scientific implementation vanished.
Avoid recreating hundreds of GiB of persistent local test checkpoints.

## 12. How a future chat should resume

1. Read this handoff and the applicable immutable execution spec. The shared
   `docs/HANDOFF.md` contains other active chats' unrelated research; preserve it.
2. Refresh follow-up status and saved results. The latest known missing cells
   are W003_s10 and ELR33_ON_s11; the latter is the key missing paired LR test.
   The nine formerly running fits completed in the December 11 snapshot;
   do not treat the December 10 interim table as a current queue view.
3. Review existing TRAIN probes and the completed timing cells before inventing
   more variants. Keep scientific outcomes distinct from execution failures.
4. Agree on the next scientific question with the user. Their current preference
   is to step back from expanding D20 sweeps. They prefer at most three seeds,
   whole-fit jobs, clear controls and no interference with current campaigns.
5. If Hbb R50 becomes a new primary selection objective, register that explicitly.
   Preserve the original AUC-selected results and avoid silent retrospective
   Hbb checkpoint reselection or mixed-readout recovery denominators.

Remote base is `/cs/home/rlyang/hlt_u100_pairs`; the persistent environment is
`environment_pair_hydra_v1/venv`. This chat's direct noninteractive SSH could
not authenticate. The operator ran commands in an authenticated Hydra terminal
or local PowerShell with `C:\Users\22rya\.ssh\id_rsa_brown_cs` interactively.
Do not repeatedly claim remote verification when only a pasted report was read.

For saved follow-up evidence, use the existing production CLI from the pinned
project `code_d20_followup600k_6d3eb20e` after sourcing its absolute common
helper. Relevant read-only commands are:

```text
scripts/luka_d20_followup_hydra.py results --spec <campaign_spec.json> --readout RAW --rejections --references
scripts/luka_d20_followup_hydra.py results --spec <campaign_spec.json> --readout EMA05 --rejections --references
scripts/luka_d20_followup_hydra.py progress --spec <campaign_spec.json>
scripts/luka_d20_followup_hydra.py mix-results --spec <campaign_spec.json>
```

Invoke them with the qualified environment's Python, `-I -u -B`, as shown in
the [runbook](LUKA_D20_600K_FOLLOWUP_RUNBOOK.md). The mixture CLI prints AUC;
class rejection measurements are in `reporting.results(spec)['mixing']`,
under each point's `measurements['R50']`. Existing viewers may hash retained
parent checkpoints even when they do not load a model. Reuse one validated
snapshot when printing several tables to avoid repeated large NFS reads.

Useful sources, relative to the Hydra base:

| Evidence | Location |
| --- | --- |
| Original 600k screen | `runs/balanced_reco_600k_dc5920f0_r1` |
| Controlled replay, complete | `runs/d20_replay600k_c4889444_r1` |
| Current follow-up | `runs/d20_followup600k_6d3eb20e_r1` |
| Full-data record, payloads retired | `runs/d20_full_5af66449_r1` |
| Separate completed EMB0 extension | `runs/d20_emb0_507a96ac_r1` |
| Encoder diagnostic | `runs/d20_encoder_updates_6e7636ad_r1` |
| Completed all-validation audit | `reports/d20_ema22_cache_recovery_f39793d693ef_v1` |

Original 600k/replay teachers, starts, populations and milestone files remain
dependencies. Never delete them just because their training job completed.
Journaled retries must reconcile exact accepted job IDs and preserve active
and completed siblings; do not blindly relaunch a whole campaign.

## Evidence index and limits

Key operator transcripts were hashed locally. Attachment IDs identify the
conversation inputs; a future checkout may not include those local attachments.
The essential observations are transcribed above, and scientific publication
still requires the authenticated underlying reports and appropriate evaluation.

| Evidence | Attachment ID | SHA256 |
| --- | --- | --- |
| First complete seed-10 replay RAW/EMA observations | `43178d35-5d5b-48ae-bf1f-b72d8ad3bc35` | `11db12b083af52f6ef40bb9cf5626d40a5c49e227d1e57988fe6bd13f742bd55` |
| Complete 26-fit replay and earlier follow-up snapshot | `76879b77-b8b1-4fab-9a19-63581acf3c44` | `81fdcc355b5fb3fc9e4745d8d53311506d48c2cb37d5062f5a62072e34d763e2` |
| Eleven-fit follow-up, failure tails, audit and final retirement | `4aa89030-e631-4096-9d5a-65a461da3681` | `faae178817beb1ee086ee0b40d6eb0bb0858221120a7cb56416777c6b7735c17` |
| Latest fifteen-fit snapshot and both mixtures | `1debbcb8-d7ed-4c08-bbda-571c41647768` | `1c14282d22f674960b7c5a4ccda75a84ecab07c54bcc56cfe2e6efbc6fff0899` |
| Final observed 24-fit snapshot, common-window EMA and complete timing curves | `95fee736-5f16-4a17-b6a3-3429a65a62da` | `cbef688cbe2a2615c757846fd9447fb0909fa61d518d404762b3cd7c55ffcdde` |

The December 10 review checked 720 printed rejection/recovery calculations,
all six readouts' 15 complete-fit counts, both 50-point grids and endpoint
equality. The December 11 review checked 1,440 rejection values, 96 Hbb
recoveries, 90 paired AUC deltas, 96 common-window entries, all 20 timing
curves and the 24-published/two-missing completion counts. A verbatim copy
of that final operator transcript is saved under
`reports/d20_followup600k_results_20261211_r1/operator_results.txt`.
Some earlier Hbb anchor counts were reconstructed uniquely from rounded printed
recoveries and integer QCD passing counts, rather than freshly fetched anchor
JSONs. Do not describe that derivation as a new remote artifact audit.
No confidence interval or across-seed significance claim is established here.
Across-seed changes combine teacher and student stochastic realizations; the
two-seed study cannot isolate their respective contributions.
