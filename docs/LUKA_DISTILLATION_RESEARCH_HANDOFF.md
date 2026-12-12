# HLT-only distillation: research results and working explanations

Evidence cutoff: **December 10, 2026**. This is a retrospective for a new chat,
not a new experiment specification or permission to launch jobs.

Read this together with the [experiment ledger](LUKA_DISTILLATION_EXPERIMENT_LEDGER.md).
That document records the marginal, negative, incomplete and technically failed
experiments, including what we cannot yet conclude. The separate
[reconstruction handoff](LUKA_RECONSTRUCTION_RESEARCH_HANDOFF.md) covers the later
particle-reconstruction investigations on different populations and schedules.
The [research premise](HLT_OFFLINE_RESEARCH_PREMISE.md) explains the broader goal.

## 1. What another chat should know first

We train classifiers that deploy on HLT particles only. Richer paired views can
teach the student during training through embeddings, logits, contrastive
matching and soft subclasses. In the standard models below, these auxiliary
heads are removed at inference. They shape the native HLT representation; their
predictions are not additional inputs to the deployed classifier.

On the **original, naturally sampled 3M TRAIN / 500k validation FullStat split**,
the main progression in selected validation AUC recovery was:

| HLT-only method | AUC recovery | Main observation |
| --- | ---: | --- |
| Original logit-only coarse ladder endpoint | 12.79% | A useful but relatively modest endpoint improvement |
| Predict original U100 embedding, weight 5 | 24.41% | Strong single-target representation baseline |
| Four original teacher embeddings, total weight 5 | 28.54% | Multiple representation targets helped in this comparison |
| Previous split-head DE000 | 31.93% | Multiple embeddings plus separate teacher-logit heads |
| Multi3 embedding prediction | 31.87% | Similar AUC without auxiliary logit KD |
| Multi3 + pure-OFFLINE contrastive matching | 34.57% | A clearer improvement over its embedding-only predecessor |
| Multi3 + contrastive + subclasses | 34.73% | Only a small additional AUC improvement |
| Six-teacher + contrastive + subclasses | 34.92% | Highest confirmed individual AUC in this original-split inventory |
| Fixed 50/50 six-teacher + Multi3+C ensemble | 38.86% | The larger remaining gain came from combining predictions |

The fixed two-model ensemble subsequently obtained **39.66% AUC recovery on the
1.5M held-out test jets**, with a reported pointwise 95% interval of
**[38.39%, 40.92%]**. Its test Hbb R50 was **888.72**, corresponding to
**27.29% rejection recovery [20.40%, 34.92%]**. These are different metrics;
39.66% AUC recovery does not imply 39.66% Hbb rejection recovery.

This is not evidence that every successive ingredient helps reliably. Most
development comparisons are one seed, reuse historical controls, and have been
inspected adaptively. The tiny subclass/six-teacher increments need replication.
The two new seeds per student are intended to assess that variation; completed
results for those four fits are not present in the evidence used here.

## 2. Evidence, authority and comparison boundaries

Method definitions below come from the linked scientific plans and code.
Measured numbers come from operator-pasted Oscar reports and the conversation,
including three locally inspected transcripts identified in section 13. This
documentation pass did not connect to Oscar, load checkpoints, rehash remote
prediction payloads or rerun inference. A reported prior check is not a fresh
verification by this document.

Some implementation plans retain old status statements such as “not yet
queued,” and training plans say that final test remains sealed. Later completed
operator reports supersede those statements about execution status, **not the
scientific recipe**. The original fixed-ensemble test was explicitly locked
and subsequently evaluated. This does not open every other campaign's test set.

| Population / campaign family | Training and evaluation meaning | Comparison rule |
| --- | --- | --- |
| Original natural FullStat | 3,000,000 TRAIN; 500,000 validation; 1,500,000 final test; 105,325 unused | Main leaderboard in this document |
| Original-data class/pT-balanced ladder | 2,425,536 eligible TRAIN rows and draws/epoch, offline pT in [200,2000) GeV; original natural 500k validation | Uses newly trained balanced anchors; do not compare recovery percentages directly with original anchors |
| Smaller screening studies | Different jet counts, schedules and sometimes data | Motivated recipes; their absolute metrics are not FullStat results |
| Later six-class / Run 2 / EMA campaigns and Hydra reconstruction work | Different populations, sampling, batch sizes, schedules or readouts | Follow their own plans and the reconstruction handoff; do not splice into this leaderboard |

The original FullStat uses paired simulated HLT/offline views. It must not be
described as the repository's initial `fixed_hlt_v3_track_dominant_proxy`, nor
as a measurement on collision data. Exact jet-row membership is authenticated
by the workflows; event-level independence and overlap with older trials were
not established in the reports. Statistical intervals below inherit that limit.

## 3. Names that are easy to confuse

| Name | Meaning here |
| --- | --- |
| M0HLT | Original native HLT-only CE baseline |
| OFFLINE | Pure offline-input classifier; upper reference and training teacher |
| Original U100 / COARSE_U100 | A privileged coordinate of the original homotopy ladder, with its own selected teacher; not the pure OFFLINE classifier |
| U100-w5 | An **HLT-only student** predicting that original COARSE_U100 teacher's embedding; it does not consume U100 particles at deployment |
| Hybrid UE100 | A later privileged-input model from the hybrid embedding/logit ladder, trained after UE000; not original COARSE_U100 |
| DE066 / DE033 | Intermediate descending-coordinate models retaining offline contribution; several campaigns have distinct models with these names |
| DE000 / D000 | An HLT-input endpoint, not a unique checkpoint identity; the campaign and recipe must also be named |
| CONCAT | Privileged teacher trained on the combined HLT and offline particle multiset |
| FUSION | Privileged teacher with cross-attention from HLT to offline representations |
| Multi3 | HLT student predicting **original U100, CONCAT, FUSION** embeddings |
| Multi3+C | The same family plus contrastive matching to **pure OFFLINE** jets |
| Six-teacher | HLT student predicting embeddings and auxiliary logits of **OFFLINE, CONCAT, FUSION, hybrid UE100, previous split-head DE066, previous split-head DE033** |

In particular, the historical Multi3 embedding trio was **not**
OFFLINE/CONCAT/FUSION. Pure OFFLINE supplied its contrastive target bank. The
six-teacher experiment explicitly replaced original U100 with pure OFFLINE in
the primary embedding trio, then added the three newer ladder teachers.

## 4. Original natural FullStat: selected validation metrics

All rows below use the same original natural 500,000 validation jets and the
original M0HLT/OFFLINE anchors. Checkpoints were selected by validation AUC
with their registered tie-breaks. Accuracy and rejection are measured at that
checkpoint, not separately maximized over epochs.
Here AUC means the registered macro one-vs-rest AUC across the eleven classes.

| Model | Selected epoch | Validation AUC | AUC rec.% | Accuracy | Acc rec.% |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0HLT | 14 | 0.96552387 | 0.00 | 0.861036 | 0.00 |
| OFFLINE | 14 | 0.96980545 | 100.00 | 0.871456 | 100.00 |
| Direct logit KD, DIRECT_D000 | 20 | 0.96602829 | 11.78 | — | — |
| Original logit ladder, COARSE_D000 | 18 | 0.96607132 | 12.79 | — | — |
| Final-rung logit KD + OFFLINE embedding, EMBED_D000 | 18 | 0.96610002 | 13.46 | — | — |
| CE + pure-OFFLINE embedding, weight 50 | 17 | 0.96650527 | 22.92 | — | — |
| CE + original U100 embedding, weight 5 | 16 | 0.96656917 | 24.41 | 0.863176 | 20.54 |
| Four original embeddings, total weight 5 | 16 | 0.96674595 | 28.54 | — | — |
| U100-w5 + frozen-readout CE | 14 | 0.96638719 | 20.16 | 0.862738 | 16.33 |
| Previous split-head DE000 | 16 | 0.96689090 | 31.93 | 0.863794 | 26.47 |
| Fine-tail DE000, after DE011 | 20 | 0.96688543 | 31.80 | 0.864010 | 28.54 |
| Fine-tuned fine-tail DE000 | +6 | 0.96690863 | 32.34 | 0.864080 | 29.21 |
| Multi3 | 17 | 0.96688831 | 31.87 | 0.863890 | 27.39 |
| Multi3 + contrastive 0.3 | 17 | 0.96700391 | 34.57 | 0.864114 | 29.54 |
| Multi3 + contrastive 0.3 + subclass 0.5 | 17 | 0.96701074 | 34.73 | 0.864072 | 29.14 |
| Multi3 + contrastive 0.6 + subclass 0.5 | 17 | 0.96698761 | 34.19 | 0.864232 | 30.67 |
| Six-teacher, subclass 0.5 | 17 | 0.96701898 | 34.92 | 0.864254 | 30.88 |
| Six-teacher, subclass 0 | 16 | 0.96697273 | 33.84 | 0.864024 | 28.68 |
| Fixed equal-logit six-teacher + Multi3+C | 17 + 17 | 0.96718757 | 38.86 | 0.864720 | 35.36 |

An em dash means this handoff does not have that measured value, not zero.
The standalone OFFLINE-embedding sweep originally specified its own matched
lambda-zero control for recovery. Its 22.92% above is a **historical-anchor
re-expression**, using original M0HLT for this common table; it does not replace
the sweep's prescribed matched-control comparison.

Original FullStat fits generally used 20 epochs, batch 128, AdamW, two-epoch
warmup and cosine decay, peak LR 3e-4 and floor 1.5e-5. Teachers and students
were not all equally expensive: a multi-stage ladder costs several fits,
whereas a final native student still deploys as one network. Fine-tuning adds
training, and the ensemble deploys two student networks.

## 5. What each successful family actually learned

### 5.1 Representation prediction

Let `h` be the student's native 128-dimensional pre-classifier vector. For
teacher `t`, obtain the frozen selected teacher's native representation and
standardize it with that teacher's **TRAIN-only** mean and standard deviation:

```text
z_t = (teacher_embedding_t - TRAIN_mean_t) / max(TRAIN_std_t, 1e-3)
E_t = mean over jets and dimensions of SmoothL1_beta1(g_t(h), z_t)
```

Population moments are accumulated in FP64 and targets stored in FP32. Each
teacher has its own `128 -> GELU -> 128` predictor. Teacher axes are not
averaged: separately trained representations need not share a coordinate basis.
Targets are detached, and only the student's predictor and encoder learn.

The [U100-w5 plan](plans/LUKA_FULLSTAT_U100_EMBEDDING_PLAN.md) uses
`CE + 5 E_U100`. The [four-teacher plan](plans/LUKA_FULLSTAT_MULTITEACHER_PLAN.md)
uses `CE + 1.25 (E_OFFLINE + E_U100 + E_D066 + E_D033)`, where all three
non-OFFLINE teachers belong to the original logit ladder. That comparison
keeps the embedding coefficient sum at five and improved AUC recovery from
24.41% to 28.54%. It is evidence for useful multiple targets in this setting,
not proof that every additional teacher improves generalization.

The earlier [final-rung embedding experiment](plans/LUKA_FULLSTAT_LAST_EMBEDDING_PLAN.md)
was different: `0.25 CE + 0.75 KD_D033 + 0.3 E_OFFLINE` on the same prediction
head as KD. It improved only from 12.79% to 13.46% recovery. Its much weaker
embedding coefficient and different objective mean it does not contradict the
later CE + embedding results.

### 5.2 Hybrid and split-head descending ladders

The [hybrid ladder](plans/LUKA_FULLSTAT_HYBRID_EMBEDDING_PLAN.md) used
`0.25 CE + 0.75 KD_predecessor + (5/N) sum E_t`. CE and KD acted on the same
classification logits. It trained fresh models down privileged coordinates;
it was not progressively modifying one model's input distribution in place.

The [split-head ladder](plans/LUKA_FULLSTAT_SPLITHEAD_PLAN.md) separated tasks:

```text
native classifier:      0.5 CE
teacher-logit heads:    (0.5/N) sum_t KD_t
embedding predictors:  (5/N)   sum_t E_t
```

Here `KD_t = T^2 KL(q_t(T) || p_t(T))`, `T=2`, with one T-squared factor,
class-summed and batch-mean reduced. The separate teacher-logit heads send
gradients into the shared encoder, but their outputs are discarded at inference.
They do not directly force the deployed CE classifier to imitate teacher logits.

The endpoint predicts OFFLINE, hybrid UE100, new split-head DE066 and new
split-head DE033. Its 31.93% AUC recovery became the “previous best DE000.”
The comparison against earlier embedding/logit experiments changed teacher sets
and losses as well as head placement; the entire gain cannot be credited to
splitting heads alone.

Intermediate results were much larger: previous split-head DE066 reached
0.96954264 AUC, about 93.9% recovery, versus original logit D066 at 0.96897645,
about 80.6%. **DE066 still has privileged input.** Neither is an HLT-only endpoint.

### 5.3 Finer ladder steps and late fine-tuning

The [fine-tail campaign](plans/LUKA_FULLSTAT_FINE_TAIL_PLAN.md) inserted
DE022 and DE011 at **2/9 and 1/9 offline contribution**, not decimal 22%/11%.
It used native CE 0.5, total auxiliary logit coefficient 1, total embedding
coefficient 40, T=2 and no relational loss. Every rung started afresh.

| Stage | Embedding and auxiliary-logit teachers | Selected AUC |
| --- | --- | ---: |
| DE022 | OFFLINE, hybrid UE100, previous split-head DE066, previous split-head DE033, M0HLT | 0.96860553 |
| DE011 | The same five plus new DE022 | 0.96818666 |
| DE000 | The same six plus new DE011 | 0.96688543 |

Teacher coefficients were divided equally within each total. The final drop
from DE011 to DE000 was about 0.001301 AUC, compared with 0.000419 from DE022
to DE011. Smaller coordinate steps did not remove the endpoint difficulty.
This suggests residual privileged input is especially valuable, but does not
measure an irreducible HLT information bound: optimization, architecture and
target predictability are still possible limitations.

The [late fine-tune](plans/LUKA_FULLSTAT_FINETUNE_PLAN.md) started from this
fine-tail DE000's selected epoch 20, not from the older split-head endpoint.
Its seven auxiliary heads were reconstructed and calibrated for three TRAIN
passes with the native model frozen. Ten additional native-training epochs
used fresh AdamW state and cosine LR 1.5e-5 to 1.5e-6, with the same losses.
The unchanged initializer remained eligible for selection. Added epoch six
reached 32.34% recovery, up **0.54 percentage points** from 31.80%.
It was a small improvement, not a continuation that unlocked a large new gain.

### 5.4 Multi3: richer teacher diversity

The [multiview plan](plans/LUKA_FULLSTAT_MULTIVIEW_PLAN.md) trains two teachers
before the HLT student:

- **CONCAT:** a combined multiset of all HLT and offline particles, without
  explicit view identifiers, deduplication or matching. Shared transforms and
  canonical ordering avoid adding an explicit source label. This does not
  guarantee source is statistically unidentifiable from particle features.
- **FUSION:** a two-stream teacher where HLT queries attend to offline keys and
  values after blocks 2, 4, 6 and 8. The target is its final enriched HLT-stream
  128-vector. The full teacher still requires offline inputs.

CONCAT reached validation AUC **0.97076492 at epoch 14**, exceeding pure OFFLINE's
0.96980545. That establishes a useful privileged teacher, not an HLT-deployable
improvement. Its reported fit took about 22h27m. FUSION's training/export attempt
ran about 42h15m before an export failure; recovery preserved the trained model.
No final selected FUSION AUC is asserted here because it is absent from the
inspected result excerpts.

The student objective is:

```text
CE + (10/3) * (E_original_U100 + E_CONCAT + E_FUSION)
```

It reached 31.87% AUC recovery. Compared with U100-w5, this changes **both**
teacher diversity and total embedding coefficient, from five to ten. We cannot
assign the whole approximately 7.45-point recovery gain to diversity alone.

### 5.5 Contrastive matching to pure OFFLINE jets

The [contrastive plan](plans/LUKA_FULLSTAT_MULTI3_CONTRASTIVE_PLAN.md) adds
an independent query head on `h`. The student must rank its paired pure-OFFLINE
TRAIN jet above other offline jets, using normalized query/key dot products
with temperature 0.1. Keys derive from the standardized OFFLINE embedding bank.

Each query has its paired positive and 1,024 distinct negatives: 512 from a
class-balanced global component, 256 from the same class, and 256 mined from
other classes. Cross-class mining starts with 4,096 balanced proposals and uses
ranks 257–1,024 rather than the nearest 256. Identity exclusions, deterministic
tie-breaking and registered random streams matter to reproducing this objective.
Event exclusions are used when authenticated grouping exists; jet identities
alone do not prove event independence.

```text
L_Multi3+C = CE + (10/3) sum_{U100,CONCAT,FUSION} E_t + 0.3 r C_OFFLINE
```

`r` is the registered update-based ramp to one over three epochs. There is no
contrastive loss against CONCAT or FUSION in this campaign. Validation and
test rows do not supply keys or mining candidates.

This raised selected AUC from 0.96688831 to 0.96700391, approximately **2.70
recovery points**. The epoch-by-epoch gain was present throughout the reported
20-epoch trajectory, stronger evidence of a useful direction than a lone
favorable epoch, but still not an independent-seed significance test.

Speed work preserved the intended candidates and objective: cached frozen
teacher outputs, resident keys, deterministic GPU mining, persistent CPU
workers and bounded lookahead. It did not shorten training or silently crop
particles. The code's parity checks do not constitute a universal runtime
guarantee across GPUs or filesystems.

### 5.6 Soft within-class subclasses

The [subclass developer guide](LUKA_FULLSTAT_SUBCLASS_DEVELOPER_GUIDE.md)
documents the full implementation. These are **jet subclasses**, not particle
clusters and not a cascade conditioned on the student's predicted class.

TRAIN-only descriptors combine the standardized pure-OFFLINE 128-vector with
ten standardized teacher logit margins relative to the true TRAIN class.
Feature blocks are scaled by `sqrt(0.75/128)` and `sqrt(0.25/10)`. The margins
are reconstructed with the frozen teacher readout from the cached embedding
and its saved normalization; this is not a new label source from validation.

MiniBatchKMeans fits ten QCD prototypes and five prototypes for each of the ten
signal classes: **60 total outputs**. Within a class, squared prototype distances
become soft assignments. TRAIN-only temperature calibration targets median
maximum assignment probability 0.8. The student has a linear 128-to-60 head;
only the true TRAIN class's group enters that jet's conditional KL loss.
There is no global 60-way competition and no hard requirement of equal subclass
occupancy. The true class is supervision, never a deployable input.

```text
L_subclass = L_Multi3+C + 0.5 r S
```

Selected AUC improved by only **0.00000683**, from 34.57% to 34.73% recovery.
Accuracy at the AUC-selected checkpoint was slightly lower. It is reasonable
to retain this as a promising small addition, but not to advertise a robust
large gain or claim that clustering solved the transfer bottleneck.

Doubling contrastive weight to 0.6 while retaining subclass 0.5 reduced AUC
recovery to **34.19%**, though selected-checkpoint accuracy improved. The original
0.3 coefficient was retained for the later six-teacher experiment.

### 5.7 Six teachers: exact combined objective

The [six-teacher plan](plans/LUKA_FULLSTAT_SIX_TEACHER_PLAN.md) uses separate
embedding and teacher-logit heads for each teacher, alongside the native CE head:

| Teacher | Embedding coefficient | Auxiliary logit KD coefficient |
| --- | ---: | ---: |
| Pure OFFLINE | 10/3 | r/6 |
| CONCAT | 10/3 | r/6 |
| FUSION | 10/3 | r/6 |
| Hybrid UE100 | 5r/3 | r/6 |
| Previous split-head DE066 | 5r/3 | r/6 |
| Previous split-head DE033 | 5r/3 | r/6 |

```text
L_six = CE
      + (10/3) sum_{OFFLINE,CONCAT,FUSION} E_t
      + (5r/3) sum_{UE100,DE066,DE033} E_t
      + (r/6) sum_{all six} KD_t
      + 0.3 r C_OFFLINE + 0.5 r S
```

At plateau, embedding coefficients sum to 15 and auxiliary KD coefficients
sum to one. T=2 and its square is applied once. Pure-OFFLINE contrastive
matching and the existing frozen subclass targets are retained. Original U100,
M0HLT, DE022 and DE011 are **not** teachers in this model.

```mermaid
flowchart LR
    x[HLT particles] --> h[Native HLT encoder: h]
    h --> ce[Native class logits: CE]
    h --> e[Six embedding predictors]
    h --> k[Six teacher-logit heads]
    h --> q[Offline contrastive query]
    h --> s[Conditional subclass head]
    ce --> out[Deployment prediction]
```

All branches other than the native classifier are training-only. The six-teacher
model reached **34.92%**, just **0.19 recovery points above the subclass model**.
This is not an isolated test of logit KD: the embedding trio changed, three
targets were added and the embedding coefficient sum increased as well.

## 6. What the diagnostics actually established

At epoch 10 of six-teacher training, mean weighted losses were CE 0.398931,
embedding 0.979508, KD 0.125160, contrastive 0.878135 and subclass 0.202849.
These objective values cannot be compared as if they were gradient magnitudes.

The first training batch of that epoch also supplied gradients over the native
encoder **and classifier**, with CE gradient norm 0.794032:

| Term | Coefficient-scaled gradient norm / CE norm | Cosine with CE |
| --- | ---: | ---: |
| KD / OFFLINE | 0.0788 | +0.3394 |
| KD / CONCAT | 0.0780 | +0.5317 |
| KD / FUSION | 0.0698 | +0.4767 |
| KD / UE100 | 0.0913 | +0.3118 |
| KD / DE066 | 0.0909 | +0.2245 |
| KD / DE033 | 0.1132 | +0.2445 |
| Embedding / OFFLINE | 0.3525 | +0.1502 |
| Embedding / CONCAT | 0.5436 | -0.0222 |
| Embedding / FUSION | 0.5302 | +0.0522 |
| Embedding / UE100 | 0.3110 | +0.0291 |
| Embedding / DE066 | 0.4065 | -0.0514 |
| Embedding / DE033 | 0.7100 | +0.0096 |
| Contrastive | 0.7451 | -0.0238 |
| Subclass | 0.4699 | -0.3321 |

This suggested testing whether subclass gradients were hurting CE optimization.
The resulting [subclass-off ablation](plans/LUKA_FULLSTAT_SIX_TEACHER_S0_PLAN.md)
kept the recipe, targets, head construction and seeds but set subclass weight
to zero. It achieved **33.84%**, below the parent's **34.92%**.

That result changes the interpretation: a negative cosine on one batch was not
proof of harmful supervision. It can reflect a competing but useful training
constraint. Nor do six individual KD gradient norms add to the norm of their
sum. Useful next diagnostics would average encoder-only and classifier-only
gradients over multiple TRAIN batches and measure actual optimizer updates;
they are proposals, not measurements already performed for this campaign.

## 7. Rejection metrics: where the rankings change

Recovery for any metric `M` is:

```text
100 * (M_student - M_M0HLT) / (M_OFFLINE - M_M0HLT)
```

For rejection, this is computed separately for every signal class, efficiency
and pT bin. `R50` means inverse QCD acceptance at 50% signal efficiency, using
`p(signal)/(p(signal)+p(QCD))`. Thresholds use the descending signal rank, with
ties included. Decimal rejection values are expected: `R = N_QCD / N_pass`.
Zero passing QCD is censored, not a measured infinite rejection. Undefined or
nonpositive anchor gaps are not assigned finite recovery percentages.

### Original validation: R50

These rounded values retain the original AUC-selected checkpoints.

| Class | M0HLT | OFFLINE | U100-w5 | Multi3 | Multi3+C | Six-teacher | Fixed ensemble | Ensemble rec.% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| X_bb | 724.8 | 1244.2 | 757.1 | 792.5 | 806.2 | 816.8 | 829.5 | 20.2 |
| X_cc | 156.5 | 227.7 | 174.3 | 175.3 | 180.2 | 177.4 | 183.4 | 37.8 |
| X_ss | 63.2 | 76.7 | 68.6 | 69.8 | 70.7 | 70.1 | 70.8 | 56.3 |
| X_qq | 57.6 | 65.8 | 61.4 | 61.3 | 61.5 | 60.9 | 61.8 | 51.4 |
| X_gg | 29.8 | 33.5 | 30.5 | 31.1 | 31.1 | 31.3 | 31.3 | 40.5 |

Recovery uses unrounded stored metrics, so recalculation from this rounded
table can differ. The other five signal classes had censored ensemble rejection
and unresolved recovery; they are not evidence of a measured 100% recovery.

### Original validation: R30

| Class | M0HLT | OFFLINE | U100-w5 | Multi3 | Multi3+C | Six-teacher | Fixed ensemble | Ensemble rec.% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| X_bb | 3010.2 | 5832.2 | 3589.1 | 4147.4 | 3808.8 | 3848.1 | 3770.3 | 26.9 |
| X_cc | 676.2 | 964.5 | 727.6 | 787.5 | 748.0 | 742.1 | 777.6 | 35.2 |
| X_ss | 240.7 | 306.0 | 261.4 | 266.4 | 270.3 | 266.6 | 270.3 | 45.4 |
| X_qq | 221.7 | 259.2 | 239.4 | 241.0 | 239.4 | 240.8 | 244.4 | 60.7 |
| X_gg | 98.8 | 115.8 | 103.3 | 104.6 | 105.1 | 104.5 | 107.3 | 49.8 |

Adding contrastive matching improved AUC and several R50 values, but reduced
Hbb and Hcc R30 relative to embedding-only Multi3. Equal-logit ensembling also
reduced Hbb R30 relative to either of its two components on validation. These
are real qualifications to “better”; AUC integrates ranking over many thresholds
and classes rather than optimizing one operating point.

The fine-tail endpoint had Hbb R50 **825.80**, slightly above six-teacher's
816.77 despite lower AUC. Its fine-tuned continuation had Hbb R50 **822.17**,
again showing that the selected-AUC gain did not improve every rejection value.

## 8. Fixed two-model ensemble and held-out test

The confirmed ensemble is exactly **six-teacher subclass-on + Multi3+C without
subclasses**, using selected epoch 17 from each and fixed equal logit weights.
It is not six-teacher + the subclass model, not a checkpoint average, and not
the five-model weight search.

Saved probability fusion computes `softmax(0.5 log p_six + 0.5 log p_multi3)`.
With positive probabilities this equals averaging logits up to row-wise
constants and saved precision. It is not arithmetic probability averaging.
The reported validation evaluation found no stored zero probabilities.

The locked test report used the same original anchors and 1.5M test rows.
The report job completed; these are no longer just preliminary validation logs.

| Model | Test AUC | AUC rec.% [95% interval] | Test accuracy | Acc rec.% [95% interval] |
| --- | ---: | --- | ---: | --- |
| M0HLT | 0.96545875 | 0 | 0.86143600 | 0 |
| OFFLINE | 0.96977913 | 100 | 0.87138133 | 100 |
| Multi3+C | 0.96698918 | 35.42 [34.11, 36.73] | 0.86441733 | 29.98 [27.61, 32.34] |
| Six-teacher | 0.96699802 | 35.63 [34.39, 36.87] | 0.86461667 | 31.98 [29.67, 34.29] |
| Fixed ensemble | 0.96717205 | 39.66 [38.39, 40.92] | 0.86494333 | 35.27 [32.96, 37.57] |

### Unbinned test R50

| Class | M0HLT R50 | OFFLINE R50 | Ensemble R50 | Recovery % [95% interval] | Signal jets | Passing QCD |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| X_bb | 738.65 | 1288.60 | 888.72 | 27.29 [20.40, 34.92] | 50,450 | 1,260 |
| X_cc | 157.01 | 240.20 | 181.99 | 30.03 [25.25, 35.97] | 50,741 | 6,153 |
| X_ss | 67.50 | 79.88 | 73.53 | 48.73 [38.25, 58.87] | 50,767 | 15,229 |
| X_qq | 60.41 | 70.12 | 65.26 | 49.96 [39.21, 60.15] | 50,739 | 17,159 |
| X_gg | 30.71 | 34.36 | 32.52 | 49.47 [39.68, 59.87] | 52,957 | 34,436 |

Every unbinned row uses 1,119,791 QCD jets. The remaining five signal classes
have censored ensemble rejection and no resolved finite recovery in the report.

### Unbinned test R30

| Class | M0HLT R30 | OFFLINE R30 | Ensemble R30 | Recovery % [95% interval] | Passing QCD |
| --- | ---: | ---: | ---: | --- | ---: |
| X_bb | 2916.12 | 5772.12 | 3589.07 | 23.56 [14.16, 36.25] | 312 |
| X_cc | 676.20 | 1098.91 | 814.99 | 32.83 [24.05, 41.43] | 1,374 |
| X_ss | 256.66 | 318.67 | 283.71 | 43.62 [31.71, 55.91] | 3,947 |
| X_qq | 225.40 | 263.48 | 244.98 | 51.41 [36.63, 70.41] | 4,571 |
| X_gg | 100.16 | 118.46 | 108.77 | 47.05 [35.98, 58.00] | 10,295 |

### What the uncertainty estimates mean

The [test contract](contracts/LUKA_FULLSTAT_ENSEMBLE_TEST.md) uses paired
stratified resampling for rejection: the same resampled rows are used across
models and anchors, and signal thresholds are recomputed within each replicate.
There are 2,000 bootstrap replicates. AUC/accuracy recovery use the registered
paired influence/delta treatment. These are pointwise finite-sample intervals,
conditional on the trained models and the class/bin counts. They are not
training-seed, detector-systematic or simultaneous confidence bands.

The pT report uses **offline jet pT**, restricting both signal and QCD to each
400-GeV bin from 200 to 3000 GeV and recomputing its own efficiency threshold.
The test Hcc R50 recovery was 28.58% [18.10,40.10] at 1400–1800,
15.58% [4.28,29.87] at 1800–2200 and 42.96% [20.10,79.34] at 2200–2600 GeV.
Thus the previously discussed validation upturn in 1800–2200 did not reproduce
as the same test pattern. The paired 1800–2200 minus 1400–1800 contrast was
-13.00 recovery points [-28.90,4.77]. Do not infer bin significance simply by
looking at separate error-bar overlap, or ignore the multiple comparisons.

Some bin recoveries have unresolved intervals because the OFFLINE–HLT gap is
small/nonpositive or resampling produces censored rejection. Dropping undefined
replicates would hide this instability. Report the underlying rejection,
counts and unresolved status rather than manufacturing a finite error bar.

## 9. Equal class / pT sampling: a separate result

The original 3M TRAIN sample was not class-balanced:

| Class | TRAIN jets |
| --- | ---: |
| QCD | 2,239,583 |
| X_bb | 100,899 |
| X_cc | 101,484 |
| X_ss | 101,533 |
| X_qq | 101,478 |
| X_gg | 105,913 |
| X_ee | 48,525 |
| X_mm | 48,020 |
| X_tauhtaue | 38,617 |
| X_tauhtaum | 37,728 |
| X_tauhtauh | 76,220 |

The pT audit found empty or very sparse class/bin cells over the full support.
Uniform sampling over all those cells was impossible without changing support.
Even [200,2300) GeV with 100-GeV bins implied about 98 appearances per epoch
for a jet in the sparsest tau-electron cell at three million draws.

The approved simpler campaign used **[200,2000) GeV, 18 bins of 100 GeV,
11 classes, equal expected probability per class/bin cell**, with replacement.
Each epoch drew 2,425,536 exposures from 2,425,536 eligible TRAIN jets. Draws
are not unique jets: some QCD jets are skipped and signals can repeat; this
does not create independent augmented views. Sampling uses offline pT even
for HLT-only students, solely to choose TRAIN examples.

It trained new OFFLINE, M0HLT, CONCAT and a UE100 → DE050 → DE000 ladder.
Evaluation stayed on the original natural 500k validation jets, including
outside-cut jets. This changed class prior, pT support, exposure frequency and
effective coverage together.

| Balanced campaign model | Selected epoch | Natural-validation AUC | Recovery against balanced anchors |
| --- | ---: | ---: | ---: |
| M0HLT | 5 | 0.95082574 | 0% |
| OFFLINE | 5 | 0.95493031 | 100% |
| Initial balanced DE000 | 7 | 0.95177112 | 23.03% |
| Balanced DE000 with main-head KD | 7 | 0.95290710 | 50.71% |

The [main-head KD follow-up](plans/LUKA_FULLSTAT_BALANCED_MAIN_KD_PLAN.md)
replaced native CE by **0.25 CE + 0.75 KD from DE050 on the deployed logits**.
It retained total embedding coefficient 10, total auxiliary-head KD coefficient
one over four teachers, and OFFLINE contrastive coefficient 0.3 with its ramp.
It improved this balanced endpoint substantially. It does not establish that
50.71% is better absolute performance than the natural six-teacher model.

At that balanced model's selected epoch, Hbb R50 was 467.7 versus balanced
HLT 434.0 and OFFLINE 629.4: **17.3% R50 recovery**, despite 50.71% AUC recovery.
Balanced OFFLINE accuracy was 0.679156, below balanced HLT's 0.688636, so the
accuracy-recovery denominator was nonpositive and reported unavailable.

A plausible explanation for the much lower natural-validation accuracy is a
class-prior mismatch, alongside changed coverage and repeated rare jets.
But prior mismatch alone does not prove the cause of the lower AUC/rejection.
We did not isolate these factors or demonstrate that pT balancing is inherently
bad. Later new-data/EMA experiments must be assessed separately.

## 10. Working theories, with their limits

These are research hypotheses, not established mechanisms or a measured ceiling.

| Hypothesis | Evidence consistent with it | What prevents a stronger claim / useful discriminator |
| --- | --- | --- |
| Embedding targets transfer within-class information missing from a small class-logit vector | U100-w5 and multi-embedding models outperform original direct/ladder logit KD | Recipes and weights differ; compare matched logit-only and embedding-only objectives, and probe predictability of teacher features |
| Multiple views give complementary constraints | Four-target embeddings improve over U100-w5; Multi3 is strong; two-student ensemble improves further | Multi3 also doubles embedding weight; teacher quality, target diversity and coefficient effects are confounded |
| Contrastive ranking complements coordinate regression | Multi3+C improves AUC over Multi3 across the reported trajectory | Ranking/instance information may favor some ROC regions over Hbb/Hcc R30; same-class negatives can compete with class invariance |
| Subclasses provide useful local class structure | Small Multi3 AUC gain; removing subclasses from six-teacher hurts by 1.08 recovery points | Original gain is tiny and accuracy can move oppositely; repeat seeds and test cluster stability/HLT predictability |
| Six-teacher supervision is largely redundant with existing objectives | Adding three teachers and logits brings only a small AUC increment | The change also swaps U100 for OFFLINE and changes embedding weight; only controlled component ablations can separate redundancy from optimization conflict |
| Auxiliary KD can be absorbed by task-specific heads without strongly changing deployed class boundaries | KD gradients in the sampled six-teacher batch were individually small; direct main-head KD helped the separate balanced campaign | No encoder-only multi-batch attribution or equivalent natural-split main-head ablation has established this mechanism |
| Residual offline inputs carry information difficult to infer from HLT | The final DE011→DE000 loss is much larger than the preceding step | This is not a Bayes-error measurement; better representation, optimization or targets might still help |
| Teacher targets can demand details not recoverable from HLT | Stronger weights and more objectives do not yield proportional gains | Need held-out TRAIN diagnostics of target residuals, information content and gradient/update behavior |
| The fixed ensemble reduces complementary model errors | Both validation and locked test AUC/accuracy exceed either component | It costs two networks; it is not evidence for seed robustness or universal improvement at every operating point |
| Frozen teacher-readout CE overconstrains predicted teacher coordinates | Readout-CE underperforms U100-w5 in AUC/accuracy | A teacher's decision boundary may be mismatched to imperfectly reconstructed features; weight, schedule and calibration remain alternative explanations |
| Late fine-tuning had little remaining optimization headroom | Ten extra epochs added only 0.54 recovery points | Different schedules/objectives might behave differently; cannot infer an absolute information ceiling |

Earlier advice to remove subclasses based on one negative gradient cosine did
not survive the actual ablation. Preserve that lesson. Similarly, the original
hope that a historical “mid-20s to low-30s” gain from a larger KD recipe would
add another five points to an already strong model assumed independent benefits
that the experiments did not establish.

## 11. Pending work and what not to claim yet

The [seed-repeat campaign](plans/LUKA_FULLSTAT_SEED_REPEATS_PLAN.md) specifies
fresh Multi3+C and six-teacher students at seeds **1101 and 1102**, four fits
total, with frozen historical teachers and subclass prototypes. It measures
student training variation conditional on those teachers. It is not a complete
multi-seed retraining of every teacher in the ladder. Preparation job 10394515
was reported completed; no completed four-fit scientific result table is
available in the evidence used here.

The [five-model validation sweep](LUKA_FULLSTAT_ENSEMBLE_SWEEP_RUNBOOK.md)
uses six-teacher, Multi3+C, Multi3+C+subclasses, fine-tuned DE000 and previous
split-head DE000. It searches 1,001 simplex weights at 0.1 increments, including
zero weights, prioritizing equal-class mean **linear R50 recovery over the five
hadronic signals**. The other signals remain in detailed outputs but their
censored anchor gaps cannot define this finite objective.

Its first job failed on an old receipt filename before evaluating candidates.
The compatibility repair is recorded in HANDOFF. The user described the rerun
as underway; this document has neither its new job binding nor its outcome.
Do not report a best five-model ensemble yet. This adaptive validation search
was proposed **after the fixed ensemble's test results were seen**. Any subsequent
test evaluation needs that chronology disclosed; it is not another untouched
confirmation of a preselected winner.

No definitive result is available here for retained-predictor versus its matched
CE-only control, meta-embedding continuation, the completed final relational
endpoint, or the full seven-weight OFFLINE embedding sweep. Cancelled setup
and training jobs must not be counted as negative scientific results.

## 12. Where the implementation and saved results live

### Code map

Package directories are under `src/hlt_classification/`; linked plans specify
which original source and immutable artifacts a real replay must authenticate.
Reading the current implementation is not a substitute for the source pinned
by a historical campaign.

| Method / operation | Code package or module | Scientific or operational guide |
| --- | --- | --- |
| U100 single embedding | `luka_fullstat_u100_embedding` | [U100 plan](plans/LUKA_FULLSTAT_U100_EMBEDDING_PLAN.md) |
| Four original embeddings | `luka_fullstat_multiteacher` | [Four-teacher plan](plans/LUKA_FULLSTAT_MULTITEACHER_PLAN.md) |
| Hybrid and split heads | `luka_fullstat_hybrid_embedding`, `luka_fullstat_splithead` | [Hybrid](plans/LUKA_FULLSTAT_HYBRID_EMBEDDING_PLAN.md), [split](plans/LUKA_FULLSTAT_SPLITHEAD_PLAN.md) |
| Fine tail / continuation | `luka_fullstat_fine_tail`, `luka_fullstat_finetune` | [Fine tail](plans/LUKA_FULLSTAT_FINE_TAIL_PLAN.md), [fine-tune](plans/LUKA_FULLSTAT_FINETUNE_PLAN.md) |
| CONCAT / FUSION / Multi3 | `luka_fullstat_multiview` | [Multiview](plans/LUKA_FULLSTAT_MULTIVIEW_PLAN.md) |
| Contrastive student | `luka_fullstat_multi3_contrastive` | [Contrastive plan](plans/LUKA_FULLSTAT_MULTI3_CONTRASTIVE_PLAN.md) |
| Subclasses / weight-0.6 comparison | `luka_fullstat_subclass`, `luka_fullstat_subclass_c06` | [Developer guide](LUKA_FULLSTAT_SUBCLASS_DEVELOPER_GUIDE.md) |
| Six teachers / subclass-off | `luka_fullstat_six_teacher`, `luka_fullstat_six_teacher_s0` | [Six](plans/LUKA_FULLSTAT_SIX_TEACHER_PLAN.md), [subclass-off](plans/LUKA_FULLSTAT_SIX_TEACHER_S0_PLAN.md) |
| Locked fixed-ensemble test | `luka_fullstat_ensemble_test` | [Test contract](contracts/LUKA_FULLSTAT_ENSEMBLE_TEST.md) |
| Student seed repeats | `luka_fullstat_seed_repeats` | [Seed plan](plans/LUKA_FULLSTAT_SEED_REPEATS_PLAN.md) |
| Saved-validation weight sweep | `operations/fullstat_ensemble_sweep.py` | [Sweep runbook](LUKA_FULLSTAT_ENSEMBLE_SWEEP_RUNBOOK.md) |

For a method change, start with the plan, then `contracts.py`, the model/loss
implementation, bank builders, training worker and reporting. Most wrappers
and CLIs are orchestration. Loss coefficients, input roles, teacher identity,
sampling, target normalization and checkpoint selection are scientific semantics;
do not edit a saved spec or reuse an old contract identity to conceal a change.

### Original Oscar artifacts

Prefix every relative location below with
`/oscar/home/rlyang/hlt_classification/checkpoints/`.
These paths locate evidence; existence alone does not authenticate reuse.

| Result | Campaign / task directory |
| --- | --- |
| M0HLT and OFFLINE | `luka_fullstat_recovery_9bc3cae0_r1/science/train_M0HLT` and `science/train_OFFLINE` |
| Direct / coarse logit endpoints | Same recovery root, `science/train_DIRECT_D000` / `science/train_COARSE_D000` |
| Final-rung OFFLINE embedding | `luka_fullstat_last_embedding_ed129fa9_r1/science/train_EMBED_D000` |
| OFFLINE embedding weight 50 | `luka_fullstat_embedding_sweep_fd687181_r1/science/w50` |
| U100-w5 | `luka_fullstat_u100_embedding_w5_7ea8b0c6_r1/train_w5` |
| Four original embeddings | `luka_fullstat_multiteacher_b21c2d4e_r1/train_multi4` |
| Previous split-head DE000 | `luka_splithead_finalize_retry_5e704ef4_r1/train_DE000` |
| Fine-tail DE022 / DE011 / DE000 | `luka_fullstat_fine_tail_k1_e40_04d1f0f5_r1/train_DE022`, `train_DE011`, `train_DE000` |
| Fine-tuned DE000 | `luka_fullstat_finetune_b9cf63b0_r1/finetune` |
| Multi3 | Export-recovery lineage; completed student job `8305743`, `train_multi3`; resolve the actual root through the Multi3+C reference rather than guess a retry suffix |
| Multi3+C | `luka_fullstat_multi3_contrastive_a7249f49_r1/train_multi3_mix` |
| Subclasses | `luka_fullstat_subclass_16546c0e_r2/train_subclass` |
| Contrastive 0.6 + subclasses | `luka_fullstat_subclass_c06_5571240c_r1/train_subclass` |
| Six-teacher | `luka_fullstat_six_teacher_memory_2fb09f38_r1/train_six` |
| Six-teacher, subclass off | `luka_fullstat_six_teacher_s0_7bab93c4_r1/train_six` |
| Fixed-ensemble final test | `luka_fullstat_ensemble_test_afd24ad4_r1`, infer job `10389790`, report job `10389791` |

Original selected native models and reports generally remain in HOME; some
large reusable targets were archived to scratch. The original HOME raw dataset
was deleted and later all 16 original ROOT files, 23.66 GiB, were restored from
CERN with matching checksums to:

```text
/oscar/scratch/rlyang/hlt_classification/datasets/luka_fullsim_fullstat_20261015_restore_v1
/oscar/scratch/rlyang/hlt_classification/target-cache-archive.mRmnPZ
```

The usable runtime for recent recovery/evaluation launches was
`/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1`.
An older scratch runtime suffered missing files, including Python and package
sources. Do not blindly reuse its path or the deleted HOME raw-container path.
Restored source bindings must preserve identities, checksums and split membership.
Neither current scratch retention nor artifact availability was checked here.

## 13. Evidence register and unresolved identification

The following local attachments were read for this handoff and hashed during
documentation. Paths are under `C:/Users/22rya/.codex/attachments/`; the report
content needed for the main conclusions is reproduced above, so a new chat does
not need access to this attachment directory to understand the results.

| ID | Attachment relative path | What it establishes |
| --- | --- | --- |
| E01 | `e7fd9ec3-7f92-4392-a649-bbba252c4b20/Pasted text.txt` | Nine original FullStat HLT-only histories, selected epochs/AUC and report locations |
| E02 | `52d22a8c-84d2-4076-8e55-e72e20e55e2c/Pasted text.txt` | Selected report inventory including six-teacher, subclass variants, fine-tail/fine-tune accuracy and R50 |
| E03 | `5b593f69-0f67-41f1-a901-c4ce827e303d/Pasted text.txt` | Completed fixed-ensemble test report, global/binned metrics, uncertainty and counts |

```text
E01 SHA256 7f2424e261f74dfe82f004d0b2380e2f2b705729199c14bbe033a3e57118a80f
E02 SHA256 7066c9ee626234372e6e7d875076ff0ec811f1eb6f3635ee427235b9bda147e4
E03 SHA256 bc3b3497f7cb48f79ad07437e4c2b838dca241b1339d15c6f876a29d385cefb6
```

Other tables use explicit operator reports in this conversation: the original
Multi3/U100 comparison, fixed-ensemble validation results, the gradient snapshot,
fine-tail progression and balanced-campaign results. Their remote payloads were
not reauthenticated in this documentation task.

An earlier image labeled “Seed 1” showed Hbb R50 861.93 and recovery 24.73%,
with anchors 732.77/1255.04. Its other R50 values were Hcc 184.43, Hgg 31.91,
Hqq 62.34 and Hss 72.78. Those anchors differ from the original validation
anchors here, and the report search did not identify the image's exact run.
Do not assign it to this fixed ensemble, a seed repeat or a test split without
the producing report. The current original-split claims do not depend on it.

## 14. Recommended handoff to the next chat

Start from the original natural FullStat results, not the balanced/EMA or
smaller-study percentages. The strongest confirmed original-split single-model
AUC is six-teacher at 34.92% validation recovery; the simpler Multi3+C is very
close at 34.57%. Subclasses and extra teacher logits have only small incremental
evidence, whereas Multi3 and contrastive matching provided larger gains.

The fixed six-teacher + Multi3+C ensemble is already test-evaluated: 39.66%
AUC recovery and Hbb R50 recovery 27.29%, with finite-sample intervals above.
Higher AUC does not guarantee stronger Hbb R30. Preserve that distinction when
choosing objectives or presenting results to collaborators.

Before proposing more combinations, obtain the four student seed-repeat results
and the validation-only five-model sweep output, authenticate their actual
receipts and compare classwise operating points as well as aggregate metrics.
Do not silently turn exploratory post-test model selection into a claim of
independent final-test confirmation. For reconstruction hypotheses and their
failed replications, use the separate reconstruction handoff rather than
reinterpreting the original FullStat evidence.
