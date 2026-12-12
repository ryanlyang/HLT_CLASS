# Distillation experiment ledger: gains, disappointments and unknowns

Evidence cutoff: **December 10, 2026**. Companion to the
[research handoff](LUKA_DISTILLATION_RESEARCH_HANDOFF.md), which contains the
selected validation leaderboard, exact teacher sets/losses, fixed-ensemble
test results and uncertainty interpretation.

This ledger covers the distillation campaigns discussed in the Oscar research
history and the relevant implementations inspected for that history. It is not
an assertion that every experiment in the repository was run, or that all
remote results have been recovered. For the later reconstruction campaigns,
use the [reconstruction research handoff](LUKA_RECONSTRUCTION_RESEARCH_HANDOFF.md).

## How to read this record

**Positive** means a reported numerical improvement in the stated comparison,
not proven significance across seeds. **Marginal** means an improvement too
small or confounded to support the larger original claim. **Negative** means
an evaluated arm was worse on the stated metric. **Unknown/incomplete** means
we lack a completed scientific comparison; it must not be summarized as a
failed idea. **Technical failure** means execution or publication failed and
does not by itself say anything about scientific quality.

Unless explicitly marked otherwise, recovery numbers refer to AUC on the
original natural 500k validation sample with original anchors
M0HLT=0.96552387 and OFFLINE=0.96980545. All model selection used the campaign's
AUC rule. A reported R50/R30 is at that selected checkpoint, not an operating-
point-specific checkpoint search. Differences in recovery below are percentage
points, not relative percentage increases.

## A. Completed comparisons that helped

| Experiment | What changed | Measured result | Classification and limit |
| --- | --- | --- | --- |
| Original direct logit KD | Train the HLT endpoint with offline teacher logits | AUC 0.96602829, recovery 11.78% | Positive versus HLT, modest absolute transfer |
| Original coarse logit ladder | Transfer through intermediate privileged coordinates to D000 | AUC 0.96607132, recovery 12.79% | Positive versus HLT; only about +1.01 points over direct KD |
| Final-rung OFFLINE embedding add-on | Keep C25/K75 D033 KD, add embedding weight 0.3 | AUC 0.96610002, recovery 13.46% | Marginal, about +0.67 points over coarse D000 |
| Standalone CE + pure-OFFLINE embedding w50 | Predict normalized teacher vector with no logit KD | AUC 0.96650527, recovery 22.92% with historical anchors | Positive; not the sweep's own matched-lambda-zero recovery |
| U100-w5 | Predict original U100 embedding with CE + 5E | AUC 0.96656917, recovery 24.41% | Strong single-target baseline; not a matched teacher-only comparison with OFFLINE-w50 |
| Four original teacher embeddings | OFFLINE/U100/D066/D033, coefficient 1.25 each | AUC 0.96674595, recovery 28.54% | Positive, +4.13 points over U100-w5 at the same total embedding coefficient |
| Split-head DE000 | Native CE plus separate teacher-logit and embedding heads | AUC 0.96689090, recovery 31.93% | Strong endpoint; teacher sets and recipe also changed, so not a pure head-placement ablation |
| Fine-tail late fine-tune | Low-LR continuation of the seven-teacher endpoint | AUC 0.96690863, recovery 32.34% | Positive but small: +0.54 points over its initializer, with extra training |
| Multi3 | Predict original U100/CONCAT/FUSION embeddings, total coefficient 10 | AUC 0.96688831, recovery 31.87% | Positive versus U100-w5; about tied with older split-head DE000; teacher count and total coefficient both change |
| Multi3 + contrastive | Add pure-OFFLINE positive/negative matching, weight 0.3 | AUC 0.96700391, recovery 34.57% | Positive, +2.70 points over Multi3; Hbb/Hcc R30 worsened |
| Multi3+C + subclasses | Add soft within-class teacher-derived targets, weight 0.5 | AUC 0.96701074, recovery 34.73% | Marginal, +0.16 points; selected-checkpoint accuracy slightly lower |
| Six-teacher | Replace original U100 by OFFLINE, add hybrid UE100/DE066/DE033, six logit heads | AUC 0.96701898, recovery 34.92% | Marginal incremental gain, +0.19 points over subclass model; several changes at once |
| Equal-logit six-teacher + Multi3+C | Fixed 50/50 mixture of selected students | AUC 0.96718757, recovery 38.86% | Positive, +3.94 points over six-teacher; two-network inference; not better at every operating point |
| Locked test of that fixed ensemble | No weight or checkpoint reselection on test | Test AUC 0.96717205; recovery 39.66% [38.39,40.92] | Independent held-out sample evaluation of the locked configuration, conditional on split-independence limitations |

The old split-head and Multi3 models are not two names for the same recipe.
Fine-tuned DE000 is not a fine-tune of the old split-head model: it continues
the DE022→DE011→DE000 campaign's final student. These distinctions matter for
reproducing ensembles and interpreting their diversity.

## B. Completed disappointments and weak gains

### B1. Frozen teacher-readout cross-entropy

Plan: [FullStat frozen readout](plans/LUKA_FULLSTAT_READOUT_PLAN.md).
Start with U100-w5, invert the embedding standardization, and apply the frozen
U100 classifier to the predicted teacher vector. Add CE through that frozen
readout, ramping its coefficient to one over three epochs. Gradients can reach
the student but cannot change the teacher readout. Native inference stays HLT-only.

| Metric | U100-w5 | Frozen readout CE |
| --- | ---: | ---: |
| Selected AUC | 0.96656917 | 0.96638719 |
| AUC recovery | 24.41% | 20.16% |
| Selected-checkpoint accuracy | 0.863176 | 0.862738 |
| Accuracy recovery | 20.54% | 16.33% |
| Hbb R50 | 757.1 | 758.7 |
| Hbb R30 | 3589.1 | 3659.4 |

**Conclusion:** negative for the intended AUC/accuracy improvement, not worse
on every metric. The teacher's readout may demand distinctions that an HLT-based
predicted embedding cannot reproduce faithfully, or the extra objective may be
misweighted. These are explanations to test, not established causes. A teacher
readout being frozen does not make its gradient automatically useful.

### B2. More contrastive weight was not a better AUC recipe

Plan: [subclass contrastive-0.6](plans/LUKA_FULLSTAT_SUBCLASS_C06_PLAN.md).
Keep the Multi3+C+subclass setup and change contrastive coefficient 0.3→0.6.
Subclass coefficient stays 0.5 with its original ramp; it is not doubled.

The selected AUC fell from **0.96701074 / 34.73%** to
**0.96698761 / 34.19%**. Accuracy rose from 0.864072 to 0.864232.
This is negative for AUC, mixed across metrics. It supports keeping 0.3 as the
working AUC recipe, not a universal claim that contrastive weight above 0.3 is
bad. Same-class instance separation, harder optimization and competition with
class supervision are plausible explanations.

### B3. Removing subclasses from six-teacher hurt

Plan: [six-teacher subclass-off](plans/LUKA_FULLSTAT_SIX_TEACHER_S0_PLAN.md).
This is a relatively clean loss ablation: same native initialization, schedule,
teachers, heads, targets and stochastic construction, subclass coefficient zero.
The inactive subclass head remains for construction consistency and is discarded
at deployment as before.

The selected result fell from **0.96701898 / 34.92%** to
**0.96697273 / 33.84%**. Accuracy fell from 0.864254 to 0.864024.
We had proposed removal after seeing a negative subclass/CE gradient cosine
on one training batch. The experiment did not support that inference. A local
gradient conflict is not sufficient evidence that a task harms generalization.

### B4. Finer ladder spacing did not beat the old endpoint

Plan: [fine tail](plans/LUKA_FULLSTAT_FINE_TAIL_PLAN.md).
The chosen `CE=0.5, K=1, E=40, plain` recipe came from smaller screening and
added DE022/DE011 stages plus extra teachers. Final DE000 reached
**0.96688543 / 31.80%**, compared with previous split-head DE000
**0.96689090 / 31.93%**. The difference is tiny, but it did not deliver the hoped-for
substantial improvement despite the extra fits.

DE022 and DE011 achieved 72.0% and 62.2% AUC recovery with privileged inputs.
Those figures do not demonstrate 62–72% transfer to a deployable HLT endpoint.
The last step remained the difficult one. We changed spacing, weights and target
set together, so this does not isolate ladder spacing as ineffective.

### B5. Late fine-tuning was worthwhile only in a small numerical sense

Plan: [fine-tune](plans/LUKA_FULLSTAT_FINETUNE_PLAN.md).
Ten added epochs, following head calibration, improved AUC recovery
**31.80→32.34%**, peaking at added epoch six. Hbb R50 went from **825.80 to
822.17** at the AUC-selected checkpoints. It improved AUC slightly at additional
compute cost; it did not provide a broad operating-point improvement.

### B6. Adding many teachers did not reproduce the historical large KD gain

Plan: [six-teacher](plans/LUKA_FULLSTAT_SIX_TEACHER_PLAN.md).
Going from Multi3+C+subclasses to six-teacher improved recovery only
**34.73→34.92%**. Six-teacher's aggregate result was good, but the incremental
result was much smaller than the hoped-for move toward roughly 39% in one model.

Possible causes include target redundancy, diminishing returns, teacher details
that cannot be inferred from HLT, and auxiliary heads absorbing teacher-specific
fits. Its sampled KD gradients were individually small but positively aligned
with CE. None of that establishes a single cause, and this was not an isolated
KD-on/off experiment. The later ensemble reached 38.86% with two networks,
which supports complementary predictions rather than a proven single-model ceiling.

### B7. Better AUC did not imply better tail rejection

Adding contrastive loss to Multi3 changed Hbb R30 **4147.4→3808.8** and Hcc R30
**787.5→748.0** while improving AUC. The equal-logit six-teacher/Multi3+C ensemble
had validation Hbb R30 **3770.3**, below both components (3848.1 and 3808.8).
It nevertheless improved AUC, accuracy and several R50 values.

These are negative results for particular operating points, not contradictions.
Classwise ROC shape, finite passing counts, calibration and ranking interactions
can differ. No mechanism has been diagnosed sufficiently to attribute these
changes to one cause. Keep R50 and R30 in reports when Hbb is a priority.

### B8. Original-data class/pT balancing weakened absolute natural-validation results

The approved campaign used offline pT [200,2000) GeV, 100-GeV bins, equal expected
class/bin sampling with replacement, 2,425,536 draws per epoch and fresh anchors.
On the original natural validation distribution, selected HLT/OFFLINE AUCs were
**0.95082574/0.95493031**, far below the original natural-training anchors
**0.96552387/0.96980545**. Several models selected early and deteriorated later.

Changing the deployed DE000 head to **0.25 CE + 0.75 DE050 KD** improved the
balanced endpoint from **23.03% to 50.71%** AUC recovery, but absolute AUC remained
**0.95290710**. Hbb R50 recovery was only **17.3%** under balanced anchors.

This comparison changes class prior, pT coverage and repetition together.
It is not a clean diagnosis of why balancing underperformed, a disproof of
balancing in general, or a statement about CMS policy. Later six-class data
and EMA results are separate experiments. Reweighting calibration alone has
not been shown to recover the original natural-training performance.

## C. Relational and screening results: limited conclusions

The small-study screen reported `K5/E20/plain` AUC 0.963044 and
`K2.5/E10/relational` 0.963040, essentially tied; the initially favored
`K5/E10/relational` gave 0.962898. These motivated a
[FullStat relational ladder](plans/LUKA_FULLSTAT_RELATIONAL_LADDER_PLAN.md).
They were not results on the original 3M/500k FullStat protocol.

At epoch 14 of FullStat DE066, the relational run was 0.96938106 versus the
previous split-head run's 0.96934561 at the same epoch. That is a small advantage,
not a completed comparison of HLT-only endpoints. The user judged the extra
compute unconvincing and moved to another strategy. A completed final relational
DE000 result is not available in the evidence used here. Do not call relational
supervision definitively harmful or treat the partial DE066 comparison as a
completed final result.

Likewise, the `K1/E40/plain` screening preference did not predict a clear FullStat
endpoint win. Moving a winner between data regimes is a hypothesis, not a
guarantee that its gain will transfer unchanged.

## D. Implemented or discussed, but not scored as scientific failures

| Setup | Intended test | Evidence available here | Proper status |
| --- | --- | --- | --- |
| Seven-weight pure-OFFLINE embedding sweep | CE + embedding weights 0,2,10,50,100,500,1000 | The w50 completed result is documented; no complete seven-arm ranking in this handoff | Partial evidence; do not invent the other arms or declare a sweep winner |
| CE-only cumulative embedding ladder | UE100→DE066→DE033→DE000, total embedding weight 5, no logits | [Plan](plans/LUKA_FULLSTAT_CUMULATIVE_EMBEDDING_PLAN.md) and archived bank lineage | Implemented; no selected endpoint result recovered here |
| FullStat final-rung attention KD | Matched logit control versus extra block-7 attention KL 0.1 | [Plan](plans/LUKA_FULLSTAT_LAST_ATTENTION_PLAN.md) | No measured comparison in the inspected evidence; unknown |
| Cold replacement gate | Privileged D033-context teacher, self-gated logit-only and gate-distilled students | [Plan](plans/LUKA_FULLSTAT_REPLACE_GATE_PLAN.md); published-file verification reported for three tasks, selected epochs 16/18/18 | Some completion evidence; no numerical result table here; unknown scientific outcome |
| Hybrid ladder original continuation | Shared CE/KD head with cumulative embedding prediction | UE100 completed; DE066 was cancelled after a partial run | Incomplete comparison; do not equate cancellation with convergence failure |
| SMOOTH_W10 neighborhoods | Add particle-level neighborhood targets to the four-teacher HLT endpoint | [Plan](plans/LUKA_FULLSTAT_NEIGHBORHOOD_PLAN.md); job8083270 cancelled after about3h31m | No completed scientific result; untested to completion |
| Meta-embedding continuation | Compare fixed teacher targets with a constrained adaptive target representation using TRAIN-only meta queries | [Plan](plans/LUKA_FULLSTAT_META_EMBEDDING_PLAN.md); setup8086712 cancelled before running | No completed fixed/meta result pair; unknown |
| Retained U100 predictor | Feed `[h,g(h)]` into an expanded classifier; matched expanded CE-only control | [Handoff](LUKA_U100_RETAINED_PREDICTOR_HANDOFF.md); retained8139055 completed, control8139056 was queued | Completion of one fit is not a measured comparison; results absent here |
| Direct KD + M0HLT and other earlier ensemble combinations | Explore complementarity with logit-only/older embedding students | Requested in conversation, but no numeric outputs supplied in this evidence set | Proposed/evaluated status unresolved; no ranking claims |
| Two additional student seeds | Multi3+C and six-teacher at1101/1102, fixed teachers/prototypes | [Plan](plans/LUKA_FULLSTAT_SEED_REPEATS_PLAN.md); prepare10394515 completed | Scientific four-fit table pending in this record; not yet evidence of robustness |
| Five-model R50 weight sweep | Saved-validation logit fusion on a1001-point simplex | [Runbook](LUKA_FULLSTAT_ENSEMBLE_SWEEP_RUNBOOK.md); first admission bug repaired; user says rerun underway | No selected weights or results available here |

For the retained-predictor experiment, unlike the usual auxiliary-head designs,
the predictor remains in the inference graph and enlarges the classifier input.
Its matched CE-only architecture is important; comparing only against native
U100-w5 would confound supervision with inference capacity.

For SMOOTH_W10, the neighborhood branch predicted smooth spatial/particle-type
summaries from HLT particle features. It did not put true offline neighborhoods
into the deployable forward. Its cancellation leaves the idea unresolved.

For the meta experiment, the planned inner/meta split was inside TRAIN and the
initializer had already seen those rows. It was not a fresh held-out validation
set. No adaptive-target gain should be claimed without the actual fixed/meta
comparison and its lineage.

## E. Execution failures are a different category

| Incident | What is supported by the evidence | Scientific interpretation |
| --- | --- | --- |
| Split-head training/finalization recoveries | Some long jobs failed after useful training; separate recovery/finalization eventually published the selected endpoint | Do not count repeated execution attempts as independent seeds or negative models |
| CONCAT/FUSION first attempts | Early failures were followed by repaired executions; CONCAT later completed | No valid failed-model comparison from a startup error |
| FUSION job8220911 | Long run ended with signal7 after training; later export recovery preserved the finished model and enabled Multi3 | Publication/export failure, not proof training diverged; no need to relabel as a fresh42-hour fit |
| Six-teacher job8821154 | Memory admission/working-set issue led to repaired memory handling and successful job8848995 | Technical failure; the contemporaneous module-outage email alone does not establish causation |
| Missing Python/Weaver/Torch files | Repeated scratch-runtime damage produced import failures | Environment damage; not a loss-function result |
| Purged original raw/prepared paths | Raw data were restored byte-identically from CERN; workflows needed explicit restored-source bindings | Storage/lineage repair; never substitute a different dataset silently |
| Original test launch attempts | Missing scratch preparation manifest and legacy schema issues blocked registration before inference | Those attempts did not produce test results; final locked evaluation later completed |
| First seed-repeat launcher | Reader used incompatible schema validation on a historical owner artifact | Admission compatibility issue; not a failed seed's scientific output |
| Five-model sweep job10420279 | Tried `task_receipt.json` for old M0HLT, whose producer wrote `receipt.json` | Failed before candidates were evaluated; repaired reader preserves per-producer validation |

Preserve immutable failed roots, accepted-job journals and report identities.
Do not delete claims and rerun blindly, infer completion from an empty queue,
or mistake a 20-epoch log for completed checkpoint/prediction publication.
Use the campaign's bound task receipt and accounting when available.

## F. Current working lessons

1. **The best-supported gains came from representation prediction and adding
   OFFLINE contrastive matching.** They were larger than the final subclass or
   six-teacher increments in the original FullStat sequence.
2. **Strong historical gains do not add independently.** A larger target set
   may repeat information already transferred by another objective. A weak
   increment is not itself proof of conflict; a clean ablation is needed.
3. **Native-head versus auxiliary-head KD is a real distinction.** Auxiliary
   heads shape the shared encoder indirectly; main-head KD directly constrains
   deployed logits. The balanced main-head result is encouraging within that
   regime, not yet a natural-split proof.
4. **Gradient snapshots help formulate experiments, not decide them.** The
   subclass removal contradicted the simple “negative cosine means harmful”
   interpretation. Measure multiple batches, parameter groups and actual updates.
5. **Metrics must stay separate.** AUC, accuracy, R50 and R30 can rank models
   differently. Recovery also depends on the anchors; a smaller denominator can
   produce a larger percentage despite worse absolute performance.
6. **Ensembling helped aggregate performance and costs inference.** The fixed
   pair has a completed test result; the larger adaptive weight search does not
   yet have a result in this record. Different methods are not independent seeds.
7. **Extra epochs and intermediate ladder rungs were not a large cure.** They
   increased compute but left the HLT-only endpoint near the previous result.
   That is evidence about these recipes, not a proven irreducible ceiling.
8. **Replication and uncertainty now matter more than another tiny validation
   increment.** Retain classwise operating-point counts and intervals, obtain
   the student-seed comparisons, and keep post-test exploration clearly labeled.

## G. How to extend this ledger

For each newly completed experiment, record its immutable root/spec, exact
teacher identities, training population/sampling, changed objective, native
versus retained inference graph, selected epoch and selection rule. Include
absolute metrics and recovery with the correct anchors, the comparator, and
whether that comparator is matched or historical. Record incomplete fits and
technical failures separately.

If results invalidate a working explanation, update the explanation rather than
discard the row. Do not turn a planned arm into a completed result, transfer a
small-study percentage into FullStat, or use an unidentified screenshot to fill
a missing value. The “Seed1” screenshot with Hbb R50 861.93 remains unbound to
a producing campaign; see the main handoff's evidence register.

This documentation does not authorize additional training, weight searches,
test access, cleanup or changes to current jobs.
