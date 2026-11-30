# One half-draw DE000 with normal and EMA evaluation

Active scientific authority for `luka_sixclass_halfdraw_oscar`. The user requested
one reduced-draw DE000, then added EMA alongside the normal model. This is a fresh
fit with frozen teachers, not a fine-tune or a new ladder. No remote submission
is part of implementation.

Revision2: the user changed TRAIN batch size from128 to256 before submission.
The v2 recipe/spec and authorization reject the earlier B128 draft. This plan
supersedes its batch-size and update-count declarations; all eligible jets,
draws, epochs, teacher targets and losses remain as specified below.

## Population and sampling

Reuse the completed wide-range Oscar population, raw new Luka dataset and split
identities. TRAIN remains all 2,488,148 eligible QCD/X_bb/X_cc/X_ss/X_qq/X_gg jets
with `200 <= offline jet_pt < 2600 GeV`. The 24 bins have width 100 GeV. Classes
and bins within each class are sampled uniformly with replacement. No jets are
deleted and no dense cell is truncated.

Draw **1,244,074 per epoch**, exactly half the full-draw B256/B128 budget. Keep20
epochs, TRAIN batch256, evaluation batch256, peak LR1e-4, floor5e-6 and the
existing two-epoch warmup/cosine schedule. There are4,860 optimizer updates per
epoch, with170 jets in the last batch:24,881,480 draws and97,200 updates total.
Do not round the draw budget or drop the last batch.

`PrefixSampler` generates the original full-budget sequence for each epoch and
takes its first1,244,074 indices. The underlying implementation draws cell and
within-cell random arrays separately; just requesting fewer indices would not
preserve the original jet prefix. All pool indices, teacher joins, balancing
counts and contrastive candidate pools remain full-sized. Original sampler and
negative seeds are unchanged. Candidate randomness remains keyed to epoch,
occurrence position and positive identity.

Each cell's expected per-jet appearances is `D/(6*24*n_cell)`. Halving D halves
this expectation: the observed sparsest X_qq cell with805 jets goes from21.46
to10.73 expected appearances per epoch. This is an expectation, not a hard cap.
The short run also encounters fewer unique jets overall.

## Objective and schedule interpretation

Retain the completed B256 OFFLINE, CONCAT, UE100 and DE050 targets exactly:

```
L = CE(main, truth)
  + 2.5 * sum_four_teachers SmoothL1(predicted_embedding, target)
  + 0.25 * sum_four_teachers [4 * KL(teacher_T2 || auxiliary_logits_T2)]
  + 0.3 * original_epoch_ramp * OFFLINE_contrastive
```

The deployed classifier receives true-label CE only. Auxiliary embedding/logit
heads and matching train the shared encoder. Inference uses native HLT inputs
only. There is no subclass term, extra main-head KD or teacher retraining.
Architecture, initialization and optimizer policy match completed B128.

LR and contrastive ramp retain their original **epoch-based** policy. With
shorter epochs they progress twice as quickly per processed jet. This is a
smaller total training budget with more frequent validation per draw, not a
same-exposure schedule or a pure change in validation frequency. The normal
half-draw result should be compared with normal full-draw B256 first. Reports
also show matching cumulative draw counts (half epoch2j versus full epochj),
explicitly acknowledging that schedules and the exact cumulative jet sequence
differ. Do not increase to40 epochs silently.

## EMA companion

Track one native HLT encoder/classifier copy; it has no optimizer and never
feeds back into the training model, sampler, targets or loss. After the first
optimizer step copy the native weights. At subsequent steps use
`ema <- 0.999*ema + 0.001*current`. Apply the same update to floating buffers,
including BatchNorm running statistics; copy integer counters. No BN
recalibration, validation-derived normalization, decay sweep or auxiliary-head
EMA is performed. Initial construction and evaluation must preserve the normal
training RNG stream and model state.

This follows the weight/buffer averaging option described by
[PyTorch](https://docs.pytorch.org/docs/2.15/generated/torch.optim.swa_utils.AveragedModel.html).
Buffer averaging avoids an additional TRAIN normalization pass. It is a declared
EMA policy, not a claim that it maximizes this task's performance. Decay is per
optimizer step, including the final partial batch.
The batch256 revision keeps decay0.999 per update; its approximate smoothing
span in processed jets is twice that of the unsubmitted batch128 draft. No
automatic LR scaling or EMA-decay compensation is introduced.

Evaluate normal and EMA independently every epoch on identical validation rows.
Select each one's best in-range macro-OVR-AUC epoch, using the original tie
breakers. Publish both native checkpoints, predictions, AUC/accuracy/R50/R30 and
recoveries. The normal selection must not depend on EMA results. Checkpoint
every EMA state and update counter so interruption/restart preserves both
trajectories and both selections exactly.

## References and evaluation

Freeze the completed wide-long `b94cb3d2` lineage and full-draw B128 `c29d73ea`
job9771555. Authenticate source, runtime, population, successful job accounting,
reports, checkpoints, predictions and teacher banks before reuse. Original
artifact identities and paths remain unchanged. Existing M0HLT and OFFLINE
selected checkpoints are the recovery anchors for all displayed rows.
Full-draw B256 is the primary same-batch reference. B128 remains an additional
historical row and an authenticated source of the unchanged inherited recipe.

Validation is unbalanced:497,954 in-range and68,078 outside, pooled to566,032.
Full-validation AUC and rejection thresholds are computed from pooled
predictions, never averaged from subgroup metrics. Both R50 and R30 use each
readout's AUC-selected checkpoint; no Hbb/R50 reselection. All20 epoch states
and normal/EMA summaries are retained. Final-test inference remains sealed.

**EMA recovery here uses historical non-EMA anchors.** It measures improvement
against that fixed reference; it is not an EMA-matched M0HLT/OFFLINE comparison.
That comparison needs separately authorized matched EMA controls. Do not
manufacture EMA anchors by renaming old checkpoints. Normal versus EMA from this
same run isolates the readout change on the identical training trajectory.

## Oscar execution and acceptance

One `train_DE000` job: one L40S,6CPUs,192000MiB,48h; reserve5GiB new HOME output.
Reuse the persistent HOME runtime and scratch raw dataset. Rebuild the full
particle population in RAM; no new persistent particle cache. Halving draws
does not halve input memory or preparation cost. Dual validation and extra EMA
outputs are included in measured timing and storage budgets.

Use a separate exact pushed checkout/spec/root. Detached registration performs
original-artifact authentication and scheduler dry review before authorized
submission. No separate preflight or teacher job. Original-source parity,
discarded production-model miniature (normal and EMA reload), maximum-support
memory checks and measured timing run inside the allocation. The Oscar-specific
acceptance boundary inherited from the active B128 plan supersedes the generic
Tigris miniature location; it does not require another cluster job.

Poor results are published scientific results. Invalid data, missing lineage,
nonfinite quantities or inadequate measured resources fail closed. Resume only
after exact prior job IDs are terminal; preserve ambiguous submission journals.
