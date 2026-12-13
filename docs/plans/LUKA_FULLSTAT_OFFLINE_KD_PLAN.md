# Pure OFFLINE logit distillation on original FullStat

## Question

Does applying the same frozen OFFLINE supervision through a training-only
classifier or directly through the deployed classifier lead to better HLT-only
predictions? The historical `DIRECT_D000` used the `U000` teacher, whose
view includes unmatched HLT particles. Its fixed checkpoint provides a
historical reference. Only the two new arms isolate head placement using
the same pure OFFLINE teacher and matched seeds.

## Population and runs

Use the original October FullStat population from
`luka_fullstat_seed_repeats_86022c5d_r1`. Use all eleven classes with
3,000,000 training jets, 500,000 validation jets and 1,500,000 test jets.
Preserve the authenticated D000 HLT views and row order. Sample by a fresh
permutation without replacement each epoch. Use no pT cuts, reweighting,
oversampling, EMA, embedding regression, contrastive matching, subclass loss,
other teachers or ensembling.

Freeze this sequence, the recipes and selection rules before seeing any
new test scores. No test result can change the fits or their order.

1. Lock and evaluate the existing `DIRECT_D000` (epoch 20, validation AUC
   0.96602829), M0HLT and OFFLINE on the original test population. Publish
   all three results. There is no training in this step.
2. After a successful preflight for both heads, fit `aux_1101`, then `aux_1102`.
3. Fit `main_1101`, then `main_1102`.
4. Lock all four validation-selected students together and evaluate them
   on exactly the same test population. Reuse the three frozen results
   from step 1 for the seven-model comparison.

The two seeds reuse the student repetitions' native initialization and sample
order streams. Each student starts from scratch. Pair comparisons by seed.
The OFFLINE teacher and both recovery controls stay fixed at their original
epoch 14. This estimates variation conditional on those controls. Two paired
seeds give limited evidence about variation.

## Objective

Let z be the deployed logits and h the 128-dimensional jet representation
entering the native classifier. The frozen bank stores q = softmax(z_offline/2)
on TRAIN. The objective is

    0.25 CE(y,z) + 0.75 * 4 KL(q || softmax(r/2))

| Arm | Recipient r | KD gradient |
| --- | --- | --- |
| Auxiliary | Independent linear projection from h to 11 logits | Auxiliary weights and shared encoder |
| Main | z | Deployed weights and shared encoder |

The auxiliary layer uses a separate RNG stream. CE reaches the native
classifier and shared encoder in both arms. Only the native classifier and
encoder are retained. Inference for all students consumes HLT inputs alone.

Use the original AdamW FullStat20 settings, batch 128, two epochs of warmup
to 0.0003 and cosine decay to 0.000015 at epoch 20. Evaluate the native
classifier after each pass. Use the established validation selection key
with macro one-vs-rest AUC first, then lower cross-entropy, higher aggregate
log R50 and earlier update. Never choose separate epochs by class or test
performance. Report every finite result, including losses in performance.

## Outputs and interpretation

Report accuracy, macro AUC, cross-entropy and per-signal QCD rejection at
50% and 30% signal efficiency. Report relative recovery for accuracy, AUC
and rejection using the original controls on that split. Compare the two
arms within each seed. Test results are a follow-up on the original test
population already evaluated for the fixed ensemble. They cannot serve as
a previously unseen holdout for choosing this method. Event independence
and older-trial overlap remain unverified.

See the [contract](../contracts/LUKA_FULLSTAT_OFFLINE_KD.md) and
[Oscar instructions](../LUKA_FULLSTAT_OFFLINE_KD_OSCAR.md).
