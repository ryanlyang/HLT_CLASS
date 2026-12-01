# Oscar six-model campaign with 50,000-jet TRAIN cell cap

Active scientific plan, approved 2026-12-01. This is a new experiment, not a
reinterpretation of earlier wide-B256 or half-draw results.

## Population and sampling

Use the authenticated new QCD Run2 / Higgs2p dataset and the existing extended
split roles. Keep QCD, X_bb, X_cc, X_ss, X_qq, X_gg, with TRAIN offline jet pT
in [200,2600) GeV and 24 equal 100-GeV bins. For each of the 144 class/bin cells,
keep all rows up to 50,000, otherwise select 50,000 without replacement using
PCG64 seeded by [50000, class index, bin index] over the canonical TRAIN row
order. Sort retained indices into the original canonical order. Freeze this
subset once for all six models. Rejected TRAIN rows never enter another role.

The original 2,488,148 eligible TRAIN rows become 1,598,978: 1,073,676 QCD and
all 525,302 signal rows. Each epoch draws 1,598,978 rows with replacement, first
uniformly choosing a class/bin cell, then uniformly choosing a retained jet
within that cell. This gives about 13.79 expected appearances in the sparsest
805-jet cell; it is not a hard bound on realized repeats.

Subset selection happens before particle materialization. Teacher banks,
normalization, matching negatives and all model fits use exactly this subset.
No persistent particle cache is introduced. Validation and sealed final-test
membership remain unchanged: 497,954 in-range and 68,078 outside-range validation
jets; 1,227,412 in-range and 205,454 outside-range final-test jets. Validation is
natural, unbalanced sampling. Final-test inference remains sealed.

## Six fresh fits and supervision

Run OFFLINE, M0HLT, CONCAT, UE100, DE050, DE000 in dependency order. The last two
are the user's UE050/UE000 descending ladder stages. Reuse no historical model.
Each stage has 20 epochs, batch 256 (6,247 updates/epoch; last batch **2**),
AdamW and the existing two-epoch warmup / cosine schedule, peak LR 1e-4 and floor
5e-6. All other optimizer settings, initial seeds and model graphs follow the
wide-B256 campaign. The 20-epoch clock runs over the smaller draw budget; it is
not a matched-total-jet comparison to the uncapped campaign.

All deployed classifiers receive true-label CE only. UE100 predicts OFFLINE,
CONCAT and M0HLT embeddings/logits; DE050 predicts OFFLINE, CONCAT, UE100 and
M0HLT; DE000 predicts OFFLINE, CONCAT, UE100 and DE050. For N teachers, retain
embedding coefficient 10/N per teacher and auxiliary T=2 KD coefficient 1/N
per teacher, including T squared. DE000 retains pure-OFFLINE contrastive
matching with coefficient 0.3 and the existing ramp/negative policy. No subclass
loss or main-classifier KD is added. Only M0HLT and DE000 deploy with HLT alone.

## Raw and EMA

Maintain native encoder/classifier EMA for every model, decay 0.999 per optimizer
update, initialized at the first post-update state. Average floating buffers;
copy integer buffers. No EMA feedback to training, extra RNG consumption or
BatchNorm recalibration. Evaluate raw and EMA every epoch on both validation
populations. Select each independently by in-range six-class macro AUC with
the existing tie rule. Publish full combined validation metrics at those same
selections; never reselect on tails or full validation. Raw selected checkpoints
alone export teacher banks. EMA predictions never become training targets.

Report raw recoveries against raw M0HLT/OFFLINE and EMA recoveries against EMA
M0HLT/OFFLINE, separately for each population. Report accuracy, macro AUC, R50,
R30 and passing-QCD counts. Zero passing counts are censored, not infinity.

## Execution and acceptance

Oscar, one L40S, six CPUs, 192000 MiB per fit. Keep the proven CONCAT pair-storage
and pointwise-input-gradient corrections; use one 72-hour CONCAT allocation and
48 hours for each other stage. Publish every completed epoch with optimizer,
RNG, raw and EMA states for exact continuation. Check every teacher and population
binding before reuse. Source must be committed, pushed and clean in an isolated
worktree. No scientific result threshold can fail or skip a fit.

This Oscar-specific plan uses local installed-Weaver checks plus genuine small
production-worker fixtures and integrated two-epoch acceptance in each science
allocation. It supersedes the generic Tigris miniature requirement for this
campaign. No standalone preflight job is requested. Actual longest authorized
rows, finite gradients, memory, raw/EMA reload and measured walltime are checked
inside each worker. Queue-ready delivery does not submit jobs; the user runs the
explicit authorized launcher after pushing the source.
