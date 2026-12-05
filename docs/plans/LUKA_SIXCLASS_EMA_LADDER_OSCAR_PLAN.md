# Uncapped EMA-teacher ladder on Oscar

Active scientific implementation plan, authorized 2026-12-05. This is a new
campaign; existing capped, half-draw, B128 and B256 executions remain immutable.
Implementation and queue tooling are authorized. No jobs are submitted as part
of implementation.

## Population and training

Use `luka_qcdrun2com_higgs2p_sb_v1` (new Run 2 QCD + Higgs2p full simulation),
QCD plus X_bb/X_cc/X_ss/X_qq/X_gg, and the authenticated WIDE-B256 split roles.
TRAIN has 2,488,148 eligible jets with 200 <= offline jet pT < 2600 GeV, in
24 bins of 100 GeV. There is no cap, role reassignment or discarded tail batch.
Draw 2,488,148 times per full epoch, uniformly over class/bin cells and then
uniformly over rows within that cell, with replacement. All fits share the
registered sampler seed and canonical row ordering.

Train 20 full epochs, batch 256, AdamW and the existing schedule: peak LR 1e-4,
two full epochs of linear warmup, cosine decay to 5e-6 at epoch 20. Each epoch
has 9,720 updates, including its final 84-row batch; total 194,400 updates and
49,762,960 draws. Evaluate after update 4,860 and update 9,720 of every epoch:
1,244,160 and 2,488,148 draws, respectively. These are 40 validation checks,
not 40 epochs. Neither validation nor resumption resets the LR, sampler,
contrastive occurrence positions, optimizer or EMA clock.

## Six fresh fits and supervision

| Fit | Input | Frozen teachers |
|---|---|---|
| OFFLINE | Offline | None |
| M0HLT | HLT | None |
| CONCAT | Unmarked HLT/offline particle union | None |
| UE100 | Existing UE100 hybrid view | OFFLINE, CONCAT, M0HLT |
| DE050 | Existing DE050 hybrid view | OFFLINE, CONCAT, UE100, M0HLT |
| DE000 | HLT | OFFLINE, CONCAT, UE100, DE050 |

All six fits have raw and EMA readouts. EMA decay is 0.999 per optimizer step,
starting with a copy of the first post-update native encoder/classifier state.
Floating buffers are averaged; integer buffers are copied. No BN recalibration,
EMA feedback into the fit, or averaging of auxiliary heads is introduced.

Select raw and EMA independently by in-range validation macro OVR AUC, then
lower CE, macro log R50, then earliest optimizer update (the existing tie rule).
Every outgoing teacher uses its **selected EMA** native checkpoint for BOTH
128-dimensional FP32 embeddings and temperature-2 soft class probabilities.
Fit normalization on unique eligible TRAIN rows only, using the existing
0.001 standard-deviation floor. Freeze those banks for descendants. Recompute
OFFLINE contrastive keys from this same standardized EMA embedding bank.
The primary scientific result is the EMA ladder; raw is a parallel diagnostic.

Keep the existing loss: native main-head CE coefficient 1, auxiliary embedding
Smooth-L1 (beta=1) total coefficient 10 split evenly across the fit's teachers, and separate
auxiliary logit KL total coefficient 1, including T^2 with T=2. DE000 additionally
uses OFFLINE contrastive matching at coefficient 0.3 with the existing three-
epoch ramp and identity/occurrence-keyed negative policy. There is no main-head
KD, subclass loss, additional rung, or change to the deployed native HLT graph.

## Evaluation and recoverability

At each check evaluate raw and EMA on all 497,954 natural in-range validation
jets and all 68,078 outside-range validation jets; recompute the combined
566,032-jet metrics from pooled predictions. Full/outside diagnostics never
select checkpoints. Keep final-test inference sealed. Report accuracy, macro
AUC, R50/R30 and QCD passing counts for each population; raw recovery uses raw
M0HLT/OFFLINE, EMA recovery uses EMA M0HLT/OFFLINE.

Publish 40 completion-last check receipts and full continuation states per fit,
with fractional epoch, absolute update and draw cursors. Mid-epoch resume
regenerates the same full draw order, skips already committed batches, restores
all optimizer/model/EMA/RNG state, and preserves contrastive occurrence offsets.
Loss means and timing in each row cover the interval since the previous check;
sampling evidence covers the consumed prefix of the current epoch. Selected
raw/EMA checkpoints and their teacher bank have explicit checksum/readout/check
bindings. Export failure may resume publication without training another step.

## Oscar execution and acceptance

Use a separate HOME result/source root and the persistent HOME runtime
`new_balanced_oscar_v1`; raw dataset remains on scratch. Build resident inputs
inside each allocation, without a persistent particle cache. Request one L40S,
6 CPUs and 192000 MiB per fit; CONCAT gets one 72-hour allocation, others 48
hours. Preserve proven CONCAT pair storage and pointwise gradient corrections.
Reserve 24 GiB HOME for 40 continuation states per model, five uncapped EMA
banks, selected predictions, scalar population metadata and operational margin.
Measured startup acceptance must include twice-per-epoch raw+EMA validation,
selected exports, resident preparation, memory headroom and remaining work.

Following the Oscar-specific acceptance policy in the CAP50K plan, use focused
local tests, real installed-Weaver CUDA parity and synthetic production-worker
miniatures locally, then real-data integrated acceptance inside each science
allocation. This explicitly replaces the repository's generic Tigris miniature
requirement for this Oscar campaign. Exact pushed source, runtime imports,
dataset/population authentication, HOME quota and all Slurm test-only requests
must pass before queue tooling submits. No separate preflight job. Local tests
must not claim Oscar resource measurements or scientific performance.
