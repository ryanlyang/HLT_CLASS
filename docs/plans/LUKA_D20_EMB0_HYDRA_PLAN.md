# Three-seed D20 without embedding prediction on Hydra

Authority: the user's 2026-12-03 request for a separate D20_EMB0 follow-up,
preserving the running full D20 study and using one uninterrupted job per fit.

## Science

Train three fresh fits, D20_EMB0_s20/s21/s22, with true-label CE plus the
original complete OFFLINE mixed22 set reconstruction. Embedding prediction
has coefficient zero from the first update. There is no teacher bank, main-head
KD, auxiliary logit loss, or contrastive loss. Preserve the original predictor
initialization for component comparisons but never evaluate or train it.
Capture the native jet representation and block-eight particle tokens whenever
reconstruction needs them, independently of the embedding objective.

Use the full authenticated population of the existing
`d20_full_5af66449_r1` campaign: 2,488,148 TRAIN and 497,954 natural validation
jets, six classes, 200 <= offline jet pT < 2600 GeV, population hash
57eb7febd6ee6ae2c9729bdcc5f58a4f34dea232d7b1eaf12b7901ca405025d1.
Retain uniform sampling across 144 class/pT cells with replacement, 2,488,148
draws per epoch, 20 epochs, global batch256, peakLR1e-4, warmup2, cosine floor5e-6.
The decoder coefficient is0.3 from the beginning. The encoder reconstruction
coefficient starts after epoch3 and follows the original six-epoch cosine ramp
to0.3. Preserve the original per-seed native/predictor/decoder starts, sampler,
dropout streams, full particle support, exact assignment, chunk8 backward,
FP32/TF32-off, SyncBatchNorm and activation-recomputation execution.

Both RAW and EMA05 are independently selected by validation macro OVR AUC,
then CE, macro logR50, earliest update. EMA is native-parameter-only, starts at
position3, has half-life0.5 draw epoch, and uses the same fixed8192 balanced
TRAIN BN recalibration on a copy. It never changes training parameters,
buffers or RNG. Report accuracy/AUC, per-class R50/R30 and QCD passing counts,
per-pT diagnostics and the600--2600 slice without checkpoint reselection.
Final-test inference stays sealed. Poor metrics never terminate or skip fits.

## Isolation and execution

Use a new owned source namespace, immutable spec, fresh result root, submission
journals and allocation-local RAM scratch. Existing source/specs, job states,
checkpoints and result payloads are read-only. No scancel, hold, release,
scontrol update, old-job replacement, or parent-campaign lock is permitted.
Read the authenticated original population, canonical untrained starts and
qualified TRAIN normalizer; copy reusable setup into the new owned root after
validation. Never resume an existing scientific fit or selected checkpoint.

Each seed receives one four-GTX1080Ti allocation for all20 epochs, 12 CPUs and
96000MiB host memory. Derive the complete20-epoch request from the authenticated
parent training/validation/BN/input timings, include both readouts, retain a1.5x
margin, round up to full hours and add a further hour. Bound the request at
seven days, subject to real Hydra/QoS admission and measured complete-fit cost.
This is a runtime ceiling, not an
expected duration. There are no five-epoch segments or periodic resubmissions.
An explicit retry after a failed job may reuse its last authenticated full
epoch checkpoint, without changing the scientific schedule.

A CPU prepare may precede the three independent GPU jobs; a CPU report follows
them with afterany. No fit depends on another fit or on the current campaign's
teachers. Before expensive input preparation, each allocation runs the proven
no-P2P communication checks, installed-Weaver parity, independent full-graph
EMB0 gradient/AdamW parity and full-support global256 memory acceptance. Then
run genuine real-input miniature, exact continuation and RAW/EMA native-reload
checks and measure the full20-epoch runtime envelope before science. Reuse the
native persistent ROOT reader and bounded owned-pool retry behavior, never the
previous hanging fsspec-close path. No persistent particle cache is created.

Existing EMA RESULT receipts belong to the recovery execution; their metric
payloads belong to the original science fit's recorded publisher job. Read only
`parent/fits/{task}/runs/{job}/fit/EMA05/metrics.json` for that exact task/job,
with reference hashes and matching recovery/science/fit/report/selection
bindings. Never broaden the payload guard to the workspace root. This is the
original producer layout, not a new scientific artifact version.

Budget4GiB of new persistent outputs plus2GiB initial spare. Check HOME only
at explicit registration/retry, with no automatic runtime HOME gate. Retire
only this follow-up's obsolete restart payloads after a newer durable commit
and final restart payloads after both readouts publish successfully.

RAW recovery uses same-seed parent M0HLT/OFFLINE RAW anchors. Matched EMA
recovery is available only when both parent EMA anchors exist (currently
seed22); expose unavailable anchors explicitly. Absolute EMA and paired
same-readout deltas to D20/W5 remain available for all seeds. Comparisons against
RAW anchors must be labelled separately. Reading results performs no inference.

## Validation and readiness

Baseline before edits:91 tests passed across the original full D20 and future
EMA suites in157.43s. New checks must establish zero embedding gradient and
teacher access, nonzero reconstruction encoder gradient after the delay,
decoder-only preparation before it, matching untrained components, independent
full-graph update parity, RAW/EMA resume/publication, sealed data access,
single-job DAG, bounded storage, submission failure behavior and parent
immutability. New files record donor source and commit in the source map.
Queue readiness requires local checks and a launcher that verifies exact pushed
source and actual scheduler admission, with real Hydra worker acceptance before
scientific updates. No remote acceptance is claimed from local tests alone.
