# Separate Hydra D20_EMB0 follow-up contract

Authority: [active plan](../plans/LUKA_D20_EMB0_HYDRA_PLAN.md).
Namespace: `LUKA_D20_EMB0_HYDRA_*`. All scientific artifacts are v1. Owned
technical launch/startup/storage/activation policies retain their explicit
schema versions. Old namespaces and immutable artifacts are unchanged.

The new recipe freezes three fresh seeds20/21/22, six classes, the authenticated
full [200,2600) GeV population, 2,488,148 TRAIN draws per epoch, 497,954 natural
validation jets, B256 with final84, AdamW peak1e-4/warmup2/cosine floor5e-6,
20epochs and four GTX1080Ti ranks. There is one scheduler job per fit.

The objective is CE plus original complete OFFLINE mixed22 reconstruction.
Embedding and main-logit KD weights are zero from update1; teachers and banks
are forbidden. The dormant predictor retains matching canonical initial tensors
but has no forward, gradients or optimizer steps. Native jet/block8 token capture
depends on reconstruction, independently of embedding. Decoder weight0.3 starts
immediately; encoder delay3 and cosine ramp6 to0.3 are unchanged. Independent
full-graph loss/gradient/AdamW parity covers both decoder-only and encoder-active
branches. No quality-based stopping, skipping or cancellation is allowed.

SPEC binds exact pushed clean source, committed shared dependency hashes,
installed runtime bytes/versions/backend, dataset transfer, copied scalar setup,
parent qualification/resource evidence, per-seed native/predictor/decoder start
component hashes, frozen normalization and saved same-seed recovery anchors.
The original `LUKA_D20_FULL_HYDRA_TARGET_NORMALIZATION/v1` identity is deliberately
retained: its population, TRAIN moments and application are scientifically
identical. Recomputed moments are evidence checked at1e-10/1e-12 tolerances;
the applied qualified record is exact. No selected/trained parent model is reused.

STARTS/SETUP/TASK/PLAN/SUBMISSION_INTENT/SUBMISSION_RESPONSE/SUBMITTED,
EARLY_GPU*/ACCEPTANCE/INITIALIZATION/EPOCH/STATE_RETIREMENT/METRICS/
TRAINING_REPORT/RESULT/RESULTS artifacts bind content and parent hashes.
Epochs are committed last; only older owned restart states may retire. Exact
continuation contains model, decoder, AdamW, CPU/CUDA RNG per rank, history,
readout selections and native-only EMA state. A final state retires only after
both native checkpoint/prediction/metric inventories and RESULT validate.

RAW is primary. EMA05 starts at draw position3, half-life0.5 draw epoch and
uses fixed8192 balanced TRAIN BN recalibration on a copy. Each readout independently
selects by macro OVR AUC, CE, macro logR50, earliest update. R50/R30 and pT/slice
diagnostics use that checkpoint without reselection. Matched recovery is
100*(model-control)/(offline-control) using the same seed and same readout.
An absent EMA anchor yields unavailable recovery; RAW anchors never substitute.

Parent EMA_RESULT receipts remain under the registered recovery's `ema/{task}`
directory. Their EMA_METRICS payload is owned by the original science worker at
`fits/{task}/runs/{publisher_job}/fit/EMA05/metrics.json`. Validate the positive
numeric publisher job, exact task/directory/filename, hash/size, and matching
recovery/science/fit/raw-report/selection before reuse. Existing RESULT and
METRICS v1 meanings are unchanged; no other fit/job or sealed path is allowed.

Only new-root locks, jobs and allocation scratch are owned. Existing Hydra
jobs, sources, specs, payloads and directories remain read-only. No cancellation,
hold, release, old-job dependency or source-path monkeypatch is permitted.
The DAG is ownCPUprepare -> three independent whole-fit GPU jobs -> CPUreport
afterany. Failed scientific metrics still appear. A technical failure propagates
and leaves journals/checkpoints intact. Explicit retry requires every prior own
job terminal, retains completed fits and omits dependencies on purged completed
Slurm IDs. Ambiguous submission requires journal reconciliation before retry.

Actual script `sbatch --test-only` admission precedes any submission. Parent
measurements project the complete20epoch runtime with RAW+EMA and1.5x margin,
rounding plus an hour, capped at7days; rejection never triggers segmentation.
Early synthetic checks run as a bounded15minute GPU step before particle input.
Real-input parity, reload, full-state continuation, complete validation timing and
full-support memory acceptance run inside each full-fit allocation before
science. Local CUDA evidence does not claim four-GPU Hydra or Tigris acceptance.

Initial registration/explicit retry admit4GiB new output plus2GiB spare. There is
no automatic HOME recheck, runtime output quota or parent storage reservation.
Persistent ROOT handles and bounded owned-pool retries preserve every authorized
span, original row order and file hashes. Validation decodes HLT branches only;
offline targets are TRAIN-only. Final-test inference remains sealed.
