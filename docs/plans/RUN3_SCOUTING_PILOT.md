# Run 3 Scouting six-class pilot on Oscar

This is a development check while the new Run 2 simulation is being produced.
The paired subset is staged on Oscar. The [Oscar runbook](../RUN3_SCOUTING_PILOT_OSCAR.md)
covers the five-fit training implementation and the separate site miniature.
Keep the original 15-class experiments separate.

## Prepared population

Use the paired ScoutingAK8 2024 native compact simulation. The local source is
`../data/ScoutingAK8_native_compact/2024/train`. All 53 ROOT files passed the
source inventory and byte checks. Use one logical `tree` per source. The
original compaction record reports 5,084,737 rows and ZSTD-compressed ROOT
files totaling 38.24 GiB.

Reuse the existing [Scouting baseline, truth and file split](SCOUTING_ALPHA_REPAIR_DISTILLATION_OPTIMAL_CAMPAIGN.md)
before reducing to six labels. QCD uses offline truth `fj_label` 309–313.
Signals use scouting labels 17, 18, 19, 20 with PID 25, and 24 respectively.
The 15-class source audit reads baseline and label scalars for allocation.
The pilot selects only train and validation after allocation. No final-test
particle data, score files or model evaluation are part of this workflow.

| Role | Source files | QCD | X_bb | X_cc | X_ss | X_qq | X_gg | Pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 32 | 400,000 | 40,000 | 40,000 | 40,000 | 40,000 | 40,000 | 600,000 |
| Validation | 11 | 75,000 | 5,000 | 5,000 | 5,000 | 5,000 | 5,000 | 100,000 |

Use one fixed draw without replacement for each class and role. There is no
pT flattening. This pilot has deliberately chosen class proportions. Report
metrics for this mixture. The source files are disjoint across roles. Physical
event independence across files is unverified.

The source and split manifests in `artifacts/run3_scouting_pilot_v1/` are
parents of `bundle/manifest.json`. The bundle contains 43 compressed NPZ
shards. Each stores all 120 native particle and vertex columns as flat arrays
with multiplicities, row scalars, original `source_entry` and six-way
`class_id`. Use the manifest source path, tree and original entry as the
identity. Preserve the charged storage boundary at `n_cpfcands`, followed by
`n_lts` appended lost tracks. Never pass label, observer, identity, index or
pairing metadata into a classifier. Shards have different class compositions.
Shuffle over the entire training population each epoch.

## Transfer from the project root in PowerShell

The bundle has already been built. The second command opens one interactive
Oscar SSH session. Enter credentials only at the login prompt. Keep the
window open until the remote verification message appears.

```powershell
conda activate tagging-hlt
python -B scripts/stage_run3_pilot.py --upload
```

Omit `--upload` to verify locally. The exact destination is
`/oscar/scratch/rlyang/hlt_classification/datasets/scouting_run3_pilot_v1/0b46575fe616b8e4`.
Allow at least 5.22 GiB for the bundle alone plus scratch headroom for later
training caches. Repeating the command checks existing files and transfers
only missing files. A conflicting destination stops the transfer. The
manifest is sent last. No training is submitted.

### Checking a staged copy

The 44 transferred files are self-contained. The upload checks the local
parent `split.json` first. On Oscar, use `transfer.staged_manifest(bundle)`
from `hlt_classification.run3_pilot` before consuming a staged copy. It
requires an exact registered manifest hash and verifies the size and SHA-256
of every listed shard. Once the pilot source is on Oscar, the equivalent
read-only command from its project root is

```bash
python -B scripts/stage_run3_pilot.py --verify-staged \
  --bundle /oscar/scratch/rlyang/hlt_classification/datasets/scouting_run3_pilot_v1/0b46575fe616b8e4
```

### Reproduction

To reproduce the bundle from the original compact sample and pinned split,
keep the original manifest intact and build in a fresh directory.

```powershell
python -B scripts/prepare_run3_pilot.py --workers 3 --work artifacts/run3_scouting_rebuild
python -B scripts/stage_run3_pilot.py --bundle artifacts/run3_scouting_rebuild/bundle
```

The Windows permission fix changed the writer source hash. The uploader
accepts the original manifest and one exact rebuild manifest with that
single change. Both require identical shard hashes. The rebuild uses a
separate destination ending in `eb9c1c339d6eb0e8`. Use the default bundle
above to resume the original transfer. The recorded environment uses NumPy
2.0.1, Awkward 2.10.0, Uproot 5.7.4 and SciPy 1.15.2.

## Five fits

Use the same pairs for every fit. Each input collection has a separate
embedding MLP. Stack its tokens with the other collections before one shared
ParT. Use the local 128-wide, eight-block ParT with six classifier outputs.
The field choices follow the manual AK15 reference configs adapted to this
AK8 data and task. The full reference training recipe differs.

| Fit | Inputs and maximum tokens | Training targets besides truth |
|---|---|---|
| M0HLT | Scouting charged 19 × 90, neutral 7 × 60 | None |
| OFFLINE | Offline charged 30 × 90 including lost tracks sorted by descending unweighted pT, neutral 7 × 60, secondary vertices 11 × 10 | None |
| CONCAT | Both views pooled by particle type, 19 × 180 and 7 × 120 | None |
| DE050 | Matched midpoint using the 19/7 fields | OFFLINE, CONCAT, M0HLT |
| DE000 | Same scouting builder as M0HLT | OFFLINE, CONCAT, DE050 and an OFFLINE-only contrastive target |

CONCAT caps each source first, projects both to shared channels and sorts
the union by transverse momentum within each type. It has no source flag,
extra Offline columns or secondary vertices. Correlations in the native
measurements can still distinguish sources. DE050 uses the same retained
scouting slots before the existing salience-weighted particle assignment.
Appended lost tracks are excluded from that assignment. Use the existing
uniform half-strength interpolation for matched slots and preserve unmatched
scouting particles. Discrete fields switch coherently. Split by resulting
charge, then apply collection caps. This is a privileged teaching view.

Each teacher supplies one 128-value jet embedding and six logits for the
same training identity. Different token counts and input widths never need
to match across networks. The prediction heads are training-only. The
deployable classifier is `PilotFit("DE000").native`. No teacher or Offline
information is needed at inference. Direct reconstruction of offline-only
fields is deferred.

## Training contract v1

Use 15 epochs, batch 128, seed 12345 and no early stopping. Each fit starts
fresh. Every epoch visits all 600,000 TRAIN pairs in the same global PCG64
permutation across fits, including the final 64. There are 4,688 updates
per epoch. AdamW uses betas (0.9, 0.999), epsilon 1e-8 and weight decay 0.01.
Warm up linearly to 3e-4 over two epochs and decay by cosine to 1.5e-5 at
the last update. Use BF16 autocast for training the native network. Compute
auxiliary heads, losses, validation and native target exports in FP32.

- All five networks use unit-weight six-class CE on their deployed logits.
- Each DE stage adds three independent 128-dimensional Smooth L1 predictions
  (beta 1, mean over jets and coordinates), each weighted 10/3. Standardize
  each teacher coordinate with its own TRAIN population mean and standard
  deviation in FP64, flooring the standard deviation at 0.001.
- Each DE stage adds three separate logit heads with weight 1/3 each. Use
  KL from the frozen teacher distribution to the auxiliary prediction at
  temperature 2, multiplied by 4 and averaged over jets. No KD term touches
  the native classifier weights directly.
- Only DE000 adds contrastive CE. Its independent query MLP predicts the
  matched OFFLINE key. Use cosine similarity on normalized queries and
  standardized OFFLINE keys at temperature 0.1. Ramp linearly by update
  from zero to 0.3 over three epochs. This auxiliary branch is discarded.

For the six-class negative sampler, draw 512 class-balanced TRAIN negatives
and 256 further same-class negatives. Propose 4,096 distinct other-class
rows balanced across the remaining five classes. Sample 256 uniformly
without replacement from ranks 257 through 1,024 in descending frozen
OFFLINE cosine similarity to the positive. Preserve proposal order for ties.
The three draws are disjoint and exclude the positive. Distribute class
remainders uniformly. These are distinct jets by source file, tree and
entry. Different jets can still share an event. The older eleven-class
sampler and its ordering are separate experiments.

## Selection and interpretation

Select by validation macro OVR AUC, then lower CE, then earlier epoch.
Report accuracy, CE, per-class efficiency and AUC, Brier, ECE15, classwise QCD
R50 and R30 at that same checkpoint. For each higher-is-better metric,
report 100 × (DE000 − M0HLT) / (OFFLINE − M0HLT) only when the reference
gap is positive and all values are finite. This measures end-to-end
recovery. A separate reduced Offline fit would be needed to isolate the
value of the extra fields.

Compute each operating point with the corresponding signal and QCD only,
using the signal-minus-QCD logit difference (monotone in the pairwise
probability ratio). Take the descending signal score at rank
`ceil(efficiency * N_signal)`, include ties and report both counts.
Zero passing QCD gives censored rejection. Keep negative recovery and
values above 100%. Never cancel a fit or its descendants for weak metrics.

This development pilot uses the v1 data, views and model contracts. The
`SCOUTING_RUN3_PILOT_SPEC/v1` record freezes the population, recipe, source,
environment and dependencies. The miniature uses 8,192 TRAIN pairs (3,072
QCD plus 1,024 per signal) and 1,024 validation pairs (704 QCD plus 64 per
signal), one epoch and the same B128 and objective code. Its artifacts and
scores are separate. Only its resource and integrity checks gate the pilot.
