# Six deterministic trigger views on public JetClass-II

## Scope and interpretation

This v1 development study asks which kinds of information loss leave enough
correlated structure for a distilled HLT student to learn. Direct is the
reference. We compare five changes on the same jets. The generator and its
track model are Loukas's fixed December 16 recipe. The five settings below
are exploratory choices for this campaign. They are neither fitted to
recovery numbers nor validated detector simulations. A large recovered
fraction can result from a very small denominator. Inspect absolute HLT,
Offline and student performance and their per-class gaps together.

This is a separate experiment from the [3M Direct study](../../src/hlt_classification/jetclass2_trigger/public_training.py)
and the historical private Delphes pilot. Reuse the public development data
and implementation, train fresh models. Keep the other jobs untouched.
Neither final-test inputs nor previous model predictions enter the study.
Selecting a proxy on development results counts as exploration. Compare
detector observables independently before drawing conclusions about realism.

## Common population

Start with the authenticated 56 development shards of the public Parquet
sample in the 3M plan. Use independent PCG64 streams seeded by
`[12345, split_index, 620]` to sample without replacement in original shard
order from each split. Preserve source index and original row identity.

| Class | TRAIN | Validation |
| --- | ---: | ---: |
| QCD | 379,042 | 151,651 |
| X_bb | 19,934 | 7,918 |
| X_cc | 20,005 | 8,063 |
| X_ss | 19,978 | 8,035 |
| X_qq | 40,546 | 15,983 |
| X_gg | 20,495 | 8,350 |
| Total | 500,000 | 200,000 |

Use all available offline jet pT. No pT reweighting, flattening or
additional cuts. Training alone uses the existing equal-class sampler with
replacement. Each epoch has 83,200 draws per class, 499,200 total, or 975
complete optimizer steps. Every stage uses the same identity order for a
given epoch. The validation sample keeps its natural composition and all
rows. Jet identities are disjoint across splits. Event independence remains
unverified. The separate public 1M final test stays sealed.

## Trigger rules

Start with `cms-jetclass-direct` for all six. Retain its fixed track model,
energy redistribution, pT dependence, geometry conventions and all other
parameters except the explicit changes below. No stochastic smearing or
track sampling. Probabilities feed deterministic cuts.

| View | Changes | Question |
| --- | --- | --- |
| Direct | Unmodified reference. Track thresholds 0.70 and 0.50. | How large is the gap under Loukas's reference? |
| Soft | Set P_KEEP and P_KEEP_HI to 0.55 and 0.35. | Does keeping marginal tracks preserve usable evidence? |
| Crowd | Soft with a 0.005 minimum angular separation between tracks. | Does losing close neighbors have a different effect from a survival cut? |
| IP | Soft with charged d0 and dz rounded to grids of 0.04 and 0.10 mm. | Can the student learn displaced-track patterns despite reduced precision? |
| Cells | Soft with hadronic and EM cell sizes 0.174 and 0.035. | Can the student exploit charged tracks when neutral deposits merge? |
| Combined | Soft with the Crowd, IP and Cells changes together. | Does the method tolerate combined losses? |

IP rounding uses the nearest grid point with ties to even after trigger
construction. Add the grid step divided by sqrt(12) in quadrature to
positive uncertainties. Keep zero uncertainties zero and neutrals unchanged.
This is an assumed quantization uncertainty. Direct, Crowd and Cells have
no additional rounding. Cross-check track and particle counts, nonzero d0
counts and energy in the saved view summaries. The model never receives
construction indices, particle fates or offline jet metadata as HLT inputs.

The real-input regression test replays all six transformations with labels
and row identities withheld, then repeats them with those metadata present.
Direct agrees exactly with the previously released generator. The following
counts cover the 5,760 class-balanced miniature TRAIN rows only. They
measure the interventions and cannot establish expected recovery.

| Collection | Particles | Charged | Charged with nonzero d0 |
| --- | ---: | ---: | ---: |
| Offline | 282,470 | 141,129 | 141,123 |
| Direct | 260,664 | 115,160 | 115,155 |
| Soft | 265,702 | 122,812 | 122,807 |
| Crowd | 260,432 | 113,847 | 113,842 |
| IP | 265,702 | 122,812 | 47,303 |
| Cells | 243,911 | 122,812 | 122,807 |
| Combined | 236,612 | 113,847 | 45,446 |

IP and Combined erase many small nonzero impact parameters. Compare their
heavy-flavor performance with the corresponding unrounded inputs. Soft versus
Direct isolates the relaxed threshold. Soft versus IP, Crowd or Cells
isolates one further change. Combined mixes all three changes, so a
difference there cannot be attributed to one mechanism.

## Fits and selection

Train one shared OFFLINE CE baseline. Each recipe then has five fits.
The HLT particle tensor is common to M0HLT, DirectKD and DE000 for that
recipe. It comes from the authenticated HLT collection alone. One shared
Weaver Particle Transformer architecture is used with six outputs. CONCAT
adds source tags to distinguish its privileged offline and HLT particles.

| Fit | Max epochs | Input and objective |
| --- | ---: | --- |
| OFFLINE | 15 | Offline CE reference shared by all views |
| M0HLT | 15 | HLT CE baseline |
| CONCAT | 7 | Privileged offline and HLT CE teacher |
| DirectKD | 15 | HLT, 25% CE and 75% temperature-2 Offline logit KD on the classifier |
| DE050 | 7 | Privileged half-interpolation on the HLT shell. Predict Offline, CONCAT and M0HLT |
| DE000 | 15 | HLT only. Predict Offline, CONCAT and DE050 with additional Offline contrastive matching |

DE050 uses the public linear-pT salience recipe with the HLT cardinality
preserved. DE050 and DE000 use native CE, teacher-averaged standardized
embedding Smooth L1 weighted by 10, and teacher-averaged temperature-2
logit KD weighted by 1 through auxiliary heads. DE000 ramps contrastive
weight to 0.3 over three epochs. The 1,024 negatives comprise 512 broad,
256 same-class and 256 semi-hard other-class rows from a 4,096-candidate
pool. All targets are TRAIN-only exports from raw selected teachers.
Saved inference checkpoints contain the native network only.

Train in FP32 with AdamW, peak LR 0.0003, two warmup epochs and cosine
decay to 0.000015 at the stage cap. Keep the global batch at 512 on every
card configuration. Accumulate ordered local groups of 64, reduced to 16
for CONCAT. Merge BatchNorm statistics in group order after each update.
Dropout, floating-point reduction order and GPU models can still affect
training. A single seed cannot measure this variability.

This user-requested study defines a narrow exception to the general
fixed-duration experiment rule. Within a fit, finish successfully after
three consecutive validation epochs without improving the raw checkpoint
selection criterion. Select by maximum macro OvR AUC, minimum cross entropy,
then earliest epoch. Apply that ordering separately to raw and EMA results.
Update EMA parameters with decay 0.999 from initialization and copy the
synchronized running statistics. Only raw selection controls stopping and
teacher exports. Quality never cancels another stage or removes a view.

## Readouts

Each epoch publishes TRAIN sampling evidence, loss, timings and two complete
validation metric sets. The status command shows provisional best epochs,
accuracy, AUC, per-class R50 and available recovery. Final results include
accuracy, AUC, CE, per-class AUC, R50 and R30, QCD passing counts and the
linear recovery of DirectKD and DE000. Read raw against raw anchors and
EMA against EMA anchors. Use 100 times (student minus HLT) divided by
(Offline minus HLT). Leave recovery undefined for a nonpositive or
unresolved gap. A zero passing count gives censored rejection. Keep
negative and above-100% values.

Use the inclusive selected epochs for every region. Recompute the signal
thresholds and QCD acceptance inside the same offline pT bin, with lower
edges included and upper edges excluded. Report 200–500, 500–1,000 and
1,000+ GeV. The last is an extrapolation. Retain missing-class counts.
The report does not supply uncertainty intervals or make a seed-spread claim.

## Qualification and deployment

The input bundle hash is `8501680ca0bb83e36f8378034b15fd17bef16af1cf22ce30da7f0a38c9790200`.
The membership hash is `9653af03ee34e6ba5c8938eba58e36b35823af16cbd80172270da26672653f72`.
The existing [benchmark](../../src/hlt_classification/jetclass2_trigger/public_benchmark.py) dependency snapshot
is `d0aeb9e1a79d6fef1a459499d8e1d1c66502788808270bf2e4c9f87d30837d06`.
The package includes the checked dependency bytes, recipe and model, split
masks, new package and workers. The pilot's previous checkpoints are excluded.
New `JETCLASS2_TRIGGER_SIX_*/v1` records link immutable membership, spec,
intents, jobs, views, stages, epochs, fits, reports, summary, dry runs,
qualification and authorization. Recheck teacher and validation payload
digests and paired identities. Each stage runs once in a fresh directory.
There is no automatic mid-stage restart. Inspect intent, receipt and Slurm
accounting before recovering an interrupted job.

The standalone Hydra launcher uses an immutable release directory. Miniature
preparation builds 13 collections. The qualification sample includes both
split maxima from the selected offline sample, with 960 TRAIN and 96
validation jets per class. Run two epochs of three 512-draw updates, full
negative pools, both checkpoint replays, an additional longest TRAIN row
backward pass, real teacher exports and reports. Miniature metrics are
technical checks only. The full workflow separates the six view builders,
six halfway builders, per-model fits and reports. After successful miniature
accounting and resource checks, Slurm reviews all 51 requests under each
layout with `--test-only`. Dependency edges are verified symbolically and
materialized with actual afterok IDs only upon submission.

| View | Preferred | Alternate | Miniature |
| --- | --- | --- | --- |
| Shared OFFLINE | 2 A6000 | 2 A6000 | 2 A6000 |
| Direct | 1 RTX PRO 6000 | 1 RTX PRO 6000 | 1 RTX PRO 6000 |
| Soft | 2 A6000 | 2 A6000 | 2 A6000 |
| Crowd | 2 A6000 | 4 GTX 1080 Ti | 4 GTX 1080 Ti |
| IP | 4 RTX 2080 Ti | 4 RTX 2080 Ti | 4 RTX 2080 Ti |
| Cells | 4 RTX 2080 Ti | 4 RTX 2080 Ti | 2 A6000 |
| Combined | 4 RTX 2080 Ti | 4 RTX 2080 Ti | 4 RTX 2080 Ti |

Each hardware profile exercises all five per-view stages. This does not
test every view on every GPU. Blackwell uses a private node-local PyTorch
2.7.1+cu128 install per allocation. Existing Hydra environments are unchanged.
Allow 28 GiB of additional free space on Hydra. Measured peak reservation
and timing extrapolations can vary with the node and jet lengths.

Use the Windows checkout and tagging-hlt to reproduce the package locally.
The source ZIP and membership live under `artifacts/jc2_six_v1`.
The `qualify` action is for a fresh release only. Use `watch` to reconnect.

```powershell
python -I -B -u scripts/stage_jetclass2_six.py local
python -I -B scripts/check_jetclass2_six_source.py
python -I -B -u scripts/stage_jetclass2_six.py watch
```

On Hydra inspect the study from the source directory. Use the approved
layout name in place of mini after a full submission.

```bash
BASE=/cs/home/rlyang/hlt_u100_pairs/jetclass2_trigger
KEY=6751f1bfbdfea13768e8f3fdf82eafbbc06bbdf9fcbeabd38450c15aa4170b2f
cd "$BASE/source_${KEY:0:16}"
/usr/bin/python3 -I -B scripts/queue_jetclass2_six.py status "$KEY" --layout mini
OUT="$BASE/runs/six_${KEY:0:16}_r1"
cat "$OUT/mini/results.txt"
```

A full launch is separate. It requires successful qualification, explicit
authorization, the actual pushed source commit and a repeat dry run.
The controller records the operator's commit attestation. It checks release
bytes and does not independently fetch a Git remote. After fetching
`origin/main`, run `python -I -B scripts/check_jetclass2_six_source.py --commit <40-character-commit>`.
This checks ancestry against the fetched branch and compares the 107 code
files to the exact qualification archive after normalizing line endings.
Retain the original snapshot and membership outside Git. The one full claim prevents
launching both layouts. Each view's `results.txt` and `results.json` live
under its layout directory. The layout-level `results.txt` compares all six.

## Qualification evidence, December 20

The nine Slurm jobs below completed with exit code 0. GPU percentages
are the largest PyTorch reservation divided by card memory over the
miniature fits in each job. Hours are extrapolations for a single fit at
its epoch cap. They exclude queue waits, environment staging and data
preparation. Full-size TRAIN banks and different jet batches can change
both memory and timing.

| Hydra job | Work | Peak reserved | Longest projected fit |
| ---: | --- | ---: | ---: |
| 370583 | CPU preparation | — | — |
| 370584 | Shared OFFLINE | 8.46% | 1.46 h |
| 370585 | Direct | 4.29% | 1.25 h |
| 370586 | Soft | 9.14% | 1.60 h |
| 370587 | Crowd | 53.88% | 2.33 h |
| 370588 | IP | 39.87% | 2.47 h |
| 370589 | Cells | 6.96% | 1.52 h |
| 370590 | Combined | 33.95% | 2.29 h |
| 370591 | CPU summary | — | — |

The controller checked the 28 GiB free-space threshold, all 31 miniature
fit records and both sets of 51 full Slurm test-only requests. The receipt
in `$OUT/qualified.json` has content hash
`653c4af84dc1a7a98b575520a4ac5820e8ae4cf9c014c12831f7e162d97c1760`.
Only the nine miniature jobs were submitted. No full-campaign recovery
results exist from this qualification.
