# SoftW at 3M on public JetClass-II

## Scope

The owner selected the existing 3M TRAIN, 1M validation and 1M sealed test split.
This development study scales up [SoftW](JETCLASS2_PUBLIC_WEAKER_HYDRA.md).
It keeps the same recipe and training controls as the smaller study while
expanding both development populations. Only the six SoftW fits are scheduled.
The [public Direct run](JETCLASS2_PUBLIC_5M_HYDRA.md), other 500k jobs and
IPSafe have separate scopes. The validation split contains the 200k jets
previously used to explore trigger settings. A validation improvement alone
cannot establish detector realism or independent replication.

## Registered inputs

The v3 `JETCLASS2_TRIGGER_SIX_SPEC` uses layouts `soft3mini` and `soft3`.
Existing record formats retain their versions and inherit the new spec digest.
The development bundle is
`8501680ca0bb83e36f8378034b15fd17bef16af1cf22ce30da7f0a38c9790200`.
The new membership is
`1f2bc81bd6e9c7884fabab16a4cd89f13a5ad85a4e89af447762f70e69c6fe5c`.
It takes every original mask in the 56 development shards and preserves row order.
The workflow has no final-test input or inference stage. Jet identities are
distinct between splits. Event-level independence is unverified.

| Class | TRAIN | Validation |
|---|---:|---:|
| QCD | 2,274,452 | 757,937 |
| X_bb | 120,104 | 40,119 |
| X_cc | 119,761 | 39,915 |
| X_ss | 119,655 | 40,095 |
| X_qq | 241,661 | 80,405 |
| X_gg | 124,367 | 41,529 |

Use the original Direct track model with `P_KEEP=0.45` and
`P_KEEP_HI=0.25`. Preserve the Direct log-pT interpolation and jet-pT
term, all other rules and original Offline input arrays. The new run
keeps its own authenticated Offline manifest pointing to those arrays.
Training draws 499,968 times per class with replacement, giving 5,859
complete updates of 512 jets per epoch. No pT cut, pT flattening, loss
reweighting or validation resampling is applied.

Train fresh OFFLINE and SoftW M0HLT, CONCAT, DirectKD, DE050 and DE000.
Use [the same objectives and optimizer](JETCLASS2_PUBLIC_SIX_HYDRA.md).
Only M0HLT, DirectKD and DE000 are deployable with trigger inputs.
Keep 7 epochs maximum for CONCAT and DE050, 15 for the other fits, and
raw checkpoint patience 3. Choose raw and EMA checkpoints independently
by macro OvR AUC, then lower CE, then earlier epoch. Only raw teachers
supervise downstream models. Report validation accuracy, macro and per-class
AUC, CE and R50/R30 with matched anchors, including the three pT bins.

## Execution

Use four GTX 1080 Ti GPUs on one Hydra node per fit, 4 CPUs, 60 GiB RAM
and a 48-hour limit. The two GPU miniature jobs use 16 GiB RAM and
40 minutes each. Check the longest TRAIN row and reserve the incremental
space for all 3M Offline embeddings, normalized keys and logits in the
DE000 miniature. Export predictions in bounded groups of rank batches.
The cache uses a private temporary directory on the GPU node, with
`/dev/shm` as a fallback if local disk space is insufficient.
Keep 17 GiB available in the Hydra home filesystem before submission.
Home capacity is shared with other campaigns and should be monitored.

In the tagging-hlt environment run the local preparation and checks first.

```powershell
python -I -B scripts/stage_jetclass2_soft3.py local
python -I -B scripts/stage_jetclass2_soft3.py qualify
```

Qualification is for a fresh release. For a submitted miniature reconnect
with `watch`. The controller verifies all four technical jobs, six fits,
the projected wall times and a test-only review of all 11 full requests.
Once the owner authorizes full training and the exact code is pushed,
fetch origin/main and use the pushed commit in the following command.

```powershell
python -I -B scripts/stage_jetclass2_soft3.py submit --commit $COMMIT --authorize AUTHORIZE_PUBLIC_JC2_SOFTW_3M_V3
```

The full claim is exclusive. Inspect job receipts and accounting after
an interrupted call. Never blindly resubmit. On Hydra the following
commands show progress and, once complete, the per-view results.

```bash
BASE=/cs/home/rlyang/hlt_u100_pairs/jetclass2_trigger
KEY=e1e485cc60130664dd3141d90450b9827205a1b23f6958d2a08ff19b5d7cdc56
cd "$BASE/source_${KEY:0:16}"
/usr/bin/python3 -I -B scripts/queue_jetclass2_six.py status "$KEY" --layout soft3
cat "$BASE/runs/six_${KEY:0:16}_r1/soft3/SoftW/results.txt"
```

## Hydra qualification on 2026-12-21

Jobs 371577–371580 completed the miniature and all 11 production requests
passed Slurm's test-only check. The qualification digest is
`b123a5e4af5b078014d3bb67b9e494dd5f78b0f1017df6a9bf6a877edf285d2f`.
The time projections below use three training steps per miniature epoch
and the observed validation and export rates. They assume the full epoch
limits and exclude queue waits, input preparation and reporting.

| Fit | Projected hours | Miniature peak GPU memory |
|---|---:|---:|
| OFFLINE | 9.31 | 63.88% |
| M0HLT | 8.96 | 58.70% |
| CONCAT | 13.45 | 64.45% |
| DirectKD | 9.47 | 58.70% |
| DE050 | 4.69 | 58.72% |
| DE000 | 11.91 | 86.14% |

The four jobs qualify the implementation. They supply no evidence about
classification performance on the full development split.
