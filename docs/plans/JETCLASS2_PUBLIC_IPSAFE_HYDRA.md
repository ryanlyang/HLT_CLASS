# Public JetClass-II IPSafe recovery study on Hydra

## Scientific scope

Use the same 500,000 public TRAIN and 200,000 natural validation jets as
[the six-view comparison](JETCLASS2_PUBLIC_SIX_HYDRA.md). Freeze membership
`9653af03ee34e6ba5c8938eba58e36b35823af16cbd80172270da26672653f72`.
Preserve the six labels, full pT range, identical equal-class TRAIN draws
and seed 12345. No resampling of validation jets or pT flattening. Test
data stay sealed. This development comparison is exploratory and uses one
training seed. Event-level independence is unverified.

The owner requested all three full ladders from the start. Baseline ratios
are diagnostics only. No metric gates or changes to queued work. The earlier
0.42 and 0.32 HLT/Offline R50 ratios were measured on a different, private
Delphes split. Use the original public OFFLINE job 370773 for this comparison.
Verify the parent spec, split, selections, predictions, TRAIN supervision
and offline payloads before starting. Do not use the 3M SoftW baseline.

## Supplied trigger revision

The external input is Loukas Gouskos's supplied December 21
`new_loukas_files/make_trigger_view(1).py` (SHA-256
`f1f11eece32c4da321899de0ac153a676ec9deb9501ed246fb0d19902ae1311f`).
It already includes `ipsafe.patch`. Use it in the private transfer archive
with the original `trigger_track_model.npz` pinned by the public benchmark.
No imported donor repository or donor commit. The previous releases retain
their original recipe. The SPEC/v4 contract binds the recipe, source,
original control, split, registration, stage order and transient storage.

Use `cms-jetclass-ipsafe` and vary only P_EXTRA. Preserve P_KEEP 0.70,
P_KEEP_HI 0.50 and the original jet-pT term in the first cut. The second
score replaces both absolute IP values by 0.01 mm and has high-pT threshold
0.40 with log-pT interpolation from 5 to 200 GeV. The first cut can still
depend on displacement. The second can use correlated track features.
No trigger fate, labels or matching metadata enter deployable inputs.

| View | P_EXTRA | Track loss on 12,000 public TRAIN jets |
|---|---:|---:|
| IPSafe945 | 0.945 | 26.03% |
| IPSafe955 | 0.955 | 28.69% |
| IPSafe969 | 0.969 | 33.20% |

These local diagnostics used a uniform draw without replacement from
the public 500k TRAIN rows in manifest order, NumPy default_rng(6202026).
Matched lost 33.44% on those same jets. The full worker records both loss
counts and the number of retained charged tracks with pT below 5 GeV and
absolute d0 above 0.1 mm. Total loss alone cannot establish detector realism.

## Training and storage

The existing objectives, optimizer and raw versus EMA reporting apply.
Train M0HLT, DirectKD, CONCAT, DE050 and DE000 in that order per view on
four GTX 1080 Tis. Use global batch 512, 975 updates per epoch and peak
learning rate 0.0003. Caps are 7 epochs for CONCAT and DE050 and 15 for
the rest. Stop after three non-improving raw validation epochs. Select by
macro OvR AUC, then lower CE and earlier epoch. Only raw teacher exports
supervise later fits. M0HLT, DirectKD and DE000 use only HLT at inference.

Each of three GPU allocations owns one complete ladder. Keep the regenerated
views and new TRAIN banks in private node-local temporary storage for the
life of that job and verify them before reporting. Persist manifests and
hashes, raw and EMA checkpoints, predictions, epoch histories, baseline
ratios and reports. Reusing the transient payloads later requires rebuilding
them. An interruption ends that ladder and requires reviewing its recorded
progress before any restart. Keep all pre-existing jobs independent.

## Execution

In the tagging-hlt environment, run `python -I -B scripts/stage_jetclass2_ipsafe.py local`.
After pushing and fetching the exact source, launch once with the full commit.

```powershell
python -I -B scripts/stage_jetclass2_ipsafe.py launch --commit $COMMIT --authorize AUTHORIZE_PUBLIC_JC2_IPSAFE_LADDERS_V4
```

The controller qualifies all 16 miniature fits including miniature OFFLINE,
checks measured resources and performs a Slurm test-only review before
submitting the full graph. The full graph has one CPU preparation, three
independent GPU ladders and one CPU summary. Each GPU job has four CPUs,
44 GiB RAM, and a 48-hour wall time. Check receipts before any retry.

On Hydra, use the release printed by the launcher.

```bash
KEY=142db0636652b01df392183f84ffa9723274fba65abe7cabda1ef4f3ed693419
BASE=/cs/home/rlyang/hlt_u100_pairs/jetclass2_trigger
D="$BASE/runs/six_${KEY:0:16}_r1/ipsafe"
cd "$BASE/source_${KEY:0:16}"
/usr/bin/python3 -I -B scripts/queue_jetclass2_six.py status "$KEY" --layout ipsafe
cat "$D"/IPSafe*/baseline.txt
cat "$D"/IPSafe*/results.txt
cat "$D/results.txt"
```

The live status uses the best available epoch per readout. The baseline
tables appear after M0HLT selection. The final files provide paired R50
and R30, passing counts, accuracy, cross entropy and AUC by readout.
Inspect X_bb and X_cc HLT/Offline R50 alongside the absolute rejections.
The suggested ranges 0.65–0.93 and 0.64–0.79 are descriptive targets.
