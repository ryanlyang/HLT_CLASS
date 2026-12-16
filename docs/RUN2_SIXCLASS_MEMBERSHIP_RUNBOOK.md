# Freezing the Run 2 six-class split on Oscar

Job **10641821** completed successfully in4m14s. The operator supplied its
canonical summary with manifest hash
`1ccf434338c32af9202699361b84f4a72cdea4c7a859f3765c06198ebad6de19`.
Published per-class counts match the table below exactly. The worker verified
persisted membership before writing the summary; future consumers must verify
the manifest/payloads again before reuse. No training or inference was run.

The [plan](plans/RUN2_SIXCLASS_MEMBERSHIP_PLAN.md) uses all 7,507,526 eligible
jets: 4,507,526 TRAIN, 1,000,000 validation and 2,000,000 final test. Each split
has natural class proportions; equal-class TRAIN sampling comes later.

The expected class quotas, computed before source decoding, are:

| Class | TRAIN | Validation | Final test |
|---|---:|---:|---:|
| QCD | 3,812,212 | 845,744 | 1,691,488 |
| X_bb | 137,844 | 30,581 | 61,161 |
| X_cc | 138,062 | 30,629 | 61,258 |
| X_ss | 137,822 | 30,576 | 61,152 |
| X_qq | 138,142 | 30,647 | 61,294 |
| X_gg | 143,444 | 31,823 | 63,647 |

## Submit

On the local Windows checkout with `tagging-hlt` active:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python -B scripts/stage_run2_membership.py --upload
```

Complete Oscar password/Duo privately in that console. The tiny authenticated
source bundle uploads over SSH. The receiver authenticates the exact accepted
audit, registers the frozen policy, tests the scheduler request and submits one
CPU job (2 CPUs,8 GiB,2h,no GPU). It prints `MEMBERSHIP_SUBMISSION` with job/log
paths and saves a local `artifacts/run2_membership_oscar_*/oscar_submission.json`.
Rerunning the same source returns its existing receipt instead of submitting
again. An unconfirmed claim blocks automatic retry; inspect the exact job first.

Canonical output:
`/oscar/home/rlyang/hlt_classification/foundations/run2_extrafeatures_sixclass_v1`.

```bash
F=/oscar/home/rlyang/hlt_classification/foundations/run2_extrafeatures_sixclass_v1
cat "$F/results.txt"
squeue --me -o '%.18i %.30j %.2t %R'
```

The receipt supplies the exact `attempts/<release>/freeze-<job>.out` to tail.
`membership_manifest.json` plus `policy.json` and `members/*.npz` are the frozen
foundation. `attempts/<release>/tools` preserves execution source. The immutable
manifest inventories the execution spec as well. A successful rerun also
republishes a missing identical `results.txt`, without reshuffling any jets.

## Verify

Use the receiver's isolated tools and the same runtime recorded in its receipt:

```bash
E=/oscar/home/rlyang/hlt_classification/environments/new_balanced_oscar_v1
# Set TOOLS to the exact attempts/<release>/tools directory from the receipt.
PYTHONNOUSERSITE=1 LD_LIBRARY_PATH="$E/lib" "$E/bin/python" -B -s \
    "$TOOLS/scripts/freeze_run2_membership.py" verify --root "$F"
```

Verification reads saved membership/source metadata, not ROOT particles. The
worker rehashes all30 ROOT files on scratch and reads only raw truth, match flag,
two multiplicities and Offline pT. Approximately150MiB of membership storage is
expected. No training, model inference or final-test inference is performed.
Jets are disjoint; event independence remains unverified because event IDs are
absent. Later campaigns must bind this exact manifest and must not refreeze the
split when changing a model's random seed.
