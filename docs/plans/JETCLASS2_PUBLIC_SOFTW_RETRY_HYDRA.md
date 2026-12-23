# SoftW 3M recovery on Hydra

## Scope

This is a continuation of [the public SoftW study](JETCLASS2_PUBLIC_SOFTW_3M_HYDRA.md).
Hydra job 371613 failed during CUDA initialization on gpu1701 before the first
DE050 epoch. The downstream jobs 371614 through 371616 were cancelled by
dependency. Preserve the previous directory, including the interrupted stage.
No changes to the other public JetClass-II studies are part of this repair.

The v5 `JETCLASS2_TRIGGER_SIX_SPEC` layouts are `soft3retrymini` and
`soft3retry`. The full repair binds the v3 spec, qualification, original commit,
release, 11 Slurm receipts, three view manifests and four finished fit hashes in
`soft3_retry.ANCHORS`. It retains the same 3M training jets, 1M validation jets,
SoftW thresholds, raw teachers, seeds, optimizer, batch of 512 and selection.
Use equal class sampling only for training. Do not flatten pT. The 1M test
jets remain sealed.

## Execution

Run a fresh miniature with the existing production workers, including all
six miniature fits and the DE000 memory probe. Require measured capacity
for the two unfinished fits and at least 6 GiB free for the new TRAIN bank,
checkpoints, validation predictions and scratch margin on the home filesystem.
Dry-run the five full jobs. Verify original Slurm accounting and source bindings
before submission. Each GPU job requests four GTX 1080 Ti cards on one node,
excludes gpu1701 and tests CUDA and a four-rank NCCL sum before input staging.
The real fits use 60 GiB RAM and a 48-hour limit each.

1. The CPU prepare worker checks every saved shard, checkpoint, prediction
   and TRAIN bank and publishes `JETCLASS2_TRIGGER_SIX_REUSE/v1` in the new
   directory. Downstream jobs verify this receipt and the files they consume.
2. Start DE050 at epoch 1 with OFFLINE, CONCAT and M0HLT supervision.
3. Start DE000 with OFFLINE, CONCAT and the new DE050. Only HLT is used
   at DE000 inference.
4. Recompute the SoftW report and summary, including the original DirectKD.
   Keep raw and EMA comparisons separate.

Use the tagging-hlt environment and the pushed commit. Run the launch command
only once. Check the launcher log and job receipts if a connection drops.

```powershell
python -I -B -u scripts/stage_jetclass2_soft3.py local --retry --commit $commit
python -I -B -u scripts/stage_jetclass2_soft3.py launch --retry --commit $commit --authorize AUTHORIZE_PUBLIC_JC2_SOFTW_RETRY_V5
```

Inspect the queue with `squeue --me -o '%.12i %.30j %.12T %.10M %R' | grep -E 'JOBID|jcS3r_'`.
The new results live under the printed run directory in
`soft3retry/SoftW/results.txt` and `soft3retry/results.txt`.
