# Four weaker public JetClass-II trigger views on Hydra

## Scope

This development follow-up supersedes only Direct, Soft, IP and Cells in
[the six-view plan](JETCLASS2_PUBLIC_SIX_HYDRA.md). The owner explicitly
retired those four settings. The original Crowd and Combined branches
continue. This was a manual intervention after inspecting four M0HLT
validation results. Keep those measurements and the stop record. Neither
absolute rejection nor recovery determines whether a worker succeeds,
whether a later stage runs or which rows to include.

We want to explore a smaller gap to the same OFFLINE model. The approximate
development targets are X_bb R50 near 600 and X_cc R50 near 215.
They do not establish detector realism. We have inspected this validation
split before and the results are exploratory. No use of final-test data.

| Original | Raw X_bb R50 | Raw X_cc R50 | Replacement | Low / high track cuts | Additional change relative to the Direct preset |
| --- | ---: | ---: | --- | --- | --- |
| Direct | 395.96 | 118.29 | DirectW | 0.50 / 0.30 | None |
| Soft | 572.27 | 169.82 | SoftW | 0.45 / 0.25 | None |
| IP | 479.91 | 136.13 | IPW | 0.45 / 0.25 | d0 and dz grids of 0.02 and 0.05 mm |
| Cells | 490.78 | 162.72 | CellsW | 0.45 / 0.25 | Hadronic and EM cells of 0.1305 and 0.02625 |

Raw OFFLINE reached 833.25 and 317.93 at epoch 5. The W suffix marks
the revised rules. The track model, log-pT ramp, jet-pT term, treatment
of quantization uncertainty and other Direct preset parameters are fixed.
The three variants based on SoftW share the same track cuts.

## Execution and comparison

The v2 SPEC record binds the original v1 split, the original preferred
spec and OFFLINE fit, the two retained report jobs and the new recipes.
The other record types keep their existing contracts and bind their
producing spec through parent hashes. The full preparation job verifies
the existing OFFLINE shards, both selected checkpoints, predictions and
the TRAIN bank from 370773. No second full OFFLINE fit is scheduled.

Use the same 500,000 public TRAIN jets and 200,000 natural validation jets.
Maintain equal-class TRAIN draws, no pT balancing, batch 512, the original
learning rate and seed, 15 epochs for M0HLT, DirectKD and DE000, seven
for CONCAT and DE050 and raw AUC patience three. Keep raw and EMA
selections independent. All five fits per view start from scratch.
Use one RTX PRO 6000 for DirectW, four 1080 Tis for SoftW and four 2080 Tis
each for IPW and CellsW. Only M0HLT, DirectKD and DE000 are HLT-only.

The December 21 allocation revision also requests four GTX 1080 Tis for
miniature OFFLINE. The earlier allocation requested two A6000s for that
check and for SoftW. The revised miniature GPU limits are 15 minutes for
OFFLINE and 30 minutes per strategy. Full fits retain 24 hours. The
hardware change leaves scientific settings fixed. Floating-point results
can vary with GPU type and distributed reductions.

The single-use --switch-pending option verifies the old source-bound
miniature, its Slurm records and continuation. It checks new receipts
before retiring the previous pending summary and its pending jobs.
The new CPU continuation requires successful miniature summary completion
and respects the same atomic full submission claim as the primary process.
Neither process launches the previous A6000 allocation. No running
or completed job is selected for cancellation.

A fresh seven-job miniature checks all 21 fits including miniature OFFLINE
and validates the previous full OFFLINE payloads. The controller checks
measured resource use, at least 20 GiB free for eight new collections,
12 training banks and fit outputs, and all 34 full job requests twice.
The four individual reports depend on their own fits. The final summary
additionally waits for Crowd 370797 and Combined 370821 if still active.
It checks the identical validation pairing, report lineage and shared
OFFLINE fit across all six. Preserve original files and job receipts.

The local staging CLI checks the new archive against an exact commit
on fetched origin/main. With only --commit it verifies code. An explicitly
authorized launch adds --authorize AUTHORIZE_PUBLIC_JC2_WEAKER_FOUR_V2.
The controller detaches on Hydra. Reconnect to the saved log if interrupted.
Do not resubmit the controller. The output path is under
`jetclass2_trigger/runs/six_<source-prefix>_r1/weaker`.
Use the published queue CLI with `status <source> --layout weaker` for
preliminary raw and EMA results.
