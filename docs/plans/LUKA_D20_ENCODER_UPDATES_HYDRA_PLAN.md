# Isolated D20 encoder-gradient and AdamW-update diagnostic

Authority: the user's2026-12-03 request to measure encoder updates while the
existing Hydra studies continue unchanged. This is a TRAIN-only diagnostic,
not a new scientific fit or a change to a registered training objective.

Capture latest authenticated complete-epoch full states from the original
full-wide D20 campaign. Default tasks: D20_s20, D20_EMB25_s20, D20_s22. Each
state must include the actual model/decoder, optimizer, four rank RNG states,
epoch/history and scientific parents. Capture before GPU queueing, with bounded
retry if an active writer retires a source while it is being copied. Never lock,
modify or retire a parent artifact. Completed native-only outputs cannot
substitute for missing decoder/optimizer state. Require an explicit task list
if the defaults no longer have eligible full states; never silently skip one.

Freeze four global256 batches from the authenticated 144-cell balanced TRAIN
sampler, fixed probe seed2026120301. The same batches serve every checkpoint.
Decode only their unique TRAIN rows, native D000 HLT inputs and complete OFFLINE
targets; verify original roles, identities/counts, selected source hashes and
qualified TRAIN normalizer. Reuse existing standardized same-seed U100 EMA05
targets by authenticated canonical row join. No validation/test particles,
predictions, metrics, calibration or selection are used.

On four actual GTX1080Ti ranks with the production FP32/SyncBN/recomputation
path, restore the copied full state and recorded per-rank RNG for each batch.
Every batch is an alternative next update from that same checkpoint, not
consecutive training. Use its next draw position, LR and original coefficients.
Separate CE, unweighted embedding, reconstruction encoder VJP and decoder
gradients from one native forward. Reduce using production sample-weighted SUM.
Measure norms/cosines for the full encoder, particle-block halves, class blocks,
input embedding and classifier; the encoder excludes the classifier/predictor/
decoder. Distinguish pooled/tokens VJPs from native parameter gradients.

For embedding coefficients0/2.5/5, use cloned original model and AdamW state
to measure native updates with and without encoder reconstruction. Preserve
decoder preparation and the original scheduled reconstruction coefficient.
Report reconstruction's incremental encoder update norm relative to the base
update and their directions, including layer groups. These are same-checkpoint
counterfactuals; coefficient0 does not stand for a model trained with EMB0.
Use a private copy of the literal production update function with only the
coefficient lookup and reconstruction tap-capture gate overridden. Do not
mutate donor globals or estimate AdamW steps by summing separately computed
FP32 gradients; near-zero components can amplify rounding through AdamW.
All temporary updates are discarded. Zero gradients and undefined zero-norm
cosines are reported, never scientific failures. Nonfinite required inputs,
invalid lineage and a production-composition/update parity failure fail closed.

Accept each diagnostic batch only after the summed component gradients and
the actual-weight AdamW update agree with the unmodified production kernel at
relativeL2<=5e-4. Record losses, target/support, checkpoint position, measured
resource/time and parity. No live training state, RNG, BN or optimizer is used
or changed. Checkpoint inputs and prepared numeric probe arrays are read-only.

Own fresh source/spec/output root, immutable snapshot/input/submission/report
artifacts, exact pushed source and runtime pins. Registration captures only
small checkpoint files; CPU preparation (4CPU/32GiB/2h) precedes one GPU probe
allocation (4GTX1080Ti/12CPU/96,000MiB/1h). No scientific segments or continuation
jobs. Admission uses actual script sbatch--test-only before any submission.
Initial persistent allowance2GiB plus1GiB spare; no runtime HOME gate or cleanup
of other studies. Poor/zero encoder influence is a valid diagnostic outcome.
All final-test capabilities remain sealed. Real four-Pascal acceptance occurs
inside the diagnostic; local single-GPU tests do not establish remote parity.
