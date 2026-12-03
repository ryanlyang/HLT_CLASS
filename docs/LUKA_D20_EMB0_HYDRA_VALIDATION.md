# D20_EMB0 Hydra implementation validation

2026-12-03. [Active plan](plans/LUKA_D20_EMB0_HYDRA_PLAN.md).

## Registration repair after first deployment

Source `7d79e214` passed runtime imports and failed before campaign SPEC creation
or any `sbatch`: the EMA RESULT receipt was correctly found in recovery storage,
but its metric reference was incorrectly confined to that same root. The actual
`Companion.finish` producer publishes the metric below the original science
fit's `runs/{publisher_job}/fit/EMA05` directory. The first fixture put it under
recovery storage and therefore missed the integration error.

The corrected reader validates the original science, recovery, fit and RAW
report bindings before reading the exact task/job/filename payload. It retains
hash/size, symlink/traversal, readout, selection and validation-row checks. No
workspace-wide allowlist or fallback anchor was introduced; scientific schemas,
recipe and old artifacts remain unchanged. Producer-layout sources are pinned
to `luka_d20_input_recovery/{ema,ema_training}.py` at
`78fc576939ee0543ee3861e623b25933931f74ad` in the donor map.

Evidence: the original focused subset passed5 tests; changing its fixture to
the real payload layout reproduced the exact remote PermissionError. After
the repair,22 targeted checks passed in19.18s, including the existing
`Companion.finish` publisher with synthetic predictions and the EMB0 reader,
all-six-anchor registration, read-only parent preservation, and18 negative
path/hash/lineage cases. The complete EMB0 plus existing future-EMA suites
passed66 tests in145.00s (50 EMB0,16 existing EMA), with no skips. Existing local
CUDA/native-update/publication/continuation checks still pass. Python syntax
and scoped diff whitespace checks pass.

The failed launcher log/worktree is preserved. Relaunch requires a new pushed
source commit and its fresh result/launcher root; no old campaign files or
currently running Hydra jobs are changed. No remote acceptance, commit/push,
new Slurm job, training or final-test inference is claimed by this repair.

## Initial implementation evidence

Before edits, original full-D20 and future-EMA focused suites passed91tests in
157.43s. The implementation lives in a separate package and leaves original
scientific and execution modules unchanged. Donor byte maps record exact original
sources; deployment verifies the pushed clean source and committed import closure.

New focused coverage includes matching real installed-Weaver native/predictor/
decoder initialization for all three seeds without RNG consumption; zero predictor
forward/gradient, nonzero native reconstruction gradients; independent full-graph
loss/gradient/AdamW parity before and after delay; exact full-state continuation;
single-job Slurm DAG and installed parser; copied setup/source checks; sealed,
role-bounded real ROOT decoding and no validation offline branch access; native
RAW/EMA publication and export interruption recovery; absent EMA anchor handling;
storage and teacher-bank prohibition.

Final local evidence:

- New focused suite:30 passed in82.43s, no skips. Includes real installed
  Weaver0.5.3 on the local NVIDIA RTX2000 Ada laptop GPU, independent complete
  graph parity at positions2/20 and a global256 backward with synthetic short
  particle support. Reconstruction VJPs reach the native encoder while the
  predictor is never evaluated and its gradients remain absent.
- Combined new/old full-D20/future-EMA regression:119 passed in221.47s.
  This run included28 new checks and all91 original regression checks; the
  final30-test new suite also covers saved parent EMA companion lineage and
  clean pushed-source capture/drift rejection.
- Genuine spawned native-ROOT input build, repeat numeric-cache byte equality,
  exact frozen normalizer application, role-bound reads, bounded replay and
  no repeated accepted prefix passed locally.
- Full20epoch production-loop synthetic miniature published RAW and EMA;
  injected failure during EMA export retained the complete state, then a fresh
  accepted job exported both streams without another training update. Exact
  serialized next-update decoder/AdamW/EMA/RNG equivalence also passed.
- Submission dry review, explicit authorization, direct Unix-shebang script,
  five-task DAG, failure journals, parent immutability, source drift rejection,
  Python/Bash syntax, LF scripts and documentation links passed.

Commands used the `tagging-hlt` Python, `PYTHONDONTWRITEBYTECODE=1`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, source plus the installed Weaver0.5.3 path,
and pytest `-q -p no:cacheprovider`. Regression files were
`tests/test_luka_d20_emb0_hydra.py`, `tests/test_luka_d20_full_hydra.py`,
`tests/test_luka_d20_future_ema.py`. Local acceptance is synthetic and single
GPU; it does not claim full316-target/280-HLT support on four Pascal GPUs.

Primary adapted donor: original `luka_d20_full_hydra` package/CLI/shells at
`5af66449d2b56ae37b01a642c7246027db94b097`. Native-reader and bounded-decode donor:
`luka_d20_input_recovery/{reader,decode}.py` at
`c09f3f9298dabbb7ce6f5f78624a3d88c72a9f43`. Per-file byte hashes and committed
shared Python dependency hashes are in `luka_d20_emb0_hydra/donors.json`;
[source map](LEGACY_SOURCE_MAP.md) records migrations. The new
[contract](contracts/LUKA_D20_EMB0_HYDRA.md) owns EMB0 artifacts; original
scientific namespaces and immutable campaign meanings remain unchanged.

Measured complete-model persistent inventory:3,406,393,754bytes, about3.17GiB,
inside the4GiB output allowance. Teacher-bank bytes0; native selected outputs
51,442,176bytes; predictions191,214,336bytes; staged concurrent restart allowance
852,047,928bytes. Initial admission also keeps2GiB spare. This estimate is not a
runtime storage gate and excludes unrelated campaigns' future growth.

No remote Hydra job, final-test inference, existing job modification, data
deletion, commit or push is performed by local validation. Four actual GTX1080Ti
distributed parity/SyncBatchNorm/memory/timing, real new-dataset acceptance and
Hydra/QoS admission remain authoritative remote checks. The launcher and each
science allocation enforce these checks before scientific updates. No Tigris
validation is claimed for this Hydra-specific follow-up.
