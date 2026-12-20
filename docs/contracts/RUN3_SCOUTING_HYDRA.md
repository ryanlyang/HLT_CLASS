# Run 3 Scouting on Hydra

**Scientific design `RUN3_SCOUTING_HYDRA_60/v2` • 15 December 2026**

The [implementation plan](../plans/RUN3_SCOUTING_OFFLINE_SUPERVISION_HYDRA_IMPLEMENTATION_PLAN.md)
defines each target, view, comparison and numerical convention. The ordered
[registry](../../src/hlt_classification/run3_hydra/registry.json) and the plan's embedded JSON
must agree. The [runbook](../RUN3_SCOUTING_HYDRA_RUNBOOK.md) covers execution.
This contract describes the local implementation. No Hydra capacity or result is assumed.

## Study identity

* Pin the order-sensitive compact registry digest
  `7dc77f8f90fe380dfe35e9ec6f0920ebc0ed223e1317d000571952da20482208`.
  Reject duplicate keys and any change to the graph, term order, weight or seed.
  Expand fractions before tensor computation. Slot order comes from the compiled registry.
* Retrain 15 references and producers and 45 individual DE000 students. The 12 new rows
  vary only the reconstruction coefficient. All 60 fits run even if a teacher or control
  performs poorly. The Oscar pilot, its natural-order variant and the Run 2 studies
  keep their existing separate contracts. No historical weight initialization or inference fusion.
* Use the original 43 Run 3 shards and manifest. Authenticate source path, tree and entry,
  labels, baseline, identities, role disjointness and quota in order. The TRAIN inventory is
  400,000 QCD and 40,000 of each of five signals. The validation inventory is 75,000 and
  5,000 each. Event independence remains unverified. Alternative repacks are out of scope.
* Reuse `SCOUTING_RUN3_EQUAL_CLASS_SAMPLING/v1`. Draw 100,000 times with replacement
  from each class, then shuffle, using PCG64 seeded by [12345, epoch, 2]. All fits share
  the draws, including the 64-row tail. No pT flattening or loss class weights.
  Fifteen epochs give 70,320 updates per fit. Teacher moments, labels, negative banks and
  cached predictions are indexed by the unique TRAIN population before resampling.
* Scope is either `technical` or `development_validation`. A miniature uses one epoch,
  12,288 draws and the pilot miniature quotas. Full-layout profiling in technical scope
  uses the real TRAIN and validation sizes for engineering measurements only.
  No role or CLI option permits final-test access.

## Prediction and losses

The only student export is the six-logit native Scouting ParT. The charged and neutral
collections are separate. The training path carries slot maps beside four-vectors through
the same trimmer and discards them before particle pair features. Target masks, assignments,
teacher outputs, identifiers and labels cannot enter the deployed tagger. The independent
student replay opens native state and validation data and authenticates the parent seals.
The owning worker checks parent payloads. Replay must match selected logits exactly.

The native Scouting tagger must be the first parameter and buffer block of each student
and M0HLT. Four-device copies pack tensors in registration order. Register all auxiliary
heads after the native network to keep the same offsets as standalone deployment.
Qualification exercises full and stripped Scouting forwards on real miniature validation
inputs in each family's mechanics job before the per-fit independent selected-state replays.
Neither comparison permits a numerical tolerance. A prior release's optimizer slots
must never be loaded under the new parameter order.

All 45 students retain the R00 objective. Truth CE has weight 1. The three embedding
predictions have 10/3 each. Three separate KD heads have 1/3 each with temperature 2
and the squared temperature multiplier. OFFLINE-only matching ramps to 0.3 over three epochs.
The 1,024 negatives use the full pilot quota. All added loss components ramp over the
same interval, with weight proportional to the one-based update until the cap.
The three teacher targets for R00 are OFFLINE, CONCAT and DE050. DE050 itself uses
OFFLINE, CONCAT and M0HLT. Native R00 classification has no direct logit KD.

| Students | Added objective at full strength |
|---|---|
| R00 | None |
| R01–R05 | 10 each for one of SV summaries, extended summaries, histograms, disk or annuli |
| R06, R07, R08 | 2 for SV, displaced or full set reconstruction respectively. Each also has four independent fits at 0.5, 5, 10, 30 |
| R09–R13, R15 | 10 for an extra-only or joint representation, a logit residual, frozen evidence or a frozen correction, as named in the registry |
| R14 | 5 frozen evidence + 5 frozen correction |
| R16, R17 | Four times 2.5, or four times 1.25 plus 5 for the aggregate correction |
| R18, R19 | 10 for the privileged Scouting + SV teacher or its matched variant |
| C01, C02, C03 | 10 duplicate OFFLINE, 5 + 5 common-context control, or 2 detached full decoder |
| T02_W10, T06_W10, Q07_W10 | 10 for the tree, dynamic graph or six queries together |
| B04 | Add 10/3 to each existing embedding term without adding a head |
| M01, M03, M06, M08, M13, M15 | Add 20, 22, 20, 30, 20 and 22 respectively across their component families |

The reconstruction decoder matches unordered objects within each collection with SciPy
linear assignment on detached costs. It differentiates the selected presence, four-vector
and typed field losses, including empty populations. R07 uses signed significance > 5
after the top-90 cap. Keep ordinary versus appended provenance distinct from the stored
lost-track flag. Signed transforms preserve finite negative SV mass and fit-quality values
observed in TRAIN. COMMON never consumes the exclusive fields. FROZEN, MULTI and CONTEXT
restore the same COMMON state and preserve its buffers. Their teacher-side classification
uses 0.75 truth CE and 0.25 OFFLINE KD, as does JOINT. C03 must reproduce the selected
native R00 state exactly. A failure of this invariance is a technical failure.

## Hydra qualification

`SCOUTING_RUN3_HYDRA_SITE_EVIDENCE/v3` is the site policy in `design.json`.
Its identity enters the specification through the design hash. The scientific
registry, training schedule and artifact envelopes keep their v2 semantics.
For this study the genuine miniature requirement is fulfilled on Hydra.

The nested `SCOUTING_RUN3_HYDRA_PLACEMENT/v4` policy in the design, SPEC and dry plan
binds the complete fit-to-family map, typed Slurm resources, mechanics IDs,
memory tiers and a numerical compatibility check. The recipe
points to this policy. Prior locks, approvals and registrations cannot be
reused. The science definitions and
population stay fixed. See [placement.py](../../src/hlt_classification/run3_hydra/placement.py).

| Family | Hydra GRES | CUDA name, with optional NVIDIA prefix | Capability | Fits | Profiles |
| --- | --- | --- | --- | ---: | ---: |
| `1080ti` | `gpu:geforce_gtx_1080_ti:4` | GeForce GTX 1080 Ti | 6.1 | 30 | 22 |
| `2080ti` | `gpu:geforce_gtx_2080_ti:4` | GeForce RTX 2080 Ti | 7.5 | 30 | 26 |

Slurm selects any single node satisfying the typed four-card request, CPU count and
memory tier. Check typed inventory and all 15 exact admission commands. The
`site_inventory` file carries `contract` equal to the site policy, `commit` and
`requests`, ordered as in `placement.probe_commands()`. A driver survey or a
node exclusion from a previous policy invalidates this evidence.

Each GPU worker, including a fresh replay interpreter, checks its allocation,
four visible devices, model, capability, CUDA 11.8, deterministic FP32 settings,
transport and a kernel calculation. Record the single numeric NVIDIA driver
version in the job log and GPU result. It can differ from the mechanics driver.
The two mechanics jobs supply separate immutable numerical references.

`SCOUTING_RUN3_HYDRA_NUMERICAL_CHECK/v1` uses freshly initialized M0HLT
(seed 12345), evaluation mode with gradients, four synthetic Scouting jets
(CPU generator seed 18653), masked charged and neutral collections of lengths
eight and five, and labels 0 through 3. Preserve the worker RNG. Each of four
cards runs the same forward pass and mean cross-entropy backward pass.
Check finite hidden states and gradients. Store these 68 FP32 values per card
in `hardware.numerical.values`, in row-major order.

| Zero-based coordinates | Quantity |
| --- | --- |
| 0–23 | Six logits for each jet |
| 24–39 | First four coordinates of each jet embedding |
| 40–63 | First four columns of the classifier weight gradient |
| 64 | Cross-entropy |
| 65–67 | Gradient L2 norms for the charged embedder, neutral embedder and transformer |

Require finite values, active output and gradient blocks, positive loss and norms.
Compare each card to card zero within the job and to the corresponding card of
its original family reference. For this check alone use
`abs(actual - reference) <= 1e-5 + 1e-4 * abs(reference)` per coordinate.
The absolute term covers near-zero FP32 values. The relative term allows small
arithmetic differences at larger scales. These initial tolerances require
verification on both Hydra architectures. A test of one small model cannot
establish equivalence of every training kernel.

CPU acceptance repeats the comparisons from hash-verified task results, reports
`observed_drivers` and carries the original mechanics profiles into science.
The science report and final verification recheck fit profiles against those
same references. Selected-logit hashes, bank checksums, exact restart tests
and existing metric rules keep their original semantics. Keep comparisons
within a family and report the family for each fit.

* Admission to the technical phase requires exactly `installed_weaver` and
  `site_inventory`, plus `read_burst` when `writers > 1`. Each reviewed record
  binds a nonempty file by absolute path and SHA-256 to the exact release
  commit with `passed: true`. The burst record also binds an integer
  `concurrent` at least as large as `writers`. Registration and technical
  reload both check these bindings. An index from the previous policy must
  be regenerated for the new commit.
* The technical graph starts with `mechanics` and `mechanics_2080`.
  Both must pass before the first miniature. The CPU acceptance job
  depends on both mechanics records, all 60 real miniatures and 48 profiles. Science
  registration requires a completed acceptance job whose output hash matches
  the recomputed qualification and published `accepted.json`. Technical
  registration and standalone parity logs cannot authorize training on the
  full split. The full dry plan and separate operator approval remain required.
* Mechanics checks host memory before releasing the miniature fits. Mechanics
  and the 48 profiles record `host_counter`. The preferred nested contract is
  `SCOUTING_RUN3_HYDRA_JOB_MEMORY/v1`. It contains `contract`, the decimal
  Slurm `job` string, absolute counter `path` and positive integer `peak_bytes`.
  Resolve the current process's memory hierarchy to its exact `job_<id>`
  ancestor. Use v2 `memory.peak` or v1 `memory.max_usage_in_bytes` with
  `memory.use_hierarchy=1`. Reject service-wide, task-only, missing and
  ambiguous readings. For each profile take the final reading after teardown
  and require the same counter and a nondecreasing peak since startup.
* Only when the v1 memory and unified memberships both equal
  `/system.slice/slurmd.service` and the freezer matches
  `/slurm_<node>/uid_<uid>/job_<id>/step_batch` on the worker, record
  `SCOUTING_RUN3_HYDRA_PROCESS_BOUND/v2`. The freezer provides
  identity only. The record binds job, node, uid, freezer path, memory group,
  the parent and largest reaped child RSS in KiB, the joined loader pools,
  four worker slots and the 32 GiB allowance. Each process registers its PID
  at initialization and records its own positive Linux `VmHWM` in KiB at
  shutdown after sending results. Require one reading per registered PID,
  unique within each pool. Pool lifetimes are sequential. Mechanics collects
  six pools (one layout check, three parity checks and two continuation
  views). A profile collects six pools (TRAIN and validation for three
  trials). Require all six on final qualification and CPU acceptance.
  Epoch diagnostics may record a partial sequence of complete pools.
  Recompute `loader_peak_kib` as the maximum over the individual readings.
  Compute `bound_bytes = 1024 * (max(self_kib, largest_child_kib) + 4 * loader_peak_kib) + 32 * 2^30`.
  The largest reaped child can reflect the parent before exec and includes
  unrelated helper processes. Version 1 evidence lacks loader measurements
  and cannot qualify a version 2 run.
  The allowance and limitations are documented in the implementation plan.
  Epoch diagnostics leave `cgroup_peak` null for this method.
* Both design and dry plan include the host memory policy. CPU acceptance
  checks job identity against the accepted attempt and verifies `host_peak`
  equals the measured peak or recomputed bound plus 2 GiB before applying
  the existing 85% rule and any cold rebuild allowance. The mechanics check
  cannot substitute for a full-layout profile. A different source or policy
  requires new evidence and approvals.
* Reserve 96 GiB for each mechanics and miniature task and 112 GiB for each
  full-layout profile. Size science per fit, taking the larger of its profile
  and any cold regeneration with held banks. Round the bound divided by 0.85
  up to a multiple of 16 GiB, minimum 96 GiB. Reject requests above the operator
  cap or 192 GiB. Never clip an oversized request. The 12 weight-only variants
  inherit profiles on their own family.
* The optional `RUN3_HYDRA_CONDITIONAL_RELEASE/v4` controller verifies exact
  CPU and per-family Slurm test-only vectors at all seven GPU memory tiers.
  It binds the new design, full command templates and both approvals, checks
  the two-job mechanics launch, and allows at most one CPU callback per
  technical task. The measured resource plan must match the acceptance.

## Paired recovery v1

`SCOUTING_RUN3_HYDRA_PAIRED_RECOVERY/v1` is a new nested execution contract.
The scientific registry and v2 envelopes retain their identities. The new source,
evidence, budget, plan and approval hashes distinguish this path. The rules here
supersede the general repeat-on-source-change and unrestricted family placement
rules only for this amendment. The previous conditional launcher is ineligible.

* Only `tech_0a8b1b0a5fb6_r1` from `bb97dc556a5637290e6986b6a66ea8f2f1b522ba`
  may supply evidence. Reconstruct its exact spec, plan, approved commands, Slurm
  outcomes and 110 successful first attempts. Require the failed comparison in
  job 368670 and no archived acceptance. Check the old and new detached worktrees,
  unchanged environment, split, design, original installed-Weaver parity and
  six-reader probe 366642. Reject changes outside the limited file list in
  [recovery.py](../../src/hlt_classification/run3_hydra/recovery.py).
  Review every allowed diff. The list includes one independent Run 2 file
  already present in the parent of this change. Run fresh installed-Weaver
  checks, typed inventory and Slurm admission tests. No archive writes or
  profile retirement are permitted through this path.
* Require new mechanics on both families. Run `paired` in one four-card Pascal
  allocation with six loader pools. Use the three verified original miniature
  TRAIN banks. Match common inputs, student initialization, shared weights,
  gradients, AdamW, RNG and negative sampling at initialization and after
  seven 128-row steps and one 64-row step. Independently train each control
  for its original 96 updates and compare the full shared student, optimizer
  slots, winning state including logits, RNG and draws exactly. Check zero
  gradient from the detached decoder into the encoder, particle and class
  blocks and require a decoder optimizer update. Never apply GPU probe tolerances
  to training trajectories.
* In the same allocation run CONCAT continuously and with a fresh model,
  optimizer and journal reader after epoch 8. Use 15 miniature epochs of 192
  balanced draws each, including the 64-row tail. Compare the entire final
  checkpoint, including the winner and random states, excluding only journal
  parent hashes containing timing evidence. These timings cannot size science.
* CPU acceptance rechecks the old 60 fits, ancestry, epochs, state retirement,
  validation predictions, cached banks, full-layout benchmark payload hashes,
  host readings and numerical evidence against both sets of mechanics. It
  records the historical mismatch explicitly. The paired result supplies the
  new exact control check. A fresh qualification signature binds the previous
  receipts, the new jobs and the recomputed resources. Full validation training
  requires a separate dry run and approval in a new root.
* Use 8 and 7 epochs in the existing worst-of-three forecasts. Charge each
  allocation all fixed overheads and probes, including replay and export.
  Charge the second a further build and four checkpoint transactions for
  restore. Apply the 25% plus 900 s margin to **each** leg and require both
  requests within 2,880 minutes. The aggregate minutes are for accounting.
  The first job publishes only a `CONCAT_BOUNDARY/v2` result in its attempt
  with the parent binding, epoch-8 tip, update 37,504 and the two live state
  references. Reconstruct and verify this boundary on resume, including retries
  after later epochs. Restore from the latest authenticated pair of live states.
  Missing committed state is fatal. Only `CONCAT` completes the 70,320-update
  fit and publishes the selected teacher after the usual independent replay.
* Pin `CONCAT_first`, `CONCAT`, `R00` and `C03` to the paired host. Test the
  four resource requests at registration. Preserve the driver records, typed
  allocations and numerical checks. Require R00 before C03, then compare
  selected native tensors exactly at C03 completion and final closure.
  A scheduling delay or driver change never permits a silent fallback.

## Publication and restart

The recipe binds `SCOUTING_RUN3_HYDRA_METRIC_REPLAY/v1` in `metric_replay`.
The producer and independent replay require exact validation metrics. A reader
may admit FP64 roundoff only after verifying the recorded epoch selection,
selected checkpoint and validation payload, population and FIT receipt,
including the exact logit digest. For `ece15`, `brier` and `cross_entropy`,
both values must be finite nonnegative floats. Require
`abs(replayed - saved) <= 8 * 2^-52 * max(1, abs(saved))`. Log the fit,
field and both values on any accepted difference. Compare every other field
by exact canonical encoding, including all AUCs and entire R30 and R50 records.
Never replace a published value or compare candidate epochs using a tolerance.
The nested policy changes the design, specification and approval hashes.
Artifact envelopes stay at v2. Requalify on the new source.

For a missing accounting comment on a live allocation, match the exact
Slurm ID, owner and job name in the live queue and check the resulting
comment against the recorded submission. If the allocation leaves the
queue during lookup, requery accounting for that ID. A conflicting tag
or an unresolved lookup blocks advancement. Only a matching accounting
record can establish a terminal outcome. This is an operational lookup
rule and leaves the attempt and outcome schemas unchanged.

Use `SCOUTING_RUN3_HYDRA_<KIND>/v2`, schema 2, sorted compact finite JSON, SHA-256 over
the envelope excluding `content_hash`. Required envelope fields include scope, source,
parents, data, sealed test status and event-independence status. The source digest binds
the detached Git tree, paths and file hashes. The spec binds the dataset, environment,
design, evidence, resources and population. File references include basename, byte count
and SHA-256. Array hashes include role/name, dtype, shape, axes and contiguous bytes.
Write temporary siblings, fsync, link without replacement and sync the directory. Accept
an already published file only if identical. Checksum integrity assumes a trusted workspace.

| Records | Purpose |
|---|---|
| SPEC, PLAN, APPROVAL, RESERVATION | Bind a root, exact commands, execution profile, admission decision and release |
| INTENT, RESPONSE, ACCEPTED, OUTCOME, REJECTED, RECOVERY, RESULT | Track scheduler exchanges by task and attempt, including interrupted submissions |
| DEPENDENCIES, PARENTS | Bind verified producers, ordered terms, inputs, target hashes, moments and seeds |
| EPOCH, ORPHAN, RETIRE | Chain states, sample order, exposures, diagnostics, selection and retirement |
| SELECTED, BANK, FIT | Seal selected native state, validation scores, TRAIN export evidence and successful replay |
| QUALIFICATION, PROFILE_RETIREMENT, PROFILES_RETIRED | Keep measurements separate from reusable science artifacts and audit optional disk reclamation |
| REPORT | Bind all 60 completed FIT hashes and paired development results |

One scheduler attempt owns one fit with an exclusive writer lock. The last two committed
boundaries retain full state until publication. A boundary contains model, nonpersistent
trim counters, optimizer, RNG streams, update number and winner including validation logits.
Quarantine uncommitted state and restart at the next complete epoch. Never silently roll back
a corrupt committed tip. An export failure after the last epoch can replay the stored winner
without training. Verify the epoch chain, replay, bank and FIT before retiring optimizer state.
Selected checkpoints and validation logits remain available for audit. No performance cutoff
is allowed in admission, restart or release.

## Execution decisions and limits

The scheduler releases complete waves of eligible work, up to the reviewed writer
count, six overall and three per family. A slow allocation can delay the next
wave. This sacrifices utilization for a bounded disk reservation and dependency checks before
each release. Technical profiling uses 48 computational layouts. Every scalar variant also
runs its own real miniature. Only the 12 additional pure coefficient variants inherit a timing
profile. The temporary technical benchmark banks are separate from the science cache. The
optional retirement command operates only on accepted technical benchmarks with an exact
plan approval. M0HLT remains in the 2 GiB science pool throughout the run for simpler replay.
The three core banks remain durable. Only the four persistent ladder banks can supply
cross-family dependencies. A missing or corrupt persistent payload stops the consumer.
Regenerate uncached optional banks only on the producing family and require the
committed raw and normalized hashes. No new replica of a bank is needed on disk.

Paired reporting uses full-precision fixed-checkpoint predictions, the pilot selection rule,
tied log-odds thresholds, counts and linear recovery. Rank 42 non-control candidates. Publish
the controls independently of rank. The shortlist and named comparisons receive 2,000 paired
stratified resamples, central 68% intervals and validity diagnostics. Suppress ratio intervals
with fewer than 95% valid replicas or a nonpositive finite 16th-percentile gap.
These are conditional development estimates. They omit seed variance and selection bias.
Future seed IDs in the report are recommendations only.
