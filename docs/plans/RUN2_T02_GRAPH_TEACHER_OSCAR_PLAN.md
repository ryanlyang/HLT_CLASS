# Run 2 T02 graph teacher and DE000 weight sweep

This is the active scientific plan for the independent `run2_t02` campaign.
It does not redefine the completed Run 2 five-model campaign or the Run 3
Hydra registry. Full science submission and final-test access are not part of
implementation authorization.

## Population and comparison

Reuse frozen membership `1ccf434338c32af9202699361b84f4a72cdea4c7a859f3765c06198ebad6de19`:
4,507,526 unique TRAIN, 1,000,000 natural validation, 2,000,000 sealed test.
Reuse the completed `run2_extrafeatures_bb942c63_r1/full` population and
authenticated OFFLINE, CONCAT and DE050 RAW TRAIN targets. Retain matching
M0HLT/OFFLINE RAW and EMA anchors and the original DE000 as the historical
weight-zero comparator. Authenticate payloads, epoch histories, source,
original and continuation job bindings before reuse. No path-only reuse.

The new teacher and all five fresh students use the existing equal-class
replacement sampler: 4,507,392 exposures/epoch, batch 128, 20 epochs,
seed 12345, AdamW, peak LR 3e-4, original warmup and cosine schedule. No pT
sampling, loss class weights, test particles, checkpoint warm start, or teacher
reselection by downstream student results. A technical miniature uses the
original mini recipe and does not select scientific hyperparameters.

## T02

Port the tree method in `docs/RUN3_T02_GRAPH_TEACHER_HANDOFF.md` using
`run3_hydra.graphs.cluster` and `GraphTeacher(tree=True)`. Ordinary offline
PF four-vectors only: remove lost tracks and SVs before truncation. Partition
charged/neutral, stably sort each by FP32 vector pT, cap 90/60, promote to
FP64 for deterministic exclusive Cambridge/Aachen clustering. Use rapidity,
wrapped phi, canonical physical tie breaks, E-scheme merges and all internal
splittings. Five node features and the graph architecture are unchanged.
Unlike the Run 3 source-order neutral convention, both Run 2 groups are
pT sorted. No charge/PID/IP/jet labels or source indices are learned graph
inputs. One-leaf jets use the original learned empty-graph representation.

Fit node mean/population standard deviation on valid TRAIN splittings only;
floor standard deviation at 0.001, apply to validation unchanged. Canonical
source/block order and FP64 merged moments permit bounded preparation.
Train graph CE in FP32; AdamW uses explicit foreach=False/fused=False as in
the graph donor. The students retain their original optimizer defaults.
No AMP, TF32, graph logit KD or geometry changes in the graph teacher.
This is one L40S/global batch 128, not a numeric reproduction of the Run 3
four-replica batch-normalization trajectory. Maintain RAW and EMA readouts,
but export the independently AUC-selected RAW teacher's E128 in eval mode.

Export each unique TRAIN jet once in canonical identity order. Fit a second
set of FP64 coordinate moments to E128, floor at 0.001, standardize in FP64
and cast to FP32; no clipping or L2 normalization. Freeze the bank with its
teacher checkpoint, node statistics, row identities, labels, logits, moments
and payload hashes. Validation embeddings are never targets.

## Five students

Fresh `PilotFit('DE000')` construction and original seed precede the new
head. An isolated RNG stream initializes a removable 128->128 GELU->128
projection of the same native embedding returned by that forward pass.
No detach and no second encoder/sequence trim. For weights 1, 5, 10, 20, 50:

`L = original_DE000_loss + weight * min(1, global_update/(3*steps_per_epoch))
     * mean(SmoothL1(project(h), frozen_T02_E128, beta=1))`.

The original CE=1, three embedding heads (10/3 each), three auxiliary logit
KD heads (1/3 each, T=2 with T squared), and pure-OFFLINE contrastive=0.3
remain unchanged, including their ramps, negative pool, RNG and native
BF16/FP32 split. Graph loss/projection run in FP32. Native EMA policy stays
the existing Run 2 policy; graph head has no deployment role. Save epoch
loss contributions, first-batch graph gradient evidence, sampling evidence,
optimizer/trimmer state and native RAW/EMA state. Exact restart at an epoch
boundary is required. Final exports contain the HLT-only native model and
must reproduce selected validation predictions exactly.

## Execution and acceptance

Benchmark C/A construction on dense frozen TRAIN/validation windows from
every source, including high constituent counts. Measure aggregate wall
rate, peak memory and cache bytes; do not extrapolate from sparse mini reads.
Prepare resumable source/block shards with bounded worker concurrency,
immutable hashes and atomic publication. One shared tree cache and one
shared standardized target bank serve all students. Use bounded mmap bank
gathers, not repeated inference. Reuse the old HLT population unchanged.

A genuine Oscar miniature must exercise production workers, the teacher,
bank, all five students, epoch restart in a separate process, standalone
RAW/EMA export replay, data joins, finite gradients and full-loss ramp tests.
Its measured times/memory/storage plus the CPU benchmark gate the full
resource qualification. If allocations do not fit, stop at qualification;
never weaken the scientific method to make a job fit. Quality never gates
acceptance. Full dry-run checks exact clean pushed source, environment,
parents, quotas, qualification, scheduler commands and dependency graph.
Full launch requires the explicit authorization token in the runbook.
Recovery journals use exact job IDs and committed epochs; old campaigns
are read-only. Exclude the reported ECC node gpu3105.

Report all five weights, even poor results, on the same natural validation
jets: accuracy, macro/per-class AUC, CE, Brier/ECE, R50/R30 passing counts,
linear recovery with matching RAW/EMA anchors, and differences from old
DE000. Use AUC, then lower CE, then earlier epoch for independent RAW/EMA
selection. Single seed, development validation; no final-test claims.

## Execution-only ECC continuation

The completed full-run W5 health probe reported uncorrectable ECC on
gpu3003 before training. The continuation contract is
`docs/contracts/RUN2_T02_ECC_RECOVERY.md`. An added execution wrapper may
retain the original scientific SPEC and qualification only when every old
Python/shell payload and the existing scientific-source fingerprints match
exactly, and the original qualification validator still passes in its own
clean pushed checkout. A separate source-bound execution journal records
the new wrapper and exact remaining jobs. Adding a node exclusion is a
resource restriction. It does not authorize changes to model/data/loss code
under the old qualification. Preserve all completed scientific outputs;
do not redo preparation, teacher training, bank export or W1 for this case.
