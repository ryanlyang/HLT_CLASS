# Original FullStat student seed repeats

Active scientific plan v1, authorized by the user's request for two additional
seeds of each original ensemble component (four fresh student fits). This is
the naturally sampled eleven-class October 15 dataset: 3,000,000 TRAIN,
500,000 validation, 1,500,000 sealed test and 105,325 unused jets. It is not the
later balanced or six-class campaign. Do not change either historical recipe.

## Four fits and comparison

Use repetition seeds 1101 and 1102. For each, train Six-teacher and Multi3+C
from scratch for 20 epochs, B128, the original AdamW, BF16 native forward,
FP32 auxiliary heads, two-epoch warmup and cosine schedule. Select on the
original full-validation selection key. Keep all finite scientific outcomes.
Derive and freeze separate seed streams for native initialization/dropout,
epoch permutations, each auxiliary head and contrastive candidates. Shared
components use the same stream within a seed pair. No previous student weights
initialize a fit. The prototype targets and teachers are fixed across repeats.

Multi3+C predicts original U100, CONCAT and FUSION standardized embeddings,
each with coefficient 10/3; native CE1 and pure-OFFLINE contrastive 0.3 with
its original three-epoch ramp. It has no auxiliary logit or subclass loss.

Six-teacher uses CE1; OFFLINE/CONCAT/FUSION embeddings at 10/3 each;
hybrid UE100 and previous split-head DE066/DE033 embeddings at 5r/3 each;
six separate logit heads at r/6 each, forward T=2 KL with T squared once;
pure-OFFLINE contrastive 0.3r and frozen subclass KL0.5r. Preserve the exact
donor floating-point ramp arithmetic, 1024 negatives, temperature0.1 and mix
sampler. Native classification consumes only the HLT encoder representation.
All auxiliary heads are removed for inference.

Report both methods and fixed equal-logit ensembles for each new seed, alongside
the historical results. The old pair plus two new pairs provide three ensemble
replicates, with uncertainty conditional on the frozen teacher pipeline. Do not
select seeds, ensemble weights or checkpoints using final-test outcomes.
These new runs have no authorization lock for test inference: use validation
only here; any subsequent test evaluation needs its own frozen model locks.

## Recovering immutable inputs

Read original six-teacher memory-recovery and Multi3+C specifications and
authenticate selected outputs, receipts, scheduler bindings, foundation and
preserved preparation admission. Reuse seven embedding banks, six T2 logit
banks and the original subclass targets/prototypes. Verify every payload hash.
For a missing original payload only, search the explicit supplied archive using
its original path relative to the checkpoints directory. A present corrupt
file fails; do not silently replace it. Stage byte-identical bank files on
scratch with original manifest bytes and new location receipts. Check exact
TRAIN identities/labels with each donor bank validator before training.
No teacher fitting, teacher inference, target regeneration or reclustering.

The 16 original ROOT files restored to scratch must match the preserved
foundation. Rebuild only D000 HLT TRAIN/validation blocks, using the original
physical conventions and input transform. Never request test/unused particle
rows or offline particle branches. Publish a new cache identity with the
original preparation binding, not a fabricated reconstruction of the old
seven-view cache hash. The legacy RamCache population field is explicitly the
original prepared-population token needed by unchanged bank validators;
cache provenance separately binds every newly produced block and foundation.

## Execution and storage

One CPU preparation job (6CPU,64,000MiB,24h) reconstructs shared inputs, followed
by four serial L40S fits (6CPU,192,000MiB,48h each): Six1101, Multi31101,
Six1102, Multi31102. Dependencies gate technical completion only. Four
scientific fits, zero teacher fits and zero separate preflight jobs. Preserve
current evaluator and unrelated training jobs. Exact clean pushed source,
immutable spec, scheduler dry review and accepted-job receipts are required.

Use separate fresh HOME result and scratch work roots. Keep selected native
weights, reports and validation predictions in HOME; keep shared cache/banks
and all complete optimizer/RNG epoch states on scratch. Require4GiB available
HOME (in addition to other jobs' reserved space) and an explicit scratch quota
covering a conservative HLT cache bound plus48GiB for banks/states/headroom.
No automatic deletion of older research artifacts. Scratch is working storage;
the runbook documents archiving required continuation states after completion.

Each science allocation performs integrated installed-Weaver parity, exact
sampler parity, longest-support full-loss gradients, CE-only classifier and
native reload checks, plus measured 64 complete updates and validation timing.
Check rebuilt HLT validation probabilities against the selected historical HLT
models before scientific updates (absolute/relative tolerance2e-5). Resource
admission includes all three spawned CPU workers using repaired post-exec VmHWM.
Discard probes and initialize science freshly. This Oscar-specific integrated
acceptance follows the authorized donor campaigns rather than adding a separate
Tigris/preflight fit. Local tests never substitute for actual Oscar evidence.

An explicit resume may continue the same spec/source only after all previous
bound jobs are terminal. Authenticate completed blocks/epochs, restore the last
optimizer and CPU/CUDA RNG states, and preserve the schedule. Ambiguous scheduler
submissions fail closed. Completed fits may publish without repeating epochs.
