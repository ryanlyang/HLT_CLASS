# D20 600k follow-up validation

Implementation: 2026-12-06.
[Plan](plans/LUKA_D20_600K_STRENGTH_TIMING_NORMALIZATION_PROPOSAL.md),
[contract](contracts/LUKA_D20_600K_FOLLOWUP.md),
[runbook](LUKA_D20_600K_FOLLOWUP_RUNBOOK.md).

## Local evidence

Twenty-nine donor paths are individually recorded in donors.json at
c488944490fbd169e2d8b000745553e9655f0e8a; 628 reusable runtime files are frozen
by exact committed Git blob hashes. New v1 artifacts preserve old campaigns.
No Fresh_check runtime dependency is introduced.

Focused checks cover independent full-graph loss/gradient/AdamW comparisons
for 13 mechanisms; amplification/zero norms/projection/LR ownership; decoder-only
counts; observational cloned steps; six readouts/delayed selection; twenty-epoch
training/export/retirement and interrupted resume around 7/9/10; real ROOT with
spawned decoders/sealed test rows; authenticated milestone mixing/endpoint
reproduction; durable submission failure, graph edges, shells and torchrun.

Installed Weaver0.5.3 runs locally on one NVIDIA RTX2000 Ada GPU,
FP32/TF32-off. This is genuine installed-model numerical coverage, not four
GTX1080Ti Hydra evidence. Four-rank CPU/Gloo separately checks uneven sample
weighting, global transforms, projection, catch-up and actual AdamW probes.

Actual initialized serialization at maximum316, independent moments/EMA/selected
storages, two restart generations, six exports and 50 mixing points/seed:

| Item | Bytes |
| --- | ---: |
| Native checkpoint | 8,643,676 |
| Restart allowance/state | 177,328,182 |
| Conservative output estimate | 16,452,424,405 |
| Rounded output allowance | 17,179,869,184 (16 GiB) |
| Initial spare | 2,147,483,648 (2 GiB) |

HOME checks run only at registration. Supplied Hydra output initially showed
about19GiB free, then 18GiB free/83GiB used with existing jobs still writing.
Reclaim more headroom before launch.

## Remote boundary

User-supplied read-only output confirms original replay seed10 ON/OFF completed
with epoch3/7/9 states present; seed11 parents pending with zero epochs.
Helpers bind exact current parent jobs or authenticated complete artifacts.
The user's later partition query reports MaxTime=UNLIMITED on gpus; actual
Slurm dry runs still check account/QoS/resource admissibility. There is no
partition-level 48-hour requirement for these whole-fit requests.

No science jobs were submitted during implementation. No actual four-GTX1080Ti
acceptance, Hydra dry run or real Hydra miniature is claimed from local tests.
Noninteractive SSH authentication was unavailable. The runbook provides
technical-only acceptance through new production workers; successful real
acceptance/accounting are mandatory before scientific release.
Tigris is not targeted or used. Earlier test layers do not imply remote acceptance.

## Requirement-by-requirement completion audit

The scientific plan remains authoritative. Local evidence and the remaining
cluster gate are deliberately distinguished:

| Requirement | Authoritative implementation/evidence | State |
| --- | --- | --- |
| 26 fits, seeds10/11, original600k/B128/LR3e-4,20epochs | contracts.py matrix, schedule-boundary and independent full-graph tests | Local passed; full-data reuse validated by preparation before release |
| Strength/timing schedules, decoder0.3 independent of encoder | contracts.weights, kernel.update; four positions for every method | Local CPU and installed-Weaver GPU passed |
| Global ratio controller/projection and zero norms | optimization.transform, uneven four-rank tests, independent gradient/AdamW comparisons | Local passed |
| Encoder-only LR ownership and decoder catch-up | optimization.build, native/decoder moment-count and full-graph tests | Local passed |
| Six readouts and delayed initialization/selection | readouts.py; installed-Weaver six-versus-four-stream weight/optimizer/RNG/draw test | Local passed; real four-GPU miniature enforces preservation too |
| Authentic normalization, canonical starts and same-seed teacher banks | setup.py, frozen hashes, original producer/reuse baseline tests and new preparation guards | Implemented; actual Hydra dependency authentication pending |
| Full-state continuation and compact retention | artifacts.py/training.py, interruption around7/9/10 and20-epoch exports | Local passed |
| Two checkpoint-mixing evaluation jobs | parents/mix_inputs/mixing, retained-state production roundtrip, exact HLT-only ROOT audit | Local passed; seed11 milestones late-bound |
| Complete strength grid and existing timing/embedding/LR references | authenticated22 first-execution references, strength grid and negative/censored rejection tests | Local passed; missing old fits remain explicit |
| Common10--20 window, late16--20, R50/R30 counts and uncertainty | reporting.py/uncertainty.py, partial-prefix and saved-prediction tests | Local passed |
| Independent whole-fit DAG, priority ordering and no science submission | campaign.py, bound dependency/journal tests, science-plan parser/gate tests | Local passed; actual Slurm admission pending |
| HLT inference only; final test sealed | native-only export/reload and adversarial ROOT-role tests | Local passed; runtime guards mandatory |
| Source lineage and preservation of old campaigns | clean pushed-source verification,29 donor hashes, parent-source validation and read-only state tests | Clean pushed audit commit verified:668 required files |
| Persistent output allowance | actual initialized serializer inventory above; registration-only check | Measured locally; user-reported free space needs more headroom |
| Actual four-GTX1080Ti parity/miniatures and measured job requests | mandatory acceptance.json with13 profiles, successful accounting and science-plan dry runs | **Pending authenticated Hydra execution** |

No failed/unfinished reference is converted into an empty successful row, and
no poor finite scientific metric is a release criterion. The optional third
seed and remaining normalization menu remain outside the implementation.

The audit update adds complete reference reporting, absolute projection/zero
diagnostics, explicit optimizer/average/draw preservation in the miniature,
planned submission ordering, and a permanently dry-run science-plan command.
It changes neither the26 training equations nor the old campaigns.

## Focused results

The final complete suite passed **100 tests in338.16s, no skips**, from a clean
isolated checkout of pushed audit commit
aad73dac5a965c6bbdc0c76901c8cb4b48bd586d. Its deployment source guard passed,
authenticating668 required files. Only the subsequent documentation record
changes; training/source/test code remains this tested snapshot.

The preceding requirement-audit batches also passed100 focused tests:
96 in338.01s, then the four final science-plan/accounting/rejection checks in7.09s.
It adds full existing-reference reporting, planned queue order, absolute
projection/zero diagnostics, an installed-Weaver six-versus-four-readout
trajectory comparison and explicit four-GPU evaluation-preservation assertions.
The measured science-plan command is permanently dry-run, even after acceptance.
No remote execution or science submission is implied by these local results.

Final consolidated verification of the exact pushed code commit
3cb59ff4171898243b09dda3a030458d2e13f891, from a clean isolated checkout:
**91 passed in413.30s, no skips**. The deployment source guard also passed,
authenticating668 required files against that clean pushed snapshot.

The earlier focused batches also passed:

- Main suite at that point: 82 passed in358.98s. This includes all13 independent
  installed-Weaver/CUDA method checks, four-rank Gloo, genuine spawned ROOT
  workers, full20-epoch interruption/resume and authenticated production mixing.
- Additional uncertainty/source/dependency guards: 3 passed in8.24s.
- Production startup miniature: 1 passed in12.94s.
- Exact mixing-subset HLT logical-read audit: 1 passed in8.74s.
- Pinned original pre-injection update/RNG parity on installed Weaver/CUDA:
  4 passed in13.46s.

The unchanged original replay focused suite passed before editing:45 passed
in79.67s. Python syntax, new documentation links, Unix shell syntax, LF endings,
CLI parsing and scoped whitespace checks also passed. Full-repository tests were
not rerun for this isolated extension.

Local command (tagging-hlt Python; installed Weaver made available on PYTHONPATH):

    python -B -s -m pytest -q -p no:cacheprovider tests/test_luka_d20_followup_hydra.py

Use PYTHONDONTWRITEBYTECODE=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8. Production
runtime/source guards remain mandatory; these local fixtures do not authorize
scientific release or assert stable reconstruction gains.
