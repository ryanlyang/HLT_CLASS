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

## Focused results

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
