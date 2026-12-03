# D20 encoder-update diagnostic validation

Scope: TRAIN-only observational diagnostic, version1. Original scientific
workers, active specs and old artifacts are unchanged. No remote submission,
final-test access or source commit/push was performed.

On2026-12-03 the final main suite passed26 tests in127.75s, and an additional
real-layout registration/count-inventory check passed in8.27s. After adding
progress markers and per-rank peak GPU/RSS recording, registration and spawned
ROOT preparation checks were rerun successfully. The unchanged
full-D20 objective/resume regression selection passed40 tests (35 deselected)
in24.43s, matching the pre-change40-test baseline. The main suite covers analytical
gradient geometry; encoder boundaries; nine saved-AdamW Tiny cases across
D20/EMB25/NO_PREP and delayed/ramped/full reconstruction; original-state restoration;
installed-Weaver CUDA recomputation/update parity; literal production
counterfactual isolation; full-state capture/retirement races; corruption/start
rejection; spawned native ROOT readers limited to selected TRAIN rows; numeric
cache roundtrip and invalid draw rejection; scheduler journal uncertainty;
installed torchrun argument parsing; and clean pushed source validation.

During development, separately computed FP32 component gradients matched
production gradients to roughly1e-6 relative error but could yield larger
AdamW update differences on near-zero components. Counterfactuals therefore
use private copies of the literal production update function, restoring saved
moments and RNG before every alternative. Only coefficient lookup and the
reconstruction capture gate differ. Donor modules/globals remain unchanged.
The actual-coefficient path is compared with unmodified production; component
gradient composition is checked independently at relativeL2<=5e-4. This probe
development finding is not evidence of a production training bug or a cause
of historical seed variance.

Local CUDA: NVIDIA RTX2000AdaGenerationLaptopGPU, installedWeaver0.5.3. This
does not establish four-GTX1080Ti SyncBatchNorm/NCCL acceptance. The isolated
Hydra probe checks transport first and validates every real batch against
production. Remote execution remains pending; Tigris execution is not claimed.


All owned Python sources parsed; all three shell scripts passed Git Bash
syntax checks with Unix shebangs/line endings. Pinned dependency hashes match
594 committed donor blobs, and no reused dependency differs locally. Scoped
Markdown links and the isolated commit patch passed their checks. The patch
was checked against the index without staging it. No full unrelated working
copy diff is included.

Commands (tagging-hlt Python, PYTHONDONTWRITEBYTECODE=1,
PYTHONPATH=src;tmp/r8-followup-weaver, CUBLAS_WORKSPACE_CONFIG=:4096:8):

```powershell
python -B -s -m pytest -q -p no:cacheprovider tests/test_luka_d20_encoder_updates.py
python -B -s -m pytest -q -p no:cacheprovider tests/test_luka_d20_full_hydra.py -k 'objective or resume_probe'
```
