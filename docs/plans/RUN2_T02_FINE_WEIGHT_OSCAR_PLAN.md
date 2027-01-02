# Run2 T02 fine weights: 25, 35, 45

The user explicitly requests canceling only pending W125 11694028 and
W200 11694030, keeping W100 11694027 and W150 11694029, and testing fresh
W25/W35/W45. Preserve completed W30/W40/W75 and all saved science. No W15
fit is added. The old source/full SPEC and submission ledger stay immutable.

## Queue amendment

Authenticate the pinned e3a0d70f high-weight source, full SPEC and exact
ledger/job names/output paths. Require the reported pending topology before
mutation. Hold W150 and the old all-seven CPU report11694031; rebind W150
to afterok:W100 and the held report to afterok:W150 before canceling either
target. Verify these changes, cancel exactly W125/W200, then release W150.
W100 is never held/canceled/requeued. Leave the obsolete all-seven report
held because it cannot publish a completed seven-fit report after these
operator cancellations. A separate new report replaces its function.
Journal each requested action and publish a completion receipt. Unexpected
state or a partial amendment fails closed for inspection, not blind retry.

## Scientific scope and qualification reuse

The three fresh fits retain the original frozen TRAIN/validation population,
20 epochs/B128/seed12345, equal-class draws, optimizer/LR, all base losses,
three-epoch graph ramp, full-bank scales, HLT inputs and native RAW/EMA
selection. Only peaks25/35/45 differ. No target/teacher preparation, test
access or automatic quality stopping. Keep all three outcomes.

Use a new `run2_t02_fine` package and new artifact namespace. Its production
training.py and inputs.py must be byte-identical copies of qualified
e3a0d70f source. Its numeric recipe/coefficient/steps/peak functions must
have identical ASTs, full recipe must agree, and policy may differ only in
the explicit new weights. Original scientific-source and frozen-bank reuse
checks remain mandatory. Do not monkeypatch the old closed registry.

Under this explicit equivalence certificate, reuse the completed genuine
version-2 L40S W200 full-cap and all-seven three-epoch mini/restart/replay
qualification. Revalidate it in the original pinned checkout. New peaks
are positive and below the qualified maximum200, with identical model and
target shapes. Installed-Weaver common-coefficient parity, all-three actual
updates through their ramps, finite gradients and restart/export checks
are required locally. This is reuse of real production-worker evidence,
not a fabricated new mini or waiver for changed training code. Any failure
of byte/recipe/AST/bank/runtime equivalence requires new GPU qualification.

Derive conservative26..48h whole-fit requests from the prior measured
projections, and budget durable storage for three fresh fits. Source must
be clean and pushed; require quota, Slurm dry review and explicit token.
Queue W25 -> W35 -> W45, with W25 afterany the retained W100 (or omit that
dependency if already terminal); final CPU report also waits afterany for
retained W150 when active at registration. An old technical failure must
not cancel fresh independent scientific fits or hide unavailable results.
New fits and retained W150 may compete under the normal Slurm limits.

Report all three alongside completed original baseline/weights and retained
W30/W40/W75/W100/W150 using authenticated original job/epoch/checkpoint/
prediction bindings. Mark W125/W200 explicitly operator-canceled and the
old report held. Never reinterpret them as failed scientific outcomes or
silently omit their cancellation. Retained partial fits stay provisional.
