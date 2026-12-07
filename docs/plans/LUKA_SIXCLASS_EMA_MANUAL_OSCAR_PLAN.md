# Manual finish controls for the queued EMA ladder

Authorized on 2026-12-07. The user has already launched the v1 early-CONCAT
recovery at commit ac354a14189541c9eaa6d368e3a064444c57c8a4. Its finalizer 10233735
and students 10233736/10233737/10233738 were all pending in the supplied snapshot.
This extension preserves the original finalizer and its source/results, and
upgrades only the three still-pending, unstarted students in a separate campaign.
The snapshot is not permission to skip fresh scheduler/job-binding checks.

Replace UE100 -> DE050 -> DE000 only after full dry review, source/runtime and
parent authentication, exact pending-ID holds and cancellation receipts. Never
cancel the upstream finalizer or a running student. New UE100 depends on the
same finalizer job, or reuses its authenticated successful publication if it
has already completed. Preserve all old scientific artifacts and source.

The numerical objective, sampler, LR schedule and EMA remain unchanged. Each
new student has a maximum of 20 full epochs and validates every half epoch.
An operator may request finish for a particular running, accepted student.
The request is content authenticated, campaign/stage/job bound and immutable.
At the next committed validation boundary the worker records a durable training
endpoint, selects raw and EMA independently over its entire saved history,
publishes selected validation and outgoing EMA targets, then exits successfully.
The existing afterok dependencies release the next student only on successful
publication/exit. Manual stopping does not mean immediate GPU release.

No automatic patience or performance threshold is introduced. Poor metrics
alone never stop a row. Training still defaults to the original full schedule;
the schedule is not compressed when stopping early. Final-test inference stays
sealed. Actual duration and operator request/acknowledgment appear in new
versioned artifacts, never disguised as a completed 20-epoch fit.

Serialize operator requests and validation commits with a per-stage lock. A
request records the last committed check and is honored at the following check.
Requests after the last check/finalization are refused. Repeated requests are
idempotent. Preserve an acknowledged endpoint across crashes and export retries;
never take another scientific optimizer step after it. Repair the narrow
commit-before-acknowledgment interruption from authenticated committed state.

Continue within the allocation with resident inputs already loaded. Reuse the
old numerical training implementation through a checkpoint-boundary callback;
do not edit source used by existing allocations. Provenance records the donor
and the explicit early-end report contract. New manual controls never call
scancel or change any Slurm job state.

Reserve 16 GiB additional HOME space conservatively; one L40S, 6 CPUs, 192000 MiB
and 48 hours per student. Reuse the existing runtime, raw scratch dataset,
population and parent teachers. Read-only results/status expose both readouts
and actual finish reason. Validate with focused tests, real installed-Weaver
miniature workers and CUDA probes; actual Oscar resource acceptance remains
inside the allocations as in the existing Oscar plan.
