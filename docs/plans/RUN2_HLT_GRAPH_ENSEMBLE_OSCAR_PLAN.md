# Run 2 HLT T02 plus M0HLT control

Train one fresh T02 tree classifier using HLT particles, then sweep its
logit mixture with the existing M0HLT. This tests whether an additional
HLT architecture and two-model inference can compete with distillation.
It does not provide new Offline supervision. Existing weight sweeps and
their sources/jobs remain unchanged.

Use the frozen December14 six-class Run2 membership and authenticated
completed bb942c63 five-model parents. Full training retains20 epochs,
B128, LR3e-4, seed12345, equal-class replacement sampling and4,507,392
exposures/epoch, without pT balancing. Validation is the same natural1M
jets. Final test remains sealed. No parent baseline is retrained.

Build exclusive C/A trees from `hlt_part_{px,py,pz,energy,charge}` only.
Convert to FP32, split by charge, stable pT-sort and cap90/60 exactly as
the existing native HLT builder. Verify every selected jet's retained p4
against its authenticated packed M0HLT population before clustering.
Read no Offline particles, lost tracks, SVs or Offline teacher targets.
Truth and immutable membership metadata supply labels and row joins only.
Use the original T02 GraphTeacher, initialization, five split features,
149-node bound, FP64 clustering and TRAIN-only node statistics. Training
uses hard-label CE alone, FP32/no TF32 and native Run2 optimizer/schedule.
Save independent RAW and EMA AUC/CE/earliest-selected readouts, all epochs,
exact restarts and standalone replay. No graph embedding bank is needed.

For each matching readout, freeze the graph and M0HLT at their original
AUC-selected checkpoints. Sweep alpha=0,.01,...,1 in
`z=(1-alpha)*z_M0HLT+alpha*z_HLT_graph`. Use one alpha across all classes.
Primary exploratory selection is RAW mean linear R50 recovery over
X_bb/X_cc/X_ss/X_qq/X_gg. EMA is a separate secondary scan with EMA
anchors. Ties use the smallest alpha. Keep all101 rows, endpoints, per-
class rejections/recoveries and passing counts. Never choose different
weights for different classes. Nonpositive anchor gaps or censored values
make a row unranked with an explicit reason; poor performance never fails
a job. Compute AUC/accuracy/CE/R30 for the selected mixture and endpoints.
Call the result a two-model HLT-only ensemble, not a single-network DE000.
Weight selection is development validation, with no new test claim.

Separate `RUN2_HLT_GRAPH_*/v1` namespace and exact pushed-source journals.
First run30 CPU dense source probes and a CPU benchmark report, then a
real mini with30 source preparations, seal, full B128/149-node L40S
capacity probe, independent epoch-one stop/resume and CPU sweep report.
Only genuine same-source CPU/GPU measurements release the full campaign:
30 full CPU preparations, seal, one whole T02 fit, CPU sweep. Source/role/
payload/recipe mismatches fail closed. Measured resource gates are technical;
miniature R50 values need not be scientifically resolved.

After the initial coordinator failure, the benchmark first runs source00.
The other29 probes depend on its successful completion; the report still
waits for all30. This is an automatic technical execution check and does
not select scientific outcomes. A source-summary-only repair uses a fresh
commit/cache/benchmark so timing excludes reuse of completed old shards.

The original Run2/T02/high-weight/fine-weight packages are unchanged.
After all local tests, publication and the two technical phases are the
next execution steps. No new GPU qualification or full job is claimed here.
