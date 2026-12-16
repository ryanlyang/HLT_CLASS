# Local development sample of the December 14 Run 2 files

The source is
`ryang@lxplus.cern.ch:/eos/user/l/llambrec/jetclass/output_20261214_extrafeatures`.
The operator located the directory on EOS and measured about 46 GiB.
The earlier path without the `jetclass` parent does not exist.

The local development sample contains only these complete files.

- `jetclass2/train_higgs2p/merged/ntuple_merged_0.root`
- `jetclass2sb/QCD_PT-170to300/merged/ntuple_merged_0.root`

The Higgs and low-pT QCD files support initial schema work. They do not
establish coverage of every source process or QCD pT range.

## Download and inspect

From the Windows project root in the tagging-hlt environment, run

```powershell
python -B -u scripts/inspect_run2_extra_features.py
```

The command opens one SSH connection. Enter CERN credentials at the SSH
prompts. It reads exactly the two selected files, computes source SHA-256
digests while streaming, verifies local bytes and checks that the source
sizes, modification times and resolved targets did not change. EOS namespace
aliases are allowed. Completed local files are rehashed against CERN and
reused. A conflicting file stops the operation. Interrupted incomplete files
are removed by the receiver and recopied when rerun.

The destination is
`artifacts/datasets/run2_extrafeatures_20261214_dev_v1/`.
The raw directory retains the EOS relative paths. The versioned transfer
record, source URI and SHA-256 sidecar describe only these two files.

After a completed transfer, the command writes `inspection.json`. Repeat
only the local audit with

```powershell
python -B -u scripts/inspect_run2_extra_features.py --inspect-only
```

## Audit scope

The reader inventories the latest tree cycle, raw entry count, every branch
name and ROOT type. It reads all available basic jet-label, matching and
kinematic scalars for these files. It examines particle and vertex values
for the first 2,048 rows in each file. Collection summaries include fields,
lengths, empty rows, nonfinite counts and fields with inconsistent lengths.

Where the actual branches provide an unambiguous PF collection and lost-track
collection, a probe merges charged PF particles with lost tracks across all
shared fields. It sorts once by pT and applies that common order to every
field and the constructed isLostTrack flag. It checks lengths, the flag
count and the sorted pT sequence. Missing lost-track feature names remain
explicit in the report. The probe does not fill missing observables or
declare the training loader ready.

The metadata reports raw labels. Their physics mapping and units need a
separate review against the producer. Two files cannot authenticate all
schemas, jet counts, overlap or matching across the complete dataset.
No dataset roles are assigned and no classifier is run in this operation.

The formats are `LUKA_RUN2_EXTRA_FEATURES_DEV_TRANSFER/v1` and
`LUKA_RUN2_EXTRA_FEATURES_DEV_AUDIT/v1`. Both have canonical content hashes.
The audit binds the transfer record and verifies both ROOT files before
reading. The implementation is in
`src/hlt_classification/operations/run2_extra_features.py`.
