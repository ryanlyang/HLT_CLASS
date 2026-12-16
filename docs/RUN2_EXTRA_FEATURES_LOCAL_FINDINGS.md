# December 14 Run 2 extra-feature sample findings

The later [input adaptation](RUN2_EXTRA_FEATURES_INPUT_ADAPTATION.md) records
the implemented mappings, full-file checks and remaining producer questions.
The initial inspection below is preserved as historical evidence.

The two development files were downloaded from
`/eos/user/l/llambrec/jetclass/output_20261214_extrafeatures`
on 15 December 2026. Source and local SHA-256 digests matched.
The local container is
`artifacts/datasets/run2_extrafeatures_20261214_dev_v1/`.
The transfer totals 2,690,705,193 bytes, about 2.506 GiB.

## Files and raw statistics

| Source file | Raw rows | HLT matched rows | Branches |
|---|---:|---:|---:|
| jetclass2/train_higgs2p/merged/ntuple_merged_0.root | 366,989 | 366,900 | 127 |
| jetclass2sb/QCD_PT-170to300/merged/ntuple_merged_0.root | 133,648 | 133,643 | 127 |

These are source-file rows. The Higgs-production file also contains background
labels. The reader counts raw labels without assigning the six physics
classes or making dataset splits. The two files have identical branch names
and ROOT types. Full scalar counts cover both complete files. Particle and
vertex checks cover the first 2,048 rows in each file.

The source hashes are

```text
0eaaf75dc0502df7083b11577283e9381041846e7ab7981495017552950ada03  jetclass2/train_higgs2p/merged/ntuple_merged_0.root
92facbcae148ac8418003b900726b13a4db2629227321fc45f6f8289875e197d  jetclass2sb/QCD_PT-170to300/merged/ntuple_merged_0.root
```

The transfer content hash is
`c2b6609ab04923e42fd0317ea0715e0c0462b94606a93bc7be74dc97c6a68cd9`.
The inspection content hash is
`4d9bba990fc2d17bcc038d868cb1b73213c3d97f37a5baa14841192b4513527c`.
See `transfer.json` and `inspection.json` in the local container for the
machine-readable source references, complete schema and per-file counts.

## Actual collections

| Collection | Fields per object | Role |
|---|---:|---|
| part_ | 36 | Offline PF, with charged and neutral particles together |
| losttrack_ | 30 | Separate Offline lost tracks |
| hlt_part_ | 22 | HLT particles |
| sv_ | 14 | Offline secondary vertices |

The stored names use `part_` and singular `losttrack_`.
Offline charged PF and lost tracks share 30 field names, including their
four-vectors. The sample merge concatenated charged PF and lost tracks
across all shared fields, sorted once by descending pT and applied that
same order to the data and the constructed isLostTrack flag. Length and
ordering checks passed in both samples. One of the 1,923 sampled Higgs-file
lost tracks fell beyond the first 90 sorted charged objects. All 1,629
sampled QCD-file lost tracks fit within that cap.

No within-collection length mismatch was found in these sampled rows.
Empty lost-track and secondary-vertex collections occur in both files.

## Changes needed in the input builder

The raw fields include `deta`, `dphi`, `d0val`, `d0err`, `dzval` and
`dzerr`. The Run 3 builder consumes already-produced relative/logarithmic
features and significances. Their Run 2 transformations and units need an
explicit mapping from these raw fields.

Names also differ for several available features.

| Run 3 reference name | New raw suffix |
|---|---|
| VTX_ass | vtxAss |
| pixelBarrelLayersWithMeasurement | pixelBarrelLayers |
| pixelEndcapLayersWithMeasurement | pixelEndcapLayers |
| stripTIBLayersWithMeasurement | stripTIBLayers |
| stripTIDLayersWithMeasurement | stripTIDLayers |
| stripTOBLayersWithMeasurement | stripTOBLayers |
| stripTECLayersWithMeasurement | stripTECLayers |
| isEl / isMu | isElectron / isMuon |
| isChargedHad / isNeutralHad | isChargedHadron / isNeutralHadron |
| isGamma | isPhoton |

The three-dimensional impact parameter fields `btagSip3dVal`,
`btagSip3dSig` and `btagJetDistVal` are available for both Offline PF
and lost tracks. They are absent from the HLT collection. The extra tracker
layer counts and vertex association also appear only on the Offline side.

### Secondary vertex vectors

The stored SV fields are pt, ptrel, mass, etarel, phirel, abseta, deltaR,
ntracks, normchi2, dxy, dxysig, d3d, d3dsig and costhetasvpv.
Explicit SV px, py, pz and energy branches are absent in both files.
The current Run 3 model consumes SV four-vectors for its pair features.
A Run 2 builder therefore needs a verified reconstruction convention for
absolute eta and phi, including the meaning of etarel and phirel.
No replacement vectors have been introduced during this audit.

### Nonfinite lost-track fields

In the first 2,048 rows of the Higgs file, four lost tracks have NaN
btagSip3dSig and positive-infinite dzerr. The QCD sample has one such lost
track. These values refer to the same tracks within each sample. Their
other inspected fields are finite.

The PF fields drminsv and hcalFrac also contain nonfinite values.
They are additional branches outside the current pilot's feature lists.
The loader must explicitly define treatment of required nonfinite
quantities before using the samples for training. This inspection reports
the raw values and applies no fill or rejection policy.

## Scope and implementation evidence

The local download initially stopped because its sender required the EOS
path and resolved namespace spelling to be identical. The corrected sender
allows EOS aliases and verifies the resolved targets remain unchanged
during transfer. Fourteen focused transfer and inspection tests passed,
including a namespace-alias regression test.

This is a development schema check on two files. It does not establish
all-file schemas, total source statistics, units, physics label mapping,
event independence or training readiness. No inference, new training,
test evaluation, dataset split or remote job was performed.

The [inspection workflow](RUN2_EXTRA_FEATURES_LOCAL_INSPECTION.md) documents
the scripts and the local-only repeat command.
