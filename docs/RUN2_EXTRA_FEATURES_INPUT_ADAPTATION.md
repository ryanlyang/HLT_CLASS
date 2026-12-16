# Run 2 input adaptation results

The active adapter is now v3 after the full-source audit found one signed
negative SV mass. The [recovery record](RUN2_SIGNED_SV_MASS_AUDIT_RECOVERY.md)
defines its treatment and the authenticated reuse of completed v2 audits.
The earlier local v2 receipts below remain historical evidence.

The December 14 source is
`/eos/user/l/llambrec/jetclass/output_20261214_extrafeatures`.
The local two-file development sample is under
`artifacts/datasets/run2_extrafeatures_20261214_dev_v1/`.
The [input contract](contracts/RUN2_EXTRA_FEATURES_INPUTS.md) and
[adaptation plan](plans/RUN2_EXTRA_FEATURES_ADAPTATION_PLAN.md) define the new
loader. The earlier [schema inspection](RUN2_EXTRA_FEATURES_LOCAL_FINDINGS.md)
remains a record of what was known before these transformations were implemented.

## Implemented collection mapping

| View | Collections | Feature channels | Retained capacities |
|---|---|---|---|
| HLT | Charged HLT PF; neutral HLT PF | 19; 7 | 90; 60 |
| Offline | Charged Offline PF plus lost tracks; neutral Offline PF; SV | 30; 7; 11 | 90; 60; 10 |
| CONCAT | HLT and Offline objects projected to the common charged/neutral feature space | 19; 7 | 180; 120 |

Offline charged PF and lost tracks are concatenated before a stable descending
pT sort and the 90-object cap. The isLostTrack channel follows the same order.
Neutral collections contain PF candidates only. SVs retain their source order.
The HLT builder reads only hlt_part_ and the native HLT axis.

CONCAT preserves the Run 3 pilot's common-feature definition. It combines the
objects retained by each view's caps, projects Offline charged features onto
the common 19 channels, and sorts the union. No source indicator is added.
The additional Offline-only feature channels and SV collection are exclusive
to the Offline model in this definition. This is explicit because a CONCAT
teacher using the entire richer Offline feature space would be a different
architecture and experiment.

This preserves the existing native tagger's channel dimensions and 128-wide jet
embedding. Richer Offline observables do not change the size of the student
embedding-prediction target. No particle correspondence is required for a
jet-level embedding target. No DE050 mixing, objective, sampling or campaign
worker was changed in this task.

## Coordinates and unit mapping

On the first 20,000 rows in each file, the reflected relative-eta definition
agreed with the stored particle values to about 1.2e-7 at the 99th percentile.
The unreflected alternatives disagreed at order unity. Wrapped relative phi
agreed to about 3e-7 at that percentile. The input audit additionally checks
every selected particle against its native axis with absolute tolerance 5e-5.

SV eta is reconstructed as jet_eta plus eta_sign times sv_etarel, where
eta_sign is +1 for positive jet eta and -1 otherwise. Phi is jet_phi plus
sv_phirel, wrapped to [-pi,pi). Stored pt and mass then determine the Lorentz
vector. Absolute eta, deltaR and the pT ratio provide independent stored
cross-checks, all enforced by the builder.

This follows the
[CMS feature producer](https://github.com/cms-sw/cmssw/blob/master/RecoBTag/FeatureTools/plugins/DeepBoostedJetTagInfoProducer.cc).
It establishes agreement with the checked definitions and data. It does not
identify the exact December 14 ntupler revision.

The v2 mapping is dxy = -0.1*d0val, dxysig = -d0val/d0err,
dz = +0.1*dzval and dzsig = +dzval/dzerr. The first magnitude-only probe did
not resolve the signs. The follow-up [2D/3D geometric checks](RUN2_IMPACT_PARAMETER_MAPPING_EVIDENCE.md)
strongly distinguish the negative transverse and positive longitudinal
conventions. Kinematic HLT-to-Offline associations also support common raw
units and signs. The exact producer revision and vertex object remain
unverified; they are provenance limitations, not a reason to defer this
empirically supported mapping. No unsupported vertex recentering is applied.
This corrects the initial v1 adapter's sign-preserving d0 mapping.

Use the reference SV ntracks normalization (ntracks minus 3) times 1.0.
The old Run 3 pilot uses factor 0.3. Its historical implementation and results
are preserved. This difference must accompany future Run 2 comparisons.

## Full local input audit

| Source | Raw rows | Unmatched excluded | Matched rows built |
|---|---:|---:|---:|
| Higgs-production file | 366,989 | 89 | 366,900 |
| QCD 170-300 file | 133,648 | 5 | 133,643 |
| Total | 500,637 | 94 | 500,543 |

The source names describe production files, not an assertion that all rows
in the first file have a signal label. There were no additional empty-input
exclusions. Every matched row passed particle/SV geometry checks and produced
finite feature and vector tensors. This technical selection does not assign
the future six-class training membership or any test split.

The raw full-file nonfinite counts include all source rows, before matching.

| Branch | Higgs-production file | QCD 170-300 file | Policy |
|---|---:|---:|---|
| part_drminsv | 532,274 | 737,144 | Outside the requested feature list |
| part_hcalFrac | 2,338,285 | 975,913 | Outside the requested feature list |
| losttrack_btagSip3dSig | 326 | 48 | Normalized NaN replacement of zero, retain track |
| losttrack_dzerr | 289 | 42 | Zero derived significance, retain track |
| losttrack_d0err | 5 | 0 | Zero derived significance, retain track |

The selected-row audit also counts finite zero uncertainties. Consequently,
its invalid-uncertainty totals exceed the nonfinite-only counts above.

| Collection | d0 invalid uncertainty | dz invalid uncertainty |
|---|---:|---:|
| HLT charged PF | 1,439 | 1,439 |
| Offline charged PF | 122 | 122 |
| Offline lost tracks | 5,108 | 5,434 |

Invalid here means zero or nonfinite error. A finite negative error fails.
The finite measurement and every other valid feature are retained.
Missing 3D significance becomes zero after normalization. Infinite 3D
significance would saturate at the clipping bound; none was observed here.
Native vectors, geometry and other required features must be finite.

## Code and local evidence

- `src/hlt_classification/run2_inputs/contracts.py` defines field order, aliases,
  scales, capacities and the content-hashed `RUN2_EXTRA_FEATURES_INPUTS/v3`.
- `inputs.py` implements `hlt`, `offline` and `concat`. Each returns a tuple of
  `ParticleInputs` groups containing features, vectors, boolean masks and
  original collection lengths.
- `audit.py` streams both development files, authenticates ROOT payloads,
  checks every selected row, counts raw nonfinites and repairs, and binds the
  input contract plus source-file hashes in an immutable audit.
- `scripts/audit_run2_extra_features_inputs.py` is the thin local CLI.
- `tests/test_run2_inputs.py` covers transformations, stable sorting and caps,
  HLT isolation, empty groups, invalid inputs, source drift and corruption,
  chunk-invariant audits, installed-Weaver preprocessing parity, and a native
  model forward/backward path.

Thirty-five focused tests passed using the tagging-hlt Python environment.
The installed-Weaver comparison exercises centering, scaling, clipping,
NaN/Inf handling and wrap padding. The two missing test-only dependencies,
Numba 0.61.2 and llvmlite 0.44.0, are isolated under ignored
`artifacts/testing/run2_reference/`.

An additional random-weight mechanics check passed on eight real development
jets, four from each file, for HLT, Offline and CONCAT. All forwards and
gradients were finite using the installed Weaver native model. No trained
checkpoint was loaded and no optimizer step was taken. This is an input/model
compatibility check, not a production-worker miniature or a physics result.

The exact focused local command was

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=(Join-Path $PWD 'src')+';'+(Join-Path $PWD 'artifacts/testing/run2_reference')+';'+(Join-Path $PWD 'artifacts/testing/kd_export_lib/installed')
python -B -m pytest -q -p no:cacheprovider tests/test_run2_inputs.py tests/test_run2_extra_features.py tests/test_luka_lowpt_qcd.py
```

The current ignored local evidence files are `inputs_audit_v2.json` and
`input_model_smoke_v2.json` in the development container. Their input parents
bind v2. The earlier `inputs_audit.json`, `inputs_audit_bound.json` and
`input_model_smoke.json` remain immutable records of the initial v1 mapping.
The source-bound reports record implementation hashes and raw nonfinite counts.

To repeat the audit without modifying the existing immutable report, choose
a new output path.

```powershell
python -B -u scripts/audit_run2_extra_features_inputs.py --output artifacts/datasets/run2_extrafeatures_20261214_dev_v1/inputs_audit_repeat.json
```

## Remaining before full training

Download and authenticate the complete source on Oscar and run the same schema
and input checks across all files and pT ranges. Establish the actual six-class
label mapping, source/event identities, disjoint membership and equal-class
training sampler for that population. Then adapt and test the five-fit campaign
and its production-worker miniature. None of those later campaign steps has
been executed here. A producer snippet would strengthen exact provenance,
especially the vertex identity. The explicit v2 mapping can be used for the
next campaign preparation without that extra confirmation. No source was
pushed and no cluster job was submitted.

