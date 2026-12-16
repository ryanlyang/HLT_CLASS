# Run 2 impact-parameter mapping evidence

This follow-up resolves the practical sign and scale choice for the December 14
development sample. It supersedes the v1 adapter's sign-preserving transverse
mapping. The active input contract is now `RUN2_EXTRA_FEATURES_INPUTS/v2`.

## Mapping for the next campaign

| Model feature, before standardization | Transformation |
|---|---|
| dxy, cm | -0.1 times raw d0val |
| dxysig | -d0val / d0err |
| dz, cm | +0.1 times raw dzval |
| dzsig | +dzval / dzerr |

Use the existing declared policy for zero/nonfinite errors. This changes both
the transverse value and its significance sign. It preserves their full signed
information. The same mapping applies to Offline charged PF, lost tracks and
HLT charged PF. No recentering against an invented vertex is performed.

The [CMS TrackBase definition](https://github.com/cms-sw/cmssw/blob/master/DataFormats/TrackReco/interface/TrackBase.h)
explicitly defines d0 = -dxy. The
[CMS IPTools implementation](https://github.com/cms-sw/cmssw/blob/master/TrackingTools/IPTools/src/IPTools.cc)
signs 2D and 3D impact parameters using the dot product of the vertex-to-track
impact vector with the jet direction. These provide independent geometric
checks against the stored btag quantities.

## Transverse check

The first 20,000 rows of each authenticated development file were examined.
Select charged PF tracks with abs(raw d0) > 1e-4, abs(stored btagSip2dVal) > 1e-5
and abs(sin(dphi)) > 0.01. In the local straight-track approximation, the signed
2D IP has the sign of -dxy times sin(particle_phi minus jet_phi). This directly
distinguishes the d0 and dxy conventions.

| Source file | Tracks | Agreement using dxy = -0.1 d0 | Median abs(d0/IP2D) |
|---|---:|---:|---:|
| Higgs production | 465,068 | 99.9699% | 10.0 |
| QCD 170-300 | 475,804 | 99.9596% | 10.0 |

The opposite transverse convention agrees on only about 0.03-0.04% of these
tracks. The magnitude ratio is within 1% of ten for over 99.999% of selected
tracks in both files. The inferred IP2D error divided by raw d0err has median
0.100246 and 0.100234. Vertex uncertainties and the different geometric
calculation mean these error ratios are not required to be exactly 0.1.

## Longitudinal and 3D check

From dxy and dz, form the displacement at transverse closest approach,
r = (-sin(phi) dxy, cos(phi) dxy, dz). With unit track direction u, project
to the closest point on a straight track using r3 = r - u times dot(r,u).
Its magnitude and its sign relative to the jet can be compared with the
stored btagSip3dVal.

Use charged tracks with abs(stored btagSip3dVal) > 1e-5 and finite native eta,
again in the first 20,000 rows per file.

| Source / collection | Tracks | Sign agreement, dz = +0.1 raw dz | Sign agreement, dz = -0.1 raw dz | Median relative magnitude error |
|---|---:|---:|---:|---:|
| Higgs PF | 502,002 | 99.8663% | 51.1038% | 0.000705% |
| Higgs lost tracks | 16,990 | 99.7822% | 62.2248% | 0.001060% |
| QCD PF | 512,897 | 99.8421% | 52.7771% | 0.000806% |
| QCD lost tracks | 15,473 | 99.6575% | 64.6352% | 0.006123% |

Both dz choices have the same magnitude by construction, but the stored sign
strongly selects the positive convention. Magnitude agreement supports the
0.1 conversion for dz as well as d0 and is consistent with a shared vertex
reference for these quantities. Curved trajectories and track-versus-PF
momentum differences prevent exact equality with this approximation.

## HLT cross-check

On the first 10,000 rows per file, charged PF objects were paired for a
diagnostic using mutual nearest angular neighbours with the same charge,
deltaR < 0.001 and abs(HLT pT / Offline pT - 1) < 0.1. These are approximate
kinematic associations, not truth matches or training inputs. For each IP
comparison require both raw absolute values > 0.05.

| Source / quantity | Selected pairs | Same raw sign | Median HLT/Offline raw ratio |
|---|---:|---:|---:|
| Higgs d0 | 29,274 | 99.9829% | 1.00149 |
| Higgs dz | 41,107 | 99.6400% | 1.00182 |
| QCD d0 | 31,268 | 99.9872% | 1.00231 |
| QCD dz | 46,489 | 99.6322% | 1.00225 |

This supports a common raw sign and unit convention across the two views.
It does not assert exact constituent identity, identical vertices or tracking.

## What remains unknown

The exact December 14 producer revision and the precise vertex object/index
have not been authenticated. The data supports a concrete mapping without
requiring a broad question to Luka. A producer snippet would strengthen
provenance and permit a claim about the exact vertex definition. We should
describe the adopted, empirically checked mapping accurately and continue
campaign preparation. We should not claim exact replication of all CMS
producer internals.

Version 1 reports remain immutable historical records. No trained results used
either new Run 2 input definition. Version 2 changes the transverse convention;
new audits and any future training must bind the v2 contract and source hashes.
A fresh classifier could learn a consistent global sign reversal because it
preserves information, but matching the documented convention makes the inputs
easier to compare and interpret.

The local reproducible 2D/3D probe is
`artifacts/run2_impact_evidence_probe.py`. Its immutable machine-readable
receipt is `impact_mapping_probe_v2.json` in the development container,
content hash `f7ff2d827f12b11b52ab286ea1a0424f31dac913f9491e7434b27a6ab0e60865`.
It reauthenticates both ROOT payloads and binds the transfer, input contract
and probe script SHA-256. The approximate HLT pairing diagnostic above was
performed separately and is not included in that receipt.

The corrected v2 adapter passed all 500,543 matched rows across the two
complete development files, with the same 94 unmatched exclusions and repair
counts as v1. The source-bound `inputs_audit_v2.json` content hash is
`a25e53b651d67b59a1c6cd53f877583a23ab14d4ceb01587833512e56f6410d0`.
All 35 focused tests and real-data random-weight native-model checks passed.

