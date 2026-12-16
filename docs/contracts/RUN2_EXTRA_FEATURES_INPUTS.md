# Run 2 extra-feature native inputs v3

The implementation is `src/hlt_classification/run2_inputs/`.
Its identity is `RUN2_EXTRA_FEATURES_INPUTS/v3`. It applies to the December 14
source referenced by the [local findings](../RUN2_EXTRA_FEATURES_LOCAL_FINDINGS.md).
The immutable audit binds the input contract and the downloaded file hashes.

## Collections and inference

HLT inputs use only hlt_part_ branches and the native hlt_jet_eta/phi axis.
Offline inputs use charged part_ plus losttrack_, neutral part_, and sv_.
All arrays of one collection must have the same per-jet length. Charged
objects have nonzero charge. Lost tracks must have nonzero charge.

Use the reference feature order of the Run 3 pilot, with 19 charged and
7 neutral HLT channels and 30 charged, 7 neutral and 11 SV Offline channels.
All five future fits must consume these same authenticated native views.
HLT construction must work when every Offline branch is absent.

Merge Offline charged PF before lost tracks, then perform a stable descending
pT sort. Sort HLT charged and neutral collections by descending pT as well.
Neutral Offline objects are PF candidates only. Truncate after sorting at
90 charged and 60 neutral objects. Preserve source SV order and retain 10.
Wrap nonempty collection padding. Padded objects have invalid masks.
Empty collections contain only zero padding and invalid masks.

CONCAT combines the objects retained by each view's caps in the common
19-channel charged and 7-channel neutral space, with stable pT sorting and
capacities 180/120. It has no source indicator and does not consume the
Offline-only feature channels or SVs. This preserves the Run 3 pilot's
CONCAT definition.

## Coordinates and units

Native particle vectors are the stored px, py, pz and energy in GeV.
Compute pT from hypot(px,py), eta from asinh(pz/pT), and phi from atan2(py,px).
Require positive pT and energy and finite native vectors.

The CMS convention has eta_sign = +1 when jet_eta > 0 and -1 otherwise.
The stored relative eta must agree with
eta_sign times (particle_eta minus the corresponding native jet_eta).
The stored relative phi must agree with wrapped particle_phi minus jet_phi.

Reconstruct SV eta as jet_eta + eta_sign times sv_etarel.
Reconstruct SV phi as wrapped jet_phi + sv_phirel.
Then form px/py from sv_pt and phi, pz from sv_pt times sinh(eta),
and energy using ROOT's signed mass convention. For nonnegative mass, keep
the exact original hypot(sv_mass, sv_pt*cosh(eta)) calculation. For a negative
stored mass, use sqrt((sv_pt*cosh(eta)) squared minus sv_mass squared).
Require positive pt, finite mass and strictly positive finite energy-squared.
Preserve the signed raw mass in the feature normalization and count negative
mass objects; do not remove the vertex or its jet. Check the reconstructed
absolute eta against sv_abseta, the relative angular distance against
sv_deltaR and pt against jet_pt times sv_ptrel.

These definitions match the
[CMS feature producer](https://github.com/cms-sw/cmssw/blob/master/RecoBTag/FeatureTools/plugins/DeepBoostedJetTagInfoProducer.cc)
and the downloaded data. The exact December 14 ntupler revision has not
been authenticated. The input contract adopts these explicit conventions.

Use dxy = -0.1*d0val and dz = +0.1*dzval in cm. Use
dxysig = -d0val/d0err and dzsig = +dzval/dzerr, since the value/error unit
conversion cancels. CMS defines d0 = -dxy. The stored signed 2D IP, native
directions and signed 3D IP independently support these choices in both
development files. HLT-to-Offline kinematic associations support the same
raw conventions across views. See the [mapping evidence](../RUN2_IMPACT_PARAMETER_MAPPING_EVIDENCE.md).

The exact producer revision and vertex object remain unverified. Use the
stored measurements without inventing a vertex correction. Producer source
would establish exact provenance, but is not required to select this explicit
empirically checked mapping. Do not claim exact CMS-producer parity.
Version 1 used the same positive sign for d0 and dxy. Version 2 corrected
that sign but rejected every negative SV mass. Version 3 accepts the ROOT
signed-mass representation with the declared energy check. Historical audits
remain immutable. V2 audit results may be reused only under the explicit
positive-mass-domain proof in the active plan, with authenticated parents and
fresh payload hashes. New fits and audits bind v3.

## Feature mapping and normalization

The pT/energy logs are natural logarithms of native unweighted quantities.
Absolute eta comes from the native vector. PID flags map Electron/Muon/
ChargedHadron/Photon/NeutralHadron to the reference El/Mu/ChargedHad/Gamma/
NeutralHad names. VTX_ass maps to vtxAss. The six reference tracker layer
measurements map to the corresponding raw *Layers suffixes.
The Offline isLostTrack feature is zero for PF and one for lost tracks.

Use the manual transforms in Sebastian's reference YAML at commit
ff98f402631c345e8cff9fe66c9982ee971d13b6. Apply centering/scaling and clip
the channels with explicit transforms to [-5,5]. Unscaled geometry and
categorical channels retain their values. In particular, SV ntracks uses
(ntracks minus 3) times 1.0. The old Run 3 pilot's factor 0.3 is a historical
difference and is not changed by this contract.

Missing required branches, inconsistent multiplicities, nonfinite native
vectors, nonfinite geometry or invalid categorical fields fail. A finite
track measurement with zero or nonfinite uncertainty has zero significance
and contributes to the invalid-uncertainty count. Finite negative
uncertainty is invalid input. Only btagSip3dSig may receive the declared
feature NaN replacement, to zero after normalization. Its infinities saturate
at the scaled feature bounds. Raw nonfinite counts remain in the audit.
The track and its other valid measurements are retained.

No drminsv, hcalFrac, labels, source IDs, pairing indices or Offline
observers enter HLT inference. The caller applies and records jet selection
before building model inputs. No dataset selection is inferred here.
