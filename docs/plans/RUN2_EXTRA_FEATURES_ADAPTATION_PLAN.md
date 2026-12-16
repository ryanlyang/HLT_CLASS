# Run 2 extra-feature input adaptation

## Frozen six-class population

The complete v3 source audit passed all30 files. The user authorized using all
7,507,526 six-class eligible jets, with4,507,526 TRAIN,1,000,000 validation and
2,000,000 final-test jets. The [membership plan](RUN2_SIXCLASS_MEMBERSHIP_PLAN.md)
now governs source selection and deterministic row assignment. It includes QCD
from Higgs-production files under raw truth labels, applies no pT cut, preserves
natural class proportions and reserves equal-class resampling for TRAIN only.
The metadata-only freeze does not release training or final-test inference.

## Signed SV mass recovery

The full v2 audit passed 29/30 files and stopped on a finite stored SV mass
of -0.198358491 GeV at pT 373.661255 GeV in Higgs file 3, entry 359348.
ROOT's signed invariant mass encodes negative m-squared as -sqrt(-m-squared).
The active input definition becomes v3: preserve the raw SV mass feature,
retain positive-SV-pT and all finite/geometry checks, and reconstruct its
energy using signed m-squared, m*abs(m). Require strictly positive finite
energy-squared. Nonnegative-mass vertices retain the exact v2 hypot formula.
This introduces no jet or vertex exclusion and no arbitrary clamping.

Recovery may reuse successful v2 file audits only under an explicit bound
proof. The parent spec/report and payload identities must authenticate, the
parent must be the exact registered v2 execution, all non-SV input code and
feature/selection definitions must agree, and v2 success establishes that
every selected SV had nonnegative mass. On that domain v3 produces identical
tensors. Rehash each reused ROOT payload, retain parent evidence and publish
a new spec and report. Rescan the unsuccessful file under v3. Unknown or
modified parents and source/payload mismatches fail closed.

Resolve the December 14 sample's collection names, coordinate conventions,
units and nonfinite measurements before adapting the five-fit Oscar campaign.
The two downloaded files are development data. Use the original six-class
equal-exposure objective for the eventual campaign. This step implements
and validates the native input builders and performs no training.

The versioned [input contract](../contracts/RUN2_EXTRA_FEATURES_INPUTS.md)
defines the transformations. It follows Sebastian's charged/neutral/SV
feature lists, with 30/7/11 Offline inputs and 19/7 HLT inputs. Offline
charged PF and lost tracks are merged and sorted before the 90-object cap.
Neutral PF is sorted before its 60-object cap. SV ordering is preserved,
with a cap of 10. The shared native classifier architecture is unchanged.

Use native four-vectors and each view's own jet axis. Verify stored particle
relative angles against those vectors. Reconstruct SV vectors using the
CMS reflected-eta and relative-phi definitions, then validate against the
stored absolute eta, deltaR and pT ratio. The adopted definitions are
supported by both the CMS reference implementation and the local data.
The exact December 14 producer commit remains unrecorded.

Use the v2 mapping dxy = -0.1*d0val and dz = +0.1*dzval for the CMS
normalization scales. Apply the same transverse sign reversal to dxysig;
the significance unit conversion cancels. Unavailable uncertainties yield
zero significance and an audit count.
Keep a track with missing significance. Map NaN 3D significance to zero and
saturate infinite feature significance at the declared clipping bound.
Require finite, physical kinematics and finite categorical measurements.
Unrequested drminsv and hcalFrac branches do not enter the input builders.

Use the reference SV ntracks normalization factor 1.0. The older Run 3 pilot
has 0.3 in its local SV_SCALE. That historical definition is preserved.
The Run 2 difference is explicit in the new contract and comparison notes.

Tests must cover feature order and transformations, stable common sorting,
lost-track flags, invalid-uncertainty handling, reconstructed SV geometry,
empty collections, mask/padding behavior and HLT independence from Offline
branches. Check a real installed-Weaver forward and gradient path on the
new native inputs. Stream every row of the two development files through
the builders, recording exclusions and every repair count. The later
all-file Oscar audit is needed for the full source population.

The [independent 2D/3D geometry checks](../RUN2_IMPACT_PARAMETER_MAPPING_EVIDENCE.md)
resolve the practical sign and scale choice beyond the original magnitude-only
probe. The exact producer revision and vertex identity remain unverified
provenance. Continue preparation using this explicit mapping without claiming
exact producer parity or attempting an unsupported vertex correction.
CONCAT uses only the common 19/7-channel feature space, as in the Run 3 pilot.

## Full-source diagnostic audit

The user authorized the full dataset audit after transferring all 30 ROOT
files to Oscar. The [execution runbook](../RUN2_EXTRA_FEATURES_FULL_DATASET_AUDIT.md)
records the exact dataset, source snapshot, resources and submitted job.
This stage reads the unassigned source population for technical input checks
and raw-label/pT occupancy. It performs no learned transformation, inference,
membership assignment, pT cut or class sampling.

Require the exact transferred inventory, CERN checksum-list coverage, known
development-file hashes, full schema agreement and all-row input checks.
Report the six-class counts under the declared provisional raw-code mapping
without relabeling jets by directory origin. Keep all raw-label counts and
non-target classes visible. Unknown codes, corrupt inputs, source drift and
duplicate payloads block acceptance. Event independence and a training
release are not established by this diagnostic.
