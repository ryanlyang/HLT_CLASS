"""Versioned charged, neutral and secondary-vertex features for Run 2."""
from ..data.cache_contracts import with_content_hash

CONTRACT = "RUN2_EXTRA_FEATURES_INPUTS/v3"
CHARGED = (
    "pt_log_nopuppi", "e_log_nopuppi", "etarel", "phirel", "abseta",
    "charge", "isEl", "isMu", "isChargedHad", "lostInnerHits", "normchi2",
    "quality", "dz", "dzsig", "dxy", "dxysig", "btagEtaRel", "btagPtRatio", "btagPParRatio",
)
NEUTRAL = ("pt_log_nopuppi", "e_log_nopuppi", "etarel", "phirel", "abseta", "isGamma", "isNeutralHad")
LAYERS = ("pixelBarrelLayers", "pixelEndcapLayers", "stripTECLayers",
          "stripTIBLayers", "stripTIDLayers", "stripTOBLayers")
EXTRA = ("btagSip3dVal", "btagSip3dSig", "btagJetDistVal") + tuple(k+"WithMeasurement" for k in LAYERS)
FULL = CHARGED[:9] + ("isLostTrack", "VTX_ass") + CHARGED[9:] + EXTRA
VERTEX = ("pt_log", "mass", "etarel", "phirel", "abseta", "ntracks",
          "normchi2", "dxy", "dxysig", "d3d", "d3dsig")
P4 = ("px", "py", "pz", "energy")
ALIASES = dict(isEl="isElectron", isMu="isMuon", isChargedHad="isChargedHadron",
               isGamma="isPhoton", isNeutralHad="isNeutralHadron", VTX_ass="vtxAss",
               **{k+"WithMeasurement":k for k in LAYERS})
SCALE = {
    "pt_log_nopuppi":(1.,.5), "e_log_nopuppi":(1.3,.5), "abseta":(.6,1.6),
    "VTX_ass":(4.,.3), "normchi2":(5.,.2), "quality":(0.,.2), "dz":(0.,180.),
    "dzsig":(0.,.9), "dxy":(0.,300.), "dxysig":(0.,1.), "btagEtaRel":(1.5,.5),
    "btagPtRatio":(0.,1.), "btagPParRatio":(0.,1.), "btagSip3dVal":(0.,100.),
    "btagSip3dSig":(0.,.5), "btagJetDistVal":(0.,40.),
    **{k+"WithMeasurement":(0.,.1) for k in LAYERS},
}
SV_SCALE = dict(pt_log=(4.,.6), mass=(1.2,.3), abseta=(.5,1.6), ntracks=(3.,1.),
                normchi2=(.8,.6), dxy=(.4,.25), dxysig=(7.,.02), d3d=(.5,.2), d3dsig=(7.,.02))
TOLERANCE = 5e-5


def contract():
    return with_content_hash(dict(
        contract=CONTRACT, schema_version=1, parents={},
        fields=dict(hlt_charged=CHARGED, offline_charged=FULL, neutral=NEUTRAL, vertex=VERTEX),
        capacities=dict(charged=90, neutral=60, vertex=10), aliases=ALIASES,
        particle_scale=SCALE, vertex_scale=SV_SCALE, d0_dz_to_cm=.1,
        d0_to_dxy_sign=-1, dz_sign=1,
        impact_mapping_evidence="CMS_d0_equals_minus_dxy_and_stored_2D_3D_IP_geometry_checks",
        eta_sign="positive_if_jet_eta_gt_zero_else_negative",
        relative_phi="wrapped_object_phi_minus_native_jet_phi",
        sv_vectors="reconstruct_from_pt_mass_and_CMS_relative_coordinates",
        sv_mass_policy="ROOT_signed_mass_feature_signed_m2_energy_positive_mass_bitwise_v2",
        sorting="stable_descending_native_pt_before_cap_charged_and_neutral_SV_source_order",
        padding="wrap_nonempty_zero_empty_with_invalid_padding_mask",
        invalid_uncertainty="zero_significance_keep_track_and_count",
        nan_sip3dsig="normalized_zero_keep_track_and_count", infinite_sip3dsig="scaled_clip",
        reference_weaver_commit="ff98f402631c345e8cff9fe66c9982ee971d13b6",
        cms_reference="https://github.com/cms-sw/cmssw/blob/master/RecoBTag/FeatureTools/plugins/DeepBoostedJetTagInfoProducer.cc",
        exact_producer_revision_verified=False, geometry_tolerance=TOLERANCE,
    ))
