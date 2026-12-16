"""Run 2 field mappings, native geometry and missing-measurement policy."""
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest

from hlt_classification.run2_inputs import contracts as c, inputs as b


def sample(jet_eta=-.7, hlt_eta=.9):
    a = dict(jet_eta=np.array([jet_eta]), jet_phi=np.array([3.12]),
             jet_pt=np.array([300.]), hlt_jet_eta=np.array([hlt_eta]),
             hlt_jet_phi=np.array([-3.12]))
    for prefix, pts, charges in (
        ("part_", (4., 10., 8.), (1., 0., -1.)),
        ("losttrack_", (8., 12.), (1., -1.)),
        ("hlt_part_", (6., 5.), (1., 0.)),
    ):
        eta0 = hlt_eta if prefix == "hlt_part_" else jet_eta
        phi0 = a["hlt_jet_phi" if prefix == "hlt_part_" else "jet_phi"][0]
        eta = eta0 + .02
        phi = b.wrap_phi(phi0 + .08)
        required = (set(c.P4) | {"charge", "deta", "dphi", "d0val", "d0err", "dzval", "dzerr"}
                    | {c.ALIASES.get(k,k) for k in c.FULL+c.NEUTRAL
                       if k not in {"pt_log_nopuppi","e_log_nopuppi","etarel","phirel",
                                    "abseta","isLostTrack","dxy","dxysig","dz","dzsig"}})
        for key in required:
            a[prefix+key] = [[0. for _ in pts]]
        a[prefix+"charge"] = [list(charges)]
        for key, values in {
            "px": np.asarray(pts)*np.cos(phi),
            "py": np.asarray(pts)*np.sin(phi),
            "pz": np.asarray(pts)*np.sinh(eta),
            "energy": np.asarray(pts)*np.cosh(eta)+.1,
            "deta": np.full(len(pts), (1 if eta0>0 else -1)*.02),
            "dphi": np.full(len(pts), .08),
            "d0val": np.full(len(pts), .01), "d0err": np.full(len(pts), .005),
            "dzval": np.full(len(pts), .02), "dzerr": np.full(len(pts), .01),
        }.items():
            a[prefix+key] = [values.tolist()]
        for key in ("isElectron","isMuon","isPhoton","isChargedHadron","isNeutralHadron"):
            a[prefix+key] = [[float(q!=0) if key=="isChargedHadron"
                             else float(q==0) if key=="isPhoton" else 0. for q in charges]]
    sv_eta = jet_eta+(1 if jet_eta>0 else -1)*.1
    for key in c.VERTEX[1:]+("pt","ptrel","deltaR"):
        a["sv_"+key] = [[0.]]
    for key,value in dict(pt=20., mass=1.5, etarel=.1, phirel=-.2,
                          abseta=abs(sv_eta), ntracks=5., normchi2=.8,
                          dxy=.4, dxysig=7., d3d=.5, d3dsig=7.,
                          ptrel=20./300., deltaR=np.hypot(.1,.2)).items():
        a["sv_"+key] = [[value]]
    return a


def test_feature_contract_is_stable_and_explicit():
    from hlt_classification.data.cache_contracts import validate_content_hash
    x = c.contract()
    validate_content_hash(x, expected_contract=c.CONTRACT)
    assert x == c.contract()
    assert [len(x["fields"][k]) for k in
            ("hlt_charged","offline_charged","neutral","vertex")] == [19,30,7,11]
    assert c.FULL[9:11] == ("isLostTrack","VTX_ass")
    assert c.SV_SCALE["ntracks"] == (3.,1.)
    assert x["exact_producer_revision_verified"] is False
    assert x["d0_to_dxy_sign"] == -1 and x["dz_sign"] == 1


@pytest.mark.parametrize("eta", [-.7, 0., .7])
def test_native_geometry_merge_stable_order_flags_units_and_padding(eta):
    a = sample(jet_eta=eta)
    charged, neutral, sv = b.offline(a)
    assert charged.features.shape == (1,30,90)
    assert neutral.features.shape == (1,7,60)
    assert sv.features.shape == (1,11,10)
    pt = np.hypot(charged.vectors[0,0,:4],charged.vectors[0,1,:4])
    np.testing.assert_allclose(pt, [12.,8.,8.,4.])
    # Equal-pT PF precedes the lost track because the joint sort is stable.
    np.testing.assert_array_equal(charged.features[0,c.FULL.index("isLostTrack"),:4], [1,0,1,0])
    np.testing.assert_allclose(charged.features[0,c.FULL.index("dxy"),:4], -.3)
    np.testing.assert_allclose(charged.features[0,c.FULL.index("dz"),:4], .36)
    np.testing.assert_allclose(charged.features[0,c.FULL.index("dxysig"),:4], -2.)
    np.testing.assert_allclose(charged.features[0,c.FULL.index("dzsig"),:4], 1.8)
    np.testing.assert_array_equal(charged.features[0,:,4],charged.features[0,:,0])
    assert charged.mask.sum() == 4 and neutral.mask.sum() == 1 and sv.mask.sum() == 1
    assert charged.raw_lengths.tolist() == [4]
    assert sv.features[0,c.VERTEX.index("ntracks"),0] == 2.
    v = sv.vectors[0,:,0].astype(float)
    expected_eta = eta+(1 if eta>0 else -1)*.1
    np.testing.assert_allclose(np.arcsinh(v[2]/np.hypot(v[0],v[1])), expected_eta, atol=1e-6)
    np.testing.assert_allclose(v[3]**2-np.dot(v[:3],v[:3]), 1.5**2, atol=2e-4)
    h = b.hlt(a)
    union = b.concat(a)
    assert [g.mask.sum() for g in union] == [5,2]
    assert [g.features.shape[1:] for g in union] == [(19,180),(7,120)]
    assert [g.mask.sum() for g in h] == [1,1]


def test_lost_tracks_merge_before_truncation():
    a = sample()
    for key in list(a):
        if key.startswith("part_"):
            a[key] = [[a[key][0][0]]*95]
    g,_,_ = b.offline(a)
    assert g.raw_lengths.tolist() == [97] and g.mask.sum() == 90
    np.testing.assert_allclose(np.hypot(g.vectors[0,0,:2],g.vectors[0,1,:2]), [12,8])
    np.testing.assert_array_equal(g.features[0,c.FULL.index("isLostTrack"),:3], [1,1,0])


def test_hlt_requires_only_its_native_fields():
    a = sample()
    hlt = {k:v for k,v in a.items() if k.startswith("hlt_")}
    first = b.hlt(hlt)
    a["part_px"] = [[np.nan]]
    a["jet_eta"] = [np.nan]
    for before,after in zip(first,b.hlt(a),strict=True):
        np.testing.assert_array_equal(before.features,after.features)
        np.testing.assert_array_equal(before.vectors,after.vectors)
    del hlt["hlt_part_px"]
    with pytest.raises(KeyError):
        b.hlt(hlt)


def test_missing_significance_keeps_track_and_audits_repair():
    a = sample()
    a["losttrack_dzerr"] = [[np.inf,0.]]
    a["losttrack_d0err"] = [[np.nan,.005]]
    a["losttrack_btagSip3dSig"] = [[np.nan,np.inf]]
    d = Counter()
    g,_,_ = b.offline(a,d)
    assert g.mask.sum() == 4
    assert d["losttrack_dz_invalid_uncertainty"] == 2
    assert d["losttrack_d0_invalid_uncertainty"] == 1
    assert d["losttrack_nan_btagSip3dSig"] == 1 and d["losttrack_inf_btagSip3dSig"] == 1
    # Sort order is lost[1], PF[2], lost[0], PF[0].
    np.testing.assert_array_equal(g.features[0,c.FULL.index("btagSip3dSig"),:4], [5,0,0,0])
    np.testing.assert_allclose(g.features[0,c.FULL.index("dzsig"),:4], [0,1.8,0,1.8])


@pytest.mark.parametrize("key,value,error", [
    ("losttrack_dzerr",-1.,"Negative uncertainty"),
    ("losttrack_px",np.nan,"Nonfinite required"),
    ("part_deta",.9,"relative-angle"),
    ("sv_abseta",9.,"SV geometry"),
    ("sv_deltaR",9.,"SV geometry"),
    ("sv_ptrel",9.,"SV geometry"),
    ("sv_mass",-1.e6,"signed SV energy"),
    ("part_quality",np.nan,"Nonfinite required"),
    ("losttrack_charge",0.,"Neutral lost track"),
])
def test_invalid_required_measurements_fail(key,value,error):
    a = sample()
    a[key][0][0] = value
    with pytest.raises(ValueError, match=error):
        b.offline(a)


def test_multiplicity_mismatch_fails_and_empty_groups_are_masked():
    a = sample()
    a["losttrack_quality"] = [[]]
    with pytest.raises(ValueError,match="lengths"):
        b.offline(a)
    a = sample()
    for key in list(a):
        if key.startswith(("part_","losttrack_","sv_","hlt_part_")):
            a[key] = [[], []]
        else:
            a[key] = np.repeat(a[key],2)
    for g in (*b.hlt(a),*b.offline(a),*b.concat(a)):
        assert not g.mask.any() and not g.features.any() and not g.vectors.any()


def test_manual_transform_and_wrap_parity_with_installed_weaver():
    pytest.importorskip("weaver.utils.dataset")
    from weaver.utils.dataset import _finalize_inputs
    fields = c.FULL
    raw = {key:np.array([[-20.,.1,60.], [], [2.]],dtype=object) for key in fields}
    raw["btagSip3dSig"] = np.array([[np.nan,np.inf,-np.inf],[],[.4]],dtype=object)
    table = {k:ak.Array(v.tolist()) for k,v in raw.items()}
    params = {k:dict(center=c.SCALE.get(k,(None,1))[0], scale=c.SCALE.get(k,(None,1))[1],
                     min=-5., max=5., length=7, pad_mode="wrap",pad_value=0.) for k in fields}
    config = SimpleNamespace(z_variables=(),label_names=(),_auto_standardization=False,
                             preprocess_params=params,input_dicts={"charged":fields})
    expected = _finalize_inputs(deepcopy(table),config)["_charged"]
    lengths = np.array([3,0,1])
    flat = {k:ak.to_numpy(ak.flatten(table[k])) for k in fields}
    normalized = b._normalize(flat,fields,c.SCALE,"test_",Counter())
    packed = b._pack(b._rows(np.column_stack((normalized,np.zeros((4,4)))),lengths),30,7)
    np.testing.assert_allclose(packed.features,expected,atol=1e-6)


def test_native_model_forward_and_gradient_on_new_views():
    torch = pytest.importorskip("torch")
    pytest.importorskip("weaver.nn.model.ParticleTransformer")
    from hlt_classification.run3_pilot.model import NativeTagger
    torch.set_num_threads(1)
    a = sample()
    for full,groups in ((False,b.hlt(a)), (True,b.offline(a))):
        # Two rows permit collection BatchNorm in a train-mode gradient check.
        tensors = [(torch.from_numpy(np.repeat(g.features,2,axis=0)),
                    torch.from_numpy(np.repeat(g.vectors,2,axis=0)),
                    torch.from_numpy(np.repeat(g.mask,2,axis=0))) for g in groups]
        torch.manual_seed(123)
        model = NativeTagger(full_offline=full).train()
        logits = model(*tensors)
        assert logits.shape == (2,6) and torch.isfinite(logits).all()
        torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.classifier.weight.grad.abs().sum()>0


def tiny_source(folder):
    import uproot
    from hlt_classification.operations import run2_extra_features as source
    from hlt_classification.data.cache_contracts import sha256_file, with_content_hash, write_immutable_json
    refs = []
    for member in source.MEMBERS:
        path = folder/"raw"/member
        path.parent.mkdir(parents=True,exist_ok=True)
        a = sample()
        a = {k:np.repeat(v,2) if isinstance(v,np.ndarray) else ak.Array(v+v)
             for k,v in a.items()}
        a.update(hlt_matched=np.array([True,False]), jet_nparticles=np.array([3,3]),
                 hlt_jet_nparticles=np.array([2,2]))
        # A malformed unmatched row must never enter the input builders.
        x = ak.to_list(a["part_px"])
        x[1][0] = np.nan
        a["part_px"] = ak.Array(x)
        with uproot.recreate(path) as f:
            f.mktree("tree",a)
        refs.append(dict(path=member,bytes=path.stat().st_size,sha256=sha256_file(path)))
    manifest = with_content_hash(dict(contract=source.TRANSFER,schema_version=1,parents={},
                                     host=source.HOST,source=source.SOURCE,files=refs))
    write_immutable_json(folder/"transfer.json",manifest)
    return refs


def test_streaming_audit_selection_binding_chunk_invariance_and_corruption(tmp_path):
    from hlt_classification.run2_inputs import audit
    from hlt_classification.data.cache_contracts import validate_content_hash
    refs = tiny_source(tmp_path)
    first = audit.inspect(tmp_path,step_size=1)
    second = audit.inspect(tmp_path,step_size=5,output=tmp_path/"second.json")
    assert first == second
    validate_content_hash(first,expected_contract="RUN2_EXTRA_FEATURES_INPUT_AUDIT/v1")
    assert len(first["source"]["files"]) == 3
    for row in first["files"]:
        assert row["flow"] == dict(raw=2,built=1,excluded_unmatched=1,excluded_empty=0)
        assert row["raw_nonfinite_counts"] == {"part_px":1}
        assert row["diagnostics"]["OFFLINE_objects_0"] == 4
    assert first["model_inference"] is False and first["split_assigned"] is False
    path = tmp_path/"raw"/refs[0]["path"]
    path.write_bytes(path.read_bytes()+b"corruption")
    with pytest.raises(ValueError,match="Changed ROOT"):
        audit.inspect(tmp_path)


def test_audit_detects_source_drift_before_publication(tmp_path,monkeypatch):
    from hlt_classification.run2_inputs import audit
    tiny_source(tmp_path)
    count = iter(("start","changed"))
    monkeypatch.setattr(audit,"_source",lambda:[next(count)])
    with pytest.raises(ValueError,match="source changed"):
        audit.inspect(tmp_path)
    assert not (tmp_path/"inputs_audit.json").exists()


def legacy_inputs():
    from pathlib import Path
    import zipfile
    archive=Path(__file__).resolve().parents[1]/"artifacts/run2_full_audit_oscar_7cf72102fd33/source_bundle.zip"
    with zipfile.ZipFile(archive) as z:
        source=z.read("src/hlt_classification/run2_inputs/inputs.py").decode()
    namespace={"__name__":"hlt_classification.run2_inputs._v2_test", "__package__":"hlt_classification.run2_inputs"}
    exec(compile(source,"<frozen-v2-inputs>","exec"),namespace)
    return namespace


def signed_sv_sample():
    a=sample(jet_eta=1.488406040938571)
    a["jet_pt"]=np.array([406.62774658203125])
    values=dict(pt=373.6612548828125,mass=-.19835849106311798,abseta=1.4862309694290161,
                etarel=-.002175071509554982,phirel=.000944086816161871,
                deltaR=.002371125388890505,ptrel=.9189270734786987,ntracks=2.,
                normchi2=1.2176518440246582,dxy=10.551149368286133,dxysig=4.1746039390563965,
                d3d=24.516178131103516,d3dsig=4.175076007843018)
    for k,v in values.items():
        a["sv_"+k]=[[v]]
    return a


def test_signed_root_mass_regression_keeps_vertex_and_mass_feature():
    a=signed_sv_sample()
    with pytest.raises(ValueError,match="Invalid SV pt or mass"):
        legacy_inputs()["offline"](a)
    diagnostics=Counter()
    _,_,sv=b.offline(a,diagnostics)
    assert sv.mask.sum()==1 and sv.raw_lengths.tolist()==[1]
    assert diagnostics["sv_signed_negative_mass_objects"]==1
    expected_mass=(np.float32(-.19835849106311798)-np.float32(1.2))*np.float32(.3)
    assert sv.features[0,c.VERTEX.index("mass"),0]==expected_mass
    p=373.6612548828125*np.cosh(1.4862309694290161)
    expected=np.float32(np.sqrt(p*p-.19835849106311798**2))
    assert sv.vectors[0,3,0]==expected and np.isfinite(sv.vectors).all()


@pytest.mark.parametrize("eta",[-.7,0.,.7])
def test_nonnegative_sv_domain_is_bitwise_identical_to_frozen_v2(eta):
    old=legacy_inputs()
    a=sample(jet_eta=eta)
    for name in ("hlt","offline","concat"):
        for before,after in zip(old[name](a),getattr(b,name)(a),strict=True):
            for attr in ("features","vectors","mask","raw_lengths"):
                np.testing.assert_array_equal(getattr(before,attr),getattr(after,attr))


def test_signed_sv_native_forward_gradient_is_finite():
    torch=pytest.importorskip("torch")
    pytest.importorskip("weaver.nn.model.ParticleTransformer")
    from hlt_classification.run3_pilot.model import NativeTagger
    torch.set_num_threads(1)
    groups=b.offline(signed_sv_sample())
    tensors=[(torch.from_numpy(np.repeat(g.features,2,axis=0)),
              torch.from_numpy(np.repeat(g.vectors,2,axis=0)),
              torch.from_numpy(np.repeat(g.mask,2,axis=0))) for g in groups]
    torch.manual_seed(123)
    model=NativeTagger(full_offline=True).train()
    logits=model(*tensors)
    torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
    assert torch.isfinite(logits).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())

