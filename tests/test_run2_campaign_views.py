"""Native endpoint bridging and lossless valid-particle cache reconstruction."""
from copy import deepcopy
from types import SimpleNamespace
import awkward as ak
import numpy as np
import pytest

from hlt_classification.run2_campaign import contracts as c, views, data, sampling
from hlt_classification.run2_inputs import inputs as native
from test_run2_inputs import sample


def test_full_recipe_requested_schedule_and_exact_equal_class_budget():
    r=c.recipe("full")
    assert r["epochs"]==r["decay_end_epoch"]==20 and r["batch"]==128 and r["peak_lr"]==3e-4
    assert sum(r["quotas"]["train"])==4507526 and sum(r["quotas"]["validation"])==1000000
    assert r["draws_per_epoch"]==4507392 and r["draws_per_epoch"]%384==0
    assert c.TEACHERS["DE050"]==("OFFLINE","CONCAT","M0HLT")
    assert c.VIEWS["M0HLT"]==c.VIEWS["DE000"]=="hlt"
    assert r["contrastive"]["weight"]==.3 and r["embedding_weight"]==10 and r["logit_weight"]==1
    assert r["pt_sampling"] is None and r["loss_class_weights"] is None
    r["views"]["M0HLT"]="offline";r["quotas"]["train"][0]=-1
    assert c.recipe("full")["views"]["M0HLT"]=="hlt"
    assert c.recipe("full")["quotas"]["train"][0]==3812212


def test_shared_concat_builder_exact_native_equivalence_and_losttrack_omission():
    a=sample()
    for x,y in zip(views.concat_groups(native.hlt(a),native.offline(a)),native.concat(a),strict=True):
        np.testing.assert_array_equal(x.features,y.features)
        np.testing.assert_array_equal(x.vectors,y.vectors)
        np.testing.assert_array_equal(x.mask,y.mask)
    p=views.endpoint_records(a)
    assert p["n_lts"].tolist()==[0] and p["n_cpfcands"].tolist()==[2]
    np.testing.assert_allclose(ak.to_list(p["cpfcandlt_dxy"]),[[-.001,-.001]])
    np.testing.assert_allclose(ak.to_list(p["scoutpfcand_dxysig"]),[[-2,-2]])
    changed=deepcopy(a)
    changed["losttrack_px"]=[[np.nan,np.nan]]
    for k,v in views.endpoint_records(changed).items():
        assert ak.to_list(v)==ak.to_list(p[k])


def test_midpoint_is_finite_reproducible_and_keeps_hlt_independent():
    a=sample()
    keys=["f"*64]
    x=views.de050(a,keys);again=views.de050(a,keys)
    for first,second in zip(x,again,strict=True):
        assert np.isfinite(first.features).all() and np.isfinite(first.vectors).all()
        np.testing.assert_array_equal(first.features,second.features)
        np.testing.assert_array_equal(first.vectors,second.vectors)
    baseline=native.hlt(a)
    a["part_px"]=[[np.nan,np.nan,np.nan]]
    for x,y in zip(native.hlt(a),baseline,strict=True):
        np.testing.assert_array_equal(x.features,y.features)


@pytest.mark.parametrize("view",["hlt","offline","concat","de050"])
def test_packed_batch_exactly_reconstructs_native_padding_masks_and_repeated_rows(view):
    torch=pytest.importorskip("torch")
    a=sample()
    a={k:np.repeat(v,2) if isinstance(v,np.ndarray) else ak.Array(v+v) for k,v in a.items()}
    # One row has empty SV and no neutral particles; empty tokens must be exactly zero.
    for k in list(a):
        if k.startswith("sv_"):
            a[k]=ak.Array([ak.to_list(a[k][0]),[]])
    groups=views.build(a,["a"*64,"b"*64])[0][view]
    arrays=data.pack_groups(groups)
    for i,(width,cap) in enumerate(c.LAYOUTS[view]):
        arrays[f"values{i}"]=np.concatenate((arrays[f"values{i}"],np.zeros((1,width+4),np.float32)))
    pop=data.Population("train",view,np.array([b"a"*64,b"b"*64],"S64"),np.array([0,1]),arrays)
    order=np.array([1,0,1])
    result=pop.batch(order,torch.device("cpu"))
    for got,g in zip(result,groups,strict=True):
        for actual,expected in zip(got,(g.features[order],g.vectors[order],g.mask[order]),strict=True):
            np.testing.assert_array_equal(actual.numpy(),expected)
    assert len(pop.batch(slice(1,2),torch.device("cpu"))[0][0])==1


def test_sampler_all_stages_share_exposures_and_training_only():
    r=c.recipe("mini")
    r["quotas"]["train"]=[10]*6;r["draws_per_epoch"]=120
    train=SimpleNamespace(role="train",labels=np.repeat(np.arange(6,dtype=np.int64),10),
                          ids=np.array([str(i).encode() for i in range(60)],"S64"))
    ix=sampling.order(train,r,1)
    assert np.bincount(train.labels[ix],minlength=6).tolist()==[20]*6
    assert np.array_equal(ix,sampling.order(train,r,1))
    assert not np.array_equal(ix,sampling.order(train,r,2))
    evidence=sampling.evidence(train,r,1)
    sampling.validate_evidence(evidence,r,1)
    train.role="validation"
    with pytest.raises(PermissionError):
        sampling.order(train,r,1)
