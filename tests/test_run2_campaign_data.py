"""Binary ROOT role cuts, packed artifacts and corruption-safe restart."""
from copy import deepcopy
from pathlib import Path
import awkward as ak
import numpy as np
import pytest
import uproot

from hlt_classification.run2_campaign import contracts as c, data
from hlt_classification.run2_inputs import membership as m
from test_run2_inputs import sample


@pytest.fixture
def packed_source(tmp_path):
    raw=tmp_path/"raw";raw.mkdir()
    path=raw/"native.root"
    labels=np.repeat(np.array([161,0,1,2,3,9],np.int32),6)
    role=np.tile(np.array([0,0,1,1,2,2],np.uint8),6)
    n=len(labels)
    a=sample()
    a={k:np.repeat(v,n) if isinstance(v,np.ndarray) else ak.Array(v*n) for k,v in a.items()}
    # Malformed final-test particles prove that no test row reaches native builders.
    for k in ("part_px","hlt_part_px","losttrack_px","sv_pt"):
        values=ak.to_list(a[k])
        for i in np.flatnonzero(role==2):
            values[i]=[float("nan")]*len(values[i])
        a[k]=ak.Array(values)
    a.update(jet_label=labels,hlt_matched=np.ones(n,bool),jet_nparticles=np.full(n,3,np.int32),
             hlt_jet_nparticles=np.full(n,2,np.int32))
    with uproot.recreate(path) as f:
        f.mktree("tree",a)
    sha=c.sha256_file(path)
    foundation=tmp_path/"foundation";foundation.mkdir()
    members={k:np.asarray(a[k],dtype=m.DTYPES[k]) for k in m.SCALARS}
    members.update(labels=np.repeat(np.arange(6,dtype=np.int8),6),roles=role)
    payload=foundation/"member.npz"
    np.savez(payload,**members)
    ref=dict(path="native.root",sha256=sha,bytes=path.stat().st_size,rows=n,tree="tree;1",
             membership=dict(path=payload.name,sha256=c.sha256_file(payload),bytes=payload.stat().st_size))
    manifest=m.record("MANIFEST",files=[ref],input_contract=c.inputs.contract(),
                      final_test_inference_sealed=True,policy=dict(classes=list(c.NAMES)))
    c.write_immutable_json(foundation/"membership_manifest.json",manifest)
    recipe=c.recipe("full");recipe["quotas"]=dict(train=[2]*6,validation=[2]*6)
    root=tmp_path/"campaign";root.mkdir()
    spec=c.record("SPEC",dict(membership=manifest["content_hash"]),root=str(root),cache=str(tmp_path/"cache"),
                  raw=str(raw),foundation=str(foundation),recipe=recipe)
    return spec,role


def test_root_cut_excludes_poisoned_test_rows_cache_replay_and_all_views(packed_source):
    torch=pytest.importorskip("torch")
    spec,roles=packed_source
    cache=data.prepare(spec,workers=1,job="synthetic")
    assert cache["bytes"]>0 and cache["shards"][0]["logical_roles"]==["train","validation"]
    assert not cache["shards"][0]["final_test_returned"]
    before={p:p.stat().st_mtime_ns for p in Path(spec["cache"]).rglob("*.npy")}
    assert data.prepare(spec,workers=1)==cache
    assert before=={p:p.stat().st_mtime_ns for p in before}
    for stage in c.STAGES:
        for role in ("train","validation"):
            pop=data.load(spec,cache,stage,role)
            assert len(pop.ids)==12 and np.bincount(pop.labels,minlength=6).tolist()==[2]*6
            assert all(np.isfinite(t.numpy()).all() for g in pop.batch(np.arange(12),torch.device("cpu")) for t in g)
    train=data.load(spec,cache,"M0HLT","train")
    val=data.load(spec,cache,"M0HLT","validation")
    assert not np.intersect1d(train.ids,val.ids).size
    # Both HLT-only fits consume exactly the same view and identity order.
    student=data.load(spec,cache,"DE000","train")
    assert np.array_equal(train.ids,student.ids)
    for key in train.arrays:
        np.testing.assert_array_equal(train.arrays[key],student.arrays[key])
    with pytest.raises(PermissionError):
        data.load(spec,cache,"M0HLT","final_test")
    path=next(Path(spec["cache"]).rglob("values0.npy"))
    path.write_bytes(path.read_bytes()+b"corrupt")
    with pytest.raises(ValueError,match="corrupt"):
        data.prepare(spec,workers=1)


def test_membership_and_raw_corruption_block_preparation(packed_source):
    spec,_=packed_source
    source=Path(spec["raw"])/"native.root"
    source.write_bytes(source.read_bytes()+b"corrupt")
    with pytest.raises(ValueError,match="ROOT payload"):
        data.prepare(spec,workers=1)
    assert not (Path(spec["root"])/"population.json").exists()


def test_identity_stable_across_chunks_and_filename_relocation():
    full=data.identity_keys("a"*64,np.arange(30))
    parts=np.r_[data.identity_keys("a"*64,np.arange(8)),data.identity_keys("a"*64,np.arange(8,30))]
    np.testing.assert_array_equal(full,parts)
    assert not np.array_equal(full,data.identity_keys("b"*64,np.arange(30)))
