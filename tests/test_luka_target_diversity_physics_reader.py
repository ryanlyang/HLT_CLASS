from types import SimpleNamespace
import hashlib
from pathlib import Path
import awkward as ak
import numpy as np
import pytest
import uproot

from hlt_classification.data.cache_contracts import sha256_file
from hlt_classification.luka_fullsim.particles import physical as legacy_physical,FIELDS
from hlt_classification.luka_fullstat.cache import conventions
from hlt_classification.luka_new_fullstat_hydra.population import identity
from hlt_classification.cms_proxy_ladder.views import build_view,match_particles
from hlt_classification.luka_u100_multiview.views import union as legacy_union
from hlt_classification.luka_target_diversity_600k_hydra import physics,inputs,reader


def raw(n=3):
    x=np.zeros((n,16),np.float64)
    x[:,0]=np.arange(1,n+1)*2; x[:,1]=.2; x[:,3]=np.sqrt((x[:,:3]**2).sum(-1)+.1)
    x[:,4]=1; x[:,5]=1; x[:,10:14]=[.1,.2,.03,.04]
    return x


def test_physical_and_frontend_byte_parity_hybrid_union():
    cfg=conventions("a"*64)
    h,o=raw(3),raw(4); o[:,:4]*=1.1
    new_h,new_o=physics.physical(h,cfg,"hlt"),physics.physical(o,cfg,"offline")
    old_h,old_o=legacy_physical(h,cfg,"hlt"),legacy_physical(o,cfg,"offline")
    for name in ("p4","charge","category","tracking","valid"):
        np.testing.assert_array_equal(getattr(new_h,name),getattr(old_h,name))
    mapping=match_particles(old_h,old_o)
    new_hybrid=physics.hybrid(new_h,new_o,mapping)
    old_hybrid=build_view(identity="a"*64,proxy=old_h,offline=old_o,coordinate="U100",mapping=mapping)
    for a,b in ((new_h,old_h),(new_hybrid,old_hybrid),(physics.union(new_h,new_o),legacy_union(old_h,old_o))):
        for k,x in inputs.frontend([a]).items():
            np.testing.assert_array_equal(x.numpy(),inputs.frontend([b])[k].numpy())


def test_zero_pt_constituents_retained_by_physical_frontend_and_restricted_models():
    x=raw(3); x[0,:4]=[0,0,0,0]
    p=physics.physical(x,conventions("a"*64),"offline")
    assert len(p)==3 and p.pt[0]==0
    batch=inputs.frontend([p])
    assert batch["mask"].sum()==3
    assert np.isfinite(batch["features"].numpy()).all()
    assert set(inputs.teacher_batch([p],"T10"))=={"mask","efn_angles","efn_weights"}
    assert set(inputs.teacher_batch([p],"T11"))=={"mask","vectors","lorentz_scalars"}


def test_production_reader_real_root_role_spans_and_reduced_rows(tmp_path):
    arrays={field:[] for field in FIELDS}
    for entry in range(6):
        x=raw(2)
        if entry in (1,2,3,4): x[:]=np.nan  # selected-out or sealed: must never form physical particles
        for col,field in enumerate(FIELDS): arrays[field].append(x[:,col])
    path=tmp_path/"input.root"
    payload={"hlt_jet_nparticles":np.full(6,2,np.int32)}
    payload.update({"hlt_part_"+k:ak.Array(v) for k,v in arrays.items()})
    with uproot.recreate(path) as f:
        f.mktree("tree",{"hlt_jet_nparticles":"int32",**{"hlt_part_"+field:"var * float64" for field in FIELDS}})
        f["tree"].extend(payload)
    record=dict(path="input.root",tree_key="tree",entries=6,sha256=sha256_file(path))
    # Identity kernel requires source identity fields, independently of local bytes.
    from hlt_classification.luka_new_fullstat_hydra.population import identity as row_id
    record.update(source_path="/synthetic/input.root",source_sha256=record["sha256"])
    # Reuse the real source-record shape accepted by the identity kernel.
    ids=np.array([np.frombuffer(bytes.fromhex(row_id(record,i)),np.uint8) for i in (0,5)])
    codes=np.array([0,0,2,1,255,0],np.uint8); keep=np.array([1,0,0,0,0,1],bool)
    pop=SimpleNamespace(dataset=str(tmp_path),manifest=dict(conventions=conventions("a"*64)),
        arrays=lambda role:dict(identities=ids,labels=np.array([0,1],np.int64)),
        selections=lambda:iter([(0,record,dict(hlt_jet_nparticles=np.full(6,2)),codes,keep)]))
    values=list(reader.selected(pop,"train",sides=("hlt",)))
    assert [rid for rid,_,_ in values]==[bytes(x) for x in ids]
    assert [y for _,y,_ in values]==[0,1]
    assert all(len(x["hlt"])==2 for _,_,x in values)
    with pytest.raises(PermissionError): list(reader.selected(pop,"final_test",sides=("hlt",)))
    with pytest.raises(PermissionError): list(reader.selected(pop,"train",sides=("truth",)))
