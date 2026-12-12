import hashlib
from types import SimpleNamespace
import numpy as np
import pytest

from hlt_classification.luka_fullstat.cache import conventions
from hlt_classification.luka_target_diversity_600k_hydra import contracts as c,data,reader,banks,working_cache
from hlt_classification.luka_target_diversity_600k_hydra.physics import Physical


def p(n,offset):
    x=np.zeros((n,4)); x[:,0]=np.arange(n)+1; x[:,1]=offset; x[:,3]=np.sqrt((x[:,:3]**2).sum(-1)+.1)
    return Physical(x,np.zeros(n,np.int8),np.ones(n,np.int8),np.zeros((n,4)),np.zeros((n,4),bool),tuple(map(str,range(n))))


def test_preparation_to_every_input_family_capabilities_reuse_and_sealed_roles(tmp_path,monkeypatch):
    metadata={}
    records={}
    for role,n in (("train",12),("validation",6)):
        ids=np.array([np.frombuffer(hashlib.sha256((role+str(i)).encode()).digest(),np.uint8) for i in range(n)])
        labels=np.arange(n,dtype=np.int64)%6
        metadata[role]=dict(identities=ids,labels=labels,pt=np.arange(n)*100.+650,parent_indices=np.arange(n,dtype=np.int64))
        records[role]=[(bytes(ids[i]),int(labels[i]),dict(hlt=p(2+i%3,.1),offline=p(3+i%4,.2))) for i in range(n)]
    pop=SimpleNamespace(manifest=c.artifact("POPULATION_BINDING",technical=True,conventions=conventions("a"*64)),arrays=metadata.__getitem__)
    calls=[]
    def selected(population,role,*,sides):
        calls.append((role,sides))
        for rid,label,values in records[role]: yield rid,label,{side:values[side] for side in sides}
    monkeypatch.setattr(reader,"selected",selected)
    root=tmp_path/"inputs"
    value=data.prepare(pop,root,source_hash="a"*64,technical=True)
    assert len(calls)==4 and len(value["caches"])==10
    assert data.prepare(pop,root,source_hash="a"*64,technical=True)==value
    retained=tmp_path/"persistent_metadata"
    working_cache.retain_metadata(root,retained,technical=True)
    assert not list(retained.rglob("*.npy"))
    local=working_cache.ensure(retained,tmp_path/"node_local",pop,"B00_s10",source_hash="a"*64,technical=True)
    assert not (local/"OFFLINE").exists()
    rebuilt=data.TaskInputs(local,pop,"B00_s10","validation",source_hash="a"*64,technical=True)
    original=data.TaskInputs(root,pop,"B00_s10","validation",source_hash="a"*64,technical=True)
    for name,value in rebuilt.batch(np.array([0,2],np.int64)).items():
        np.testing.assert_array_equal(value.numpy(),original.batch(np.array([0,2],np.int64))[name].numpy())
    working_cache.ensure(retained,local,pop,"teacher_T02_s10",source_hash="a"*64,technical=True)
    assert (local/"trees/train/tree_cache.json").exists() and not (local/"CONCAT").exists()
    for task in ("B00_s10","teacher_OFFLINE_s10","teacher_U100_s10","teacher_CONCAT_s10","teacher_FUSION_s10","teacher_T02_s10","teacher_T04_s10","teacher_T06_s10","teacher_T10_s10","teacher_T11_s10","teacher_Q03_s10"):
        loaded=data.TaskInputs(root,pop,task,"validation",source_hash="a"*64,technical=True)
        batch=loaded.batch(np.array([0,2],np.int64))
        if task=="B00_s10": assert set(loaded.caches)=={"D000"} and set(batch)=={"features","vectors","mask"}
        if task=="teacher_FUSION_s10": assert set(batch)=={"features","vectors","mask","context_features","context_vectors","context_mask"}
        if task=="teacher_T10_s10": assert set(batch)=={"mask","efn_weights","efn_angles"}
        if task=="teacher_T11_s10": assert set(batch)=={"mask","vectors","lorentz_scalars"}
        if task=="teacher_T02_s10": assert batch["graph_full"]["counts"]==[2,4]
    with pytest.raises(PermissionError): data.TaskInputs(root,pop,"B00_s10","final_test",source_hash="a"*64,technical=True)
    with pytest.raises(ValueError): loaded.batch(np.array([.5]))
    # A student must not open an unused OFFLINE validation payload.
    path=next((root/"OFFLINE/validation/shards").glob("*_features.npy"))
    with path.open("r+b") as f: f.seek(-1,2); f.write(b"x")
    data.TaskInputs(root,pop,"B00_s10","validation",source_hash="a"*64,technical=True)
    with pytest.raises(ValueError): data.TaskInputs(root,pop,"teacher_OFFLINE_s10","validation",source_hash="a"*64,technical=True)


def test_offline_raw_logits_bank_and_typed_alias(tmp_path):
    n=270
    ids=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(n)])
    labels=np.arange(n,dtype=np.int64)%6
    raw=np.random.default_rng(1).normal(size=(n,128)).astype(np.float32)
    logits=np.random.default_rng(2).normal(size=(n,6)).astype(np.float32)
    parents={k:"a"*64 for k in ("source","population","checkpoint","selection","architecture","inputs")}
    bankroot=tmp_path/"bank"
    v=banks.build(bankroot,bank="O",identities=ids,labels=labels,parents=parents,
        export=lambda lo,hi:{"global":raw[lo:hi],"__raw_logits__":logits[lo:hi]},technical=True)
    opened=banks.Bank(bankroot,bank="O",identities=ids,labels=labels,parents=parents,technical=True)
    assert v["has_raw_logits"] and v["logit_temperature"]==1
    ix=np.array([269,0,128,0],np.int64)
    np.testing.assert_array_equal(opened.gather_logits(ix),logits[ix])
    alias=banks.alias("O_REPEAT_POOL",v,technical=True)
    assert not alias["duplicate_payload"] and len(alias["supervision_slots"])==6
    assert alias["parents"]["bank"]==v["content_hash"]
    with pytest.raises(ValueError): banks.alias("Q09",v,technical=True)
