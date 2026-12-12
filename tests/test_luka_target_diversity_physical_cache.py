import hashlib
import numpy as np
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import physical_cache as cache,inputs
from hlt_classification.luka_target_diversity_600k_hydra.physics import Physical


def particle(n):
    p4=np.zeros((n,4)); p4[:,0]=np.arange(n); p4[:,3]=np.arange(n)+.1
    return Physical(p4,np.zeros(n,np.int8),np.ones(n,np.int8),np.zeros((n,4)),np.zeros((n,4),bool),tuple(map(str,range(n))))


def test_ragged_cache_join_full_support_native_parity_corruption(tmp_path,monkeypatch):
    monkeypatch.setattr(cache,"MAX_PARTICLES",15)
    ps=[particle(n) for n in (1,5,12,3,9)]
    ids=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(len(ps))])
    y=np.arange(len(ps),dtype=np.int64)
    parents=dict(source="a"*64,population="b"*64,conventions="c"*64)
    folder=tmp_path/"input"
    v=cache.build(folder,zip(map(bytes,ids),y,ps),view="D000",role="train",identities=ids,labels=y,parents=parents,technical=True)
    loaded=cache.Cache(folder,view="D000",role="train",identities=ids,labels=y,parents=parents,technical=True)
    assert len(v["shards"])==3 and v["max_support"]==12
    ix=np.array([4,0,3,4],np.int64)
    expected=inputs.frontend([ps[i] for i in ix])
    actual=loaded.batch(ix)
    for name in actual: np.testing.assert_array_equal(actual[name].numpy(),expected[name].numpy())
    for i,p in enumerate(ps): np.testing.assert_array_equal(loaded.particle(i).p4,p.p4)
    with pytest.raises(ValueError): cache.Cache(folder,view="OFFLINE",role="train",identities=ids,labels=y,parents=parents,technical=True)
    with pytest.raises(PermissionError): cache.Cache(folder,view="D000",role="final_test",identities=ids,labels=y,parents=parents,technical=True)
    with pytest.raises(ValueError): cache.Cache(folder,view="D000",role="train",identities=ids[::-1],labels=y,parents=parents,technical=True)
    path=folder/v["shards"][0]["payloads"]["features"]["path"]
    with path.open("r+b") as handle: handle.seek(-1,2); handle.write(b"x")
    with pytest.raises(ValueError): cache.Cache(folder,view="D000",role="train",identities=ids,labels=y,parents=parents,technical=True)


def test_bad_row_order_and_incomplete_cache_never_publish(tmp_path):
    ids=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(2)])
    y=np.array([0,1],np.int64); parents=dict(source="a"*64,population="b"*64,conventions="c"*64)
    with pytest.raises(ValueError):
        cache.build(tmp_path/"bad",[(bytes(ids[1]),0,particle(2))],view="D000",role="train",identities=ids,labels=y,parents=parents,technical=True)
    assert not (tmp_path/"bad/physical_cache.json").exists()
    with pytest.raises(ValueError):
        cache.build(tmp_path/"short",[(bytes(ids[0]),0,particle(2))],view="D000",role="train",identities=ids,labels=y,parents=parents,technical=True)
    assert not (tmp_path/"short/physical_cache.json").exists()
