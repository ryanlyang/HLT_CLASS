import hashlib
import numpy as np
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import banks as b, contracts as c
from hlt_classification.luka_target_diversity_600k_hydra.normalization import Moments, normalize


def rows(n):
    ids=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(n)])
    return ids,np.arange(n,dtype=np.int64)%6


def test_streaming_moments_constant_and_uneven_batches():
    x=np.random.default_rng(7).normal(size=(269,4)).astype(np.float32); x[:,0]=17
    moments=Moments(4)
    for value in (x[:128],x[128:256],x[256:]): moments.update(value)
    mean,scale,floored=moments.finish()
    np.testing.assert_allclose(mean,x.astype(np.float64).mean(0),atol=1e-15)
    np.testing.assert_allclose(scale,np.maximum(x.astype(np.float64).std(0),.001),atol=1e-15)
    assert floored.tolist()==[True,False,False,False]
    assert np.all(normalize(x,mean,scale)[:,0]==0)


def test_bank_roundtrip_alias_witness_corruption_and_no_overwrite(tmp_path):
    n=8211; ids,y=rows(n)
    raw=np.random.default_rng(8).normal(size=(n,128)).astype(np.float32)
    parents={k:hashlib.sha256(k.encode()).hexdigest() for k in ("source","population","checkpoint","selection","architecture","inputs")}
    folder=tmp_path/"bank"
    v=b.build(folder,bank="O",identities=ids,labels=y,parents=parents,export=lambda lo,hi:{"global":raw[lo:hi]},technical=True)
    bank=b.Bank(folder,bank="T12",identities=ids,labels=y,parents=parents,technical=True)
    assert len(v["shards"])==2 and len(v["witnesses"])==16
    ix=np.array([8210,0,8191,8192,0],np.int64)
    np.testing.assert_allclose(bank.gather(ix)["global"],normalize(raw,*MomentsHelper(raw))[ix],atol=1e-6)
    assert not list((folder/"staging").glob("*.npy"))
    with pytest.raises(ValueError): b.Bank(folder,bank="Q01",identities=ids,labels=y,parents=parents,technical=True)
    with pytest.raises(ValueError): b.Bank(folder,bank="O",identities=ids[::-1],labels=y,parents=parents,technical=True)
    with pytest.raises(FileExistsError): b.build(folder,bank="O",identities=ids,labels=y,parents=parents,export=None,technical=True)
    payload=folder/v["shards"][0]["slots"]["global"]["path"]
    with payload.open("r+b") as handle: handle.seek(-1,2); handle.write(b"X")
    with pytest.raises(ValueError): b.Bank(folder,bank="O",identities=ids,labels=y,parents=parents,technical=True)


def MomentsHelper(x):
    m=Moments(x.shape[1]); m.update(x)
    mean,scale,_=m.finish()
    return mean,scale


def test_wrong_scope_or_nonreproducing_export_never_publishes(tmp_path):
    ids,y=rows(256)
    parents={k:"a"*64 for k in ("source","population","checkpoint","selection","architecture","inputs")}
    rng=np.random.default_rng(1)
    with pytest.raises(ValueError,match="reproduction"):
        b.build(tmp_path/"bad",bank="O",identities=ids,labels=y,parents=parents,
                export=lambda lo,hi:{"global":rng.normal(size=(hi-lo,128)).astype(np.float32)},technical=True)
    assert not (tmp_path/"bad/bank.json").exists()
    with pytest.raises(ValueError): b.build(tmp_path/"science",bank="O",identities=ids,labels=y,parents=parents,export=None)
