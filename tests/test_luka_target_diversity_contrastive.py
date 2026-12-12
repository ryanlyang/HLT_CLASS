import hashlib
import numpy as np
import pytest
import torch
from hlt_classification.luka_target_diversity_600k_hydra.contrastive import Sampler,keys_from_targets,loss


def make(n=5400,zero=False,device="cpu"):
    y=np.arange(n,dtype=np.int64)%6
    ids=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(n)])
    x=np.zeros((n,128),np.float32) if zero else np.random.default_rng(8).normal(size=(n,128)).astype(np.float32)
    return Sampler(keys_from_targets(x),ids,y,seed=10,device=device)


@pytest.mark.parametrize("zero",[False,True])
def test_full_sampler_independent_reference_ties_repeats_and_stream(zero):
    s=make(zero=zero)
    anchors=np.array([0,1,2,0,67],np.int64)
    accelerated=s.sample(anchors,2)
    reference=s.sample(anchors,2,reference=True)
    np.testing.assert_array_equal(accelerated,reference)
    np.testing.assert_array_equal(accelerated[0],accelerated[3])
    assert accelerated.shape==(5,1025)
    for anchor,row in zip(anchors,accelerated):
        assert row[0]==anchor and len(set(row))==1025
        assert np.all(s.labels[row[1:257]] != s.labels[anchor])
        assert np.all(s.labels[row[257:513]] == s.labels[anchor])
    assert not np.array_equal(accelerated,s.diagnostic_sampler().sample(anchors,2))
    query=torch.randn(5,128,requires_grad=True)
    value=loss(query,s.candidate_keys(accelerated)); value.backward()
    assert torch.isfinite(value) and torch.isfinite(query.grad).all()
    if zero: assert value.item()==pytest.approx(np.log(1025),abs=1e-6)


def test_capacity_and_dense_exclusion_draw_reference():
    with pytest.raises(ValueError,match="820"): make(4902)
    pool=np.arange(100,dtype=np.int64)
    blocked=set(range(60))
    a=Sampler.draw(pool,15,blocked,np.random.default_rng(1))
    b=Sampler.draw(pool,15,blocked,np.random.default_rng(1),reference=True)
    np.testing.assert_array_equal(a,b)
