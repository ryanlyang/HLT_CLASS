import itertools
import math
import numpy as np
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import trees as t


def massless(pt, y, phi):
    return [pt*math.cos(phi), pt*math.sin(phi), pt*math.sinh(y), pt*math.cosh(y)]


def test_hand_two_leaf_split_and_primary():
    p4=np.array([massless(10, 0, 0), massless(5, .2, 0)])
    tree=t.cluster(p4)
    np.testing.assert_allclose(tree.p4[-1],p4.sum(0),rtol=0,atol=0)
    np.testing.assert_allclose(tree.features[0,:3],[math.log(1),math.log(.2),math.log(1/3)],atol=1e-14)
    assert tree.features[0,4] == pytest.approx(.5)
    assert tree.primary.tolist() == [True]
    assert tree.edges.shape == (0,2)


def test_full_support_zero_pt_duplicates_and_permutations():
    x=np.array([massless(10,0,0),massless(5,.1,0),massless(3,1,2),[0,0,0,0]])
    authority=t.reference_cluster(x)
    for order in itertools.permutations(range(4)):
        for method in (t.cluster,t.reference_cluster):
            tree=method(x[list(order)])
            assert len(tree.leaves)==4 and len(tree.features)==3
            for field in ("leaves","p4","children","parents","features","primary"):
                np.testing.assert_array_equal(getattr(tree,field),getattr(authority,field))
    duplicate=t.cluster(np.repeat(x[:1],4,axis=0))
    assert len(duplicate.features)==3 and np.isfinite(duplicate.features).all()
    assert duplicate.p4[-1,0]==40


def test_reference_random_wrap_ties_and_single_leaf():
    rng=np.random.default_rng(4)
    for n in (1,2,3,8,19):
        x=np.array([massless(float(rng.uniform(0,10)),float(rng.normal()),float(rng.uniform(-math.pi,math.pi))) for _ in range(n)])
        fast,slow=t.cluster(x),t.reference_cluster(x)
        np.testing.assert_array_equal(fast.children,slow.children)
        np.testing.assert_array_equal(fast.features,slow.features)
        np.testing.assert_allclose(fast.p4[-1],x.sum(0),atol=1e-12)
        rel,dist=t.relations(fast)
        np.testing.assert_array_equal(dist,dist.T)
        assert np.all(np.diag(rel)==0)
    x=np.array([massless(2,0,math.pi-.01),massless(1,0,-math.pi+.01)])
    assert math.exp(t.cluster(x).features[0,1])==pytest.approx(.02)
    assert t.cluster(x[:1]).features.shape==(0,5)


def test_physical_failures_and_roundoff():
    for bad in ([],[[1,0,0,0]],[[0,0,0,-1]],[[0,0,float("nan"),1]]):
        with pytest.raises(ValueError): t.cluster(bad)
    assert t.mass2(np.array([1.,0,0,1.-1e-8]))==0
