import numpy as np
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import technical_population as t,contracts as c


def test_technical_subset_replays_all_cells_minimum_capacity_and_support_witnesses():
    n=6*20*64
    labels=np.repeat(np.arange(6),20*64)
    pt=np.tile(np.repeat(650.+100*np.arange(20),64),6)
    ids=np.zeros((n,32),np.uint8); ids[:,:8]=np.arange(n,dtype="<u8").view(np.uint8).reshape(n,8)
    meta=dict(identities=ids,labels=labels,pt=pt)
    audit=dict(maximum_indices=[1,7000,31])
    # Small local fixture uses the same selector; real-data builder fixes 6000/class.
    selected=t.choose(meta,"train",audit,per_class=512)
    np.testing.assert_array_equal(selected,t.choose(meta,"train",audit,per_class=512))
    assert set(audit["maximum_indices"])<=set(selected)
    assert np.all(np.bincount(labels[selected],minlength=6)==512)
    cells=labels[selected]*20+np.searchsorted(c.EDGES,pt[selected],side="right")-1
    assert set(cells)==set(range(120))
    with pytest.raises(ValueError): t.choose(meta,"train",audit,per_class=6000)
    with pytest.raises(PermissionError): t.choose(meta,"test",audit)
