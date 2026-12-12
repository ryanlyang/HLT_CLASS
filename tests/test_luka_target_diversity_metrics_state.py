import copy
import random
import numpy as np
import pytest
import torch
from torch import nn

from hlt_classification.luka_target_diversity_600k_hydra import metrics,readouts
from hlt_classification.luka_target_diversity_600k_hydra.runtime_state import rng_state,restore_rng,preserve


def test_metrics_ties_censoring_fixed_bins_and_recovery():
    y=np.repeat(np.arange(6,dtype=np.int64),20)
    p=np.full((len(y),6),1/6,np.float32)
    m=metrics.evaluate(y,p,pt=np.full(len(y),650.))
    assert m["primary"]["macro_ovr_auc"]==pytest.approx(.5)
    assert all(r["rejection"]==1 for r in m["R50"].values())
    assert len(m["pt_bins"])==10
    assert m["pt_bins"]["800_1000"]["summary"]["status"]=="missing_class"
    perfect=np.eye(6,dtype=np.float32)[y]
    censored=metrics.evaluate(y,perfect)
    assert all(r["status"]=="censored" and r["rejection"] is None for r in censored["R50"].values())
    assert metrics.recovery(.7,.8,.9)["percent"]==pytest.approx(-100)
    assert metrics.recovery(.9,.8,.8)["percent"] is None
    assert metrics.recovery(None,.8,.9)["percent"] is None
    assert metrics.selection_key(m,2)<metrics.selection_key(m,3)
    with pytest.raises(ValueError): metrics.evaluate(y,p.astype(np.float64))


def test_rng_and_buffers_probe_restoration():
    net=nn.Sequential(nn.BatchNorm1d(4),nn.Dropout(.7),nn.Linear(4,2))
    buffers=copy.deepcopy(dict(net.named_buffers()))
    torch.manual_seed(2); np.random.seed(2); random.seed(2)
    initial=rng_state()
    with preserve(net):
        net.train(); net(torch.ones(8,4)); np.random.random(); random.random()
    a=(torch.rand(3),np.random.random(3),random.random())
    restore_rng(initial)
    b=(torch.rand(3),np.random.random(3),random.random())
    torch.testing.assert_close(a[0],b[0],rtol=0,atol=0)
    np.testing.assert_array_equal(a[1],b[1]); assert a[2]==b[2]
    for name,value in net.named_buffers(): torch.testing.assert_close(value,buffers[name],rtol=0,atol=0)


def test_ema_actual_draw_half_life_native_only_and_exact_restore():
    net=nn.Module(); net.mod=nn.Linear(2,2); net.aux=nn.Linear(2,2)
    ema=readouts.Averages()
    ema.update(net,1799936,128)
    assert not ema.values
    ema.update(net,1800000,64)
    first=ema.snapshot()
    assert first["started_draws"]==1800000 and all(k.startswith("mod.") for k in first["values"])
    with torch.no_grad():
        for p in net.parameters(): p.add_(1)
    ema.update(net,1800128,128)
    decay=2**(-128/300000)
    for name,value in ema.values.items():
        torch.testing.assert_close(value,first["values"][name]+(1-decay),rtol=1e-6,atol=1e-7)
    restored=readouts.Averages(); restored.restore(ema.snapshot(),"cpu")
    with torch.no_grad():
        for p in net.parameters(): p.add_(1)
    restored.update(net,1800256,128); ema.update(net,1800256,128)
    for name in ema.values: torch.testing.assert_close(restored.values[name],ema.values[name],rtol=0,atol=0)
