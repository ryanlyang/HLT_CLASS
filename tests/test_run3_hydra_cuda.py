"""Optional local kernel and autograd exercise. One GPU emulates four serial shards only."""
import os

import numpy as np
import pytest
import torch

from test_run3_hydra_cycle import index,store
from hlt_classification.run3_hydra import (
    contracts, native, parallel, registry, restart, site, students, training,
)
from hlt_classification.run3_pilot import objectives


@pytest.mark.parametrize('kind',['cpu','cuda'])
def test_numerical_probe_repeatable_and_rng_neutral(kind):
    if kind=='cuda' and os.environ.get('R3H_CUDA')!='1':
        pytest.skip('Opt-in single-device CUDA numerical check')
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    from hlt_classification.run3_hydra import qualification
    site.deterministic()
    devices = (torch.device(kind),)*4
    before = restart.capture()
    try:
        one = site.numerical_probe(devices)
        qualification.equal(before,restart.capture())
        restart.seed(72)
        other = restart.capture()
        with torch.no_grad():
            two = site.numerical_probe(devices)
        qualification.equal(other,restart.capture())
        assert one==two
        assert all(row==one['values'][0] for row in one['values'])
    finally:
        restart.reset(before)


@pytest.mark.skipif(os.environ.get('R3H_CUDA')!='1',reason='Opt-in single-device CUDA replay')
@torch.no_grad()
def test_stripped_cuda_replay_identical(tmp_path):
    """Exercise full and tail batches including the unaligned Hydra failures."""
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    assert torch.cuda.is_available() and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    site.deterministic()
    devices = (torch.device('cuda',0),)*4
    data = store(registry.FITS['R00'],index('validation',192),small=False)
    rng = np.random.default_rng(7)
    for k in ('x0','x1'):
        data.arrays[k][:] = rng.normal(size=data.arrays[k].shape)

    def scores(model):
        copies = parallel.inference_copies(model,devices)
        assert copies is not None
        return torch.cat([parallel.forward(model,data,rows,devices,serial=True,copies=copies)['logits']
                          for rows in (np.arange(128),np.arange(128,192))]).cpu().numpy()

    for key in ('R00','R01','R02','R03','R04','R05','R06','R07','R08','R10','R15','M03','M08','M15'):
        fit = students.build_fit(registry.FITS[key]).eval().to(devices[0])
        for trim in fit.selected.trim:
            trim._counter.fill_(5)
        expected = scores(fit)
        ref = restart.save(tmp_path/(key+'.pt'),native.snapshot(fit.selected))
        stripped = students.Deployment(restart.load(tmp_path,ref,key+'.pt')).to(devices[0])
        actual = scores(stripped)
        assert contracts.array_hash('logits',actual)==contracts.array_hash('logits',expected), key


@pytest.mark.skipif(os.environ.get('R3H_CUDA')!='1',reason='Opt-in single-device CUDA kernel check')
def test_local_cuda_layouts():
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    assert torch.cuda.is_available()
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    site.deterministic()
    dev = torch.device('cuda',0)
    cfg = registry.recipe(True)
    rng = np.random.default_rng(321)
    common = native.snapshot(students.build_fit(registry.FITS['COMMON']).selected)
    # Synthetic frozen banks with the actual quota of broad, same and hard negatives.
    idx = index('train',6144)
    def vectors(n):
        return torch.tensor(rng.normal(size=(len(idx.ids),n)),dtype=torch.float32,device=dev)
    learned = {p:(vectors(128),vectors(6)) for p in registry.LADDER}
    sampler = objectives.OfflineMatching(idx,learned['OFFLINE'][0],cfg['contrastive'])
    for key in ('CONCAT','DE050','T02','T06','Q07','MULTI','SCOUT_SV_MATCH','R03','R05',
                'R07_W30','R08_W30','C03','M03','M08','M15'):
        print('Local CUDA',key,flush=True)
        spec = registry.FITS[key]
        data = store(spec,index('train',12),small=False)
        for k,_ in spec.terms:
            if k in registry.WIDTH:
                data.targets[k] = rng.normal(size=(12,registry.WIDTH[k])).astype(np.float32)
        net = students.build_fit(spec,common).train().to(dev)
        opt = training.optimizer(net,cfg)
        base = {p:learned[p] for p in spec.parents if p in learned}
        restart.seed(9)
        result,grad = training.update(net,opt,data,np.arange(12),base,sampler if spec.student else None,
                                     rng,cfg,289,96,(dev,)*4,serial=True,diagnose=key in ('C03','M03'))
        assert result['total'].isfinite()
        if key=='C03':
            assert grad['joint_extra']['encoder']['norm']==0.
        if key=='M03':
            assert grad['joint_extra']['encoder']['norm']>0.
        del net,opt


@pytest.mark.skipif(not (os.environ.get('R3H_CUDA')=='1' and os.environ.get('R3H_BUNDLE')),
                    reason='Requires local GPU and pinned TRAIN bundle')
def test_real_reconstruction_full_and_tail():
    """Exercise measured fields at 30 with production batch shapes and synthetic banks."""
    from pathlib import Path
    from hlt_classification.run3_hydra import population, banks
    from hlt_classification.run3_pilot import sampling
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    assert torch.cuda.is_available() and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    site.deterministic()
    cfg = registry.recipe(True)
    spec = registry.FITS['R08_W30']
    pop = population.register(Path(os.environ['R3H_BUNDLE']),cfg)
    data = population.prepare(pop,spec,'train')
    # The network sees real jets and real target sets. Frozen models are represented by synthetic outputs.
    rng = np.random.default_rng(321)
    dev = torch.device('cuda',0)
    def vectors(n):
        return rng.normal(size=(len(data.ids),n)).astype(np.float32)
    sources = {}
    for k in spec.parents:
        raw,proof = banks.generate(k,data,dict(logits=vectors(6),E=vectors(128)))
        sources[k] = banks.verify(data,raw,proof)
    base = banks.attach(spec,data,sources,dev)
    match = objectives.OfflineMatching(data,base['OFFLINE'][0],cfg['contrastive'])
    order = sampling.order(data,cfg,1)
    model = students.build_fit(spec).train().to(dev)
    opt = training.optimizer(model,cfg)
    restart.seed(12346)
    assert len(data.ids)==8192
    for i,ix in enumerate([order[:128],order[-64:]]):
        stats,_ = training.update(model,opt,data,ix,base,match,rng,registry.recipe(),3*4688+i+1,4688,(dev,)*4,serial=True)
        assert stats['ramp'].item()==1. and stats['weighted_ce'].isfinite()
        assert stats['total'].isfinite() and stats['weighted_extra_S.full']>0
