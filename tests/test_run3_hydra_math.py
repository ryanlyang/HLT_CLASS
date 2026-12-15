"""Independent numerical controls for the Run 3 screen."""
from copy import deepcopy
import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from test_run3_hydra_cycle import fixture,index,store,CPU
from hlt_classification.run3_hydra import (
    registry as r, views, targets, statistics, sets, graphs, metrics, losses,
    parallel,native,students,banks,restart,training,qualification,
)
from hlt_classification.run3_pilot import reporting, objectives


@pytest.mark.parametrize('size',range(1,6))
def test_assignment(size):
    torch.set_num_threads(1)
    width = list(sets.layout('V'))[-1][1].stop
    n = list(sets.layout('V'))[-1][2].stop
    generator = torch.Generator().manual_seed(size)
    for count in range(size+1):
        p = torch.randn(1,size,width,generator=generator,requires_grad=True)
        y = torch.zeros((1,size,n))
        y[0,:,:5] = torch.randn(size,5,generator=generator)
        mask = torch.arange(size).view(1,-1)<count
        y[~mask] = float('nan')
        observed,_ = sets.set_rows('V',p,y,mask)
        candidates = {}
        with torch.no_grad():
            for js in itertools.permutations(range(size),count):
                positive = torch.zeros(size,dtype=torch.bool)
                positive[list(js)] = True
                a = p[0,:,0]
                groups = [v.mean() for v in [F.softplus(-a[positive]),F.softplus(a[~positive])] if len(v)]
                loss = sum(groups)/len(groups)
                if count:
                    p4,fields = sets.field_cost('V',p[0,list(js)],y[0,:count],pair=False)
                    loss += .5*(p4+fields).mean()
                candidates[js] = loss.item()
        assert observed.item()==pytest.approx(min(candidates.values()),abs=2e-6)
        order,_,_ = sets.assignment('V',p,y,mask)
        observed.sum().backward()
        assert torch.isfinite(p.grad).all() and (p.grad[:,:,1:][order<0]==0).all()
        y[:,:count] = y[:,:count].flip(1)
        assert sets.set_rows('V',p,y,mask)[0].item()==pytest.approx(observed.item())
    if size>1:
        mask[0,0] = False
        with pytest.raises(ValueError,match='packed'):
            sets.set_rows('V',p,y,mask)


def test_charged_cap_before_or_after_boundary():
    a = fixture(1)
    a['cpfcandlt_pt_nopuppi'] = [np.r_[np.ones(90),300]]
    a['n_cpfcands'][0] = 90
    assert np.array_equal(views.order(a,True)[0],np.arange(90))
    assert np.array_equal(views.order(a)[0],np.r_[90,np.arange(89)])
    a = fixture(1)
    common = views.common(a)
    # isLostTrack deliberately disagrees with indexing. Row 2 is still appended.
    join = views.corrections(a,'frozen')
    assert join['join'][0,:3].tolist()==[-1,0,1]
    assert join['ordinary'][0,:3].tolist()==[False,True,True]
    a['cpfcandlt_btagSip3dSig'][0][1] = 1000
    assert np.array_equal(views.common(a)[0].features,common[0].features)
    assert not views.corrections(a,'context')
    assert abs(views.wrap(2*math.pi-.001)+.001)<1.e-12


def test_raw_measurement_masks_and_signed_values():
    a = fixture(2)
    for k in a:
        if k.startswith('sv_'):
            a[k] = [np.r_[x,0.] for x in a[k]]
            a[k][1] = np.array([])
    a['sv_d3dsig'][0] = np.array([24.,13.,2.])
    a['n_sv'] = np.array([3,0])
    data = targets.summaries(a,'sv_summary')
    assert np.allclose(np.expm1(data['values'][0,1:5]),[3,2,2,1])
    assert data['valid'][1].tolist()==[True]*6+[False]*6
    assert np.allclose(statistics.signed_log(np.array([-42.,0.,42.])),[-np.log(43),0,np.log(43)])
    y = targets.summaries(a,'histograms')
    assert y['values'][0,10:20].sum()==pytest.approx(1)
    d = sets.build(a,views.pilot.scouting(a),'S.displaced')
    assert d['F_mask'].sum()==2
    # Masked values cannot affect the fitted moments.
    v = np.array([3.,4.,np.nan])
    stats = statistics.coordinate(v,np.array([True,True,False]))
    assert stats['mean']==3.5 and v.tolist()==[-1.,1.,0.]
    scores = torch.randn(1,3,3,requires_grad=True)
    zero = targets.local_rows(scores,dict(values=torch.rand_like(scores),valid=torch.zeros(1,3,dtype=torch.bool)),
                              torch.full((1,3),-1))
    zero.backward()
    assert not scores.grad.any()


def test_graph_structure():
    x = np.array([[4.,0.,0.,4.],[1.,1.,0.,2.],[4.,0.,0.,4.]])
    features,edges,root = graphs.cluster(x)
    assert features.shape==(2,5) and np.array_equal(root,x.sum(0))
    assert 3 in edges[-1] and np.isfinite(features).all()
    for perm in itertools.permutations(x):
        assert np.array_equal(graphs.cluster(perm)[0],features)
    assert graphs.cluster(x[:1])[0].shape==(0,5)
    with pytest.raises(ValueError):
        graphs.cluster([[3.,0.,0.,1.]])
    pos = torch.zeros(2,18,2)
    mask = torch.ones(2,18,dtype=torch.bool)
    mask[1,1:] = False
    pos[0,0,1],pos[0,17,1] = math.pi-.01,-math.pi+.01
    i,j,d = graphs.neighbors(pos,mask,True)
    assert 17 in j[i==0] and 18 not in j[i<18]
    assert d.tolist()==[16]*18+[1] and j[i==18].tolist()==[18]
    v = torch.zeros((3,6),requires_grad=True)
    # Only signal 2 occurs, giving one nonempty pair.
    assert losses.pair_bce(v,torch.tensor([2,2,2])).item()==pytest.approx(math.log(2)/5)


def test_tied_bootstrap_and_unstable_gap():
    y = np.tile(np.arange(6),9)
    z = np.random.default_rng(30).integers(-1,2,(len(y),6)).astype(np.float32)
    w = metrics.multiplicities(y,range(8))
    got = metrics.Scorer(y,z).score(w)
    for j,row in enumerate(w):
        ix = np.repeat(np.arange(len(y)),row)
        expected = metrics.measures(reporting.metrics(y[ix],z[ix]))
        for k,v in expected.items():
            if v is None:
                assert np.isnan(got[k][j])
            else:
                assert got[k][j]==pytest.approx(v,abs=1.e-10)
    assert metrics.compare(6,3,4,1)['recovery']==300
    assert metrics.compare(0,3,4,1)['recovery']==-300
    assert metrics.compare(1,1,1,0)['recovery'] is None
    h = np.ones(100)
    off = h*2
    off[:6] = 0
    interval = metrics.uncertainty(h*3,h,off,h,metrics.compare(3,1,2,1))
    assert interval['recovery']['bounds'] is None and interval['recovery']['valid']==94


def test_negative_sampler_repeated_anchor_and_ranks():
    labels = np.repeat(np.arange(6),1024)
    a = index('train',len(labels))
    a.labels = labels
    bank = objectives.OfflineMatching(a,torch.ones(len(labels),128),r.recipe()['contrastive'])
    result = bank.candidates(np.array([33,33,2030]),np.random.default_rng(8)).numpy()
    assert result.shape==(3,1025)
    assert not np.array_equal(result[0],result[1])
    for row in result:
        assert len(np.unique(row))==len(row)
        assert (labels[row[1:257]]==labels[row[0]]).all()
        assert (labels[row[-256:]]!=labels[row[0]]).all()
    assert training.pilot.lr(r.recipe(),9376,4688)==.0003
    assert training.pilot.lr(r.recipe(),70320,4688)==.000015


def test_core_and_extra_objective_weights():
    cfg = r.recipe()
    b = 6
    y = torch.arange(b)
    ix = np.arange(b)
    bank = {k:(torch.zeros(b,128),torch.zeros(b,6)) for k in r.CORE}
    class Matching:
        def loss(self,*args):
            return torch.tensor(5.)
    o = dict(logits=torch.zeros(b,6),E=None,base={k:torch.ones(b,128) for k in bank},
             kd={k:torch.ones(b,6) for k in bank},query=torch.ones(b,128))
    for key,spec in r.FITS.items():
        if not spec.student:
            continue
        o['extras'] = {k:torch.full((b,),.5) for k,w in spec.terms}
        total,terms = losses.objective(spec,o,y,ix,bank,Matching(),None,cfg,1.5)
        assert total.item()==pytest.approx(math.log(6)+5+.75+.25*float(sum(w for k,w in spec.terms)))
        assert terms['contrastive']==.75


@pytest.mark.parametrize('key',['M0HLT','OFFLINE','CONCAT'])
def test_native_tap_installed_weaver_and_restart(key):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    model = students.build_fit(r.FITS[key]).selected
    other = deepcopy(model)
    data = store(r.FITS[key],index('train',8),small=False)
    groups = data.batch(np.arange(8),'cpu')['groups']
    for i in range(1,8):
        restart.seed(90+i)
        if i==6:
            other = native.restore(students.build_fit(r.FITS[key]).selected,native.snapshot(other))
        def inputs():
            return [(x.clone().requires_grad_(),v,m,slot) for x,v,m,slot in groups]
        x = inputs()
        model.zero_grad(set_to_none=True)
        h = model.encode(*(g[:3] for g in x))
        a = model.classifier(h)
        a.square().sum().backward()
        state = restart.capture()
        restart.seed(90+i)
        y = inputs()
        other.zero_grad(set_to_none=True)
        b,h2,_,_,pos = native.forward_native(other,y)
        b.square().sum().backward()
        qualification.equal(state,restart.capture())
        qualification.equal((a,h),(b,h2))
        qualification.equal(native.snapshot(model),native.snapshot(other))
        for u,v in zip(model.parameters(),other.parameters(),strict=True):
            qualification.equal(u.grad,v.grad)
        for (u,*_),(v,*_),j in zip(x,y,pos,strict=True):
            assert torch.equal(u.grad,v.grad)
            assert (j>=-1).all()


def test_context_with_selected_common_and_trailing_padding():
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    spec = r.FITS['CONTEXT']
    net = students.build_fit(r.FITS['COMMON']).selected
    for trimmer in net.trim:
        trimmer._counter.fill_(5)
    common = native.snapshot(net)
    batch = store(spec,index('train',8),small=False).batch(np.arange(8),'cpu')
    assert batch['groups'][0][2].shape[-1]==90 and not batch['side']
    teacher = students.build_fit(spec,common).train()
    out = teacher(**batch)
    out['logits'].sum().backward()
    qualification.equal(common,native.snapshot(teacher.net.common))
    # Trimming the same padded batch in advance must yield identical evidence.
    trimmed = [tuple(x[...,:size] for x in group)
               for group,size in zip(batch['groups'],(2,1),strict=True)]
    alt = teacher(groups=trimmed,side={},target={})
    torch.testing.assert_close(out['E'],alt['E'],atol=1.e-6,rtol=1.e-5)


def test_correction_and_query_controls():
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    common = native.snapshot(students.build_fit(r.FITS['COMMON']).selected)
    for k in ('FROZEN','MULTI','CONTEXT','JOINT','Q07'):
        batch = store(r.FITS[k],index('train',8)).batch(np.arange(8),'cpu')
        teacher = students.build_fit(r.FITS[k],common).train()
        z = teacher(**batch)
        z['logits'].sum().backward()
        if k=='Q07':
            for j,head in enumerate(teacher.net.output):
                assert torch.equal(head(z['q'+str(j)]),z['logits'][:,j:j+1])
                assert teacher.net.queries.grad[j].norm()>0
        elif k=='JOINT':
            assert teacher.net.common.classifier.weight.grad is not None
        else:
            assert not teacher.net.common.training
            qualification.equal(common,native.snapshot(teacher.net.common))
            out = teacher.eval()(**batch)
            delta = F.linear(out['D'],teacher.net.common.classifier.weight)
            torch.testing.assert_close(out['logits']-out['audit_z0'],delta,atol=1e-6,rtol=1.e-5)
            assert not teacher.net.correct(torch.zeros(1,128),torch.zeros(1,teacher.net.w.in_features))[1].any()


def test_parallel_host_storage_and_corruption(monkeypatch):
    parallel.transport_test(CPU)
    a = torch.arange(40.).view(8,5).T[:,1::2]
    b = parallel.unpack(parallel.pack(a))
    assert a.stride()==b.stride() and torch.equal(a,b)
    monkeypatch.setattr(parallel,'transfer',lambda t,d:t+1)
    with pytest.raises(ValueError,match='transfer'):
        parallel.transport_test(CPU)


def test_diagnostic_reference():
    from hlt_classification.run3_hydra import diagnostics
    a = fixture()
    scouting = views.pilot.scouting(a)
    for k in (*r.LOCAL,*r.SUMMARY,*sets.SETS):
        if k in sets.SETS:
            data = sets.build(a,scouting,k)
            stats = sets.normalize(k,data)
        else:
            data = targets.summaries(a,k) if k in r.SUMMARY else targets.spatial(a,scouting,k)
            stats = targets.normalize(k,data)
        before = banks.signature(data)
        info = diagnostics.reference(k,data,stats)
        assert banks.signature(data)==before
        assert np.isfinite(info['loss']) and info['loss']>=0
        for kind,entry in info.get('sets',{}).items():
            y = torch.from_numpy(data[kind])
            mask = torch.from_numpy(data[kind+'_mask'])
            values = torch.tensor(entry['fields']).expand(*y.shape[:2],-1)
            logits = torch.tensor(entry['logits']).expand(*y.shape[:2])
            p = torch.cat((logits.unsqueeze(-1),values),2)
            expected,_ = sets.set_rows(kind,p,y,mask)
            assert expected.mean().item()==pytest.approx(entry['loss'],abs=1.e-6)


def test_reference_tree():
    trees = pytest.importorskip('hlt_classification.luka_target_diversity_600k_hydra.trees')
    rng = np.random.default_rng(48)
    for n in (1,2,3,4,12,16):
        x = rng.integers(-3,4,size=(n,4)).astype(float)
        x[:,3] = np.linalg.norm(x[:,:3],axis=1)+1
        if n>2:
            x[0] = x[1]
        f,edges,root = graphs.cluster(x)
        ref = trees.reference_cluster(x)
        assert np.array_equal(edges,ref.children)
        np.testing.assert_allclose(f,ref.features,rtol=1.e-10,atol=1.e-10)
        np.testing.assert_allclose(root,ref.p4[-1])
