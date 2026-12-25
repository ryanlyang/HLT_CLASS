"""Scientific parity, connected supervision, immutable joins and launch gates."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest
import torch

from hlt_classification.run2_t02 import contracts as c, data, models, banks, training, oscar
from hlt_classification.run2_campaign import contracts as base, training as old, ema, sampling
from hlt_classification.run3_hydra import graphs
from hlt_classification.run3_pilot import objectives, reporting

CPU=torch.device('cpu')


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def raw(n=3):
    pt=np.r_[np.arange(1,95),np.arange(1,65)].astype(float)
    pz=pt*.2;py=pt*.1;energy=np.sqrt(pt**2+py**2+pz**2)+.1
    return {'part_'+k:ak.Array([v.tolist()]*n) for k,v in dict(px=pt,py=py,pz=pz,energy=energy,
        charge=np.r_[np.ones(94),np.zeros(64)]).items()}


def test_pf_only_caps_sort_and_forbidden_fields():
    a=raw();g=data.leaves(a)
    assert [int(x.mask[0].sum()) for x in g]==[90,60]
    assert g[0].vectors[0,0].tolist()==list(range(94,4,-1))
    assert g[1].vectors[0,0].tolist()==list(range(64,4,-1))
    before=graphs.trees(g)
    # Arbitrarily large lost tracks must not displace ordinary PF leaves.
    a.update(losttrack_px=ak.Array([[1e6]]*3),sv_pt=ak.Array([[1e9]]*3),
             jet_label=np.array([0,1,2]),hlt_part_px=ak.Array([[float('nan')]]*3))
    after=graphs.trees(data.leaves(a))
    assert all(np.array_equal(before[k],after[k]) for k in before)
    a['part_energy']=ak.Array([[float('nan')]*158]*3)
    with pytest.raises(ValueError,match='Invalid ordinary'):data.leaves(a)


def test_ca_port_moments_and_empty_tree():
    a=raw(1);actual=graphs.trees(data.leaves(a));assert actual['counts'].tolist()==[149]
    x=actual['nodes'][0]
    stats=data.merge([data.moments(x[:30]),data.moments(x[30:])],5)
    assert np.allclose(stats['mean'],x.mean(0),rtol=0,atol=1e-12)
    assert np.allclose(stats['scale'],x.std(0).clip(.001),rtol=1e-12,atol=1e-12)
    donor={k:v.copy() for k,v in actual.items()};m=graphs.normalize(donor,'train',None)
    assert np.allclose(data.standardize(actual['nodes'],stats),donor['nodes'],atol=1e-6)
    a={k:v[:,:1] for k,v in a.items()};one=graphs.trees(data.leaves(a))
    one.update(identities=np.array([b'one'],'S64'),labels=np.array([0],np.int64))
    one['nodes']=one['nodes'].astype(np.float32);data.validate_tree(one,1)
    out=models.teacher()(None,data.Trees('train',one).batch(np.array([0]),CPU))
    assert out['E'].shape==(1,128) and torch.isfinite(out['logits']).all()
    out['logits'].sum().backward()


def test_frozen_stats_floor_and_hash_publication(tmp_path):
    x=np.ones((21,128),np.float32);x[:,0]=np.arange(21)
    stat=data.merge([data.moments(x[:8]),data.moments(x[8:])],128)
    assert stat['scale'][1]==.001
    z=data.standardize(x,stat)
    assert np.allclose(z.mean(0),0,atol=1e-7)
    p=tmp_path/'array.npy'
    with data.mapped_output(p,x.shape,x.dtype) as dest:dest[:]=x
    ref=c.ref(p);assert np.array_equal(np.load(c.verified(tmp_path,ref,'array.npy')),x)
    with data.mapped_output(p,x.shape,x.dtype) as dest:dest[:]=x
    with pytest.raises(ValueError,match='Conflicting'):
        with data.mapped_output(p,x.shape,x.dtype) as dest:dest[:]=x+1
    with pytest.raises(ValueError):c.verified(tmp_path,{**ref,'sha256':'0'*64},'array.npy')
    assert data.bank_indices(np.array([b'b',b'a']),np.array([b'a',b'b'])).tolist()==[1,0]
    with pytest.raises(ValueError,match='Missing'):data.bank_indices(np.array([b'a']),np.array([b'x']))
    with pytest.raises(ValueError,match='Duplicate'):data.bank_indices(np.array([b'a',b'a']),np.array([b'a']))


def test_closed_recipe_loss_clock_and_no_donor_mutation():
    for mode in ('mini','full'):
        assert c.recipe(mode)==base.recipe(mode)
    r=c.recipe('full');assert c.steps(r)==35214
    assert c.coefficient('W50',1,35214)==pytest.approx(50/105642)
    assert c.coefficient('W50',105642,35214)==50
    assert c.coefficient('W1',704280,35214)==1
    with pytest.raises(ValueError):c.coefficient('W2',1,2)
    with pytest.raises(ValueError):c.coefficient('W5',0,2)
    assert tuple(base.STAGES)==('M0HLT','OFFLINE','CONCAT','DE050','DE000')


def test_real_root_cut_shard_seal_and_resume(tmp_path,monkeypatch):
    import uproot
    n=68;labels=np.r_[np.repeat(np.arange(6),8),np.repeat(np.arange(6),2),np.zeros(8)].astype(np.int64)
    a=raw(n)
    # Keep this I/O test small while retaining both PF groups and a merge.
    for k in a:a[k]=a[k][:,[0,1,94]]
    a['part_px']=ak.Array([([float('nan')]*3 if i>=60 else ak.to_list(a['part_px'][i])) for i in range(n)])
    a.update(jet_label=labels,hlt_matched=np.ones(n,bool))
    root=tmp_path/'raw';root.mkdir();p=root/'source.root'
    with uproot.recreate(p) as f:f.mktree('tree',a)
    ref=dict(path='source.root',sha256=c.sha256_file(p),bytes=p.stat().st_size,rows=n,tree='tree')
    members=dict(jet_label=labels,labels=labels,roles=np.r_[np.zeros(48),np.ones(12),np.full(8,2)].astype(np.uint8))
    monkeypatch.setattr(data.old,'membership_arrays',lambda *a:members)
    parent=dict(raw=str(root),foundation='unused')
    r=c.recipe('mini');r['quotas']=dict(train=[8]*6,validation=[2]*6)
    spec=c.record('SPEC',{},cache=str(tmp_path/'cache'),recipe=r)
    chosen=dict(train=np.arange(48),validation=np.arange(48,60))
    args=(spec,parent,ref,0,n,chosen)
    shard=data._shard(args)
    assert data._shard(args)==shard
    assert sum(row['rows'] for row in shard['roles'].values())==60
    m=dict(files=[ref]);monkeypatch.setattr(data,'selection',lambda *a:(m,{}))
    c.publish(Path(spec['cache'])/'tree_sources/0.json','TREE_SOURCE',dict(spec=spec['content_hash'],source=ref['sha256']),
        shards=[shard],seconds=1.)
    cache=data.seal(spec,parent,dict(id='1',attempt=1));assert data.cache(spec)==cache
    train=data.load(spec,cache,'train');val=data.load(spec,cache,'validation')
    assert len(train.ids)==48 and len(val.ids)==12
    assert len(np.intersect1d(train.ids,val.ids))==0
    assert np.array_equal(train.ids,data.old.identity_keys(ref['sha256'],np.arange(48)))
    bad=(spec,parent,ref,0,n,dict(train=np.arange(60,68)))
    # Use a new cache so reuse cannot mask an invalid requested role.
    badspec=c.record('SPEC',{},cache=str(tmp_path/'badcache'),recipe=r)
    with pytest.raises(PermissionError,match='sealed'):data._shard((badspec,*bad[1:]))
    nodes=Path(spec['cache'])/'trees/train/nodes.npy'
    with nodes.open('r+b') as f:f.seek(-1,2);f.write(b'\xff')
    with pytest.raises(ValueError,match='corrupt'):data.cache(spec)


def test_original_init_and_same_embedding_gradient():
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    from hlt_classification.run3_pilot.model import PilotFit
    old._seed(12345);baseline=PilotFit('DE000');random_state=torch.random.get_rng_state()
    old._seed(12345);net=models.student()
    assert torch.equal(torch.random.get_rng_state(),random_state)
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in baseline.state_dict().items())
    assert sum(p.numel() for p in net.graph_projection.parameters())==33024
    h=torch.randn(4,128,requires_grad=True);out=(None,h,None,None,None);target=torch.randn_like(h)
    term,rawloss=models.graph_term(net,out,target,5)
    assert term.item()==pytest.approx(5*rawloss.item())
    term.backward();assert h.grad is not None and torch.isfinite(h.grad).all() and h.grad.abs().sum()>0
    assert all(p.grad is not None for p in net.graph_projection.parameters())
    assert not any('graph_projection' in k for k in net.native.state_dict())


def test_commands_are_single_model_jobs_and_fail_closed(tmp_path,monkeypatch):
    spec=dict(mode='full',sources=2,root='/oscar/home/rlyang/case',
        source=dict(project='/oscar/home/rlyang/source'),qualification=dict(resources=dict(fit_hours={t:48 for t in (*c.FITS,'bank')})))
    graph=oscar.dependencies(spec)
    assert graph['seal']==['prepare_00','prepare_01'] and graph['T02']==['seal']
    assert all(not re in k for k in graph for re in ('_e05','_e10','_e15'))
    for task,cmd in oscar.commands(spec).items():
        r=oscar.resources(spec,task)
        assert ('--gres=gpu:l40s:1' in cmd)==r['gpu']
        if r['gpu']:assert '--exclude=gpu3105' in cmd and '--time=48:00:00' in cmd
        bound=oscar._command(cmd,['123'],2)
        assert bound.index('--dependency=afterok:123')<bound.index('/oscar/home/rlyang/source/'+oscar.WORKER)
        assert bound[-1]=='2'
    # Qualification is required before a full SPEC can even be registered.
    monkeypatch.setattr(oscar,'source',lambda _:dict(project=str(tmp_path)))
    monkeypatch.setattr(oscar.site,'environment',lambda :{})
    monkeypatch.setattr(oscar.parents,'authenticate',lambda *a:({'content_hash':'p'},{'content_hash':'q'},{},{}))
    with pytest.raises(ValueError,match='requires benchmark'):oscar.register('a'*40,'full','r1','parent')
    # A stale source cannot enter a worker, even with a plausible path.
    with pytest.raises(ValueError):oscar.validate(dict(source=dict(commit='a'*40),mode='full',run='r1',root='x',cache='x'))


def test_dry_review_exact_authorization_and_live_recovery_guard(tmp_path,monkeypatch):
    monkeypatch.setattr(oscar,'_site',lambda :None)
    monkeypatch.setattr(oscar,'validate',lambda *a,**k:None)
    monkeypatch.setattr(oscar.site,'BASE',tmp_path)
    monkeypatch.setattr(oscar.site,'SCRATCH',tmp_path)
    resource=dict(required_home_gib=1,required_scratch_gib=1,fit_hours={t:4 for t in (*c.FITS,'bank')})
    spec=c.record('SPEC',{},mode='full',sources=2,root=str(tmp_path/'root'),
        source=dict(project=str(tmp_path/'source')),qualification=dict(resources=resource))
    calls=[]
    def scheduler(args):
        calls.append(args)
        return 'estimated only' if '--test-only' in args else str(1000+len(calls))
    monkeypatch.setattr(oscar.site,'_run',scheduler)
    plan=oscar.review(spec,10,10)
    assert len(calls)==len(oscar.dependencies(spec)) and all('--test-only' in row for row in calls)
    for token,review in ((None,plan['content_hash']),(oscar.TECHNICAL,plan['content_hash']),(oscar.AUTHORIZE,'0'*64)):
        with pytest.raises(PermissionError):oscar.review(spec,10,10,execute=review,authorization=token)
    before=len(calls)
    ledger=oscar.review(spec,10,10,execute=plan['content_hash'],authorization=oscar.AUTHORIZE)
    assert len(calls)==2*before and set(ledger['jobs'])==set(oscar.dependencies(spec))
    for task,job in ledger['jobs'].items():assert oscar.accepted(spec,task,1,job)['job']==job
    with pytest.raises(FileExistsError):oscar.review(spec,10,10,execute=plan['content_hash'],authorization=oscar.AUTHORIZE)
    def live(*a,**k):raise ValueError('live previous campaign job')
    monkeypatch.setattr(oscar,'terminal',live)
    count=len(calls)
    with pytest.raises(ValueError,match='live'):oscar.review(spec,10,10,attempt=2)
    assert len(calls)==count


def tiny_tree(role):
    n=48 if role=='train' else 12;rng=np.random.default_rng(351)
    nodes=rng.normal(size=(n,149,5)).astype(np.float32)
    children=np.full((n,149,2),-1,np.int16);counts=np.tile(np.array([0,1,2,3],np.int64),n//4)
    for i,k in enumerate(counts):
        for j in range(1,k):children[i,j,0]=j-1
    return data.Trees(role,dict(nodes=nodes,children=children,counts=counts,
        identities=np.array([f'{role}-{i}'.encode() for i in range(n)],'S64'),labels=np.repeat(np.arange(6,dtype=np.int64),n//6)))


def test_production_teacher_bank_five_students_and_restart(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    from test_run2_campaign_training import tiny_population
    r=c.recipe('mini');r.update(batch=8,draws_per_epoch=48,quotas=dict(train=[8]*6,validation=[2]*6))
    r['contrastive'].update(broad=6,same=2,pool=15,hard=2,ranks=[2,8])
    spec=c.record('SPEC',{},root=str(tmp_path/'root'),cache=str(tmp_path/'scratch'),mode='mini',
        recipe=r,parent_evidence=dict(content_hash='parent'))
    cache=c.record('TREE_CACHE',dict(spec=spec['content_hash']))
    tree={role:tiny_tree(role) for role in ('train','validation')}
    monkeypatch.setattr(data,'load',lambda s,k,role:tree[role])
    monkeypatch.setattr(data,'hlt',lambda p,k,role,t:tiny_population(role,'hlt'))
    reference=reporting.metrics(np.repeat(np.arange(6),2),np.zeros((12,6),np.float32))
    fits={n:dict(validation=reference,ema=dict(validation=reference)) for n in ('M0HLT','OFFLINE')}
    def base_banks(p,f,train,device):
        rng=np.random.default_rng(72);result={}
        for name in ('OFFLINE','CONCAT','DE050'):
            x=rng.normal(size=(len(train.ids),128)).astype(np.float32);y=rng.normal(size=(len(train.ids),6)).astype(np.float32)
            result[name]=(torch.from_numpy(x),torch.from_numpy(y))
        return result
    monkeypatch.setattr(banks,'base_banks',base_banks)
    assert training.fit(spec,cache,{}, {},fits,'T02',CPU,dict(id='1',attempt=1),stop_after=1) is None
    teacher=training.fit(spec,cache,{}, {},fits,'T02',CPU,dict(id='2',attempt=1))
    assert teacher['restored_epoch']==1
    bank=training.export_bank(spec,cache,CPU)
    saved,a=banks.read(spec,cache,teacher,tree['train']);assert saved==bank
    assert a['targets'].shape==(48,128) and np.allclose(a['targets'].mean(0),0,atol=1e-6)
    # Every weight runs actual production loss, optimizer, EMA and stripped export.
    for task in c.FITS[1:]:
        if task=='W1':training.fit(spec,cache,{}, {},fits,task,CPU,dict(id='3',attempt=1),stop_after=1)
        fit=training.fit(spec,cache,{}, {},fits,task,CPU,dict(id='4',attempt=1))
        assert training.completed(spec,cache,task,bank)==fit
        for readout in ('raw','ema'):
            suffix='_ema' if readout=='ema' else ''
            state=c.load_state(Path(spec['root'])/task,fit[readout]['checkpoint'],'selected'+suffix+'.pt')
            assert not any('graph_projection' in key or 'embedding_heads' in key or 'logit_heads' in key for key in state['state'])
            assert fit[readout]['replay_exact']
        row=c.read(Path(spec['root'])/task/'epoch_01.json','EPOCH')
        assert row['gradient']['projection_norm']>0
        assert row['losses']['total']==pytest.approx(sum(v for k,v in row['losses'].items() if k not in ('total','graph_raw')),rel=1e-6)
    # An uninterrupted W1 must exactly reproduce the resumed optimization path.
    again=c.record('SPEC',{},root=str(tmp_path/'again'),cache=str(tmp_path/'scratch2'),mode='mini',
        recipe=r,parent_evidence=dict(content_hash='parent'))
    cache2=c.record('TREE_CACHE',dict(spec=again['content_hash']))
    teacher2=training.fit(again,cache2,{}, {},fits,'T02',CPU,dict(id='5',attempt=1))
    training.export_bank(again,cache2,CPU)
    other=training.fit(again,cache2,{}, {},fits,'W1',CPU,dict(id='6',attempt=1))
    first=c.read(Path(spec['root'])/'W1/epoch_02.json','EPOCH');second=c.read(tmp_path/'again/W1/epoch_02.json','EPOCH')
    assert first['raw']==second['raw'] and first['ema']==second['ema'] and first['losses']==second['losses']
    sa=training.checkpoint(Path(spec['root'])/'W1',first);sb=training.checkpoint(tmp_path/'again/W1',second)
    assert all(torch.equal(v,sb['net'][k]) for k,v in sa['net'].items())
    assert all(torch.equal(v,sb['ema']['tensors'][k]) for k,v in sa['ema']['tensors'].items())
    assert first['sampling']==second['sampling']
