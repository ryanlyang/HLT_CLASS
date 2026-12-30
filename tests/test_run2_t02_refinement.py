"""Frozen-target refinement, numerical parity, restart and execution contracts."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hlt_classification.run2_t02 import contracts as old, training as donor, models
from hlt_classification.run2_campaign import training as native, ema
from hlt_classification.run3_pilot import objectives, reporting as metrics
from hlt_classification.run2_t02_refinement import contracts as c, inputs, training, oscar, reporting

CPU=torch.device('cpu')


def test_closed_registry_original_unchanged_and_exact_clock():
    assert c.WEIGHTS==(30,40,75,100,125,150,200) and old.WEIGHTS==(1,5,10,20,50)
    small=old.recipe('mini');small['epochs']=3
    assert c.recipe('full')==old.recipe('full') and c.recipe('mini')==small
    for task in c.FITS:
        peak=c.peak(task)
        assert c.coefficient(peak,1,20)==pytest.approx(peak/60)
        assert c.coefficient(peak,60,20)==peak==c.coefficient(peak,400,20)
    for task in ('W1','W15','W20','W25','W35','T02','W50','W-1'):
        with pytest.raises(ValueError):c.peak(task)
    for args in ((np.nan,1,1),(-1,1,1),(1,0,1),(1,1,0),(True,1,1)):
        with pytest.raises(ValueError):c.coefficient(*args)
    with pytest.raises(ValueError):c.recipe('test')


def test_subset_identity_and_full_scale_repeated_target_lookup():
    y=np.repeat(np.arange(6,dtype=np.int64),2000)
    full=inputs.Role('train',np.array([f'train-{i}'.encode() for i in range(len(y))],'S64'),y)
    recipe=c.recipe('mini');a,ix=inputs.subset(full,recipe);b,jx=inputs.subset(full,recipe)
    assert np.array_equal(ix,jx) and np.array_equal(a.ids,b.ids)
    assert np.bincount(a.labels).tolist()==recipe['quotas']['train'] and (np.diff(ix)>0).all()
    targets=np.arange(len(y)*128,dtype=np.float32).reshape(-1,128)+500
    bundle=inputs.Bundle(None,None,dict(targets=targets),ix,{},None)
    repeated=np.array([0,2,0,7,2])
    result=bundle.target(repeated,CPU).numpy()
    assert np.array_equal(result,targets[ix[repeated]]) and result.mean()>500
    with pytest.raises(PermissionError):inputs.subset(inputs.Role('final_test',full.ids,y),recipe)


def test_role_maps_detect_overlap_and_identity_payload_corruption(tmp_path,monkeypatch):
    original=dict(cache=str(tmp_path/'cache'),recipe=dict(quotas=dict(train=[2]*6,validation=[2]*6)))
    tc=dict(roles={})
    for role in ('train','validation'):
        arrays=dict(identities=np.array([f'{role}-{i}'.encode() for i in range(12)],'S64'),labels=np.repeat(np.arange(6),2))
        directory=Path(original['cache'])/'trees'/role
        directory.mkdir(parents=True)
        refs={}
        for key,a in arrays.items():
            path=directory/(key+'.npy');np.save(path,a);refs[key]=c.ref(path)
        tc['roles'][role]=dict(files=refs)
    r=dict(mode='full',quotas=original['recipe']['quotas'])
    maps,roles,ix=inputs.row_maps(original,tc,r,'reuse')
    assert maps['roles']['train']['rows']==12 and np.array_equal(ix['train'],np.arange(12))
    with pytest.raises(PermissionError):inputs.identities(original,tc,'final_test')
    path=Path(original['cache'])/'trees/train/identities.npy'
    with path.open('r+b') as stream:stream.seek(-1,2);stream.write(b'X')
    with pytest.raises(ValueError):inputs.identities(original,tc,'train')
    shared=inputs.Role('train',np.array([b'a']*12,'S64'),np.repeat(np.arange(6),2))
    monkeypatch.setattr(inputs,'identities',lambda *args:inputs.Role(args[-1],shared.ids,shared.labels))
    with pytest.raises(ValueError,match='overlap'):inputs.row_maps(original,tc,r,'reuse')


@pytest.fixture
def queue(tmp_path,monkeypatch):
    monkeypatch.setattr(oscar.oldsite,'_site',lambda :None)
    monkeypatch.setattr(oscar,'validate',lambda *a,**k:None)
    monkeypatch.setattr(oscar.oldsite.site,'BASE',tmp_path)
    monkeypatch.setattr(oscar.oldsite.site,'SCRATCH',tmp_path)
    monkeypatch.setattr(oscar.shutil,'disk_usage',lambda _:SimpleNamespace(free=1000*2**30))
    spec=c.record('SPEC',{},root=str(tmp_path/'root'),mode='full',source=dict(project=str(tmp_path/'source')),
        qualification=dict(fit_hours={t:26 for t in c.FITS}),resources=dict(required_home_gib=4,required_scratch_gib=1))
    calls=[]
    def scheduler(args):
        calls.append(args);return 'estimate only' if '--test-only' in args else str(1000+len(calls))
    monkeypatch.setattr(oscar.oldsite.site,'_run',scheduler)
    return spec,calls


def test_review_requests_only_seven_whole_jobs_plus_report_and_exact_authorization(queue,monkeypatch):
    spec,calls=queue
    assert tuple(oscar.dependencies(spec))==(*c.FITS,'report')
    assert oscar.dependencies(spec)['W30']==[]
    plan=oscar.review(spec,10,1)
    assert len(calls)==8 and all('--test-only' in cmd for cmd in calls)
    assert not any('scancel' in cmd or 'T02' in cmd or 'prepare' in cmd for cmd in calls)
    for task,cmd in plan['commands'].items():
        assert ('--gres=gpu:l40s:1' in cmd)==(task!='report')
        if task!='report':assert '--time=26:00:00' in cmd and '--exclude=gpu3003,gpu3105' in cmd
    for token,review in ((None,plan['content_hash']),(oscar.AUTH_MINI,plan['content_hash']),(oscar.AUTH_FULL,'0'*64)):
        with pytest.raises(PermissionError):oscar.review(spec,10,1,execute=review,authorization=token)
    ledger=oscar.review(spec,10,1,execute=plan['content_hash'],authorization=oscar.AUTH_FULL)
    assert len(calls)==16 and set(ledger['jobs'])==set(oscar.dependencies(spec))
    for task,job in ledger['jobs'].items():oscar.accepted(spec,task,1,job)
    with pytest.raises(ValueError):oscar.accepted(spec,'W30',1,'wrong-job')
    with pytest.raises(FileExistsError):oscar.review(spec,10,1)
    def live(*a,**k):raise ValueError('previous refinement job live')
    monkeypatch.setattr(oscar,'terminal',live)
    with pytest.raises(ValueError,match='live'):oscar.review(spec,10,1,attempt=2)
    assert len(calls)==16


def test_mini_is_separate_stop_restart_and_full_requires_new_qualification(tmp_path,monkeypatch):
    assert tuple(oscar.dependencies(dict(mode='mini')))==('capacity','W30_stop',*c.FITS,'report')
    assert oscar.dependencies(dict(mode='mini'))['W30']==['W30_stop']
    assert oscar.dependencies(dict(mode='mini'))['W30_stop']==['capacity']
    monkeypatch.setattr(oscar,'source',lambda _:dict(commit='a'*40))
    monkeypatch.setattr(oscar.oldsite.site,'environment',lambda :{})
    original=dict(environment={},content_hash='original')
    reuse=c.record('REUSE',{},resources=dict(epoch_checkpoint_bytes=1000,hlt_bytes=1000))
    monkeypatch.setattr(inputs,'authenticate',lambda *a,**k:(original,{},None,None,None,{},reuse))
    monkeypatch.setattr(inputs,'row_maps',lambda *a:({},None,None))
    with pytest.raises(ValueError,match='genuine new miniature'):oscar.register('a'*40,'full','r1','original')


@pytest.mark.parametrize('node',('gpu3003','gpu3105'))
def test_excluded_worker_never_reads_large_inputs(tmp_path,monkeypatch,node):
    c.publish(tmp_path/'campaign_spec.json','SPEC',{},mode='mini')
    monkeypatch.setattr(oscar.oldsite,'_site',lambda :None)
    monkeypatch.setenv('SLURM_JOB_NAME','r2t02h_W30');monkeypatch.setenv('SLURM_JOB_NODELIST',node)
    monkeypatch.setattr(oscar,'validate',lambda *a,**k:pytest.fail('Read input on failed GPU'))
    with pytest.raises(ValueError,match='Unexpected'):oscar.worker(tmp_path,'W30',1)


def test_qualification_requires_genuine_all_weight_restart_evidence(tmp_path,monkeypatch):
    monkeypatch.setattr(oscar.oldsite.site,'BASE',tmp_path)
    source=dict(commit='a'*40,project='p');environment={}
    root=oscar.locations(source['commit'],'mini','r1')
    reuse=c.record('REUSE',dict(original='original'),root='original-root',original_qualification='original-q',
        resources=dict(hlt_bytes=1_000_000))
    maps=c.record('ROLE_MAPS',dict(reuse=reuse['content_hash']))
    mini=c.record('SPEC',dict(original='original',reuse=reuse['content_hash']),root=str(root),run='r1',mode='mini',
        source=source,environment=environment,reuse=reuse,parent_root='original-root',role_maps=maps,
        recipe=c.recipe('mini'),policy=c.policy(),final_test_accessed=False)
    c.write_immutable_json(root/'campaign_spec.json',mini)
    fits={t:dict(content_hash=t,job=dict(id=str(i+2),attempt=1),device=dict(type='cuda',name='NVIDIA L40S'),
        gpu_reserved_bytes=3*2**30,restored_epoch=1 if t=='W30' else 0,train_seconds=1,
        checkpoint_seconds=1,validation_seconds=1,replay_seconds=1) for i,t in enumerate(c.FITS)}
    cap=dict(content_hash='cap',job=dict(id='capacity',attempt=1),gpu_reserved_bytes=5*2**30,synthetic_bank_rows=6144)
    monkeypatch.setattr(oscar.capacity,'completed',lambda _:cap)
    c.publish(root/'miniature.json','MINIATURE',dict(spec=mini['content_hash']),capacity='cap',fits={t:t for t in c.FITS},job=dict(id='report',attempt=1))
    c.publish(root/'W30/epoch_01.json','EPOCH',{},job=dict(id='stop',attempt=1))
    monkeypatch.setattr(inputs,'authenticate',lambda *a,**k:({},None,None,None,None,None,reuse))
    monkeypatch.setattr(inputs,'row_maps',lambda *a:(maps,None,None))
    monkeypatch.setattr(training,'completed',lambda s,t:fits[t])
    checked=[];monkeypatch.setattr(oscar,'successful',lambda s,t,j,*args:checked.append((t,j)))
    q=oscar.qualification(root,source,environment,reuse)
    assert set(t for t,j in checked)=={'capacity','report','W30_stop',*c.FITS}
    assert set(q['fit_hours'])==set(c.FITS) and set(q['fit_hours'].values())=={26} and q['quality_gate'] is False
    full=c.recipe('full');small=c.recipe('mini');factor=20/3
    tr=full['draws_per_epoch']/small['draws_per_epoch'];vr=sum(full['quotas']['validation'])/sum(small['quotas']['validation'])
    assert q['projected_seconds']['W30']==pytest.approx(1.3*((tr+1)*factor+vr*factor+vr)+1800)
    fits['W30']['restored_epoch']=0
    with pytest.raises(ValueError,match='restart'):oscar.qualification(root,source,environment,reuse)
    fits['W30']['restored_epoch']=1;fits['W40']['device']['type']='cpu'
    with pytest.raises(ValueError,match='genuine L40S'):oscar.qualification(root,source,environment,reuse)
    fits['W40']['device']['type']='cuda';fits['W40']['train_seconds']=100_000
    with pytest.raises(ValueError,match='exceeds 48h'):oscar.qualification(root,source,environment,reuse)


def test_historical_receipts_keep_original_and_recovery_bindings_and_pending(tmp_path,monkeypatch):
    from hlt_classification.run2_t02 import oscar as original_site, recovery
    root=tmp_path/'old';rr=tmp_path/'recovery'
    original=dict(root=str(root),content_hash='original')
    rs=old.record('ECC_RECOVERY_SPEC',dict(original='original'),root=str(rr),parent_root=str(root))
    c.write_immutable_json(rr/'recovery_spec.json',rs)
    fits={t:dict(content_hash=t,job=dict(id=str(i+10),attempt=1)) for i,t in enumerate(('W1','W5'))}
    for task,fit in fits.items():
        c.write_immutable_json(root/task/'training_report.json',fit)
        journal=root if task=='W1' else rr
        if task=='W1':
            old.publish(journal/'submit_1/ledger.json','LEDGER',dict(spec='original'),jobs={task:fit['job']['id']})
            old.publish(journal/'submit_1/W1.complete.json','COMPLETION',dict(spec='original'),task=task,job=fit['job'],result=task)
        else:
            recovery.publish(journal/'submit_1/ledger.json','LEDGER',dict(spec=rs['content_hash']),jobs={task:fit['job']['id']})
            recovery.publish(journal/'submit_1/W5.complete.json','COMPLETION',dict(spec=rs['content_hash'],original='original'),task=task,job=fit['job'],result=task)
    monkeypatch.setattr(donor,'completed',lambda s,k,t,b:fits[t])
    monkeypatch.setattr(original_site,'accepted',lambda *a:None)
    monkeypatch.setattr(recovery,'policy',lambda *a:None);monkeypatch.setattr(recovery,'accepted',lambda *a:None)
    seen,pending=reporting.historical(dict(prior_recovery=str(rr)),original,None,None)
    assert seen==fits and pending==['W10','W20','W50']
    fits['W5']['job']['id']='999'
    with pytest.raises(ValueError,match='job binding'):reporting.historical(dict(prior_recovery=str(rr)),original,None,None)


def tiny_bundle():
    from test_run2_campaign_training import tiny_population
    r=c.recipe('mini');r.update(batch=8,draws_per_epoch=48,quotas=dict(train=[8]*6,validation=[2]*6))
    r['contrastive'].update(broad=6,same=2,pool=15,hard=2,ranks=[2,8])
    train=tiny_population('train','hlt');val=tiny_population('validation','hlt');rng=np.random.default_rng(72)
    base={name:(torch.from_numpy(rng.normal(size=(48,128)).astype(np.float32)),
                torch.from_numpy(rng.normal(size=(48,6)).astype(np.float32))) for name in ('OFFLINE','CONCAT','DE050')}
    graph=dict(targets=rng.normal(7,3,size=(100,128)).astype(np.float32));ix=np.arange(48)[::-1].copy()
    matching=objectives.OfflineMatching(train,base['OFFLINE'][0],r['contrastive'])
    return r,inputs.Bundle(train,val,graph,ix,base,matching)


def test_installed_weaver_epoch_matches_original_w1_exactly():
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    r,bundle=tiny_bundle();native._seed(r['seed']);a=models.student();native._seed(r['seed']);b=models.student()
    avg_a=ema.Average(a.native);avg_b=ema.Average(b.native)
    options=dict(lr=r['peak_lr'],betas=tuple(r['betas']),eps=r['eps'],weight_decay=r['weight_decay'])
    oa=torch.optim.AdamW(a.parameters(),**options);ob=torch.optim.AdamW(b.parameters(),**options)
    before=donor.epoch(a,oa,'W1',bundle.train,bundle.base_banks,bundle.matching,
        dict(targets=bundle.graph['targets'][bundle.graph_index]),r,1,CPU,avg_a)
    after=training.epoch(b,ob,'W30',bundle,r,1,CPU,avg_b,peak_weight=1)
    assert before==after
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    assert all(torch.equal(v,avg_b.model.state_dict()[k]) for k,v in avg_a.model.state_dict().items())
    assert all(torch.equal(v,native._trim(b)[k]) for k,v in native._trim(a).items())


def test_installed_weaver_all_new_weights_exports_and_restart_exact(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    r,bundle=tiny_bundle();monkeypatch.setattr(inputs,'load',lambda *a:(bundle,{}))
    def spec(root):return c.record('SPEC',{},root=str(root),mode='mini',recipe=r,reuse=dict(content_hash='full-bank'),role_maps=dict(content_hash='roles'))
    s=spec(tmp_path/'resumed')
    assert training.fit(s,'W30',CPU,dict(id='1',attempt=1),stop_after=1) is None
    for task in c.FITS:
        f=training.fit(s,task,CPU,dict(id='2',attempt=1));assert training.completed(s,task)==f
        assert f['restored_epoch']==(1 if task=='W30' else 0)
        assert training.history(s,task)[0][-1]['last_graph_coefficient']==c.peak(task)
        for mode in ('raw','ema'):
            suffix='_ema' if mode=='ema' else ''
            state=c.load_state(Path(s['root'])/task,f[mode]['checkpoint'],'selected'+suffix+'.pt')
            assert not any('graph_projection' in k or 'heads' in k for k in state['state'])
            assert f[mode]['replay_exact'] and state['peak_weight']==c.peak(task)
    other=spec(tmp_path/'uninterrupted');training.fit(other,'W30',CPU,dict(id='3',attempt=1))
    a=c.read(Path(s['root'])/'W30/epoch_03.json','EPOCH');b=c.read(Path(other['root'])/'W30/epoch_03.json','EPOCH')
    assert a['losses']==b['losses'] and a['raw']==b['raw'] and a['ema']==b['ema'] and a['sampling']==b['sampling']
    aa=training.checkpoint(Path(s['root'])/'W30',a);bb=training.checkpoint(Path(other['root'])/'W30',b)
    assert all(torch.equal(v,bb['net'][k]) for k,v in aa['net'].items())
    assert all(torch.equal(v,bb['ema']['tensors'][k]) for k,v in aa['ema']['tensors'].items())


def test_report_recomputes_paired_raw_ema_and_keeps_poor_new_rows(tmp_path,monkeypatch):
    y=np.repeat(np.arange(6,dtype=np.int64),12);ids=np.array([f'v-{i}'.encode() for i in range(len(y))],'S64')
    role=inputs.Role('validation',ids,y);rng=np.random.default_rng(17)
    root=tmp_path/'refinement';parent=tmp_path/'parent';base={};new={}
    def fit(folder,quality):
        result={}
        for mode in ('raw','ema'):
            z=rng.normal(size=(len(y),6)).astype(np.float32);z[np.arange(len(y)),y]+=quality
            suffix='_ema' if mode=='ema' else ''
            ref=c.save_arrays(folder/('validation'+suffix+'.npz'),dict(identities=ids,labels=y,logits=z))
            result[mode]=dict(epoch=3,validation=metrics.metrics(y,z),predictions=ref)
        return result
    for n,q in (('M0HLT',1),('OFFLINE',3),('DE000',2)):
        f=fit(parent/n,q);base[n]=dict(f['raw'],ema=f['ema'])
    for n in c.FITS:new[n]=dict(fit(root/n,-1),content_hash=n)
    reuse=dict(content_hash='reuse');maps=dict(content_hash='maps')
    spec=c.record('SPEC',{},root=str(root),mode='full',recipe={},parent_root='original',reuse=reuse,role_maps=maps)
    monkeypatch.setattr(training,'completed',lambda s,t:new[t]);monkeypatch.setattr(reporting,'completion',lambda *a:None)
    monkeypatch.setattr(inputs,'authenticate',lambda *a,**k:({},None,None,dict(root=str(parent)),None,base,reuse))
    monkeypatch.setattr(inputs,'row_maps',lambda *a:(maps,dict(validation=role),None))
    monkeypatch.setattr(reporting,'historical',lambda *a:({},['W50']))
    report=reporting.run(spec,dict(id='report',attempt=1))
    assert report['historical_pending']==['W50'] and report['quality_gate'] is False
    assert set(report['readouts']['raw'])=={'M0HLT','OFFLINE','DE000',*c.FITS}
    for mode in ('raw','ema'):
        rows=report['readouts'][mode]
        assert rows['OFFLINE']['recovery_pct']['macro_ovr_auc']==pytest.approx(100)
        assert rows['W30']['recovery_pct']['macro_ovr_auc']<0
        expected=base['M0HLT']['validation'] if mode=='raw' else base['M0HLT']['ema']['validation']
        assert rows['M0HLT']['metrics']==expected
    text=(root/'results.txt').read_text();assert 'Historical results not published' in text and 'W40' in text
    corrupted=inputs.Role('validation',ids[::-1],y)
    with pytest.raises(ValueError,match='identities'):reporting.measured(parent/'M0HLT',base['M0HLT'],'raw',corrupted)
