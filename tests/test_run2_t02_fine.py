"""Frozen scientific equivalence, exact queue scope and paired fine reports."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hlt_classification.run2_campaign import training as native, ema
from hlt_classification.run2_t02 import models
from hlt_classification.run2_t02_refinement import contracts as prior, training as prior_training
from hlt_classification.run2_t02_fine import contracts as c, inputs, training, qualification as q, oscar, reporting
from hlt_classification.run3_pilot import reporting as metrics
from test_run2_t02_refinement import tiny_bundle
from test_run2_t02_fine_pivot import setup as pivot_setup

CPU=torch.device('cpu')
PROJECT=Path(__file__).resolve().parents[1]


def test_closed_registry_and_numeric_contract_identity():
    assert c.WEIGHTS==(25,35,45) and c.VERSION==1
    assert prior.WEIGHTS==(30,40,75,100,125,150,200) and prior.VERSION==2
    assert c.recipe('full')==prior.recipe('full')
    for mode in ('mini','full'):
        r=c.recipe(mode)
        for w in c.WEIGHTS:
            for update in (1,c.steps(r),3*c.steps(r),20*c.steps(r)):
                assert c.coefficient(w,update,c.steps(r))==prior.coefficient(w,update,c.steps(r))
    for task in ('W30','W40','W125','W200','T02','W25_stop'):
        with pytest.raises(ValueError):c.peak(task)
    for name in ('training.py','inputs.py'):
        assert (PROJECT/'src/hlt_classification/run2_t02_fine'/name).read_bytes()==(PROJECT/'src/hlt_classification/run2_t02_refinement'/name).read_bytes()
    with pytest.raises(ValueError):oscar.locations('a'*40,'mini','r1')


@pytest.fixture
def compatibility(tmp_path,monkeypatch):
    paths=('src/hlt_classification/run2_t02_refinement/training.py',
           'src/hlt_classification/run2_t02_refinement/inputs.py',
           'src/hlt_classification/run2_t02_refinement/contracts.py')
    pinned=tmp_path/'pinned';new=tmp_path/'new'
    for root in (pinned,new):
        for name in paths:
            dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((PROJECT/name).read_bytes())
    for name in ('training.py','inputs.py','contracts.py'):
        dest=new/'src/hlt_classification/run2_t02_fine'/name
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((PROJECT/'src/hlt_classification/run2_t02_fine'/name).read_bytes())
    src=dict(project=str(pinned),refinement_files={name:c.sha256_file(pinned/name) for name in paths})
    monkeypatch.setattr(q.dense_execution,'_checkout',lambda s:pinned)
    return src,new


def test_equivalence_fails_for_changed_math_old_code_and_out_of_envelope(compatibility,monkeypatch):
    src,new=compatibility
    result=q.compatibility(src,new)
    assert result['qualified_maximum']==200 and result['new_weights']==[25,35,45]
    target=new/'src/hlt_classification/run2_t02_fine/training.py';saved=target.read_bytes()
    target.write_bytes(saved+b'\n# changed\n')
    with pytest.raises(ValueError,match='numerical code'):q.compatibility(src,new)
    target.write_bytes(saved)
    target=new/'src/hlt_classification/run2_t02_fine/contracts.py';saved=target.read_bytes()
    target.write_bytes(saved.replace(b'3*steps',b'4*steps'))
    with pytest.raises(ValueError,match='contract code'):q.compatibility(src,new)
    target.write_bytes(saved)
    monkeypatch.setattr(c,'WEIGHTS',(25,35,201))
    with pytest.raises(ValueError,match='envelope'):q.compatibility(src,new)
    monkeypatch.setattr(c,'WEIGHTS',(25,35,45))
    target=new/'src/hlt_classification/run2_t02_refinement/inputs.py';target.write_bytes(b'changed')
    with pytest.raises(ValueError,match='high-weight code'):q.compatibility(src,new)


def test_certificate_requires_same_banks_roles_and_environment(monkeypatch):
    old=dict(content_hash='prior',source={'project':'pinned'},environment={'python':'same'},reuse=prior.record('REUSE',{},bank='bank'),
        role_maps=dict(roles={'train':{'rows':123}}),qualification=dict(content_hash='gpu',fit_hours={'W30':26,'W200':33},
        projected_gpu_bytes=5,projected_host_bytes=12))
    monkeypatch.setattr(q,'original',lambda _:old)
    monkeypatch.setattr(q,'compatibility',lambda *a:{'exact':True})
    monkeypatch.setattr(q,'amendment',lambda _:{'amendment':'amended'})
    calls=[];monkeypatch.setattr(q,'replay',lambda _:calls.append('pinned-GPU-evidence'))
    reuse=c.record('REUSE',{},bank='bank');maps=c.record('ROLE_MAPS',{},roles=old['role_maps']['roles'])
    result=q.proof('old',{'project':'new'},old['environment'],reuse,maps)
    assert calls==['pinned-GPU-evidence'] and result['real_gpu_evidence_reused'] is True
    assert result['new_gpu_run_claimed'] is False and result['fit_hours']=={t:33 for t in c.FITS}
    assert q.proof('old',{'project':'new'},old['environment'],reuse,maps,full_check=False)==result
    assert len(calls)==1
    for env,bank,roles in (({},reuse,maps),(old['environment'],c.record('REUSE',{},bank='other'),maps),
                          (old['environment'],reuse,c.record('ROLE_MAPS',{},roles={}))):
        with pytest.raises(ValueError,match='Runtime/banks/role'):q.proof('old',{'project':'new'},env,bank,roles)


def test_queue_amendment_certificate_requires_exact_journal(pivot_setup):
    spec,ledger,states,calls,run=pivot_setup
    ledger=prior.record('LEDGER',dict(spec=spec['content_hash']),jobs=ledger['jobs'])
    prior.write_immutable_json(Path(spec['root'])/'submit_1/ledger.json',ledger)
    done=q.pivot.amend(spec,ledger,run)
    evidence=q.amendment(spec)
    assert evidence['amendment']==done['content_hash']
    assert '68fc4394ba4df36f955300e140934637b5d121b0e6e2db1f9ad6fd3d1eb854ba' in q.helper_hashes()
    path=Path(spec['root'])/'control/fine_weight_pivot_v1/action_04.request.json'
    record=q.load_json(path);record['command'][-1]='Dependency=afterok:11694030'
    record.pop('content_hash');record=c.with_content_hash(record)
    path.write_bytes(canonical(record))
    with pytest.raises(ValueError,match='action journal'):q.amendment(spec)


def canonical(record):
    from hlt_classification.data.cache_contracts import canonical_json_bytes
    return canonical_json_bytes(record)


@pytest.fixture
def queue(tmp_path,monkeypatch):
    monkeypatch.setattr(oscar.oldsite,'_site',lambda:None)
    monkeypatch.setattr(oscar,'validate',lambda *a,**k:None)
    monkeypatch.setattr(oscar.oldsite.site,'BASE',tmp_path)
    monkeypatch.setattr(oscar.oldsite.site,'SCRATCH',tmp_path)
    monkeypatch.setattr(oscar.shutil,'disk_usage',lambda _:SimpleNamespace(free=1000*2**30))
    spec=c.record('SPEC',{},root=str(tmp_path/'root'),mode='full',source=dict(project=str(tmp_path/'source')),
        qualification=dict(fit_hours={t:33 for t in c.FITS}),resources=dict(required_home_gib=6,required_scratch_gib=1),
        external={t:dict(job=q.pivot.JOBS[t],dependency=q.pivot.JOBS[t],state_at_registration='RUNNING' if t=='W100' else 'PENDING') for t in ('W100','W150')})
    calls=[]
    def scheduler(args):
        calls.append(args);return 'estimate only' if '--test-only' in args else str(2000+len(calls))
    monkeypatch.setattr(oscar.oldsite.site,'_run',scheduler)
    return spec,calls


def test_only_three_full_fits_and_report_with_external_dependencies(queue,monkeypatch):
    spec,calls=queue
    assert oscar.dependencies(spec)=={'W25':[],'W35':['W25'],'W45':['W35'],'report':['W45']}
    plan=oscar.review(spec,8,1)
    assert len(calls)==4 and all('--test-only' in cmd for cmd in calls)
    assert all('--time=33:00:00' in cmd for cmd in calls[:3])
    assert '--dependency=afterany:11694027' in calls[0] and '--dependency=afterany:11694029' in calls[3]
    for token,review in ((None,plan['content_hash']),('AUTHORIZE_RUN2_T02_HIGH_FULL_V2',plan['content_hash']),
                         (oscar.AUTH_FULL,'0'*64)):
        with pytest.raises(PermissionError):oscar.review(spec,8,1,execute=review,authorization=token)
    ledger=oscar.review(spec,8,1,execute=plan['content_hash'],authorization=oscar.AUTH_FULL)
    assert set(ledger['jobs'])=={'W25','W35','W45','report'} and len(calls)==8
    actual=calls[4:]
    assert '--dependency=afterany:11694027' in actual[0]
    assert '--dependency=afterok:'+ledger['jobs']['W25'] in actual[1]
    assert '--dependency=afterany:11694029,afterok:'+ledger['jobs']['W45'] in actual[-1]
    assert all('--kill-on-invalid-dep=yes' in cmd for cmd in actual)
    assert not any(any('11694028' in x or '11694030' in x or x=='scancel' for x in cmd) for cmd in calls)
    for task,job in ledger['jobs'].items():oscar.accepted(spec,task,1,job)
    with pytest.raises(ValueError):oscar.accepted(spec,'W25',1,'wrong')
    with pytest.raises(FileExistsError):oscar.review(spec,8,1)
    monkeypatch.setattr(oscar,'terminal',lambda *a,**k:(_ for _ in ()).throw(ValueError('still active')))
    with pytest.raises(ValueError,match='active'):oscar.review(spec,8,1,attempt=2)
    assert len(calls)==8


def test_completed_external_jobs_are_omitted_and_partial_submission_is_not_retried(queue,monkeypatch):
    spec,calls=queue
    for item in spec['external'].values():item.update(dependency=None,state_at_registration='COMPLETED')
    assert not any(x.startswith('--dependency=') for cmd in oscar.commands(spec).values() for x in cmd)
    plan=oscar.review(spec,8,1)
    def crash(args):raise RuntimeError('connection lost after submission could have happened')
    monkeypatch.setattr(oscar.oldsite.site,'_run',crash)
    with pytest.raises(RuntimeError):oscar.review(spec,8,1,execute=plan['content_hash'],authorization=oscar.AUTH_FULL)
    assert (Path(spec['root'])/'submit_1/claimed').is_dir()
    with pytest.raises(FileExistsError):oscar.review(spec,8,1)
    with pytest.raises(FileNotFoundError):oscar.review(spec,8,1,attempt=2)


def test_installed_weaver_common_coefficient_is_bitwise_equal():
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    r,b=tiny_bundle();native._seed(r['seed']);a=models.student();native._seed(r['seed']);d=models.student()
    avg_a,avg_d=ema.Average(a.native),ema.Average(d.native)
    options=dict(lr=r['peak_lr'],betas=tuple(r['betas']),eps=r['eps'],weight_decay=r['weight_decay'])
    oa,od=torch.optim.AdamW(a.parameters(),**options),torch.optim.AdamW(d.parameters(),**options)
    before=prior_training.epoch(a,oa,'W30',b,r,1,CPU,avg_a,peak_weight=30)
    after=training.epoch(d,od,'W25',b,r,1,CPU,avg_d,peak_weight=30)
    assert before==after
    assert all(torch.equal(v,d.state_dict()[k]) for k,v in a.state_dict().items())
    assert all(torch.equal(v,avg_d.model.state_dict()[k]) for k,v in avg_a.model.state_dict().items())


def test_installed_weaver_three_weights_restart_and_native_raw_ema_exports(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    r,b=tiny_bundle();monkeypatch.setattr(inputs,'load',lambda *a:(b,{}))
    def spec(root):return c.record('SPEC',{},root=str(root),mode='mini',recipe=r,reuse=dict(content_hash='bank'),role_maps=dict(content_hash='roles'))
    s=spec(tmp_path/'resumed');real_epoch=training.epoch
    def interrupted(*args,**kwargs):
        if args[5]==2:raise RuntimeError('simulated process interruption after epoch one')
        return real_epoch(*args,**kwargs)
    monkeypatch.setattr(training,'epoch',interrupted)
    with pytest.raises(RuntimeError,match='interruption'):training.fit(s,'W25',CPU,dict(id='1',attempt=1))
    monkeypatch.setattr(training,'epoch',real_epoch)
    for task in c.FITS:
        fit=training.fit(s,task,CPU,dict(id='2',attempt=1))
        assert training.completed(s,task)==fit and fit['restored_epoch']==(1 if task=='W25' else 0)
        rows,_=training.history(s,task)
        assert rows[-1]['last_graph_coefficient']==c.peak(task)
        assert all(np.isfinite(v) for row in rows for v in row['losses'].values())
        for mode in ('raw','ema'):
            suffix='_ema' if mode=='ema' else ''
            state=c.load_state(Path(s['root'])/task,fit[mode]['checkpoint'],'selected'+suffix+'.pt')
            assert fit[mode]['replay_exact'] and state['peak_weight']==c.peak(task)
            assert not any('graph_projection' in k or 'heads' in k for k in state['state'])
    other=spec(tmp_path/'uninterrupted');training.fit(other,'W25',CPU,dict(id='3',attempt=1))
    a=c.read(Path(s['root'])/'W25/epoch_03.json','EPOCH');d=c.read(Path(other['root'])/'W25/epoch_03.json','EPOCH')
    assert all(a[k]==d[k] for k in ('losses','raw','ema','sampling'))
    aa=training.checkpoint(Path(s['root'])/'W25',a);dd=training.checkpoint(Path(other['root'])/'W25',d)
    assert all(torch.equal(v,dd['net'][k]) for k,v in aa['net'].items())
    assert all(torch.equal(v,dd['ema']['tensors'][k]) for k,v in aa['ema']['tensors'].items())


def test_report_keeps_poor_new_rows_retained_rows_and_explicit_cancellation(tmp_path,monkeypatch):
    y=np.repeat(np.arange(6,dtype=np.int64),12);ids=np.array([f'v-{i}'.encode() for i in range(len(y))],'S64')
    role=inputs.Role('validation',ids,y);rng=np.random.default_rng(17)
    root,parent,prior_root=tmp_path/'fine',tmp_path/'parent',tmp_path/'retained';base={};new={};kept={}
    def fit(folder,quality):
        result={}
        for mode in ('raw','ema'):
            z=rng.normal(size=(len(y),6)).astype(np.float32);z[np.arange(len(y)),y]+=quality
            suffix='_ema' if mode=='ema' else ''
            ref=c.save_arrays(folder/('validation'+suffix+'.npz'),dict(identities=ids,labels=y,logits=z))
            result[mode]=dict(epoch=5,validation=metrics.metrics(y,z),predictions=ref)
        return result
    for name,quality in (('M0HLT',1),('OFFLINE',3),('DE000',2)):
        f=fit(parent/name,quality);base[name]=dict(f['raw'],ema=f['ema'])
    for name in c.FITS:new[name]=dict(fit(root/name,-1),content_hash=name)
    kept['W30']=dict(fit(prior_root/'W30',2),content_hash='kept')
    reuse=dict(content_hash='reuse');maps=dict(content_hash='maps')
    spec=c.record('SPEC',{},root=str(root),prior_root=str(prior_root),mode='full',recipe={},parent_root='original',reuse=reuse,role_maps=maps)
    monkeypatch.setattr(training,'completed',lambda s,t:new[t]);monkeypatch.setattr(reporting,'completion',lambda *a:None)
    monkeypatch.setattr(inputs,'authenticate',lambda *a,**k:({},None,None,dict(root=str(parent)),None,base,reuse))
    monkeypatch.setattr(inputs,'row_maps',lambda *a:(maps,dict(validation=role),None))
    monkeypatch.setattr(reporting.prior_report,'historical',lambda *a:({},['W50']))
    monkeypatch.setattr(reporting,'retained',lambda *a:(kept,{'W150':'FAILED'}))
    result=reporting.run(spec,dict(id='report',attempt=1))
    assert result['operator_canceled']==['W125','W200'] and result['retained_unavailable']=={'W150':'FAILED'}
    assert result['historical_pending']==['W50'] and result['quality_gate'] is False
    for mode in ('raw','ema'):
        rows=result['readouts'][mode]
        assert set(rows)=={'M0HLT','OFFLINE','DE000','W30',*c.FITS}
        assert rows['W25']['recovery_pct']['macro_ovr_auc']<0
        assert rows['OFFLINE']['recovery_pct']['macro_ovr_auc']==pytest.approx(100)
    text=(root/'results.txt').read_text()
    assert 'W125 and W200' in text and 'W150=FAILED' in text and 'old all-seven report held' in text
