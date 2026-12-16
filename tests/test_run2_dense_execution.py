"""Execution-only recovery: preserve old science, require new successful evidence."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from hlt_classification.run2_campaign import contracts as c, dense_execution as d, oscar, ema, data, training
from test_run2_campaign_data import packed_source


def estimate():
    seconds=9.87*3600
    return dict(workers=8,ordinary_rows=5507526,batching_representative=True,fits_24h=True,
                qualification_granted=False,projected_prepare_seconds=seconds,
                projected_scheduled_seconds=1.3*seconds+1200,
                predicted_view_bytes={view:8*2**30 for view in c.LAYOUTS})


def test_dense_estimate_keeps_original_time_memory_and_storage_gates():
    from test_run2_campaign_oscar import measurement_fixture
    s,p,f=measurement_fixture()
    p['shards'][0]['builder_seconds']=1175
    with pytest.raises(ValueError,match='CPU preparation'):
        oscar.measurements(s,p,f,48*2**30)
    report=dict(estimate=estimate())
    result=oscar.measurements(s,p,f,48*2**30,preparation=report)
    assert result['prepare_seconds']==estimate()['projected_prepare_seconds']
    assert result['predicted_view_bytes']==estimate()['predicted_view_bytes']
    assert result['required_scratch_gib']>50
    f['CONCAT']['train_seconds']=100000
    with pytest.raises(ValueError,match='miniature resources'):
        oscar.measurements(s,p,f,48*2**30,preparation=report)
    f['CONCAT']['train_seconds']=1
    report['estimate']['predicted_view_bytes']['concat']=100*2**30
    with pytest.raises(ValueError,match='miniature resources'):
        oscar.measurements(s,p,f,48*2**30,preparation=report)


@pytest.mark.parametrize('field,value',[
    ('workers',4),('ordinary_rows',5507525),('batching_representative',False),
    ('qualification_granted',True),('fits_24h',False),('projected_prepare_seconds',float('nan')),
    ('projected_scheduled_seconds',90000)])
def test_dense_unsafe_or_relabelled_benchmark_cannot_release(field,value):
    v=estimate();v[field]=value
    with pytest.raises(ValueError,match='eight-worker'):
        d.check_estimate(v)


def execution_spec(tmp_path,mode):
    return c.record('SPEC',dict(membership=c.MEMBERSHIP,qualification='q'),
                    root=str(tmp_path/'checkpoints'/mode),cache=str(tmp_path/'cache'/mode),
                    foundation='/foundation',source=dict(project='/project'),environment=dict(runtime='fixture'),
                    recipe=c.recipe('mini' if mode=='recover' else 'full'),
                    dependencies=oscar.dependencies(mode),dense_policy=d.policy(),execution_phase=mode,
                    resource_proof=dict(content_hash='q',resources=dict(required_home_gib=8,required_scratch_gib=100)))


@pytest.mark.parametrize('mode',['recover','full'])
def test_exact_plan_execution_and_bound_new_resources(tmp_path,monkeypatch,mode):
    monkeypatch.setenv('USER','rlyang')
    monkeypatch.setattr(oscar,'BASE',tmp_path)
    monkeypatch.setattr(oscar,'SCRATCH',tmp_path)
    monkeypatch.setattr(oscar.shutil,'disk_usage',lambda _:SimpleNamespace(free=1000*2**30))
    monkeypatch.setattr(data,'foundation',lambda _:dict(content_hash=c.MEMBERSHIP))
    calls=[]
    def run(args):
        if args[0]=='scontrol':return 'ClusterName = slurmctld'
        calls.append(args)
        return 'estimate' if '--test-only' in args else str(100+len(calls))
    monkeypatch.setattr(oscar,'_run',run)
    s=execution_spec(tmp_path,mode)
    templates=oscar.commands(s)
    assert len(templates)==(1 if mode=='recover' else 21)
    if mode=='recover':
        cmd=templates['requalify']
        assert '--gres=gpu:l40s:1' in cmd and '--time=1:00:00' in cmd and '--mem=64000M' in cmd
        assert oscar.storage_requirements(s)==(2,1)
    else:
        cmd=templates['prepare']
        assert '--cpus-per-task=12' in cmd and '--mem=64000M' in cmd and '--time=24:00:00' in cmd
        assert not any(a.startswith('--gres') for a in cmd)
        assert '--cpus-per-task=6' in templates['DE000_e20']
        assert '--mem=192000M' in templates['DE000_e20']
    oscar.submit(s,10,200,1)
    plan=c.read(tmp_path/'checkpoints'/mode/'submit_1/plan.json','PLAN')
    with pytest.raises(PermissionError):
        oscar.submit(s,10,200,1,'0'*64)
    calls.clear()
    oscar.submit(s,10,200,1,plan['content_hash'])
    ledger=c.read(tmp_path/'checkpoints'/mode/'submit_1/ledger.json','LEDGER')
    for task,job in ledger['jobs'].items():
        oscar._accepted(s,task,1,job)
    with pytest.raises(ValueError,match='submitted'):
        oscar.submit(s,10,200,1,plan['content_hash'])


def test_new_dense_phase_does_not_reinterpret_legacy_specs(tmp_path):
    legacy=execution_spec(tmp_path,'full')
    legacy.pop('dense_policy');legacy.pop('execution_phase')
    assert '--cpus-per-task=6' in oscar.commands(legacy)['prepare']
    assert '--mem=32000M' in oscar.commands(legacy)['prepare']
    s=execution_spec(tmp_path,'full');s['dense_policy']['workers']=4
    with pytest.raises(ValueError,match='policy'):
        oscar.commands(s)


def test_replay_and_restart_use_real_raw_ema_models_and_validation_only(tmp_path,monkeypatch):
    from test_run2_campaign_training import tiny_population
    torch=pytest.importorskip('torch')
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    recipe=c.recipe('mini');recipe.update(batch=8,draws_per_epoch=48,quotas=dict(train=[8]*6,validation=[2]*6))
    s=c.record('SPEC',{},root=str(tmp_path/'root'),cache=str(tmp_path/'cache'),recipe=recipe,ema=ema.policy())
    p=c.record('POPULATION',dict(spec=s['content_hash']))
    monkeypatch.setattr(data,'load',lambda s,p,k,r:tiny_population(r,c.VIEWS[k]))
    device=torch.device('cpu')
    fit=training.fit(s,p,'M0HLT',device,'1')
    # Replay must not load TRAIN, create optimizer updates or alter saved bytes.
    def validation_only(s,p,k,r):
        assert r=='validation'
        return tiny_population(r,c.VIEWS[k])
    monkeypatch.setattr(data,'load',validation_only)
    before={x.name:c.sha256_file(x) for x in (tmp_path/'root/M0HLT').iterdir() if x.is_file()}
    assert d.replay(s,p,'M0HLT',fit,device)==d._bindings({'M0HLT':fit})['M0HLT']
    assert d.restart_replay(s,p,device)['optimizer_updates']==0
    assert before=={x.name:c.sha256_file(x) for x in (tmp_path/'root/M0HLT').iterdir() if x.is_file()}
    bad=deepcopy(fit);bad['validation']['accuracy']+=.01
    with pytest.raises(ValueError,match='validation replay differs'):
        d.replay(s,p,'M0HLT',bad,device)
    (tmp_path/'root/M0HLT/validation_ema.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='corrupt'):
        d.replay(s,p,'M0HLT',fit,device)


def test_requalification_requires_new_completed_gpu_job(tmp_path,monkeypatch):
    s=execution_spec(tmp_path,'recover')
    root=tmp_path/'mini';root.mkdir()
    epoch=c.publish(root/'M0HLT/epoch_01.json','EPOCH',{},epoch=1)
    mini=dict(root=str(root),recipe=c.recipe('mini'))
    proof=dict(content_hash='basis')
    fits={k:dict(epoch=1,checkpoint={},predictions={},validation={},ema=dict(epoch=1,checkpoint={},predictions={},validation={})) for k in c.STAGES}
    monkeypatch.setattr(d,'validate_spec',lambda _:None)
    monkeypatch.setattr(d,'basis',lambda *a:(proof,mini,{},fits,dict(estimate=estimate())))
    monkeypatch.setattr(oscar,'measurements',lambda *a,**k:dict(capacity=48*2**30))
    s['recovery_basis']=dict(report=dict(path='/report'))
    q=c.publish(tmp_path/'checkpoints/recover/qualification.json','DENSE_QUALIFICATION',
                dict(spec=s['content_hash'],basis='basis'),job='999',attempt=1,gpu='NVIDIA L40S',
                resources=dict(capacity=48*2**30),replays=d._bindings(fits),
                restart=dict(epoch=epoch['content_hash'],optimizer_restored=True,ema_updates=ema.updates(mini['recipe'],1),
                             raw_exact=True,ema_exact=True,optimizer_updates=0),optimizer_updates=0,final_test_accessed=False)
    calls=[]
    monkeypatch.setattr(oscar,'_accepted',lambda spec,task,attempt,job:calls.append((task,attempt,job)))
    def terminal(job,task,success=False):
        assert (job,task,success)==('999','requalify',True)
        raise ValueError('Job is still running')
    monkeypatch.setattr(oscar,'_terminal',terminal)
    with pytest.raises(ValueError,match='still running'):
        d.qualification(s)
    assert calls==[('requalify',1,'999')]
    monkeypatch.setattr(oscar,'_terminal',lambda *a,**k:None)
    assert d.qualification(s)==q


def test_dense_basis_authenticates_real_packed_payload_selection_and_cpu_job(packed_source,monkeypatch):
    original,_=packed_source
    root=data.Path(original['root'])
    env=dict(runtime='fixture')
    parent=c.record('PREP_PROBE_PARENT',{},fixed_seconds=600.)
    mini=dict(raw=original['raw'],foundation=original['foundation'])
    monkeypatch.setattr(d,'_miniature',lambda e:(mini,{}, {},parent,{'science':'same'}))
    monkeypatch.setattr(d,'_checkout',lambda s:oscar.PROJECT)
    monkeypatch.setattr(d,'scientific_source',lambda p:{'science':'same'})
    monkeypatch.setattr(c,'MEMBERSHIP',original['parents']['membership'])
    monkeypatch.setattr(c,'QUOTAS',dict(train=[2]*6,validation=[2]*6))
    # Small real ROOT fixture; production semantics are unchanged, only test
    # read/build chunk dimensions are reduced to exercise dense full batches.
    monkeypatch.setattr(data,'BUILD_ROWS',4)
    foundation=data.foundation
    monkeypatch.setattr(data,'foundation',lambda p:foundation(p,expected=c.MEMBERSHIP))
    manifest=data.foundation(original['foundation'])
    raw=manifest['files'][0]
    plan=d.probe.describe(d.probe.window_plan(data.membership_arrays(original['foundation'],raw),raw['sha256']))
    spec=c.publish(root/'probe_spec.json','PREP_PROBE_SPEC',dict(membership=c.MEMBERSHIP,parent=parent['content_hash']),
                   run='r1',root=str(root),cache=original['cache'],source=dict(commit='a'*40,project=str(oscar.PROJECT)),
                   environment=env,parent_miniature=parent,foundation=mini['foundation'],raw=mini['raw'],
                   fixed_seconds=600.,selections={raw['sha256']:plan},planned_sample_rows=24,
                   policy=dict(workers=8,windows_per_class=d.probe.WINDOWS_PER_CLASS,seed=12345,
                               read_rows=data.READ_ROWS,build_rows=data.BUILD_ROWS,
                               selection='source_and_class_stratified_dense_raw_windows'),
                   training_performed=False,inference_performed=False,final_test_accessed=False)
    source=d.probe._source((spec,raw))
    measured=d.probe.estimate([source],fixed_seconds=600.,workers=8)
    assert measured['batching_representative']
    report=c.publish(root/'report.json','PREP_PROBE_REPORT',dict(spec=spec['content_hash']),
                     job='777',sources=[source],estimate=measured,training_performed=False,inference_performed=False,final_test_accessed=False)
    c.publish(root/'submit_1/job.json','PREP_PROBE_JOB',{},job='777',attempt=1)
    monkeypatch.setattr(d.site,'locations',lambda *a:(root,data.Path(original['cache'])))
    accepted=[]
    monkeypatch.setattr(d.site,'accepted',lambda s,a,j:accepted.append((a,j)))
    monkeypatch.setattr(oscar,'_terminal',lambda j,t,success=False:accepted.append((j,t,success)))
    result=d.basis(root/'report.json',env)[0]
    assert result['report']['content_hash']==report['content_hash']
    assert accepted==[(1,'777'),('777','prepare_probe',True)]
    # A successfully bound CPU receipt alone cannot excuse altered packed data.
    shard=source['shards'][0]
    role=shard['roles'][0]['role']
    payload=data.Path(spec['cache'])/'shards'/shard['name']/role/'hlt/values0.npy'
    payload.write_bytes(payload.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='corrupt'):
        d.basis(root/'report.json',env)


def test_dense_registration_requires_explicit_matching_evidence_and_new_full_root(tmp_path,monkeypatch):
    monkeypatch.setattr(oscar,'BASE',tmp_path)
    monkeypatch.setattr(oscar,'SCRATCH',tmp_path/'scratch')
    src=dict(commit='b'*40,project='/project')
    monkeypatch.setattr(oscar,'source',lambda _:src)
    monkeypatch.setattr(oscar,'environment',lambda:dict(runtime='fixture'))
    proof=dict(content_hash='basis',report=dict(path='/report'))
    mini=dict(foundation='/foundation',raw='/raw')
    monkeypatch.setattr(d,'basis',lambda *a:(proof,mini,{},{},{}))
    with pytest.raises(ValueError,match='needs'):
        d.specification('b'*40,'recover','r1')
    recover=d.specification('b'*40,'recover','r1',preparation_report='/report')
    assert recover['recipe']==c.recipe('mini') and recover['resource_proof'] is None
    c.write_immutable_json(data.Path(recover['root'])/'campaign_spec.json',recover)
    checked=[]
    def qualified(s):
        assert s==recover
        checked.append(s['content_hash'])
        return dict(content_hash='qualification')
    monkeypatch.setattr(d,'qualification',qualified)
    full=d.specification('b'*40,'full','r1',recovery_root=recover['root'])
    assert checked==[recover['content_hash']]
    assert full['recipe']==c.recipe('full') and full['source']==src
    assert full['parents']==dict(membership=c.MEMBERSHIP,basis='basis',qualification='qualification')
    assert full['root']!=recover['root'] and not data.Path(full['root']).exists()
    assert len(full['dependencies'])==21
    d.validate_spec(full)
    altered=deepcopy(full);altered['recipe']['epochs']=15
    with pytest.raises(ValueError,match='registration changed'):
        d.validate_spec(altered)
    with pytest.raises(ValueError,match='matching'):
        d.specification('b'*40,'full','r2',recovery_root=recover['root'])


def test_completed_miniature_preserves_failed_job_history_and_source_equivalence(tmp_path,monkeypatch):
    root=tmp_path/'mini';cache=tmp_path/'cache'
    old=tmp_path/'old_source';new=tmp_path/'new_source'
    env=dict(runtime='fixture')
    s=c.publish(root/'campaign_spec.json','SPEC',dict(membership=c.MEMBERSHIP),
                root=str(root),cache=str(cache),environment=env,foundation=str(tmp_path/'foundation'),raw='/raw',
                source=dict(commit=d.probe.PARENT_COMMIT,project=str(old)),recipe=c.recipe('mini'),ema=ema.policy())
    p=c.record('POPULATION',dict(spec=s['content_hash']),seconds=800.,shards=[dict(builder_seconds=200.)])
    fits={k:c.record('FIT',{},stage=k,validation=dict(macro_ovr_auc=0.)) for k in c.STAGES}
    parents=training._parents(s,p,fits)
    c.publish(root/'results.json','RESULTS',parents)
    c.publish(root/'results_ema.json','EMA_RESULTS',parents,policy=ema.policy())
    epoch=c.publish(root/'M0HLT/epoch_01.json','EPOCH',{},epoch=1)
    c.publish(root/'restart_probe.json','RESTART',dict(spec=s['content_hash'],population=p['content_hash']),
              epoch=epoch['content_hash'],independent_process=True,job='222',attempt=1)
    c.publish(root/'submit_1/ledger.json','LEDGER',dict(spec=s['content_hash']),jobs=dict(prepare='111',miniature='222'))
    monkeypatch.setattr(oscar,'locations',lambda *a:(root,cache))
    monkeypatch.setattr(oscar,'FOUNDATION',tmp_path/'foundation')
    monkeypatch.setattr(oscar,'PROJECT',new)
    monkeypatch.setattr(oscar,'_population',lambda spec:p)
    monkeypatch.setattr(d,'_checkout',lambda src:old)
    changed=[False]
    monkeypatch.setattr(d,'scientific_source',lambda path:{'science':'changed' if path==new and changed[0] else 'same'})
    monkeypatch.setattr(training,'completed',lambda s,p,k,seen:seen.update({k:fits[k]}))
    monkeypatch.setattr(training,'_checkpoint',lambda *a:None)
    monkeypatch.setattr(oscar,'_accepted',lambda *a:None)
    def accounting(args):
        job=args[args.index('-j')+1]
        return job+'|r2nat_'+('prepare' if job=='111' else 'miniature')+'|rlyang|'+('COMPLETED|0:0' if job=='111' else 'FAILED|1:0')
    monkeypatch.setattr(oscar,'_run',accounting)
    result=d._miniature(env)
    assert result[3]['jobs']==dict(prepare='111',miniature='222')
    assert result[3]['fixed_seconds']==750.
    assert not (root/'qualification.json').exists()
    changed[0]=True
    with pytest.raises(ValueError,match='Scientific implementation changed'):
        d._miniature(env)
