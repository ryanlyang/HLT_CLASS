"""Version-2 numerical qualification, live metadata and exact manual stop."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from hlt_classification.run2_campaign import sampling, training as native
from hlt_classification.run2_t02 import models
from hlt_classification.run3_pilot import reporting as metrics
from hlt_classification.run2_t02_refinement import contracts as c, capacity, control, oscar, progress, training
from test_run2_t02_refinement import queue, tiny_bundle


def test_version_one_artifacts_and_old_weights_cannot_enter_v2(tmp_path):
    assert c.VERSION==2 and c.recipe('mini')['epochs']==3 and c.recipe('full')['epochs']==20
    for suffix,schema in (('v1',1),('v2',1),('v1',2)):
        row=c.with_content_hash(dict(contract=c.PREFIX+'SPEC/'+suffix,schema_version=schema,parents={}))
        path=tmp_path/(suffix+str(schema)+'.json');c.write_immutable_json(path,row)
        with pytest.raises(ValueError):c.read(path,'SPEC')
    for task in ('W15','W25','W35','W50'):
        with pytest.raises(ValueError):c.peak(task)
    record=c.publish(tmp_path/'v2.json','SPEC',{})
    assert c.read(tmp_path/'v2.json','SPEC')==record and record['schema_version']==2


def cap_record(spec,**updates):
    fields=dict(job=dict(id='capacity',attempt=1),synthetic=True,scientific_population=False,batch=128,caps=[90,60],
        peak_weight=200,applied_graph_coefficient=200.,precision='native_BF16_aux_FP32',objective='unchanged_DE000_plus_T02',
        synthetic_bank_rows=6144,full_coefficient_at_peak_lr=True,parameters_and_ema_finite=True,
        final_test_accessed=False,gpu_reserved_bytes=5*2**30,device='NVIDIA L40S',
        losses=dict(ce=1.,graph=100.,graph_raw=.5),total_loss=101.,gradient_norm=4.)
    fields.update(updates)
    return c.record('CAPACITY',dict(spec=spec['content_hash']),**fields)


@pytest.mark.parametrize('change',(
    dict(applied_graph_coefficient=50.),dict(peak_weight=50),dict(parameters_and_ema_finite=False),
    dict(batch=32),dict(caps=[40,20]),dict(gpu_reserved_bytes=44*2**30),dict(device='CPU'),
    dict(losses=dict(ce=1.,graph=25.,graph_raw=.5)),dict(full_coefficient_at_peak_lr=False)))
def test_capacity_requires_actual_full_w200_evidence(tmp_path,change):
    spec=dict(root=str(tmp_path),content_hash='spec')
    c.write_immutable_json(tmp_path/'capacity.json',cap_record(spec,**change))
    with pytest.raises(ValueError):capacity.completed(spec)


def test_capacity_accepts_finite_full_w200_and_refuses_cpu_execution(tmp_path):
    spec=dict(root=str(tmp_path),content_hash='spec',mode='mini',recipe=c.recipe('mini'))
    row=cap_record(spec);c.write_immutable_json(tmp_path/'capacity.json',row)
    assert capacity.completed(spec)==row
    with pytest.raises(PermissionError):capacity.run(spec,torch.device('cpu'),dict(id='fake'))


def test_installed_weaver_capacity_objective_has_finite_w200_gradients():
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    r,b=tiny_bundle();native._seed(r['seed']);net=models.student();ix=np.arange(8)
    target=b.target(ix,torch.device('cpu'));y=torch.as_tensor(b.train.labels[ix])
    total,terms,gradient=capacity.loss(net,b.train.batch(ix,torch.device('cpu')),y,b.base_banks,ix,r,
        b.matching,np.random.default_rng(42),target,torch.device('cpu'))
    assert terms['graph'].item()==pytest.approx(200*terms['graph_raw'].item(),rel=1e-6)
    assert gradient['graph_weighted_norm']>0 and torch.isfinite(total)
    total.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def submit(queue,monkeypatch):
    original,calls=queue;src=dict(original['source'],commit='a'*40)
    fields={k:v for k,v in original.items() if k not in ('content_hash','contract','schema_version','parents')}
    fields.update(source=src,environment={},recipe=c.recipe('full'),policy=c.policy())
    spec=c.record('SPEC',{},**fields)
    plan=oscar.review(spec,10,1);ledger=oscar.review(spec,10,1,execute=plan['content_hash'],authorization=oscar.AUTH_FULL)
    monkeypatch.setattr(oscar,'source',lambda _:src);monkeypatch.setattr(oscar.oldsite.site,'environment',lambda :{})
    statuses={task:('COMPLETED' if task in ('W30','W40') else 'RUNNING' if task=='W75' else 'PENDING') for task in ledger['jobs']}
    cancelled=[]
    def scheduler(args):
        if args[0]=='sacct':
            job=args[args.index('-j')+1];task=next(t for t,j in ledger['jobs'].items() if j==job)
            return '|'.join((job,'r2t02h_'+task,'rlyang',statuses[task]))+'|'
        assert args[0]=='scancel';cancelled.append(args[1]);task=next(t for t,j in ledger['jobs'].items() if j==args[1])
        statuses[task]='CANCELLED';return ''
    monkeypatch.setattr(oscar.oldsite.site,'_run',scheduler)
    return spec,ledger,statuses,cancelled


def test_manual_stop_preview_then_only_exact_later_ids(queue,monkeypatch):
    spec,ledger,statuses,cancelled=submit(queue,monkeypatch)
    preview=control.stop(spec,125)
    expected={t:ledger['jobs'][t] for t in ('W125','W150','W200','report')}
    assert preview['jobs']==expected and not cancelled and preview['automatic_metric_rule'] is False
    assert not (Path(spec['root'])/'control').exists()
    receipt=control.stop(spec,125,apply=True)
    assert set(cancelled)==set(expected.values()) and statuses['W75']=='RUNNING' and statuses['W100']=='PENDING'
    assert receipt['jobs']==expected and receipt['termination_confirmed'] is False
    assert control.stop(spec,125,apply=True)==receipt and len(cancelled)==4
    path=Path(spec['root'])/'control/stop_from_125_attempt_1/request.json'
    request=c.read(path,'STOP_REQUEST');request['jobs']['W125']='unrelated'
    path.write_bytes(canonical_request(request))
    with pytest.raises(ValueError,match='scope'):control.stop(spec,125,apply=True)
    assert len(cancelled)==4


def canonical_request(record):
    return c.old.canonical_json_bytes(c.with_content_hash({k:v for k,v in record.items() if k!='content_hash'}))


def test_manual_stop_refuses_unbound_task_job_or_source(queue,monkeypatch):
    spec,ledger,statuses,cancelled=submit(queue,monkeypatch)
    with pytest.raises(ValueError):control.stop(spec,15,apply=True)
    monkeypatch.setattr(control,'state',lambda *a:(_ for _ in ()).throw(ValueError('wrong job')))
    with pytest.raises(ValueError,match='wrong job'):control.stop(spec,100,apply=True)
    assert not cancelled
    changed=deepcopy(spec);changed['source']['commit']='b'*40
    with pytest.raises(ValueError,match='source'):control.stop(changed,100,apply=True)


def test_live_epochs_validate_jobs_without_checkpoint_or_particle_reads(tmp_path,monkeypatch):
    r,b=tiny_bundle();spec=c.record('SPEC',{},root=str(tmp_path),mode='mini',recipe=r,
        reuse=dict(content_hash='reuse'),role_maps=dict(content_hash='roles'))
    previous=training.bindings(spec);expected=[]
    measured=metrics.metrics(b.validation.labels,np.zeros((12,6),np.float32))
    for number in range(1,4):
        row=c.publish(tmp_path/'W30'/f'epoch_{number:02d}.json','EPOCH',previous,task='W30',epoch=number,
            peak_weight=30,last_graph_coefficient=c.coefficient(30,number*c.steps(r),c.steps(r)),
            job=dict(id='stop' if number==1 else 'fit',attempt=1),sampling=sampling.evidence(b.train,r,number),
            raw=dict(validation=measured),ema=dict(validation=measured,updates=number*c.steps(r)))
        expected.append(row);previous=dict(training.bindings(spec),previous=row['content_hash'])
    calls=[];monkeypatch.setattr(oscar,'accepted',lambda s,t,a,j:calls.append((t,j)))
    monkeypatch.setattr(training,'checkpoint',lambda *a:pytest.fail('Loaded a model checkpoint'))
    assert progress.epochs(spec,'W30')==expected
    assert calls==[('W30_stop','stop'),('W30','fit'),('W30','fit')]
    ref=dict(readouts={mode:{name:dict(epoch=5,metrics=measured) for name in ('M0HLT','OFFLINE','W50')} for mode in ('raw','ema')})
    text=progress.display(spec,ref,dict(W30=expected),task='W30')
    assert 'W30 e03' in text and 'provisional' in text and 'not rehashed' in text
    (tmp_path/'W30/epoch_02.json').unlink()
    with pytest.raises(ValueError,match='Noncontiguous'):progress.epochs(spec,'W30')


def test_three_epoch_projection_uses_twenty_over_three_not_ten():
    full=c.recipe('full');mini=c.recipe('mini')
    assert full['epochs']/mini['epochs']==pytest.approx(20/3)
    assert c.coefficient(200,3*c.steps(mini),c.steps(mini))==200
    assert c.coefficient(200,2*c.steps(mini),c.steps(mini))<200
