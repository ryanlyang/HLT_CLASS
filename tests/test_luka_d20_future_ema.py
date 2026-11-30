"""RAW isolation, exact full-history companion continuation and export recovery."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch
from hlt_classification.luka_subclass_ddp_hydra.distributed import Context
from hlt_classification.luka_d20_full_hydra import (
    contracts as science,training,artifacts,readouts,kernel,model,campaign,resources,banks,worker)
from hlt_classification.luka_d20_input_recovery import contracts as c,ema,ema_training,controller
from hlt_classification.data.cache_contracts import with_content_hash
from test_luka_d20_full_hydra import small_fixture,run_fit,single_thread


def fixture(root,monkeypatch,task='M0HLT_s20'):
    spec,tr,val,pt,targets,jobs=small_fixture(root/'science',monkeypatch)
    tr.coordinate_name=val.coordinate_name=science.cell(task)['coordinate']
    execution=c.artifact('SPEC',root=str(root/'execution'),future_ema_fits=[task])
    for row in jobs:
        if row['task'].startswith(task+'_p'):row['execution_recovery']=execution['content_hash']
    old=SimpleNamespace(spec=spec,contracts=science,training=training,artifacts=artifacts,readouts=readouts,
        kernel=kernel,model=model,campaign=campaign,resources=resources,worker=worker)
    return execution,old,tr,val,pt,targets,jobs


def extended(execution,old,tr,val,pt,targets,job,end,task='M0HLT_s20',bank=None):
    return ema_training.fit(execution,old,old.spec,task,dict(train=tr,validation=val),
        targets if science.cell(task)['reconstruction'] else None,bank,pt,
        Context(0,1,torch.device('cpu')),artifacts.fit_root(old.spec,task)/'runs'/job/'fit',job,
        validation_pt=np.full(len(val),650.),end_epoch=end)


def skip_acceptance(monkeypatch):
    monkeypatch.setattr(ema,'acceptance',lambda *a,**kw:dict(discarded=True))


def test_ema_is_copy_only_native_and_full_history_policy():
    policy=c.ema_policy()
    assert policy['start_position']==3 and policy['half_life_draw_epochs']==.5
    assert policy['training_feedback'] is False and policy['partial_history_backfill'] is False
    assert policy['primary']=='RAW' and science.readouts('D20_s20')==('RAW',)


def test_snapshot_selects_exactly15_fresh_fits_and_never_existing_history(tmp_path):
    old=SimpleNamespace(spec=dict(root=str(tmp_path)),contracts=science)
    fits=controller.future_fits(old,c.RECOVERY_TASKS)
    assert len(fits)==15 and 'M0HLT_s22' in fits
    assert {t for t in fits if t.startswith('U100_W5')}=={f'U100_W5_s{s}' for s in (20,21,22)}
    assert not {'M0HLT_s20','M0HLT_s21','OFFLINE_s21','U100_s21'} & set(fits)
    path=tmp_path/'fits/D20_s20/epochs/01.json';path.parent.mkdir(parents=True);path.write_text('{}')
    assert 'D20_s20' not in controller.future_fits(old,c.RECOVERY_TASKS)


def test_live_raw_model_optimizer_and_dropout_rng_are_identical(tmp_path,monkeypatch):
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path/'raw',monkeypatch)
    task='M0HLT_s20';job=next(j['job'] for j in jobs if j['task']==task+'_p01')
    run_fit(old.spec,task,tr,val,pt,targets,job,5)
    commit=c.read(artifacts.fit_root(old.spec,task)/'epochs/05.json')
    original=torch.load(commit['state']['path'],weights_only=True)
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path/'ema',monkeypatch)
    skip_acceptance(monkeypatch);extended(execution,old,tr,val,pt,targets,job,5)
    commit=c.read(artifacts.fit_root(old.spec,task)/'epochs/05.json')
    actual=torch.load(commit['state']['path'],weights_only=True)
    assert all(ema.equal(original[k],actual[k]) for k in ('model','optimizer','rng','selected','averages'))
    assert actual['future_ema']['averages']


@pytest.mark.parametrize('task',['U100_W5_s20','D20_s20','D20_NO_PREP_s20'])
def test_embedding_and_reconstruction_students_keep_native_only_ema(tmp_path,monkeypatch,task):
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path,monkeypatch,task=task)
    skip_acceptance(monkeypatch)
    bank=SimpleNamespace(identities=tr.identities,labels=tr.labels,teacher_receipt='c'*64,
        manifest=dict(content_hash='d'*64),targets=np.zeros((len(tr),128),np.float32))
    job=next(j['job'] for j in jobs if j['task']==task+'_p01')
    extended(execution,old,tr,val,pt,targets,job,5,task=task,bank=bank)
    commit=c.read(artifacts.fit_root(old.spec,task)/'epochs/05.json')
    state=torch.load(commit['state']['path'],weights_only=True)
    assert all(k.startswith('mod.') for k in state['future_ema']['averages']['EMA05'])
    assert all(k.startswith('mod.') for k in state['future_ema']['best'])
    assert len(state['future_ema']['history'])==5
    assert state['history'][-1]['losses']['embedding']>0


def test_raw_updates_selected_state_and_rng_match_without_companion(tmp_path,monkeypatch):
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path/'raw',monkeypatch)
    task='M0HLT_s20';job=next(j['job'] for j in jobs if j['task']==task+'_p04')
    base=run_fit(old.spec,task,tr,val,pt,targets,job,20)
    raw=torch.load(base['files']['RAW_checkpoint']['path'],weights_only=True)
    base_report=artifacts.completed(old.spec,task)['report']
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path/'ema',monkeypatch)
    skip_acceptance(monkeypatch)
    result=extended(execution,old,tr,val,pt,targets,job,20)
    actual=torch.load(result['files']['RAW_checkpoint']['path'],weights_only=True)
    assert ema.equal(raw,actual)
    report=artifacts.completed(old.spec,task)['report']
    assert report['selected']==base_report['selected']
    assert all(a['readouts']==b['readouts'] and a['losses']==b['losses'] and a['sampling']==b['sampling']
        for a,b in zip(report['history'],base_report['history']))
    companion=ema.completed(execution,old,task)
    assert companion['selected']['epoch']>=3
    assert set(result['files'])=={'RAW_checkpoint','RAW_predictions','RAW_metrics','report','initialization'}
    assert len(list((ema.location(execution,task)/'epochs').glob('*.json')))==20
    assert not list(artifacts.fit_root(old.spec,task).rglob('state_*.pt'))


def test_four_segment_companion_is_exact_and_restores_selected_state(tmp_path,monkeypatch):
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path/'full',monkeypatch)
    skip_acceptance(monkeypatch);task='M0HLT_s20'
    job=next(j['job'] for j in jobs if j['task']==task+'_p04')
    extended(execution,old,tr,val,pt,targets,job,20)
    expected=ema.completed(execution,old,task)
    selected=torch.load(expected['files']['checkpoint']['path'],weights_only=True)
    metrics=c.read(Path(expected['files']['metrics']['path']))
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path/'segments',monkeypatch)
    for part,end in enumerate((5,10,15,20),1):
        job=next(j['job'] for j in jobs if j['task']==task+f'_p{part:02d}')
        extended(execution,old,tr,val,pt,targets,job,end)
        if end<20:
            commit=c.read(artifacts.fit_root(old.spec,task)/'epochs'/f'{end:02d}.json')
            state=torch.load(commit['state']['path'],weights_only=True)
            assert len(state['future_ema']['history'])==end
            assert state['averages']=={} and state['future_ema']['averages']
    actual=ema.completed(execution,old,task)
    assert ema.equal(selected,torch.load(actual['files']['checkpoint']['path'],weights_only=True))
    actual_metrics=c.read(Path(actual['files']['metrics']['path']))
    assert actual_metrics['measurements']==metrics['measurements']
    assert actual['selected']==expected['selected']


def test_existing_raw_history_cannot_be_backfilled_with_ema(tmp_path,monkeypatch):
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path,monkeypatch)
    task='M0HLT_s20';job=next(j['job'] for j in jobs if j['task']==task+'_p01')
    run_fit(old.spec,task,tr,val,pt,targets,job,5)
    before={p:p.read_bytes() for p in (artifacts.fit_root(old.spec,task)/'epochs').glob('*.json')}
    skip_acceptance(monkeypatch)
    job=next(j['job'] for j in jobs if j['task']==task+'_p02')
    with pytest.raises(ValueError,match='never backfill'):
        extended(execution,old,tr,val,pt,targets,job,10)
    assert {p:p.read_bytes() for p in before}==before


@pytest.mark.parametrize('stage',['companion','raw_result'])
def test_final_export_retry_uses_epoch20_without_new_training(tmp_path,monkeypatch,stage):
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path,monkeypatch)
    skip_acceptance(monkeypatch);task='M0HLT_s20'
    job=next(j['job'] for j in jobs if j['task']==task+'_p04')
    native=ema.publish if stage=='companion' else ema_training.write_immutable_json
    def fail(path,value):
        if (stage=='companion' and Path(path)==ema.location(execution,task)/'result.json') or (
            stage=='raw_result' and Path(path)==artifacts.fit_root(old.spec,task)/'result.json'):
            raise OSError('injected final export interruption')
        return native(path,value)
    if stage=='companion':monkeypatch.setattr(ema,'publish',fail)
    else:monkeypatch.setattr(ema_training,'write_immutable_json',fail)
    with pytest.raises(RuntimeError,match='injected final export'):
        extended(execution,old,tr,val,pt,targets,job,20)
    assert len(list((artifacts.fit_root(old.spec,task)/'epochs').glob('*.json')))==20
    assert list(artifacts.fit_root(old.spec,task).rglob('state_20.pt'))
    if stage=='companion':monkeypatch.setattr(ema,'publish',native)
    else:monkeypatch.setattr(ema_training,'write_immutable_json',native)
    jobs.append(dict(task=task+'_p04',job='999',execution_recovery=execution['content_hash']))
    monkeypatch.setattr(kernel,'update',lambda *a,**kw:pytest.fail('Export retry repeated a scientific update'))
    extended(execution,old,tr,val,pt,targets,'999',20)
    assert ema.completed(execution,old,task)
    assert artifacts.completed(old.spec,task)
    assert not list(artifacts.fit_root(old.spec,task).rglob('state_*.pt'))


def test_real_native_companion_acceptance_and_resource_refusal(tmp_path,monkeypatch):
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path,monkeypatch)
    folder=tmp_path/'acceptance';folder.mkdir()
    path=tmp_path/'qualified.json'
    c.publish(path,c.artifact('QUALIFIED_ARM',measured=dict(conservative_seconds=10,
        memory=dict(host_peak_bytes=1024,ranks=[dict(gpu_peak_bytes=1024)]))))
    monkeypatch.setattr(resources,'qualification',lambda *a:dict(files={'M0HLT':c.ref(path)}))
    value=ema.acceptance(execution,old,'M0HLT_s20',dict(train=tr,validation=val),pt,
        Context(0,1,torch.device('cpu')),folder,'777')
    assert value['passed'] and value['serialized_next_update_exact'] and value['native_reload_exact']
    assert value['complete_validation_rows']==len(val) and value['discarded']
    assert c.referenced(value['serialized_state']).exists()
    path2=tmp_path/'too_slow.json'
    c.publish(path2,c.artifact('QUALIFIED_ARM',measured=dict(conservative_seconds=48*3600,
        memory=dict(host_peak_bytes=1024,ranks=[dict(gpu_peak_bytes=1024)]))))
    monkeypatch.setattr(resources,'qualification',lambda *a:dict(files={'M0HLT':c.ref(path2)}))
    folder2=tmp_path/'refuse';folder2.mkdir()
    with pytest.raises(ValueError,match='48h segment'):
        ema.acceptance(execution,old,'M0HLT_s20',dict(train=tr,validation=val),pt,
            Context(0,1,torch.device('cpu')),folder2,'778')
    assert not (ema.location(execution,'M0HLT_s20')/'acceptance/778.json').exists()


def test_dispatch_changes_only_registered_fresh_fits(monkeypatch):
    calls=[]
    old=SimpleNamespace(spec={'science':'old'},training=SimpleNamespace(fit=lambda *a,**kw:calls.append('original')))
    spec=dict(future_ema_fits=['D20_s20'])
    monkeypatch.setattr(ema_training,'fit',lambda *a,**kw:calls.append('companion'))
    ema.install(spec,old)
    old.training.fit(old.spec,'M0HLT_s20');old.training.fit(old.spec,'OFFLINE_s20')
    old.training.fit(old.spec,'D20_s20')
    assert calls==['original','original','companion']


def test_companion_result_rejects_tampered_predictions(tmp_path,monkeypatch):
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path,monkeypatch)
    skip_acceptance(monkeypatch);task='M0HLT_s20';job=next(j['job'] for j in jobs if j['task']==task+'_p04')
    extended(execution,old,tr,val,pt,targets,job,20)
    result=ema.completed(execution,old,task)
    path=Path(result['files']['predictions']['path']);path.write_bytes(path.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='payload differs'):ema.completed(execution,old,task)


def test_reporting_labels_missing_ema_anchors_and_retains_r50(tmp_path,monkeypatch,capsys):
    execution,old,tr,val,pt,targets,jobs=fixture(tmp_path,monkeypatch)
    skip_acceptance(monkeypatch);task='M0HLT_s20';job=next(j['job'] for j in jobs if j['task']==task+'_p04')
    extended(execution,old,tr,val,pt,targets,job,20)
    value=ema.report(execution,old,rejections=True)
    row=value['models'][task]
    assert row['matched_ema_recovery'] is None and row['RAW_anchor_comparison'] is None
    assert row['anchor_status']=='unavailable_missing_EMA05_anchor'
    assert 'R50' in row['measurements'] and value['primary']=='RAW'
    assert 'RAW-anchor' in capsys.readouterr().out
    missing=deepcopy(row['measurements'])
    lo=deepcopy(missing);hi=deepcopy(missing)
    lo['summary']['macro_ovr_auc']=.7;hi['summary']['macro_ovr_auc']=.9
    for label in missing['R50']:
        lo['R50'][label]['rejection']=10.;hi['R50'][label]['rejection']=30.
    recovered=ema.recover(missing,lo,hi)
    assert 'R50' in recovered and set(recovered['R50'])==set(science.CLASS_NAMES[1:])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Installed-Weaver CUDA unavailable')
def test_real_installed_weaver_ema_has_no_raw_feedback_and_reloads_exactly(tmp_path):
    from hlt_classification.luka_sixclass_balanced_oscar.model import installed_parity
    from test_luka_sixclass_balanced_oscar import cache
    from test_luka_direct_reconstruction import target
    kernel.configure(1,3)
    tr=cache(rows=144);val=cache(rows=12,role='validation')
    assert installed_parity(tr,device='cuda')['passed']
    task='D20_s20';ctx=Context(0,1,torch.device('cuda'))
    state=cpu(model.fresh(task,4).state_dict())
    control,opt=kernel.build(task,4,ctx,state);net,other=kernel.build(task,4,ctx,state)
    average=readouts.Averages(task);average.enabled=True
    old=SimpleNamespace(readouts=readouts,training=training,model=model,kernel=kernel)
    membership=readouts.membership(tr,np.repeat(np.arange(250,2600,100),6).astype(float),'a'*64)
    ix=np.resize(np.arange(len(tr)),256);raw=tr.batch(ix)
    emb=np.zeros((len(ix),128),np.float32);targets=[target(1+int(i)%4) for i in ix]
    for position in (2.,3.,4.):
        rng=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state(ctx.device).clone()
        kernel.update(control,opt,raw,emb,None,targets,task,ctx,position)
        after=torch.get_rng_state().clone();after_cuda=torch.cuda.get_rng_state(ctx.device).clone()
        torch.set_rng_state(rng);torch.cuda.set_rng_state(cuda,ctx.device)
        kernel.update(net,other,raw,emb,None,targets,task,ctx,position)
        average.update(net,position,len(ix))
        measured=ema.evaluate(old,net,average,tr,val,membership,ctx)
        assert torch.equal(after,torch.get_rng_state()) and torch.equal(after_cuda,torch.cuda.get_rng_state(ctx.device))
        assert ema.equal(control.state_dict(),net.state_dict()) and ema.equal(opt.state_dict(),other.state_dict())
    native=training.readouts_native(measured[2],ctx)
    np.testing.assert_array_equal(training.predict(native,val,ctx),measured[1])
    path=tmp_path/'ema.pt';torch.save(cpu(average.values),path)
    restored=readouts.Averages(task);restored.enabled=True
    restored.restore(torch.load(path,weights_only=True),ctx.device)
    average.update(net,4.5,256);restored.update(net,4.5,256)
    assert ema.equal(average.values,restored.values)


def cpu(value):
    from hlt_classification.luka_fullstat_readout.training import cpu_state
    return cpu_state(value)
