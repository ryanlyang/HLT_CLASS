"""Operator early finalization, immutable cut, zero-update export and unchanged tail."""
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import subprocess
import numpy as np
import pytest
import torch
from hlt_classification.data.cache_contracts import load_json, write_immutable_json, with_content_hash, sha256_file
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_sixclass_ema_ladder_oscar import (
    contracts as old, training, model, worker as parent_worker, artifacts as parent_artifacts,
    campaign as parent_campaign, views, execution)
from hlt_classification.luka_sixclass_ema_early_oscar import (
    contracts as c, campaign, cut, artifacts, banks, worker, submission, inspect)
from test_luka_sixclass_ema_ladder_oscar import worker_fixture


def prepare(tmp_path, monkeypatch, *, anchors=True, checks=4, concat_device='cpu'):
    p, tr, val, sampler, parent_jobs = worker_fixture(tmp_path/'parent', monkeypatch)
    if anchors:
        for stage in c.ANCHORS:
            parent_worker.run(p, 'train_'+stage, device='cpu')
    caches, _ = views.load(p, 'CONCAT', None)
    tr, val, outside = (caches[x] for x in ('train', 'validation', 'outside_validation'))
    folder = Path(p['root'])/'train_CONCAT/runs/102'
    folder.mkdir(parents=True, exist_ok=False)
    parents = parent_artifacts.fit_parents(p, 'CONCAT', {})
    def save(i, row, state):
        parent_artifacts.save_epoch(p['root'], folder, 'CONCAT', i, row, state, parents, '102')
    training.train(tr, val, banks={}, sampler=sampler, stage='CONCAT', parents=parents,
        device=concat_device, save_epoch=save, outside=outside, stop_check=checks,
        **execution.model_options(p, 'CONCAT'))
    frozen = cut.capture(p, '102')
    root = tmp_path/'recovery'; root.mkdir()
    fields = {k:p[k] for k in ('dataset','environment_dir','environment','backend','foundation_producer',
        'population','population_root','counts','cpus','memory_mb','preparation_workers','candidate_workers',
        'gpu','execution_site','transfer_manifest_sha256')}
    spec = c.artifact('SPEC', parents=dict(parent=p['content_hash']), root=str(root), project=p['project'],
        commit='e'*40, source={}, parent_spec=file_ref(Path(p['root'])/'campaign_spec.json'),
        parent_jobs={r['task']:r['job'] for r in parent_jobs},
        anchors={s:file_ref(Path(p['root'])/('train_'+s)/'result.json') for s in c.ANCHORS} if anchors else {},
        cut=frozen, policy=c.policy(), recipe=old.recipe(), tasks=c.tasks(), minutes=c.minutes(),
        storage=dict(reservation_gib=c.RESULT_GIB,declared_available_gib=16), **fields)
    write_immutable_json(root/'campaign_spec.json', spec)
    accepted = [dict(task=t,job=str(200+i)) for i,t in enumerate(c.tasks())]
    monkeypatch.setattr(c,'REQUIRED_PARENT_COMMIT',p['commit'])
    check = campaign.check
    monkeypatch.setattr(campaign,'check',lambda s,**kw:check(s,live=False))
    monkeypatch.setattr(campaign,'source',lambda *a:{})
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:{})
    monkeypatch.setattr(submission,'accepted_jobs',lambda *a,**kw:accepted)
    monkeypatch.setattr(submission,'validate_stop',lambda *a:None)
    monkeypatch.setattr(worker,'allocation',lambda s,t,d:next(r['job'] for r in reversed(accepted) if r['task']==t))
    monkeypatch.setattr(worker,'memory_snapshot',parent_worker.memory_snapshot)
    def acceptance(s,*a):
        return c.artifact('EXPORT_ACCEPTANCE',parents=dict(spec=s['content_hash'],cut=s['cut']['content_hash']),
            installed_weaver_parity=dict(test=True),full_support_verified=True,scientific_optimizer_updates=0,
            raw_state_sha256=s['cut']['raw_state_sha256'],ema_state_sha256=s['cut']['ema_state_sha256'],
            memory=dict(peak_rss_bytes=1024,gpu_peak_bytes=0),gpu_total_bytes=None,timing=worker.export_estimate(1,.001,.001))
    monkeypatch.setattr(worker,'export_acceptance',acceptance)
    return p,spec,tr,val,outside,sampler,accepted


def scheduler_fixture(tmp_path, monkeypatch):
    p=dict(root=str(tmp_path/'parent'),project='/original/source',content_hash='a'*64)
    root=tmp_path/'new';root.mkdir()
    jobs={f'train_{s}':str(100+i) for i,s in enumerate(old.STAGES)}
    spec=dict(root=str(root),project='/new/source',content_hash='b'*64,parent_jobs=jobs,
        cut=dict(content_hash='c'*64,cursor=dict(epoch_fraction=8.),checks=16),
        storage=dict(declared_available_gib=16),minutes=c.minutes())
    states={jobs[t]:'RUNNING' if t=='train_CONCAT' else 'PENDING' for t in jobs}
    events=[]
    def scheduler(job):
        task=next((t for t,j in jobs.items() if j==job),None)
        if task is None:return dict(JobId=job,JobState=states[job])
        return dict(JobId=job,JobState=states[job],JobName='luka6ema_'+task,
            WorkDir=p['project'],Account='default',Partition='gpu',QOS='norm-gpu',Comment=p['content_hash']+':'+task)
    def terminal(job):
        if states[job] not in ('COMPLETED','CANCELLED','FAILED'):raise ValueError('Not terminal')
        return [job,states[job],'0:0']
    def run(args,**kwargs):
        events.append(list(args))
        if args[:2]==['scontrol','hold']:return SimpleNamespace(returncode=0)
        if args[0]=='scancel':
            states[args[1]]='CANCELLED'
            if args[1]==jobs['train_UE100']:
                states[jobs['train_DE050']]=states[jobs['train_DE000']]='CANCELLED'
            return SimpleNamespace(returncode=0)
        if args[0]=='sbatch':
            job=str(200+sum(e[0]=='sbatch' for e in events));states[job]='PENDING'
            return SimpleNamespace(returncode=0,stdout=job+'\n',stderr='')
        raise AssertionError(args)
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'parent',lambda *a,**kw:p)
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'anchor',lambda *a,**kw:events.append(['authenticate_anchor',a[1]]))
    monkeypatch.setattr(campaign,'submission_lock',lambda *a:nullcontext())
    monkeypatch.setattr(campaign,'site',lambda rows:events.append(['dry_review',len(rows)]))
    monkeypatch.setattr(campaign,'terminal',terminal)
    monkeypatch.setattr(submission,'scheduler',scheduler)
    monkeypatch.setattr(submission.subprocess,'run',run)
    monkeypatch.setattr(cut,'validate',lambda *a,**kw:([],[]))
    return spec,states,events


def test_exact_cancellation_auto_cancel_and_idempotent_submission(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    result=submission.queue(s,execute=True,authorization=c.AUTH)
    assert len(result)==4
    first_hold=next(i for i,e in enumerate(events) if e[0]=='scontrol')
    assert events[0]==['dry_review',4]
    assert all(events.index(['authenticate_anchor',a])<first_hold for a in c.ANCHORS)
    assert [e for e in events if e[0]=='scancel']==[['scancel','103'],['scancel','102']]
    assert all(states[s['parent_jobs'][t]]=='CANCELLED' for t in ('train_CONCAT','train_UE100','train_DE050','train_DE000'))
    submit=[e for e in events if e[0]=='sbatch']
    assert '--dependency=afterok:'+result['finalize_CONCAT'] in submit[1]
    assert submission.validate_stop(s)['jobs']['train_CONCAT']=='102'
    events.clear()
    assert submission.queue(s,execute=True,authorization=c.AUTH)==result
    assert not any(e[0] in ('sbatch','scancel','scontrol') for e in events)


@pytest.mark.parametrize('bad',['running_child','binding','auth','corrupt_cut','dry_review'])
def test_reject_before_any_job_mutation(tmp_path,monkeypatch,bad):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    token=c.AUTH
    if bad=='running_child':states['103']='RUNNING'
    if bad=='binding':
        lookup=submission.scheduler
        monkeypatch.setattr(submission,'scheduler',lambda j:dict(lookup(j),Comment='wrong'))
    if bad=='auth':token='wrong'
    if bad=='corrupt_cut':monkeypatch.setattr(cut,'validate',lambda *a,**kw:(_ for _ in ()).throw(ValueError('corrupt')))
    if bad=='dry_review':monkeypatch.setattr(campaign,'site',lambda *a:(_ for _ in ()).throw(ValueError('site refused')))
    with pytest.raises((ValueError,PermissionError)):submission.queue(s,execute=True,authorization=token)
    assert not any(e[0] in ('sbatch','scancel','scontrol') for e in events)


def test_interrupted_stop_resumes_and_tampered_cancel_rejected(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    run=submission.subprocess.run
    def interrupted(args,**kwargs):
        if args==['scancel','102']:raise RuntimeError('disconnected')
        return run(args,**kwargs)
    monkeypatch.setattr(submission.subprocess,'run',interrupted)
    with pytest.raises(RuntimeError,match='disconnected'):submission.queue(s,execute=True,authorization=c.AUTH)
    assert states['103']==states['104']==states['105']=='CANCELLED' and states['102']=='RUNNING'
    path=Path(s['root'])/'parent_stop/train_DE050.cancel.json'
    valid=path.read_bytes();value=load_json(path)
    path.write_text(json.dumps(with_content_hash(dict(value,job='999'))))
    monkeypatch.setattr(submission.subprocess,'run',run)
    with pytest.raises(ValueError,match='intent differs'):submission.queue(s,execute=True,authorization=c.AUTH)
    path.write_bytes(valid)
    assert len(submission.queue(s,execute=True,authorization=c.AUTH))==4


def test_ambiguous_submission_never_resubmits(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    run=submission.subprocess.run
    def ambiguous(args,**kwargs):
        value=run(args,**kwargs)
        if args[0]=='sbatch':raise RuntimeError('lost receipt')
        return value
    monkeypatch.setattr(submission.subprocess,'run',ambiguous)
    with pytest.raises(RuntimeError):submission.queue(s,execute=True,authorization=c.AUTH)
    with pytest.raises(ValueError,match='Ambiguous'):submission.queue(s,execute=True,authorization=c.AUTH)
    assert sum(e[0]=='sbatch' for e in events)==1


def test_quota_never_credits_abandoned_or_parent_files(tmp_path):
    path=tmp_path/'train_CONCAT/runs/200/selected.pt';path.parent.mkdir(parents=True);path.write_bytes(b'abandoned')
    assert campaign.committed_bytes(tmp_path)==0
    marker=tmp_path/'train_UE100/checks/01.json'
    payload=tmp_path/'train_UE100/runs/201/checks/01/state.pt';payload.parent.mkdir(parents=True);payload.write_bytes(b'committed')
    write_immutable_json(marker,c.artifact('CHECK_COMMIT',state=file_ref(payload)))
    assert campaign.committed_bytes(tmp_path)==9
    wrong=tmp_path.parent/'outside.pt';wrong.write_bytes(b'bad')
    marker.write_text(json.dumps(c.artifact('CHECK_COMMIT',state=file_ref(wrong))))
    with pytest.raises(ValueError,match='quota'):campaign.committed_bytes(tmp_path)


def test_zero_update_concat_then_three_real_student_workers(tmp_path,monkeypatch,capsys):
    p,s,tr,val,outside,sampler,jobs=prepare(tmp_path,monkeypatch)
    before={str(x):sha256_file(x) for x in Path(p['root']).rglob('*') if x.is_file()}
    original_train=training.train
    with monkeypatch.context() as guard:
        guard.setattr(training,'train',lambda *a,**kw:pytest.fail('CONCAT finalization must never train'))
        guard.setattr(torch.optim.AdamW,'step',lambda *a,**kw:pytest.fail('No optimizer step in CONCAT export'))
        worker.run(s,'finalize_CONCAT',device='cpu')
    result=artifacts.completed(s,'CONCAT')
    assert result['report']['passes']==4 and result['report']['full_epochs']==2
    assert result['report']['planned_full_epochs']==20 and result['report']['finalization_optimizer_updates']==0
    assert not (Path(s['root'])/'train_CONCAT/checks').exists()
    assert before=={str(x):sha256_file(x) for x in Path(p['root']).rglob('*') if x.is_file()}
    bank=banks.Bank(result['folder']/'bank',tr,'CONCAT',result['refs'],s)
    assert bank.manifest['teacher_readout']=='ema'
    assert bank.manifest['selection']['state_sha256']==s['cut']['ema_state_sha256']
    for stage in ('UE100','DE050','DE000'):
        if stage=='UE100':
            with monkeypatch.context() as fail:
                fail.setattr(banks,'export',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('rung export interrupted')))
                with pytest.raises(RuntimeError,match='rung export interrupted'):worker.run(s,'train_'+stage,device='cpu')
            jobs.append(dict(task='train_UE100',job='301'))
            with monkeypatch.context() as guard:
                guard.setattr(torch.optim.AdamW,'step',lambda *a,**kw:pytest.fail('Completed rung export retry must not train'))
                worker.run(s,'train_'+stage,device='cpu')
        else:
            worker.run(s,'train_'+stage,device='cpu')
        published=artifacts.completed(s,stage)
        assert published['report']['passes']==40 and published['report']['full_epochs']==20
        assert published['report']['validation_history'][-1]['update']==80
    summary=inspect.results(s)
    assert summary['matched_ema_anchors']
    assert set(summary['readouts'])=={'normal','ema'}
    assert all(len(x)==6 for x in summary['readouts'].values())
    for kind in ('normal','ema'):
        assert summary['readouts'][kind]['M0HLT']['recovery_percent']['in_range']['macro_ovr_auc'] in (0,None)
    inspect.print_results(summary)
    assert 'Manual CONCAT early finalization' in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Requires installed-Weaver CUDA')
def test_real_cuda_zero_update_finalizer_and_selected_ema_bank(tmp_path,monkeypatch):
    acceptance=worker.export_acceptance
    p,s,tr,*_=prepare(tmp_path,monkeypatch,concat_device='cuda:0')
    monkeypatch.setattr(worker,'export_acceptance',acceptance)
    monkeypatch.setattr(worker,'memory_snapshot',lambda _:dict(rss_bytes=2**30,peak_rss_bytes=2**30,
        gpu_peak_bytes=torch.cuda.max_memory_allocated()))
    monkeypatch.setattr(training,'train',lambda *a,**kw:pytest.fail('Finalization must not train'))
    monkeypatch.setattr(torch.optim.AdamW,'step',lambda *a,**kw:pytest.fail('Finalization must not update'))
    worker.run(s,'finalize_CONCAT',device='cuda:0')
    result=artifacts.completed(s,'CONCAT')
    proof=load_json(result['folder']/'startup.json')
    worker.validate_export_acceptance(s,proof)
    assert proof['scientific_optimizer_updates']==0 and proof['installed_weaver_parity']
    bank=banks.Bank(result['folder']/'bank',tr,'CONCAT',result['refs'],s)
    native=model.new_model('CONCAT',**execution.model_options(s,'CONCAT')).deployed().cuda().eval().requires_grad_(False)
    native.load_state_dict(torch.load(result['refs']['checkpoint']['path'],weights_only=True))
    ix=np.arange(min(len(tr),banks.EXPORT_BATCH))
    # BF16 kernels depend on batch shape; compare the exact production export batch.
    with torch.inference_mode():
        logits=model.forward(native,tr.batch(ix),'cuda:0',bf16=True)
    np.testing.assert_allclose(bank.probabilities[ix],(logits.float()/2).softmax(-1).cpu().numpy(),rtol=0,atol=2e-6)


def test_frozen_prefix_ignores_later_parent_checks_and_detects_corruption(tmp_path,monkeypatch):
    p,s,tr,val,outside,sampler,jobs=prepare(tmp_path,monkeypatch,anchors=False)
    rows,records=cut.validate(s['cut'],p,payloads=True)
    parents=parent_artifacts.fit_parents(p,'CONCAT',{})
    resume=parent_artifacts.restore(p,'CONCAT',parents,sampler)
    folder=Path(p['root'])/'train_CONCAT/runs/102'
    def save(i,row,state):parent_artifacts.save_epoch(p['root'],folder,'CONCAT',i,row,state,parents,'102')
    training.train(tr,val,banks={},sampler=sampler,stage='CONCAT',parents=parents,device='cpu',
        save_epoch=save,outside=outside,stop_check=6,resume=resume,**execution.model_options(p,'CONCAT'))
    assert len(cut.validate(s['cut'],p,payloads=True)[0])==4
    assert len(parent_artifacts.history(p,'CONCAT',parents)[0])==6
    target=Path(records[0]['state']['path']);target.write_bytes(target.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='bytes differ'):cut.validate(s['cut'],p,payloads=True)


def test_distinct_raw_ema_selection_and_partial_report_rejected_by_original(tmp_path,monkeypatch):
    p,s,*_=prepare(tmp_path,monkeypatch,anchors=False)
    # Forge only fixture metric values (and hashes) to force independent maxima.
    for i in range(1,5):
        path=Path(p['root'])/'train_CONCAT/checks'/f'{i:02d}.json'
        r=load_json(path)
        r['row']['validation']['macro_ovr_auc']=.9 if i==2 else .8
        r['row']['ema']['validation']['macro_ovr_auc']=.92 if i==3 else .81
        path.write_text(json.dumps(with_content_hash(r)))
    frozen=cut.capture(p,'102'); assert (frozen['selected_pass'],frozen['ema_selected_pass'])==(2,3)
    rows,_=cut.validate(frozen,p,payloads=True)
    s=dict(s,cut=frozen);parents=artifacts.fit_parents(s,'CONCAT',{})
    report=cut.make_report(frozen,rows,parents)
    cut.validate_report(report,'CONCAT',parents,old.COUNTS['validation'])
    assert report['selected_epoch']==1 and report['ema_selected_epoch']==1.5
    with pytest.raises(ValueError):training.validate_report(report,'CONCAT',parents,old.COUNTS['validation'])
    broken=with_content_hash(dict(report,full_epochs=20))
    with pytest.raises(ValueError,match='semantics'):cut.validate_report(broken,'CONCAT',parents,old.COUNTS['validation'])


def test_export_failure_retry_uses_same_cut_without_training(tmp_path,monkeypatch):
    p,s,tr,val,outside,sampler,jobs=prepare(tmp_path,monkeypatch)
    export=banks.export
    monkeypatch.setattr(banks,'export',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('export interruption')))
    with pytest.raises(RuntimeError,match='export interruption'):worker.run(s,'finalize_CONCAT',device='cpu')
    assert not (Path(s['root'])/'train_CONCAT/result.json').exists()
    monkeypatch.setattr(banks,'export',export)
    jobs.append(dict(task='finalize_CONCAT',job='300'))
    monkeypatch.setattr(training,'train',lambda *a,**kw:pytest.fail('No scientific training on export retry'))
    worker.run(s,'finalize_CONCAT',device='cpu')
    result=artifacts.completed(s,'CONCAT')
    assert result['receipt']['job_id']=='300' and result['report']['cut']==s['cut']
    assert (Path(s['root'])/'train_CONCAT/runs/200/failure.json').exists()


def test_changed_selected_prediction_blocks_publication(tmp_path,monkeypatch):
    p,s,*_=prepare(tmp_path,monkeypatch)
    predict=training.predict
    monkeypatch.setattr(training,'predict',lambda *a,**kw:np.roll(predict(*a,**kw),1,axis=1))
    with pytest.raises(ValueError,match='reload differs'):worker.run(s,'finalize_CONCAT',device='cpu')
    assert not (Path(s['root'])/'train_CONCAT/result.json').exists()


def test_raw_teacher_cannot_be_mislabeled_ema(tmp_path,monkeypatch):
    p,s,tr,*_=prepare(tmp_path,monkeypatch)
    worker.run(s,'finalize_CONCAT',device='cpu')
    r=artifacts.completed(s,'CONCAT')
    wrong=dict(r['refs'],checkpoint=r['receipt']['files']['checkpoint'])
    with pytest.raises(ValueError,match='selected EMA'):banks.selected_teacher(s,'CONCAT',wrong)


def test_dag_and_loss_schedule_unchanged():
    assert c.tasks()==dict(finalize_CONCAT=[],train_UE100=['finalize_CONCAT'],
        train_DE050=['train_UE100'],train_DE000=['train_DE050'])
    assert c.minutes()['finalize_CONCAT']==1440
    assert all(c.minutes()['train_'+x]==2880 for x in ('UE100','DE050','DE000'))
    assert old.recipe()['batch_size']==256 and old.learning_rate(2)==1e-4
    assert old.learning_rate(20)==5e-6 and old.DRAWS==2488148 and old.CHECKS==40


def test_export_budget_has_no_remaining_training():
    x=worker.export_estimate(4*3600,.13,.2)
    assert x['scientific_optimizer_updates']==0 and x['conservative_minutes']<1440
    for value in (0,float('nan'),-1):
        with pytest.raises(ValueError):worker.export_estimate(1,value,.2)


def test_shell_syntax_and_frozen_donors():
    project=Path(__file__).resolve().parents[1]
    bash=Path('C:/Program Files/Git/bin/bash.exe')
    for name in ('scripts/queue_luka_sixclass_ema_early_oscar.sh',
                 'scripts/launch_luka_sixclass_ema_early_oscar.sh','sbatch/run_luka_sixclass_ema_early_oscar.sh'):
        subprocess.run([str(bash),'-n',str(project/name)],check=True)
    manifest=load_json(Path(c.__file__).with_name('donors.json'))
    assert manifest['donor_commit']==c.REQUIRED_PARENT_COMMIT
    for name,digest in manifest['files'].items():
        blob=subprocess.check_output(['git','show',manifest['donor_commit']+':'+name],cwd=project)
        assert hashlib.sha256(blob).hexdigest()==digest
        assert (project/name).read_bytes().replace(b'\r\n',b'\n')==blob.replace(b'\r\n',b'\n')
    text=(project/'sbatch/run_luka_sixclass_ema_early_oscar.sh').read_text()
    assert 'source "$PROJECT_DIR/sbatch/' in text and 'exec "$ENV_DIR/bin/python"' in text
