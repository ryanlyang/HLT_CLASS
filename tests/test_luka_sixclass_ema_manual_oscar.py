"""Pending-student upgrades, durable manual finish, and real-Weaver publication."""
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
import hashlib
import json
import subprocess
import pytest
import torch
from hlt_classification.data.cache_contracts import load_json, write_immutable_json, with_content_hash
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_sixclass_ema_ladder_oscar import contracts as old, training, views, execution
from hlt_classification.luka_sixclass_ema_early_oscar import worker as early_worker, campaign as early_campaign
from hlt_classification.luka_sixclass_ema_manual_oscar import (
    contracts as c, campaign, submission, artifacts, controls, completion, worker, inspect, banks)
from test_luka_sixclass_ema_early_oscar import prepare as early_prepare


def prepare(tmp_path, monkeypatch):
    p, early, tr, val, outside, sampler, upstream_jobs = early_prepare(tmp_path, monkeypatch)
    early_worker.run(early, 'finalize_CONCAT', device='cpu')
    root = tmp_path/'manual'; root.mkdir()
    spec = c.artifact('SPEC', parents=dict(parent=early['content_hash']), root=str(root), project=early['project'],
        commit='f'*40, source={}, parent_spec=file_ref(Path(early['root'])/'campaign_spec.json'),
        parent_jobs={r['task']:r['job'] for r in upstream_jobs}, policy=c.policy(), recipe=old.recipe(),
        tasks=c.tasks(), minutes=c.minutes(), storage=dict(reservation_gib=16,declared_available_gib=16),
        **{k:early[k] for k in campaign.SAME})
    write_immutable_json(root/'campaign_spec.json', spec)
    jobs=[dict(task=t,job=str(300+i)) for i,t in enumerate(c.tasks())]
    monkeypatch.setattr(c, 'PARENT_COMMIT', early['commit'])
    check=campaign.check
    monkeypatch.setattr(campaign, 'check', lambda s,**kw:check(s,live=False))
    monkeypatch.setattr(campaign, 'source', lambda *a:{})
    monkeypatch.setattr(submission, 'accepted_jobs', lambda *a,**kw:jobs)
    monkeypatch.setattr(submission, 'validate_stop', lambda *a:None)
    monkeypatch.setattr(worker, 'allocation', lambda s,t,d:next(r['job'] for r in reversed(jobs) if r['task']==t))
    monkeypatch.setattr(worker, 'memory_snapshot', early_worker.memory_snapshot)
    def scheduler(job):
        task=next(r['task'] for r in jobs if r['job']==job)
        return dict(JobId=job,JobState='RUNNING',JobName='luka6mf_'+task,Account='default',QOS='norm-gpu',
            Partition='gpu',WorkDir=spec['project'],Comment=spec['content_hash']+':'+task)
    monkeypatch.setattr(submission, 'scheduler', scheduler)
    return spec,sampler,jobs,early


def scheduler_fixture(tmp_path, monkeypatch):
    parent=dict(root=str(tmp_path/'parent'),project='/original/source',content_hash='a'*64)
    root=tmp_path/'manual';root.mkdir()
    jobs=dict(finalize_CONCAT='200',train_UE100='201',train_DE050='202',train_DE000='203')
    s=dict(root=str(root),project='/new/source',content_hash='b'*64,parent_jobs=jobs,
        storage=dict(declared_available_gib=16),minutes=c.minutes())
    states={j:'PENDING' for j in jobs.values()};events=[]
    def scheduler(job):
        task=next((t for t,j in jobs.items() if j==job),None)
        if task is None:return dict(JobId=job,JobState=states[job])
        return dict(JobId=job,JobState=states[job],JobName='luka6ef_'+task,WorkDir=parent['project'],
            Account='default',Partition='gpu',QOS='norm-gpu',Comment=parent['content_hash']+':'+task)
    def terminal(job):
        if states[job] not in ('COMPLETED','CANCELLED','FAILED'): raise ValueError('Not terminal')
        return [job,states[job],'0:0']
    def run(args,**kw):
        events.append(list(args))
        if args[:2]==['scontrol','hold']:return SimpleNamespace(returncode=0)
        if args[0]=='scancel':
            assert args[1]!='200'
            states[args[1]]='CANCELLED'
            if args[1]=='201':states['202']=states['203']='CANCELLED'
            return SimpleNamespace(returncode=0)
        if args[0]=='sbatch':
            j=str(300+sum(e[0]=='sbatch' for e in events));states[j]='PENDING'
            return SimpleNamespace(returncode=0,stdout=j+'\n',stderr='')
        raise AssertionError(args)
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'parent',lambda *a,**kw:parent)
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'anchor',lambda *a,**kw:dict(receipt=dict(job_id='200')))
    monkeypatch.setattr(campaign,'submission_lock',lambda *a:nullcontext())
    monkeypatch.setattr(campaign,'site',lambda rows:events.append(['dry_review',len(rows)]))
    monkeypatch.setattr(campaign,'terminal',terminal)
    monkeypatch.setattr(submission,'scheduler',scheduler)
    monkeypatch.setattr(submission.subprocess,'run',run)
    return s,states,events


@pytest.mark.parametrize('upstream_state',['PENDING','RUNNING','COMPLETED'])
def test_pending_upgrade_preserves_finalizer_and_afterok(tmp_path,monkeypatch,upstream_state):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch);states['200']=upstream_state
    result=submission.queue(s,execute=True,authorization=c.AUTH)
    assert states['200']==upstream_state
    assert [e for e in events if e[0]=='scancel']==[['scancel','201']]
    submit=[e for e in events if e[0]=='sbatch'];assert len(submit)==3
    assert ('--dependency=afterok:200' in submit[0]) == (upstream_state!='COMPLETED')
    assert '--dependency=afterok:'+result['train_UE100'] in submit[1]
    assert '--dependency=afterok:'+result['train_DE050'] in submit[2]
    events.clear();submission.queue(s,execute=True,authorization=c.AUTH)
    assert not any(e[0] in ('sbatch','scancel','scontrol') for e in events)


@pytest.mark.parametrize('bad',['running_child','finished_child','binding','auth','upstream_failed','dry_review','outputs'])
def test_upgrade_refuses_changed_jobs_before_mutation(tmp_path,monkeypatch,bad):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch);token=c.AUTH
    if bad=='running_child':states['201']='RUNNING'
    if bad=='finished_child':states['202']='COMPLETED'
    if bad=='upstream_failed':states['200']='FAILED'
    if bad=='auth':token='bad'
    if bad=='binding':
        lookup=submission.scheduler
        monkeypatch.setattr(submission,'scheduler',lambda j:dict(lookup(j),Comment='bad'))
    if bad=='dry_review':monkeypatch.setattr(campaign,'site',lambda *a:(_ for _ in ()).throw(ValueError('refused')))
    if bad=='outputs':(tmp_path/'parent/train_UE100/runs/201').mkdir(parents=True)
    with pytest.raises((ValueError,PermissionError)):submission.queue(s,execute=True,authorization=token)
    assert not any(e[0] in ('sbatch','scancel','scontrol') for e in events)


def test_uncertain_submission_and_interrupted_cancellation(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch);run=submission.subprocess.run
    def interrupted(args,**kw):
        value=run(args,**kw)
        if args[0]=='scancel':raise RuntimeError('lost connection')
        return value
    monkeypatch.setattr(submission.subprocess,'run',interrupted)
    with pytest.raises(RuntimeError):submission.queue(s,execute=True,authorization=c.AUTH)
    def uncertain(args,**kw):
        value=run(args,**kw)
        if args[0]=='sbatch':raise RuntimeError('lost submission receipt')
        return value
    monkeypatch.setattr(submission.subprocess,'run',uncertain)
    with pytest.raises(RuntimeError):submission.queue(s,execute=True,authorization=c.AUTH)
    with pytest.raises(ValueError,match='Ambiguous'):submission.queue(s,execute=True,authorization=c.AUTH)
    assert sum(e[0]=='sbatch' for e in events)==1 and states['200']=='PENDING'


def test_three_real_student_workers_manual_finish_and_full_default(tmp_path,monkeypatch,capsys):
    spec,sampler,jobs,early=prepare(tmp_path,monkeypatch)
    original_train=training.train
    desired=dict(UE100=1,DE050=2)  # DE000 keeps the full budget with no request.
    def train(*a,**kw):
        stage=kw['stage'];save=kw['save_epoch']
        reference={}
        if stage=='DE000':
            def record(i,row,state):
                reference[i]=(training.state_hash(state['student']),training.state_hash(state['ema']['model']),row['losses'])
            original_train(*a,**dict(kw,save_epoch=record))
        # The finish CLI runs between committed checks; no direct Slurm changes.
        if desired.get(stage)==1:
            req=controls.finish(spec,stage,job='300')
            assert req['after_check']==0 and controls.finish(spec,stage)==req
        def callback(i,row,state):
            if reference:
                assert reference[i]==(training.state_hash(state['student']),training.state_hash(state['ema']['model']),row['losses'])
            save(i,row,state)
            if desired.get(stage)==i+1: controls.finish(spec,stage)
        return original_train(*a,**dict(kw,save_epoch=callback))
    monkeypatch.setattr(training,'train',train)
    for stage in c.STUDENTS:
        worker.run(spec,'train_'+stage,device='cpu')
        result=artifacts.completed(spec,stage)
        n=desired.get(stage,40)
        assert result['report']['passes']==n and result['report']['full_epochs']==n/2
        assert result['report']['termination']['reason']==('operator_request' if stage in desired else 'budget_complete')
        assert controls.status(spec,stage)['result_published']
        with pytest.raises(ValueError):training.validate_report(result['report'],stage,result['receipt']['fit_parents'],12,sampler)
        if stage in desired:
            assert controls.finish(spec,stage)['after_check']==n-1
        else:
            with pytest.raises(ValueError,match='already finished'):controls.finish(spec,stage)
        if stage!='DE000':
            cache=views.load(spec,stage,None)[0]['train']
            bank=banks.Bank(result['folder']/'bank',cache,stage,result['refs'],spec)
            assert bank.manifest['selection']['check_index']==result['report']['ema_selected_pass']
            assert bank.manifest['teacher_readout']=='ema'
    value=inspect.results(spec);inspect.print_results(value);inspect.progress(spec,'DE000')
    assert set(value['readouts']['ema'])==set(old.STAGES)
    assert 'FULL VALIDATION' in capsys.readouterr().out
    upstream=campaign.anchor(spec,'CONCAT')
    target=upstream['folder']/'bank/targets.npy';saved=target.read_bytes()
    target.write_bytes(saved+b'corrupt')
    with pytest.raises(ValueError):campaign.anchor(spec,'CONCAT')
    target.write_bytes(saved)


@pytest.mark.parametrize('failure',['after_commit','during_export'])
def test_finish_crash_retry_takes_no_additional_updates(tmp_path,monkeypatch,failure):
    spec,sampler,jobs,early=prepare(tmp_path,monkeypatch)
    original=training.train
    def train(*a,**kw):
        controls.finish(spec,'UE100')
        return original(*a,**kw)
    monkeypatch.setattr(training,'train',train)
    save=artifacts.save_epoch;publish=worker.publish_predictions
    if failure=='after_commit':
        def fail(*a,**kw):save(*a,**kw);raise RuntimeError('crash after commit')
        monkeypatch.setattr(artifacts,'save_epoch',fail)
    else:monkeypatch.setattr(worker,'publish_predictions',lambda *a:(_ for _ in ()).throw(RuntimeError('export interrupted')))
    with pytest.raises(RuntimeError):worker.run(spec,'train_UE100',device='cpu')
    parents,rows,records=controls.history(spec,'UE100');assert len(rows)==1
    old_hash=records[0]['state']['sha256']
    jobs.append(dict(task='train_UE100',job='310'))
    monkeypatch.setattr(artifacts,'save_epoch',save);monkeypatch.setattr(worker,'publish_predictions',publish)
    monkeypatch.setattr(training,'train',lambda *a,**kw:pytest.fail('No scientific training on export retry'))
    worker.run(spec,'train_UE100',device='cpu')
    done=artifacts.completed(spec,'UE100')
    assert done['report']['passes']==1 and done['receipt']['job_id']=='310'
    assert controls.history(spec,'UE100')[2][0]['state']['sha256']==old_hash


def test_frozen_donor_inventory():
    data=load_json(Path(campaign.__file__).with_name('donors.json'))
    assert data['donor_commit']==c.PARENT_COMMIT
    for path,digest in data['files'].items():
        current=Path(path).read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(current).hexdigest()==digest,path


def test_request_binding_validation_and_late_refusal(tmp_path,monkeypatch):
    spec=dict(root=str(tmp_path),content_hash='a'*64,project='/new/source')
    parents=dict(spec=spec['content_hash']);records=[];rows=[]
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(controls,'history',lambda *a:(parents,rows,records))
    monkeypatch.setattr(submission,'accepted_jobs',lambda *a:[dict(task='train_UE100',job='300')])
    expected=dict(JobId='300',JobState='RUNNING',JobName='luka6mf_train_UE100',Account='default',QOS='norm-gpu',
        Partition='gpu',WorkDir=spec['project'],Comment=spec['content_hash']+':train_UE100')
    monkeypatch.setattr(submission,'scheduler',lambda *a:expected)
    write_immutable_json(tmp_path/'train_UE100/runs/300/fit_binding.json',c.artifact('FIT_BINDING',parents=parents,stage='UE100',job_id='300'))
    with pytest.raises(ValueError,match='latest'):controls.finish(spec,'UE100',job='999')
    expected['JobState']='PENDING'
    with pytest.raises(ValueError,match='running'):controls.finish(spec,'UE100')
    expected['JobState']='RUNNING'
    request=controls.finish(spec,'UE100');path=tmp_path/'controls/UE100/request.json'
    for bad in (dict(stage='DE050'),dict(job_id='999'),dict(after_check=40),dict(after_commit='bad')):
        path.write_text(json.dumps(with_content_hash(dict(request,**bad))))
        with pytest.raises(ValueError):controls.request_record(spec,'UE100',records)
    path.write_text(json.dumps(request))
    assert controls.finish(spec,'UE100')==request
    with pytest.raises(PermissionError):controls.finish(spec,'CONCAT')
    monkeypatch.setattr(controls,'request_record',lambda *a:None)
    rows.extend([{}]*40)
    with pytest.raises(ValueError,match='already finished'):controls.finish(spec,'UE100')


def test_control_lock_serializes_boundary_and_operator(tmp_path):
    import threading
    spec=dict(root=str(tmp_path));started=threading.Event();entered=threading.Event();errors=[]
    def other():
        started.set()
        try:
            with controls.lock(spec,'UE100'):entered.set()
        except BaseException as exc:errors.append(exc)
    with controls.lock(spec,'UE100'):
        thread=threading.Thread(target=other);thread.start()
        assert started.wait(2)
        assert not entered.wait(.2)
    thread.join(5)
    assert not thread.is_alive() and not errors and entered.is_set()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA acceptance requires a GPU')
def test_real_cuda_manual_student_selected_reload_and_bank(tmp_path,monkeypatch):
    import numpy as np
    from hlt_classification.luka_sixclass_ema_ladder_oscar import model
    spec,sampler,jobs,early=prepare(tmp_path,monkeypatch)
    train=training.train
    def with_request(*a,**kw):
        controls.finish(spec,'UE100')
        return train(*a,**kw)
    monkeypatch.setattr(training,'train',with_request)
    worker.run(spec,'train_UE100',device='cuda:0')
    result=artifacts.completed(spec,'UE100');assert result['report']['passes']==1
    cache=views.load(spec,'UE100',None)[0]['train']
    bank=banks.Bank(result['folder']/'bank',cache,'UE100',result['refs'],spec)
    native=model.new_model('UE100').deployed().cuda().eval().requires_grad_(False)
    native.load_state_dict(torch.load(result['refs']['checkpoint']['path'],weights_only=True))
    ix=np.arange(min(len(cache),old.EXPORT_BATCH))
    with torch.inference_mode():
        logits=model.forward(native,cache.batch(ix),'cuda:0',bf16=True)
    np.testing.assert_allclose(bank.probabilities[ix],(logits.float()/2).softmax(-1).cpu().numpy(),rtol=0,atol=2e-6)
