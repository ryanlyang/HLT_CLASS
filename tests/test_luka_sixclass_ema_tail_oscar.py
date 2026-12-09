"""Fresh all-EMA tail, immutable completed teachers and non-destructive queueing."""
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
import hashlib
import json
import pytest
import torch
from hlt_classification.data.cache_contracts import load_json, write_immutable_json, with_content_hash
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_sixclass_ema_ladder_oscar import contracts as old, training, views, execution
from hlt_classification.luka_sixclass_ema_early_oscar import worker as early_worker
from hlt_classification.luka_sixclass_ema_tail_oscar import (
    contracts as c, campaign, submission, artifacts, controls, completion, worker, inspect, banks)
from test_luka_sixclass_ema_early_oscar import prepare as early_prepare


def prepare(tmp_path, monkeypatch):
    p, early, tr, val, outside, sampler, upstream_jobs = early_prepare(tmp_path, monkeypatch)
    early_worker.run(early, 'finalize_CONCAT', device='cpu')
    root = tmp_path/'tail'; root.mkdir()
    spec = c.artifact('SPEC', parents=dict(parent=early['content_hash']), root=str(root), project=early['project'],
        commit='f'*40, source={}, parent_spec=file_ref(Path(early['root'])/'campaign_spec.json'),
        upstream=campaign.capture_upstream(early), policy=c.policy(), recipe=old.recipe(),
        tasks=c.tasks(), minutes=c.minutes(), storage=dict(reservation_gib=16,declared_available_gib=16),
        **{k:early[k] for k in campaign.SAME})
    write_immutable_json(root/'campaign_spec.json', spec)
    jobs=[dict(task=t,job=str(300+i)) for i,t in enumerate(c.tasks())]
    monkeypatch.setattr(c, 'PARENT_COMMIT', early['commit'])
    check=campaign.check
    monkeypatch.setattr(campaign, 'check', lambda s,**kw:check(s,live=False))
    monkeypatch.setattr(campaign, 'source', lambda *a:{})
    monkeypatch.setattr(submission, 'accepted_jobs', lambda *a,**kw:jobs)
    monkeypatch.setattr(worker, 'allocation', lambda s,t,d:next(r['job'] for r in reversed(jobs) if r['task']==t))
    monkeypatch.setattr(worker, 'memory_snapshot', early_worker.memory_snapshot)
    def scheduler(job):
        task=next(r['task'] for r in jobs if r['job']==job)
        return dict(JobId=job,JobState='RUNNING',JobName='luka6et_'+task,Account='default',QOS='norm-gpu',
            Partition='gpu',WorkDir=spec['project'],Comment=spec['content_hash']+':'+task)
    monkeypatch.setattr(submission, 'scheduler', scheduler)
    return spec,sampler,jobs,early


def scheduler_fixture(tmp_path, monkeypatch):
    root=tmp_path/'tail'; root.mkdir()
    s=dict(root=str(root),project='/new/source',content_hash='b'*64,
        storage=dict(declared_available_gib=16),minutes=c.minutes())
    states={'10243899':'RUNNING', '10233735':'COMPLETED'};events=[];tasks={}
    def scheduler(job):
        assert job not in ('10243899','10233735'), 'Never query unrelated jobs'
        task=tasks[job]
        return dict(JobId=job,JobState=states[job],JobName='luka6et_'+task,
            WorkDir=s['project'],Account='default',Partition='gpu',QOS='norm-gpu',
            Comment=s['content_hash']+':'+task)
    def terminal(job):
        assert job not in ('10243899','10233735')
        if states[job] not in ('COMPLETED','CANCELLED','FAILED'):raise ValueError('Not terminal')
        return [job,states[job],'0:0' if states[job]=='COMPLETED' else '1:0']
    def run(args,**kw):
        assert args[0]=='sbatch', 'No scheduler mutations except new submissions'
        events.append(list(args));job=str(300+len(tasks))
        tasks[job]=args[-1];states[job]='PENDING'
        return SimpleNamespace(returncode=0,stdout=job+'\n',stderr='')
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'anchor',lambda s,stage,**kw:events.append(['authenticate',stage]))
    monkeypatch.setattr(campaign,'submission_lock',lambda *a:nullcontext())
    monkeypatch.setattr(campaign,'site',lambda rows:events.append(['dry_review',len(rows)]))
    monkeypatch.setattr(campaign,'terminal',terminal)
    monkeypatch.setattr(submission,'scheduler',scheduler)
    monkeypatch.setattr(submission.subprocess,'run',run)
    return s,states,events


def test_fresh_three_job_chain_preserves_existing_jobs_and_reentry(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    jobs=submission.queue(s,execute=True,authorization=c.AUTH)
    assert states['10243899']=='RUNNING' and states['10233735']=='COMPLETED'
    commands=[e for e in events if e[0]=='sbatch'];assert len(commands)==3
    assert not any(a.startswith('--dependency=') for a in commands[0])
    assert '--dependency=afterok:'+jobs['train_UE100'] in commands[1]
    assert '--dependency=afterok:'+jobs['train_DE050'] in commands[2]
    assert events.index(['dry_review',3]) < events.index(commands[0])
    assert all(events.index(['authenticate',s]) < events.index(commands[0]) for s in c.REUSED)
    events.clear();submission.queue(s,execute=True,authorization=c.AUTH)
    assert not any(e[0]=='sbatch' for e in events)
    with pytest.raises(ValueError,match='terminal'):
        submission.queue(s,execute=True,authorization=c.AUTH,retry=True)


@pytest.mark.parametrize('bad',['auth','bank','review','quota'])
def test_refuses_before_new_submission(tmp_path,monkeypatch,bad):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    def fail(*a,**kw):raise ValueError('injected failure')
    if bad=='bank':monkeypatch.setattr(campaign,'anchor',fail)
    if bad=='review':monkeypatch.setattr(campaign,'site',fail)
    if bad=='quota':monkeypatch.setattr(campaign,'storage',fail)
    with pytest.raises((PermissionError,ValueError)):
        submission.queue(s,execute=True,authorization='wrong' if bad=='auth' else c.AUTH)
    assert not any(e[0]=='sbatch' for e in events)


def test_dry_review_has_no_writes(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    plan=submission.queue(s)
    assert len(plan['commands'])==3 and plan['existing_jobs_preserved']
    assert not list(Path(s['root']).iterdir())
    assert not any(e[0]=='sbatch' for e in events)


def test_ambiguous_submission_never_duplicates(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch);run=submission.subprocess.run
    def uncertain(*a,**kw):
        run(*a,**kw);raise RuntimeError('Lost receipt')
    monkeypatch.setattr(submission.subprocess,'run',uncertain)
    with pytest.raises(RuntimeError):submission.queue(s,execute=True,authorization=c.AUTH)
    with pytest.raises(ValueError,match='Ambiguous'):
        submission.queue(s,execute=True,authorization=c.AUTH,retry=True)
    assert sum(e[0]=='sbatch' for e in events)==1


def test_partial_submission_resumes_after_durable_accepted_receipt(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    publish=submission.write_immutable_json
    def interrupted(path,value):
        publish(path,value)
        if path.name=='train_UE100.submitted.json':
            raise RuntimeError('Launcher interrupted after accepted receipt')
    monkeypatch.setattr(submission,'write_immutable_json',interrupted)
    with pytest.raises(RuntimeError,match='Launcher interrupted'):
        submission.queue(s,execute=True,authorization=c.AUTH)
    assert len(submission.accepted_jobs(s))==1
    monkeypatch.setattr(submission,'write_immutable_json',publish)
    jobs=submission.queue(s,execute=True,authorization=c.AUTH)
    commands=[e for e in events if e[0]=='sbatch']
    assert [x[-1] for x in commands]==list(c.tasks())
    assert '--dependency=afterok:'+jobs['train_UE100'] in commands[1]
    assert '--dependency=afterok:'+jobs['train_DE050'] in commands[2]


def test_retry_reuses_completed_stage_and_only_queues_unfinished(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    jobs=submission.queue(s,execute=True,authorization=c.AUTH)
    for job in jobs.values():states[job]='CANCELLED'
    states[jobs['train_UE100']]='COMPLETED'
    path=Path(s['root'])/'train_UE100/result.json';path.parent.mkdir();path.write_text('{}')
    monkeypatch.setattr(artifacts,'completed',lambda *a:dict(receipt=dict(job_id=jobs['train_UE100'])))
    events.clear();result=submission.queue(s,execute=True,authorization=c.AUTH,retry=True)
    commands=[e for e in events if e[0]=='sbatch']
    assert [x[-1] for x in commands]==['train_DE050','train_DE000']
    assert not any(x.startswith('--dependency=') for x in commands[0])
    assert '--dependency=afterok:'+result['train_DE050'] in commands[1]


def test_changed_running_job_binding_refuses_reentry(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    submission.queue(s,execute=True,authorization=c.AUTH);lookup=submission.scheduler
    monkeypatch.setattr(submission,'scheduler',lambda j:dict(lookup(j),Comment='wrong'))
    events.clear()
    with pytest.raises(ValueError,match='identity'):submission.queue(s,execute=True,authorization=c.AUTH)
    assert not any(e[0]=='sbatch' for e in events)


def test_recipe_and_resource_contract():
    assert c.STUDENTS==('UE100','DE050','DE000') and c.TEACHERS==old.TEACHERS
    assert c.tasks()==dict(train_UE100=[],train_DE050=['train_UE100'],train_DE000=['train_DE050'])
    assert c.policy()['teacher_readout']=='selected_ema' and not c.policy()['automatic_patience']
    assert (old.DRAWS,old.BATCH,old.CHECKS)==(2488148,256,40)
    spec=dict(root='/new/root',project='/source',content_hash='a'*64,minutes=c.minutes())
    commands=campaign.commands(spec,list(c.tasks()))
    for row in commands:
        assert '--mem=192000M' in row['command'] and '--time=2880' in row['command']
        assert '--gres=gpu:l40s:1' in row['command']
    with pytest.raises(ValueError):artifacts.fit_parents(spec,'DE000',{})


def test_frozen_donor_inventory():
    data=load_json(Path(campaign.__file__).with_name('donors.json'))
    assert data['donor_commit']=='6e0d815c3d115ff0e00a6cb4be27b335a163feae'
    for path,digest in data['files'].items():
        current=Path(path).read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(current).hexdigest()==digest,path


def test_upstream_selections_are_immutable(tmp_path,monkeypatch):
    spec,sampler,jobs,early=prepare(tmp_path,monkeypatch)
    campaign.check(spec,live=False)
    corrupt=with_content_hash(dict(spec,upstream=dict(spec['upstream'],CONCAT=dict(
        spec['upstream']['CONCAT'],job_id='999'))))
    with pytest.raises(ValueError):campaign.check(corrupt,live=False)
    with pytest.raises(ValueError):campaign.anchor(corrupt,'CONCAT')
    with pytest.raises(PermissionError):campaign.anchor(spec,'UE100')
    missing=Path(spec['upstream']['CONCAT']['result']['path']);missing.unlink()
    with pytest.raises(FileNotFoundError):campaign.check(spec,live=False)


def test_registration_authenticates_completed_teachers_before_publishing(tmp_path,monkeypatch):
    spec,sampler,jobs,early=prepare(tmp_path,monkeypatch)
    monkeypatch.setattr(campaign,'sys',SimpleNamespace(prefix=str(Path(early['environment_dir']).resolve())))
    monkeypatch.setattr(campaign,'runtime',lambda:early['environment'])
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:dict(reservation_gib=16,declared_available_gib=16))
    parent_path=Path(early['root'])/'campaign_spec.json'
    root=tmp_path/'registered'
    result=campaign.create(parent_path,root,early['project'],'f'*40,available_gib=16)
    assert load_json(root/'campaign_spec.json')==result
    assert result['upstream']==spec['upstream'] and result['tasks']==c.tasks()
    assert not (root/'submission').exists()
    with pytest.raises(FileExistsError):
        campaign.create(parent_path,root,early['project'],'f'*40,available_gib=16)
    Path(early['root'],'train_CONCAT','result.json').unlink()
    missing_root=tmp_path/'unpublished_parent'
    with pytest.raises(FileNotFoundError):
        campaign.create(parent_path,missing_root,early['project'],'f'*40,available_gib=16)
    assert not missing_root.exists()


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


def test_request_binding_validation_and_late_refusal(tmp_path,monkeypatch):
    spec=dict(root=str(tmp_path),content_hash='a'*64,project='/new/source')
    parents=dict(spec=spec['content_hash']);records=[];rows=[]
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(controls,'history',lambda *a:(parents,rows,records))
    monkeypatch.setattr(submission,'accepted_jobs',lambda *a:[dict(task='train_UE100',job='300')])
    expected=dict(JobId='300',JobState='RUNNING',JobName='luka6et_train_UE100',Account='default',QOS='norm-gpu',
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
