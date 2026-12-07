"""Mixed RAW/EMA target joins, one-job upgrade, real workers and finish recovery."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import numpy as np
import pytest
import torch
from hlt_classification.data.cache_contracts import load_json, write_immutable_json, with_content_hash, sha256_file
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_sixclass_ema_ladder_oscar import contracts as old, training, views
from hlt_classification.luka_sixclass_wide_b256_oscar import worker as raw_worker
from hlt_classification.luka_sixclass_mixed_ema_oscar import (
    contracts as c, campaign, reuse, submission, artifacts, controls, completion, worker, inspect)


def scheduler_fixture(tmp_path, monkeypatch):
    parent=dict(root=str(tmp_path/'manual'),project='/manual/source',content_hash='a'*64)
    Path(parent['root']).mkdir()
    early=dict(root=str(tmp_path/'early'),project='/early/source',content_hash='e'*64)
    root=tmp_path/'mixed';root.mkdir()
    jobs=dict(finalize_CONCAT='200',train_UE100='301',train_DE050='302',train_DE000='303')
    s=dict(root=str(root),project='/new/source',content_hash='b'*64,parent_jobs=jobs,
        parents=dict(parent=parent['content_hash']), raw_reuse={},
        storage=dict(declared_available_gib=6),minutes=c.minutes())
    states={j:'PENDING' for j in jobs.values()};events=[]
    def scheduler(job):
        task=next((t for t,j in jobs.items() if j==job),None)
        if task is None:return dict(JobId=job,JobState=states[job])
        p=early if job=='200' else parent
        return dict(JobId=job,JobState=states[job],JobName=('luka6ef_' if job=='200' else 'luka6mf_')+task,
            WorkDir=p['project'],Account='default',Partition='gpu',QOS='norm-gpu',Comment=p['content_hash']+':'+task)
    def terminal(job):
        if states[job] not in ('COMPLETED','CANCELLED','FAILED'): raise ValueError('Not terminal')
        return [job,states[job],'0:0']
    def run(args,**kw):
        events.append(list(args))
        if args[:2]==['scontrol','hold']:return SimpleNamespace(returncode=0)
        if args[0]=='scancel':
            assert args[1]!='200';states[args[1]]='CANCELLED'
            if args[1]=='301':states['302']=states['303']='CANCELLED'
            return SimpleNamespace(returncode=0)
        if args[0]=='sbatch':
            j=str(400+sum(e[0]=='sbatch' for e in events));states[j]='PENDING'
            return SimpleNamespace(returncode=0,stdout=j+'\n',stderr='')
        raise AssertionError(args)
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'parent',lambda *a,**kw:parent)
    monkeypatch.setattr(campaign,'finalizer_parent',lambda *a,**kw:early)
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'anchor',lambda *a,**kw:dict(receipt=dict(job_id='200')))
    monkeypatch.setattr(reuse,'check',lambda *a,**kw:events.append(['raw_auth',kw.get('payloads')]))
    monkeypatch.setattr(campaign,'submission_lock',lambda *a:nullcontext())
    monkeypatch.setattr(campaign,'site',lambda rows:events.append(['dry_review',len(rows)]))
    monkeypatch.setattr(campaign,'terminal',terminal)
    monkeypatch.setattr(submission,'scheduler',scheduler)
    monkeypatch.setattr(submission.subprocess,'run',run)
    return s,states,events


@pytest.mark.parametrize('state',['PENDING','RUNNING','COMPLETED'])
def test_exact_one_job_upgrade_preserves_finalizer(tmp_path,monkeypatch,state):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch);states['200']=state
    result=submission.queue(s,execute=True,authorization=c.AUTH)
    assert states['200']==state
    assert set(result)-{'finalize_CONCAT'}=={'train_DE000'}
    assert [e for e in events if e[0]=='scancel']==[['scancel','301']]
    assert len([e for e in events if e[:2]==['scontrol','hold']])==3
    submit=[e for e in events if e[0]=='sbatch'];assert len(submit)==1
    assert ('--dependency=afterok:200' in submit[0]) == (state!='COMPLETED')
    assert events.index(['raw_auth',True]) < next(i for i,e in enumerate(events) if e[0]=='scontrol')
    events.clear();submission.queue(s,execute=True,authorization=c.AUTH)
    assert not any(e[0] in ('sbatch','scancel','scontrol') for e in events)


@pytest.mark.parametrize('bad',['running','finished','binding','auth','failed_finalizer','review','outputs','missing_targets'])
def test_upgrade_refuses_before_mutation(tmp_path,monkeypatch,bad):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch);token=c.AUTH
    if bad=='running':states['301']='RUNNING'
    if bad=='finished':states['302']='COMPLETED'
    if bad=='failed_finalizer':states['200']='FAILED'
    if bad=='auth':token='wrong'
    if bad=='binding':
        lookup=submission.scheduler
        monkeypatch.setattr(submission,'scheduler',lambda j:dict(lookup(j),Comment='bad'))
    if bad=='review':monkeypatch.setattr(campaign,'site',lambda *a:(_ for _ in ()).throw(ValueError('refused')))
    if bad=='outputs':(tmp_path/'manual/train_UE100/runs/301').mkdir(parents=True)
    if bad=='missing_targets':monkeypatch.setattr(reuse,'check',lambda *a,**kw:(_ for _ in ()).throw(ValueError('missing bank')))
    with pytest.raises((ValueError,PermissionError)):submission.queue(s,execute=True,authorization=token)
    assert not any(e[0] in ('sbatch','scancel','scontrol') for e in events)


def test_interrupted_cancel_and_ambiguous_submit_do_not_duplicate(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch);run=submission.subprocess.run
    def interrupted(args,**kw):
        result=run(args,**kw)
        if args[0]=='scancel':raise RuntimeError('connection interrupted')
        return result
    monkeypatch.setattr(submission.subprocess,'run',interrupted)
    with pytest.raises(RuntimeError):submission.queue(s,execute=True,authorization=c.AUTH)
    def uncertain(args,**kw):
        result=run(args,**kw)
        if args[0]=='sbatch':raise RuntimeError('receipt interrupted')
        return result
    monkeypatch.setattr(submission.subprocess,'run',uncertain)
    with pytest.raises(RuntimeError):submission.queue(s,execute=True,authorization=c.AUTH)
    with pytest.raises(ValueError,match='Ambiguous'):submission.queue(s,execute=True,authorization=c.AUTH)
    assert sum(e[0]=='sbatch' for e in events)==1 and states['200']=='PENDING'


def test_dry_review_makes_no_claim_or_scheduler_change(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    plan=submission.queue(s)
    assert len(plan['commands'])==1
    assert not list(Path(s['root']).iterdir())
    assert not list((tmp_path/'manual').iterdir())
    assert not any(e[0] in ('sbatch','scancel','scontrol') for e in events)


def test_existing_parent_claim_refuses_another_upgrade(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    write_immutable_json(tmp_path/'manual/mixed_ema_de000_claim_v1.json',
        c.artifact('CLAIM',parents=dict(parent=s['parents']['parent']),spec='f'*64,root='/another/root'))
    with pytest.raises(ValueError,match='already claimed'):
        submission.queue(s,execute=True,authorization=c.AUTH)
    assert not any(e[0] in ('sbatch','scancel','scontrol') for e in events)


def test_retry_refuses_live_replacement_job(tmp_path,monkeypatch):
    s,states,events=scheduler_fixture(tmp_path,monkeypatch)
    result=submission.queue(s,execute=True,authorization=c.AUTH)
    states[result['train_DE000']]='RUNNING';events.clear()
    with pytest.raises(ValueError,match='Not terminal'):
        submission.queue(s,execute=True,authorization=c.AUTH,retry=True)
    assert not any(e[0] in ('sbatch','scancel','scontrol') for e in events)


def prepare(tmp_path,monkeypatch):
    from test_luka_sixclass_wide_b256_oscar import worker_fixture as raw_fixture
    from test_luka_sixclass_ema_manual_oscar import prepare as manual_prepare
    import test_luka_sixclass_ema_ladder_oscar as ema_fixture
    raw,tr,*_=raw_fixture(tmp_path/'raw',monkeypatch)
    for stage in ('OFFLINE','M0HLT','CONCAT','UE100','DE050'):
        raw_worker.run(raw,'train_'+stage,device='cpu')
    # Both miniature campaigns consume identical authenticated scalar membership.
    original=ema_fixture.spec_fixture
    monkeypatch.setattr(ema_fixture,'spec_fixture',lambda p:with_content_hash(dict(original(p),population=raw['population'])))
    manual, sampler, manual_jobs, early=manual_prepare(tmp_path/'ema',monkeypatch)
    # The upstream tiny fixture keeps contrastive keys on CPU. Honor the
    # worker device for the mixed worker's CUDA stop/reload integration test.
    fixture_match=worker.contrastive.Sampler
    class DeviceMatch(fixture_match):
        def __init__(self,*a,device='cpu',**kw):
            super().__init__(*a,**kw)
            self.keys=self.keys.to(device)
    monkeypatch.setattr(worker.contrastive,'Sampler',DeviceMatch)
    monkeypatch.setattr(c,'PARENT_COMMIT',manual['commit'])
    monkeypatch.setattr(c,'RAW_SCHEMA',1)
    monkeypatch.setattr(c,'RAW_ROOT',raw['root']);monkeypatch.setattr(c,'RAW_SPEC',raw['root']+'/campaign_spec.json')
    monkeypatch.setattr(c,'RAW_COMMIT',raw['commit'])
    monkeypatch.setattr(c,'RAW_JOBS',{s:load_json(Path(raw['root'])/('train_'+s)/'result.json')['job_id'] for s in c.RAW_TEACHERS})
    monkeypatch.setattr(c,'RAW_EPOCHS',{s:reuse.raw_inspect.selected_metadata(raw,s)['selected_pass'] for s in c.RAW_TEACHERS})
    monkeypatch.setattr(reuse,'capture_source_snapshot',lambda *a,**kw:{})
    monkeypatch.setattr(reuse.raw_campaign,'terminal',lambda j:[j,'COMPLETED','0:0'])
    arrays=dict(train_identities=tr.identities,train_labels=tr.labels)
    monkeypatch.setattr(reuse,'rows',lambda current:reuse.TrainRows(arrays))
    frozen=reuse.capture(manual,arrays=arrays)
    root=tmp_path/'mixed';root.mkdir()
    spec=c.artifact('SPEC',parents=dict(parent=manual['content_hash']),root=str(root),project=manual['project'],
        commit='c'*40,source={},parent_spec=file_ref(Path(manual['root'])/'campaign_spec.json'),
        parent_jobs=campaign.parent_jobs(manual),policy=c.policy(),recipe=c.recipe(),raw_reuse=frozen,
        tasks=c.tasks(),minutes=c.minutes(),storage=dict(reservation_gib=6,declared_available_gib=6),
        **{k:manual[k] for k in campaign.SAME})
    write_immutable_json(root/'campaign_spec.json',spec)
    check=campaign.check
    monkeypatch.setattr(campaign,'check',lambda s,**kw:check(s,live=False))
    monkeypatch.setattr(campaign,'source',lambda *a:{})
    monkeypatch.setattr(submission,'validate_stop',lambda *a:None)
    jobs=[dict(task='train_DE000',job='400')]
    monkeypatch.setattr(submission,'accepted_jobs',lambda *a,**kw:jobs)
    monkeypatch.setattr(worker,'allocation',lambda *a:jobs[-1]['job'])
    monkeypatch.setattr(worker,'memory_snapshot',lambda _:dict(peak_rss_bytes=1024,rss_bytes=1024,gpu_peak_bytes=0))
    def scheduler(job):
        return dict(JobId=job,JobState='RUNNING',JobName='luka6mx_train_DE000',Account='default',QOS='norm-gpu',
            Partition='gpu',WorkDir=spec['project'],Comment=spec['content_hash']+':train_DE000')
    monkeypatch.setattr(submission,'scheduler',scheduler)
    return spec,sampler,jobs,tr


def test_real_mixed_worker_full_fit_numerical_parity_and_target_guards(tmp_path,monkeypatch,capsys):
    spec,sampler,jobs,tr=prepare(tmp_path,monkeypatch)
    original=training.train
    def train(*a,**kw):
        banks=kw['banks']
        assert {s:b.manifest.get('teacher_readout','raw') for s,b in banks.items()}==c.teacher_readouts()
        reference={}
        def record(i,row,state):reference[i]=(training.state_hash(state['student']),training.state_hash(state['ema']['model']),row['losses'])
        original(*a,**dict(kw,save_epoch=record))
        save=kw['save_epoch']
        def compare(i,row,state):
            assert reference[i]==(training.state_hash(state['student']),training.state_hash(state['ema']['model']),row['losses'])
            save(i,row,state)
        return original(*a,**dict(kw,save_epoch=compare))
    monkeypatch.setattr(training,'train',train)
    parent_files={p:sha256_file(p) for name in ('raw','ema') for p in (tmp_path/name).rglob('*') if p.is_file()}
    worker.run(spec,'train_DE000',device='cpu')
    r=artifacts.completed(spec,'DE000');assert r['report']['passes']==40
    assert r['report']['teacher_readouts']==c.teacher_readouts() and 'bank' not in r['receipt']['files']
    assert all(sha256_file(p)==h for p,h in parent_files.items())
    assert not any((Path(spec['root'])/('train_'+s)).exists() for s in c.REUSED)
    result=inspect.results(spec);inspect.print_results(result);inspect.progress(spec,'DE000')
    for kind in ('normal','ema'):
        assert set(result['readouts'][kind])==set(c.STAGES)
        rows=result['readouts'][kind]
        for pop in ('in_range','full_validation','outside_range'):
            low,high=(rows[s]['metrics'][pop]['summary']['macro_ovr_auc'] for s in ('M0HLT','OFFLINE'))
            expected=inspect.reporting.recovery(rows['DE000']['metrics'][pop]['summary']['macro_ovr_auc'],low,high)
            assert rows['DE000']['recovery_percent'][pop]['macro_ovr_auc']==expected
    assert 'FULL VALIDATION' in capsys.readouterr().out
    for stage in c.RAW_TEACHERS:
        old_result=reuse.resolve(spec,stage,payloads=True)
        wrong=deepcopy(tr);wrong.identities=wrong.identities[::-1]
        with pytest.raises(ValueError,match='identity'):reuse.bank(old_result,wrong,stage)
        wrong=deepcopy(tr);wrong.labels=wrong.labels[::-1]
        with pytest.raises(ValueError,match='identity'):reuse.bank(old_result,wrong,stage)
        wrong=deepcopy(tr);wrong.role='final_test'
        with pytest.raises(PermissionError):reuse.bank(old_result,wrong,stage)
        path=old_result['folder']/'bank/targets.npy';saved=path.read_bytes();path.write_bytes(saved+b'corrupt')
        with pytest.raises(ValueError):reuse.check(spec['raw_reuse'],spec,payloads=True)
        path.write_bytes(saved)
        with pytest.raises(ValueError):reuse.bank(old_result,tr,'OFFLINE')
    for key,value in [('policy',dict(spec['policy'],teacher_readout='ema')),('recipe',old.recipe()),
                      ('tasks',dict(train_UE100=[])),('counts',dict(spec['counts'],train=1))]:
        with pytest.raises(ValueError):campaign.check(with_content_hash(dict(spec,**{key:value})))
    changed=with_content_hash(dict(spec['raw_reuse'],models={}))
    with pytest.raises(ValueError):reuse.check(changed,spec)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_real_manual_boundary_crash_and_export_retry(tmp_path,monkeypatch,device):
    if device=='cuda:0' and not torch.cuda.is_available():pytest.skip('CUDA required')
    spec,sampler,jobs,tr=prepare(tmp_path,monkeypatch)
    original=training.train
    def train(*a,**kw):
        controls.finish(spec,'DE000',job='400')
        return original(*a,**kw)
    monkeypatch.setattr(training,'train',train)
    save=artifacts.save_epoch
    def fail(*a,**kw):save(*a,**kw);raise RuntimeError('after commit before acknowledgment')
    monkeypatch.setattr(artifacts,'save_epoch',fail)
    with pytest.raises(RuntimeError,match='after commit'):worker.run(spec,'train_DE000',device=device)
    jobs.append(dict(task='train_DE000',job='401'));monkeypatch.setattr(artifacts,'save_epoch',save)
    monkeypatch.setattr(training,'train',lambda *a,**kw:pytest.fail('No scientific updates on export retry'))
    publish=worker.publish_predictions
    monkeypatch.setattr(worker,'publish_predictions',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('export failure')))
    with pytest.raises(RuntimeError,match='export failure'):worker.run(spec,'train_DE000',device=device)
    jobs.append(dict(task='train_DE000',job='402'));monkeypatch.setattr(worker,'publish_predictions',publish)
    worker.run(spec,'train_DE000',device=device)
    result=artifacts.completed(spec,'DE000')
    assert result['report']['passes']==1 and result['report']['termination']['reason']=='operator_request'
    assert controls.status(spec,'DE000')['result_published']
    assert len(controls.history(spec,'DE000')[1])==1
    for stage in ('UE100','DE050'):
        with pytest.raises(PermissionError):controls.finish(spec,stage)
        with pytest.raises(PermissionError):c.task_stage('train_'+stage)


def test_donors_and_only_declared_scientific_changes():
    record=load_json(Path(campaign.__file__).with_name('donors.json'))
    assert record['donor_commit']==c.PARENT_COMMIT
    for path,digest in record['files'].items():
        assert hashlib.sha256(Path(path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest,path
    assert c.tasks()=={'train_DE000':['finalize_CONCAT']}
    assert c.TEACHERS['DE000']==old.TEACHERS['DE000']
    a,b=old.recipe(),c.recipe()
    changes={'contract','parents','content_hash','teacher_readout','ema','scientific_stages','exported_banks','teacher_source'}
    assert {k:v for k,v in a.items() if k not in changes}=={k:v for k,v in b.items() if k not in changes}
    assert c.policy()['automatic_patience'] is False
