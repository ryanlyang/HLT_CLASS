"""ECC-only continuation preserves completed science and exact job lineage."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from hlt_classification.run2_t02 import contracts as c, recovery as r


@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.setenv('USER','rlyang')
    monkeypatch.setattr(r.oscar.site,'BASE',tmp_path)
    monkeypatch.setattr(r.oscar.site,'SCRATCH',tmp_path)
    monkeypatch.setattr(r.oscar,'_site',lambda :None)
    monkeypatch.setattr(r.oscar.shutil,'disk_usage',lambda _:SimpleNamespace(free=1000*2**30))
    src=dict(project=str(tmp_path/'source'),commit='a'*40)
    environment=dict(runtime='unchanged')
    original=dict(root=str(tmp_path/'original'),content_hash=r.ORIGINAL,parent_root='old-parents',
        parent_evidence={'content_hash':'old-parent-evidence'},recipe=c.recipe('full'),
        qualification=dict(content_hash='qualified',resources=dict(fit_hours={t:22 if t=='W20' else 21 for t in r.TASKS[:-1]})))
    tc=dict(content_hash='trees');bank=dict(content_hash='bank')
    w1=dict(content_hash='w1',epoch_checkpoint_bytes=1_000_000)
    evidence=c.record('ECC_RECOVERY_BASIS',dict(original=r.ORIGINAL),preserved=dict(T02='teacher',bank='bank',W1='w1'))
    state={t:dict(epochs=0,fit=None) for t in r.TASKS[:-1]}
    monkeypatch.setattr(r,'source',lambda _:src)
    monkeypatch.setattr(r.oscar.site,'environment',lambda :environment)
    monkeypatch.setattr(r,'basis',lambda *a,**k:(original,tc,bank,w1,evidence))
    monkeypatch.setattr(r,'progress',lambda *a:deepcopy(state))
    spec=c.record('ECC_RECOVERY_SPEC',dict(original=r.ORIGINAL,trees='trees',bank='bank'),
        root=str(tmp_path/'checkpoints/run2_t02_ecc_recovery_aaaaaaaa_r1'),parent_root=original['root'],
        run='r1',source=src,environment=environment,basis=evidence,tasks=list(r.TASKS),exclude=r.EXCLUDE,
        initial_progress=deepcopy(state),resources=r.budget(original,w1,state),original_qualification='qualified',
        scientific_recipe='unchanged',evaluation_scope='development_validation',final_test_accessed=False)
    calls=[]
    def scheduler(args):
        calls.append(args);return 'estimate only' if '--test-only' in args else str(9000+len(calls))
    monkeypatch.setattr(r.oscar.site,'_run',scheduler)
    return spec,original,tc,bank,w1,state,calls


def test_only_four_remaining_fits_and_report_with_new_exclusions(setup):
    spec,original,tc,bank,w1,state,calls=setup
    plan=r.review(spec,20,2)
    assert len(calls)==5 and all('--test-only' in cmd for cmd in calls)
    assert tuple(plan['commands'])==r.TASKS
    for task,cmd in plan['commands'].items():
        assert not any('prepare_' in x or 'T02_stop' in x or 'W1_stop' in x for x in cmd)
        if task!='report':
            assert '--exclude=gpu3003,gpu3105' in cmd
            assert '--gres=gpu:l40s:1' in cmd and '--mem=192000M' in cmd
            assert '--time='+str(original['qualification']['resources']['fit_hours'][task])+':00:00' in cmd
    with pytest.raises(PermissionError):r.review(spec,20,2,execute='0'*64)
    ledger=r.review(spec,20,2,execute=plan['content_hash'])
    assert len(calls)==10 and tuple(ledger['jobs'])==r.TASKS
    assert not any(x.startswith('--dependency=') for x in calls[5])
    for i,task in enumerate(r.TASKS):
        r.accepted(spec,task,1,ledger['jobs'][task])
        if i:assert '--dependency=afterok:'+ledger['jobs'][r.TASKS[i-1]] in calls[5+i]
    with pytest.raises(FileExistsError):r.review(spec,20,2,execute=plan['content_hash'])
    with pytest.raises(ValueError,match='Unbound'):r.accepted(spec,'W5',1,'123')


def test_recovery_requires_stable_parents_progress_budget_and_terminal_jobs(setup,monkeypatch):
    spec,original,tc,bank,w1,state,calls=setup
    changed=deepcopy(spec);changed['resources']['fit_hours']['W5']=96
    with pytest.raises(ValueError,match='resource'):r.review(changed,20,2)
    with pytest.raises(ValueError,match='quota'):r.review(spec,0,2)
    state['W5']['epochs']=1
    with pytest.raises(ValueError,match='progress'):r.review(spec,20,2)
    state['W5']['epochs']=0
    plan=r.review(spec,20,2);r.review(spec,20,2,execute=plan['content_hash'])
    count=len(calls)
    def live(*a):raise ValueError('previous job still running')
    monkeypatch.setattr(r,'terminal',live)
    with pytest.raises(ValueError,match='running'):r.review(spec,20,2,attempt=2)
    assert len(calls)==count


@pytest.mark.parametrize('node',('gpu3003','gpu3105'))
def test_worker_refuses_each_excluded_node_before_cuda_or_data(setup,monkeypatch,node):
    spec,_,_,_,_,_,_=setup
    r.write_immutable_json(Path(spec['root'])/'recovery_spec.json',spec)
    monkeypatch.setenv('SLURM_JOB_NAME','r2t02r_W5');monkeypatch.setenv('SLURM_JOB_NODELIST',node)
    monkeypatch.setattr(r.oscar.site,'gpu_device',lambda :pytest.fail('Touched excluded GPU'))
    with pytest.raises(ValueError,match='Unexpected'):r.worker(spec['root'],'W5',1)


def submitted(setup,monkeypatch,task='W5'):
    spec,original,tc,bank,w1,state,calls=setup
    plan=r.review(spec,20,2);ledger=r.review(spec,20,2,execute=plan['content_hash'])
    monkeypatch.setenv('SLURM_JOB_NAME',r.PREFIX+task)
    monkeypatch.setenv('SLURM_JOB_ID',ledger['jobs'][task]);monkeypatch.setenv('SLURM_JOB_NODELIST','gpu2708')
    return ledger


def test_ecc_probe_precedes_large_cache_reads(setup,monkeypatch):
    import torch
    spec,*_=setup;submitted(setup,monkeypatch)
    monkeypatch.setattr(r.oscar.site,'gpu_device',lambda :torch.device('cpu'))
    def ecc(*a,**k):raise RuntimeError('uncorrectable ECC error encountered')
    monkeypatch.setattr(torch,'ones',ecc)
    monkeypatch.setattr(r,'basis',lambda *a,**k:pytest.fail('Read data before health probe'))
    with pytest.raises(RuntimeError,match='ECC'):r.worker(spec['root'],'W5',1)
    assert not (Path(spec['root'])/'submit_1/W5.started').exists()


def test_worker_keeps_original_scientific_spec_and_protected_w1(setup,monkeypatch):
    import torch
    spec,original,tc,bank,w1,state,calls=setup;ledger=submitted(setup,monkeypatch)
    root=Path(original['root']);root.mkdir();sentinel=root/'preserved_W1';sentinel.write_text('keep exact bytes')
    monkeypatch.setattr(r.oscar.site,'gpu_device',lambda :torch.device('cpu'))
    monkeypatch.setattr(torch.cuda,'synchronize',lambda *a:None)
    monkeypatch.setattr(r.parents,'reuse',lambda *a:('old-parent','old-population','old-fits','evidence'))
    seen=[]
    def fit(*args,**kw):seen.append((args,kw));return dict(content_hash='finished-W5')
    monkeypatch.setattr(r.training,'fit',fit)
    r.worker(spec['root'],'W5',1)
    assert seen==[((original,tc,'old-parent','old-population','old-fits','W5',torch.device('cpu'),
                    dict(id=ledger['jobs']['W5'],attempt=1)),{})]
    assert sentinel.read_text()=='keep exact bytes'
    done=r.read(Path(spec['root'])/'submit_1/W5.complete.json','COMPLETION')
    assert done['parents']==dict(spec=spec['content_hash'],original=r.ORIGINAL)
    assert done['result']=='finished-W5' and done['scientific_recipe']=='unchanged'


def test_report_aggregates_existing_campaign_without_training(setup,monkeypatch):
    spec,original,tc,bank,w1,state,calls=setup;submitted(setup,monkeypatch,'report')
    monkeypatch.setattr(r.parents,'reuse',lambda *a:('old-parent','old-population','old-fits','evidence'))
    monkeypatch.setattr(r.training,'fit',lambda *a,**k:pytest.fail('Report trained a model'))
    seen=[]
    monkeypatch.setattr(r.reporting,'run',lambda *a:(seen.append(a) or dict(content_hash='results')))
    r.worker(spec['root'],'report',1)
    assert seen==[(original,tc,'old-parent','old-fits')]


def test_science_code_changes_cannot_reuse_old_qualification(tmp_path,monkeypatch):
    project=tmp_path/'new';old=tmp_path/'old';project.mkdir();old.mkdir()
    a=project/'science.py';a.write_text('fixed science')
    monkeypatch.setattr(r.oscar,'PROJECT',project)
    monkeypatch.setattr(r.dense,'_checkout',lambda _:old)
    monkeypatch.setattr(r.dense,'scientific_source',lambda _:dict(base='same'))
    original=dict(source=dict(t02_files={'science.py':c.sha256_file(a),'operator.md':'different docs are allowed'}))
    assert r.science_compatibility(original)['t02_code']=={'science.py':c.sha256_file(a)}
    a.write_text('changed loss')
    with pytest.raises(ValueError,match='code changed'):r.science_compatibility(original)


def test_original_log_and_complete_ledger_are_required(tmp_path,monkeypatch):
    root=tmp_path/'full';root.mkdir()
    original=dict(root=str(root),content_hash=r.ORIGINAL,mode='full',sources=1)
    jobs={t:str(100+i) for i,t in enumerate(r.oscar.dependencies(original))};jobs['W5']=r.FAILED
    c.publish(root/'submit_1/ledger.json','LEDGER',dict(spec=r.ORIGINAL),jobs=jobs)
    path=root/('W5-'+r.FAILED+'.out');path.write_text('gpu3003: uncorrectable ECC error encountered')
    checks=[];monkeypatch.setattr(r.oscar,'accepted',lambda *a:checks.append(a[1]))
    monkeypatch.setattr(r.oscar,'terminal',lambda *a,**k:None)
    monkeypatch.setattr(r.oscar.site,'_run',lambda *a:r.FAILED+'|FAILED|1:0|gpu3003|')
    ledger,failure=r.original_jobs(original)
    assert set(checks)==set(jobs) and failure['payload']==c.ref(path)
    path.write_text('gpu2708: some other training error')
    with pytest.raises(ValueError,match='ECC'):r.original_jobs(original)
    path.write_text('gpu3003: uncorrectable ECC error encountered')
    (root/'submit_1/W5.started').mkdir()
    with pytest.raises(ValueError,match='pre-training'):r.original_jobs(original)


def test_preserved_fit_receipts_are_authenticated(tmp_path,monkeypatch):
    root=tmp_path/'original';environment=dict(runtime='same')
    original=c.record('SPEC',{},root=str(root),mode='full',source=dict(commit=r.COMMIT),
        recipe=c.recipe('full'),policy=c.policy(),environment=environment,final_test_accessed=False)
    c.write_immutable_json(root/'campaign_spec.json',original)
    monkeypatch.setattr(r,'ORIGINAL',original['content_hash'])
    monkeypatch.setattr(r.oscar.site,'environment',lambda :environment)
    monkeypatch.setattr(r,'science_compatibility',lambda _:dict(science='same'))
    proofs=[];monkeypatch.setattr(r,'old_qualification',lambda s:proofs.append(s['content_hash']))
    ids=dict(seal='11389542',T02='11389543',bank='11389544',W1='11389545')
    kept={k:c.record('FIXTURE',{},job=dict(id=j,attempt=1)) for k,j in ids.items()}
    monkeypatch.setattr(r,'original_jobs',lambda _:(dict(content_hash='ledger',jobs=ids),dict(job=r.FAILED)))
    monkeypatch.setattr(r.data,'cache',lambda _:kept['seal'])
    monkeypatch.setattr(r.data,'load',lambda *a:'train')
    monkeypatch.setattr(r.training,'completed',lambda s,t,k,*a:kept[k])
    monkeypatch.setattr(r.banks,'read',lambda *a:(kept['bank'],{}))
    for task,value in kept.items():
        c.publish(root/'submit_1'/(task+'.complete.json'),'COMPLETION',dict(spec=original['content_hash']),
            job=value['job'],task=task,result=value['content_hash'])
    _,_,_,_,evidence=r.basis(root)
    assert proofs==[original['content_hash']]
    assert evidence['preserved']=={k:v['content_hash'] for k,v in kept.items()}
    kept['W1']['job']=dict(id='99999999',attempt=1)
    with pytest.raises(ValueError,match='job binding'):r.basis(root)


def test_finished_epochs_reduce_remaining_storage_only(setup):
    spec,original,tc,bank,w1,state,_=setup
    large=dict(w1,epoch_checkpoint_bytes=100*2**20)
    before=r.budget(original,large,state)
    state['W5']=dict(epochs=20,fit='done')
    after=r.budget(original,large,state)
    assert after['required_home_gib']<before['required_home_gib']
    assert after['required_scratch_gib']==1 and after['fit_hours']==before['fit_hours']
