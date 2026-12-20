"""Separate recovery journal, one fit per job, preserved scientific lineage."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from hlt_classification.run2_campaign import contracts as c,whole_recovery as r,ema


@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.setenv('USER','rlyang')
    monkeypatch.setattr(r.oscar,'BASE',tmp_path)
    monkeypatch.setattr(r.oscar,'SCRATCH',tmp_path)
    monkeypatch.setattr(r.shutil,'disk_usage',lambda _:SimpleNamespace(free=1000*r.oscar.GIB))
    parent=dict(root=str(tmp_path/'original'),content_hash='original',recipe=c.recipe('full'))
    population=dict(content_hash='population',view_bytes={k:100 for k in c.LAYOUTS})
    basis=dict(scientific_source={'training.py':'unchanged'},ledger='old',failure={'job':'10651108'})
    state={k:dict(epochs=20 if k in ('M0HLT','OFFLINE') else 15 if k=='CONCAT' else 0,last=k)
           for k in c.STAGES}
    source=dict(project='/new/project',commit='a'*40,recovery_worker_sha256='worker')
    spec=c.record('WHOLE_RECOVERY_SPEC',dict(spec='original',population='population'),run='r1',
                  root=str(tmp_path/'checkpoints/run2_whole_recovery_aaaaaaaa_r1'),
                  parent_root=parent['root'],source=source,environment={'runtime':'same'},basis=basis,
                  initial_progress=deepcopy(state),resources=dict(hours=48,required_home_gib=2,required_scratch_gib=10),
                  stages=list(r.STAGES),exclude=r.EXCLUDE,scientific_recipe='unchanged',
                  evaluation_scope='development_validation',final_test_accessed=False)
    monkeypatch.setattr(r,'parent_basis',lambda *a,**kw:(parent,population,basis))
    monkeypatch.setattr(r,'progress',lambda *a:deepcopy(state))
    monkeypatch.setattr(r,'_validate_source',lambda _:source)
    monkeypatch.setattr(r.oscar,'environment',lambda :spec['environment'])
    calls=[]
    def command(args):
        if args[0]=='scontrol':return 'ClusterName = slurmctld'
        calls.append(args)
        return 'estimate' if '--test-only' in args else str(700+len(calls))
    monkeypatch.setattr(r.oscar,'_run',command)
    return spec,parent,population,state,calls


def test_three_whole_fits_exact_review_and_dependency_chain(setup):
    spec,parent,population,state,calls=setup
    plan=r.submit(spec,10,20)
    assert len(calls)==3 and all('--test-only' in a for a in calls)
    for a in calls:
        assert '--exclude=gpu3105' in a and '--time=48:00:00' in a
        assert '--cpus-per-task=6' in a and '--mem=192000M' in a and '--gres=gpu:l40s:1' in a
        assert not any('_e05' in s or '_e10' in s or '_e15' in s for s in a)
    with pytest.raises(PermissionError,match='PLAN'):
        r.submit(spec,10,20,execute='0'*64)
    calls.clear();r.submit(spec,10,20,execute=plan['content_hash'])
    assert len(calls)==3 and all('--test-only' not in a for a in calls)
    ledger=c.read(Path(spec['root'])/'submit_1/ledger.json','WHOLE_RECOVERY_LEDGER')
    for i,stage in enumerate(r.STAGES):
        r._accepted(spec,stage,1,ledger['jobs'][stage])
        if i:
            assert '--dependency=afterok:'+ledger['jobs'][r.STAGES[i-1]] in calls[i]
    with pytest.raises(ValueError,match='already submitted'):
        r.submit(spec,10,20,execute=plan['content_hash'])


def test_claim_conflicts_changed_progress_and_policy_fail_closed(setup):
    from pathlib import Path
    spec,parent,_,state,_=setup
    bad=deepcopy(spec);bad['exclude']=''
    with pytest.raises(ValueError,match='policy'):
        r.submit(bad,10,20)
    state['CONCAT']['epochs']=16
    with pytest.raises(ValueError,match='progress changed'):
        r.submit(spec,10,20)
    state['CONCAT']['epochs']=15
    c.publish(Path(parent['root'])/'whole_fit_recovery_claim.json','WHOLE_RECOVERY_CLAIM',{'spec':'another'},root='/other')
    with pytest.raises(ValueError,match='Another continuation'):
        r.submit(spec,10,20)


def test_requests_cannot_be_rebound_and_retry_requires_terminal_jobs(setup,monkeypatch):
    from pathlib import Path
    spec,_,_,state,_=setup
    plan=r.submit(spec,10,20);r.submit(spec,10,20,execute=plan['content_hash'])
    ledger=c.read(Path(spec['root'])/'submit_1/ledger.json','WHOLE_RECOVERY_LEDGER')
    with pytest.raises(ValueError,match='Unbound'):
        r._accepted(spec,'CONCAT',1,'999999')
    monkeypatch.setattr(r,'_terminal',lambda *a:(_ for _ in ()).throw(ValueError('running')))
    with pytest.raises(ValueError,match='running'):
        r.submit(spec,10,20,attempt=2)
    checked=[];monkeypatch.setattr(r,'_terminal',lambda *a:checked.append(a))
    state['CONCAT']['epochs']=20
    second=r.submit(spec,10,20,attempt=2)
    assert len(checked)==3 and second['attempt']==2
    r.submit(spec,10,20,attempt=2,execute=second['content_hash'])


def test_ecc_probe_precedes_expensive_parent_and_fit_work(setup,monkeypatch):
    spec,_,_,_,_=setup
    plan=r.submit(spec,10,20);r.submit(spec,10,20,execute=plan['content_hash'])
    from pathlib import Path
    job=c.read(Path(spec['root'])/'submit_1/CONCAT.json','WHOLE_RECOVERY_JOB')['job']
    monkeypatch.setenv('SLURM_JOB_NAME','r2whole_CONCAT');monkeypatch.setenv('SLURM_JOB_ID',job)
    monkeypatch.setattr(r,'parent_basis',lambda *a,**kw:pytest.fail('Loaded parent before CUDA probe'))
    monkeypatch.setattr(r,'device_check',lambda :(_ for _ in ()).throw(RuntimeError('uncorrectable ECC error')))
    with pytest.raises(RuntimeError,match='ECC'):
        r.worker(Path(spec['root']),'CONCAT',1)


def test_worker_runs_remaining_epochs_in_one_fit_with_original_parents(setup,monkeypatch):
    from pathlib import Path
    spec,parent,population,_,_=setup
    plan=r.submit(spec,10,20);r.submit(spec,10,20,execute=plan['content_hash'])
    job=c.read(Path(spec['root'])/'submit_1/CONCAT.json','WHOLE_RECOVERY_JOB')['job']
    monkeypatch.setenv('SLURM_JOB_NAME','r2whole_CONCAT');monkeypatch.setenv('SLURM_JOB_ID',job)
    monkeypatch.setattr(r,'device_check',lambda :'qualified CUDA')
    calls=[]
    def fit(*args,**kwargs):
        calls.append((args,kwargs));return {'content_hash':'finished'}
    monkeypatch.setattr(r.training,'fit',fit)
    r.worker(Path(spec['root']),'CONCAT',1)
    assert calls==[((parent,population,'CONCAT','qualified CUDA',job),{})]
    proof=c.read(Path(spec['root'])/'submit_1/CONCAT.complete.json','WHOLE_RECOVERY_CONTINUATION')
    assert proof['starting_epoch']==15 and proof['ending_epoch']==20
    assert proof['original_spec']=='original' and proof['parents']=={'spec':spec['content_hash'],'fit':'finished'}


def test_resource_review_bounds_whole_fit_and_reuses_existing_cache(tmp_path):
    root=tmp_path/'parent'
    c.publish(root/'CONCAT/epoch_15.json','EPOCH',{},checkpoint={'bytes':10_000_000})
    parent=dict(root=str(root),resource_proof={'resources':{'chunk_seconds':{k:3600 for k in r.STAGES}}})
    population=dict(view_bytes={k:100 for k in c.LAYOUTS})
    state={k:dict(epochs=15 if k=='CONCAT' else 0) for k in r.STAGES}
    value=r.resources(parent,population,state)
    assert value['seconds']['DE050']>value['seconds']['CONCAT']
    assert value['required_scratch_gib']<15 and value['hours']==48
    parent['resource_proof']['resources']['chunk_seconds']['DE000']=48000
    with pytest.raises(ValueError,match='exceeds 48 hours'):
        r.resources(parent,population,state)


def test_contiguous_epoch_prefix_and_ema_state_are_required(tmp_path,monkeypatch):
    from pathlib import Path
    # Exercise real progress validation with controlled checkpoint metadata.
    parent={'root':str(tmp_path),'recipe':c.recipe('full')};population={'content_hash':'pop'}
    for stage in ('M0HLT','OFFLINE'):
        (tmp_path/stage).mkdir();(tmp_path/stage/'training_report.json').write_text('{}')
    (tmp_path/'CONCAT').mkdir()
    for i in range(1,16):(tmp_path/'CONCAT'/f'epoch_{i:02d}.json').write_text('{}')
    rows=[dict(epoch=i,content_hash=str(i)) for i in range(1,16)]
    monkeypatch.setattr(r.training,'completed',lambda *args:dict(epochs=20,content_hash=args[2],last_epoch='last'))
    monkeypatch.setattr(r.training,'_parents',lambda *args:{})
    monkeypatch.setattr(r.training,'_restore',lambda *args:(rows,{}))
    monkeypatch.setattr(r.training,'_ema_epoch',lambda *args:None)
    monkeypatch.setattr(r.training,'_checkpoint',lambda *args:{'ema':{'updates':ema.updates(parent['recipe'],15)}})
    assert r.progress(parent,population)['CONCAT']['epochs']==15
    (tmp_path/'CONCAT/epoch_05.json').unlink()
    with pytest.raises(ValueError,match='holes'):
        r.progress(parent,population)


def test_original_ledger_requires_all_jobs_terminal_and_exact_ecc_incident(tmp_path,monkeypatch):
    parent=dict(root=str(tmp_path),content_hash='original')
    jobs={k:str(100+i) for i,k in enumerate(r.oscar.dependencies('full'))}
    jobs['CONCAT_e20']='10651108'
    c.publish(tmp_path/'submit_1/ledger.json','LEDGER',dict(spec='original'),jobs=jobs)
    log=tmp_path/'CONCAT_e20-10651108.out'
    log.write_text('Nodelist gpu3105\nRuntimeError: uncorrectable ECC error encountered\n')
    monkeypatch.setattr(r.oscar,'_accepted',lambda *a:None)
    checked=[]
    monkeypatch.setattr(r.oscar,'_terminal',lambda job,task,**kw:checked.append((job,task,kw)))
    ledger,failure=r._old_jobs(parent)
    assert len(checked)==21 and failure['job']=='10651108' and failure['node']=='gpu3105'
    assert next(kw for job,task,kw in checked if task=='CONCAT_e15')['success']
    log.write_text('RuntimeError: unrelated scientific issue\n')
    with pytest.raises(ValueError,match='GPU ECC incident'):
        r._old_jobs(parent)
    log.write_text('gpu3105 uncorrectable ECC error')
    (tmp_path/'submit_2').mkdir()
    with pytest.raises(ValueError,match='original single'):
        r._old_jobs(parent)
