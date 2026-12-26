"""Historical parent job representations and fail-closed continuation binding."""
from copy import deepcopy

import pytest

from hlt_classification.run2_t02 import contracts as c, parents


@pytest.fixture
def historical(tmp_path,monkeypatch):
    old=parents.old;recovery=parents.recovery
    root=tmp_path/'original';resume=tmp_path/'continuation';checkout=tmp_path/'source'
    worker=checkout/recovery.WORKER;worker.parent.mkdir(parents=True);worker.write_text('locked worker\n')
    environment=dict(runtime='fixed')
    parent=dict(root=str(root),content_hash='original',source=dict(commit=c.BASE_DONOR))
    population=dict(content_hash='population')
    basis=dict(scientific_source={'science.py':'unchanged'})
    spec=old.publish(resume/'recovery_spec.json','WHOLE_RECOVERY_SPEC',{},root=str(resume),
        parent_root=str(root),basis=basis,environment=environment,
        source=dict(project=str(checkout),recovery_worker_sha256=c.sha256_file(worker)))
    old.publish(root/'whole_fit_recovery_claim.json','WHOLE_RECOVERY_CLAIM',
                dict(spec=spec['content_hash']),root=str(resume))
    originals=dict(M0HLT_e20='10651100',OFFLINE_e20='10651104')
    old.publish(root/'submit_1/ledger.json','LEDGER',{},jobs=originals)
    jobs=dict(CONCAT='10887582',DE050='10887583',DE000='10887584')
    old.publish(resume/'submit_1/ledger.json','WHOLE_RECOVERY_LEDGER',dict(spec=spec['content_hash']),jobs=jobs)
    # Both original worker functions pass SLURM_JOB_ID directly to fit(),
    # and training_report.json serializes that string without a wrapper.
    fits={stage:old.record('FIT',{},stage=stage,job=jobs.get(stage,originals.get(stage+'_e20')))
          for stage in old.STAGES}
    for stage,job in jobs.items():
        old.publish(resume/'submit_1'/(stage+'.complete.json'),'WHOLE_RECOVERY_CONTINUATION',
            dict(spec=spec['content_hash'],fit=fits[stage]['content_hash']),stage=stage,job=job,
            ending_epoch=20,original_spec=parent['content_hash'],scientific_source=basis['scientific_source'],
            final_test_accessed=False)
    monkeypatch.setattr(recovery,'parent_basis',lambda *a:(parent,population,basis))
    monkeypatch.setattr(recovery,'_policy',lambda *a:None)
    monkeypatch.setattr(parents.dense,'_checkout',lambda *a:checkout)
    monkeypatch.setattr(parents.dense,'scientific_source',lambda *a:basis['scientific_source'])
    checks=[]
    monkeypatch.setattr(recovery,'_accepted',lambda s,t,a,j:checks.append((t,a,j)))
    monkeypatch.setattr(recovery,'_terminal',lambda *a:None)
    monkeypatch.setattr(parents.oscar,'_run',lambda args:args[args.index('-j')+1]+'|COMPLETED|0:0|')
    def completed(s,p,stage,seen):
        seen[stage]=deepcopy(fits[stage]);return seen[stage]
    monkeypatch.setattr(parents.training,'completed',completed)
    return root,resume,environment,fits,checks


def change_job(historical,stage,value):
    """Keep metadata hashes consistent so the job check itself is exercised."""
    root,resume,environment,fits,_=historical
    old=parents.old
    fits[stage]=old.record('FIT',{},stage=stage,job=value)
    if stage in parents.recovery.STAGES:
        path=resume/'submit_1'/(stage+'.complete.json')
        done=old.read(path,'WHOLE_RECOVERY_CONTINUATION')
        body={k:v for k,v in done.items() if k!='content_hash'}
        body['parents']['fit']=fits[stage]['content_hash']
        path.write_bytes(old.canonical_json_bytes(old.with_content_hash(body)))


def test_real_legacy_string_jobs_are_authenticated(historical):
    root,resume,environment,fits,checks=historical
    _,_,seen,evidence=parents.authenticate(root,environment)
    assert seen==fits
    assert {t:j for t,a,j in checks}==dict(CONCAT='10887582',DE050='10887583',DE000='10887584')
    assert evidence['executions']['CONCAT']['attempt']==1
    assert evidence['executions']['CONCAT']['job']=='10887582'


@pytest.mark.parametrize('stage',('M0HLT','OFFLINE','CONCAT','DE050','DE000'))
def test_different_job_still_fails_closed(historical,stage):
    root,resume,environment,fits,_=historical
    change_job(historical,stage,'99999999')
    with pytest.raises(ValueError,match='job'):
        parents.authenticate(root,environment)


@pytest.mark.parametrize('stage',('M0HLT','OFFLINE','CONCAT','DE050','DE000'))
def test_unexpected_dictionary_is_not_silently_accepted(historical,stage):
    root,resume,environment,fits,_=historical
    change_job(historical,stage,dict(id=fits[stage]['job'],attempt=1))
    with pytest.raises(ValueError,match='job'):
        parents.authenticate(root,environment)
