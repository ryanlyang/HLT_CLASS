"""Controlled B128 fit: frozen supervision, scientific replay and one-job execution."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import math
import os
import subprocess
import sys
import time
import numpy as np
import pytest
import torch
from hlt_classification.data.cache_contracts import load_json, write_immutable_json, with_content_hash, sha256_file
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_sixclass_b128_oscar import (
    contracts as c, campaign, reuse, training, model, startup, artifacts, worker, inspect, early_memory)
from hlt_classification.luka_sixclass_wide_b256_oscar import (
    contracts as oldc, model as oldmodel, worker as oldworker, banks, contrastive)
from hlt_classification.luka_sixclass_wide_b256_oscar.sampling import BalancedSampler
from test_luka_sixclass_wide_b256_oscar import worker_fixture, cache, tiny, spec_fixture
from test_luka_fullstat_balanced_ladder import threads


def fixture_spec(tmp_path, parent):
    return c.artifact('SPEC', **{k:v for k,v in parent.items()
        if k not in ('contract','schema_version','parents','content_hash',*c.FLAGS,
                     'root','project','recipe','nodes','tasks','minutes','storage')},
        root=str(tmp_path), project='/new-project', recipe=c.recipe(), nodes={'DE000':c.node('DE000')},
        tasks=c.tasks(), minutes={'train_DE000':2880}, storage=dict(declared_available_gib=4,
        new_results_budget_bytes=4*2**30), reuse=c.artifact('REUSE', models={
            t:dict(receipt_sha256=t) for t in c.REFERENCES}))


def test_only_training_batch_and_derived_scope_change():
    new,old=c.recipe(),oldc.recipe()
    ignored={'contract','content_hash','parents','batch_size','updates_per_epoch',
             'base_recipe_sha256','exported_banks','teacher_source'}
    assert {k:v for k,v in old.items() if k not in ignored} == {k:new[k] for k in old if k not in ignored}
    assert c.BATCH==128 and c.EVAL_BATCH==256 and c.STEPS==19439 and c.DRAWS==2488148
    assert c.DRAWS % c.BATCH==84 and c.EPOCHS==20
    assert c.node('DE000')==oldc.node('DE000') and c.TEACHERS['DE000']==oldc.TEACHERS['DE000']
    assert c.tasks()=={'train_DE000':[]} and c.RESULT_GIB==4
    assert c.learning_rate(2)==1e-4 and c.learning_rate(20)==5e-6
    assert c.main_policy('DE000')['kd_weight']==0
    assert new['exported_banks']==[] and new['base_recipe_sha256']==old['content_hash']
    with pytest.raises(PermissionError):model.new_model('OFFLINE')


def test_identical_initialization_objective_and_ce_only_classifier(monkeypatch):
    tiny(monkeypatch)
    a=model.new_model('DE000');b=oldmodel.new_model('DE000')
    for key,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)
    assert model.objective is oldmodel.objective
    tr=cache(coordinate='D000');ix=np.array([1,1,2,3,4]);rng=np.random.default_rng(17)
    targets={t:SimpleNamespace(targets=rng.normal(size=(12,128)).astype(np.float32),
        probabilities=rng.dirichlet(np.ones(6),size=12).astype(np.float32)) for t in c.TEACHERS['DE000']}
    keys=torch.nn.functional.normalize(torch.randn(12,128),dim=-1)
    match=SimpleNamespace(candidate_keys=lambda indices:keys[indices])
    candidates=np.tile(np.arange(1025)%12,(len(ix),1));candidates[:,0]=ix
    a.eval()
    loss,parts=model.objective(a,tr.batch(ix),ix,targets,update=3*c.STEPS,steps=c.STEPS,
        device='cpu',sampler=match,candidates=candidates)
    expected=parts['ce']+sum(2.5*parts['embedding_'+t]+.25*parts['kd_'+t] for t in targets)+.3*parts['matching']
    torch.testing.assert_close(loss,expected)
    gradients=torch.autograd.grad(parts['ce'],tuple(a.mod.fc.parameters()),retain_graph=True)
    loss.backward()
    for p,g in zip(a.mod.fc.parameters(),gradients):torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
    assert all(p.grad is not None for p in a.parameters())
    assert not any(k.startswith(('predictors.','logit_heads.','matching.')) for k in a.deployed().state_dict())


def test_same_draw_occurrences_and_negative_candidates_across_boundaries():
    sampler=BalancedSampler(np.repeat(np.arange(6),24),np.tile(np.arange(250,2600,100),6))
    order=sampler.draw(3)
    assert len(order)==c.DRAWS
    assert np.array_equal(np.concatenate([ix for _,ix in sampler.batches(order,batch_size=128)]),order)
    assert np.array_equal(np.concatenate([ix for _,ix in sampler.batches(order,batch_size=256)]),order)
    tr=cache(coordinate='D000',rows=5400)
    keys=np.random.default_rng(11).normal(size=(5400,128)).astype(np.float32)
    keys/=np.linalg.norm(keys,axis=1,keepdims=True)
    matching=contrastive.Sampler(keys,tr.identities,tr.labels,device='cpu')
    positions=np.array([126,127,128,129,254,255,256,257])
    ids=np.array([1,1,2,3,4,4,5,6])
    together,_=matching.sample(ids,3,positions,evidence=False)
    regrouped=np.concatenate([matching.sample(ids[j:j+2],3,positions[j:j+2],evidence=False)[0] for j in range(0,8,2)])
    assert np.array_equal(together,regrouped)


def test_prediction_and_timing_keep_eval_batch_256(monkeypatch):
    seen=[]
    class Net:
        def eval(self):return self
    monkeypatch.setattr(model,'forward',lambda net,raw,*a,**kw:(seen.append(len(raw['labels'])) or torch.zeros(len(raw['labels']),6)))
    predictions=training.predict(Net(),cache(role='validation',rows=600),'cpu')
    assert seen==[256,256,88] and predictions.shape==(600,6)
    t=startup.estimate('DE000',.1,.2,0,30)
    expected=math.ceil((30+3600+1.3*(20*19439*.1+21*(math.ceil(c.COUNTS['validation']/256)+math.ceil(c.OUTSIDE['validation']/256))*.2))/60)
    assert t['conservative_minutes']==expected


@pytest.mark.parametrize('field,value',[('recipe',{}),('tasks',{}),('nodes',{}),('counts',{}),
    ('gpu','a40'),('memory_mb',1),('candidate_workers',0),('final_test_accessed',True)])
def test_rehashed_control_changes_rejected(tmp_path,monkeypatch,field,value):
    parent=spec_fixture(tmp_path/'old');s=fixture_spec(tmp_path/'new',parent)
    monkeypatch.setattr(reuse,'check',lambda *a,**kw:parent)
    campaign.check(s,live=False)
    s[field]=value
    with pytest.raises(ValueError):campaign.check(with_content_hash(s),live=False)


@pytest.mark.parametrize('ambiguous',[False,True])
def test_one_job_journal_and_duplicate_protection(tmp_path,monkeypatch,ambiguous):
    s=fixture_spec(tmp_path,spec_fixture(tmp_path/'old'))
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(reuse,'check',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:{})
    reviews=[];calls=[]
    monkeypatch.setattr(campaign,'site',lambda rows:reviews.append(rows))
    def run(args,**kw):calls.append(args);return SimpleNamespace(returncode=0,stdout='uncertain' if ambiguous else '201',stderr='')
    monkeypatch.setattr(subprocess,'run',run)
    plan=campaign.queue(s)
    assert plan['scientific_fits']==1 and plan['preflight_jobs']==0 and not calls
    with pytest.raises(PermissionError):campaign.queue(s,execute=True)
    if ambiguous:
        with pytest.raises(RuntimeError):campaign.queue(s,execute=True,authorization=c.AUTH)
        with pytest.raises(ValueError,match='Ambiguous'):campaign.queue(s,execute=True,authorization=c.AUTH,resume=True)
    else:
        assert campaign.queue(s,execute=True,authorization=c.AUTH)=={'train_DE000':'201'}
        with pytest.raises(FileExistsError):campaign.queue(s,execute=True,authorization=c.AUTH)
        monkeypatch.setattr(campaign,'terminal',lambda job:(_ for _ in ()).throw(ValueError('not confirmed terminal')))
        with pytest.raises(ValueError,match='terminal'):campaign.remaining(s,True)
    assert len(calls)==1 and len(reviews)==2
    assert '--gres=gpu:l40s:1' in calls[0] and '--time=2880' in calls[0]
    assert not any(x.startswith('--dependency') for x in calls[0])


def frozen_fixture(tmp_path,monkeypatch):
    old,tr,val,sampler,jobs=worker_fixture(tmp_path/'old',monkeypatch)
    for stage in oldc.STAGES:oldworker.run(old,'train_'+stage,device='cpu')
    monkeypatch.setattr(c,'JOBS',{x['task'].removeprefix('train_'):x['job'] for x in jobs})
    monkeypatch.setattr(reuse,'parent',lambda path:old)
    models={}
    for stage in c.REFERENCES:
        path=Path(old['root'])/('train_'+stage)/'result.json';r=load_json(path)
        bank=load_json(r['files']['bank']['path'])['content_hash'] if stage!='DE000' else None
        models[stage]=dict(origin_spec=file_ref(Path(old['root'])/'campaign_spec.json'),result=file_ref(path),
            receipt_sha256=r['content_hash'],bank_sha256=bank)
    record=c.artifact('REUSE',parents=dict(reference_spec=old['content_hash']),
        spec=file_ref(Path(old['root'])/'campaign_spec.json'),source=old['source'],models=models)
    reuse.check(record)
    monkeypatch.setattr(reuse,'authenticate',lambda path:record)
    monkeypatch.setattr(c,'DRAWS',24);monkeypatch.setattr(c,'BATCH',4);monkeypatch.setattr(c,'STEPS',6)
    monkeypatch.setattr(c,'COUNTS',oldc.COUNTS);monkeypatch.setattr(c,'OUTSIDE',oldc.OUTSIDE)
    s=fixture_spec(tmp_path/'new',old);s=with_content_hash(dict(s,reuse=record))
    write_immutable_json(Path(s['root'])/'campaign_spec.json',s)
    new_jobs=[dict(task='train_DE000',job='201')]
    monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**kw:new_jobs)
    monkeypatch.setattr(campaign,'source',lambda *a:{})
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:{})
    check=campaign.check
    monkeypatch.setattr(campaign,'check',lambda s,**kw:check(s,live=False))
    monkeypatch.setattr(worker,'allocation',lambda *a:new_jobs[-1]['job'])
    monkeypatch.setattr(worker,'memory_snapshot',lambda _:dict(peak_rss_bytes=1024,rss_bytes=1024,gpu_peak_bytes=0))
    def early(s,stage,loaded,device,folder):
        write_immutable_json(folder/'early_memory.json',c.artifact('EARLY_MEMORY',parents=dict(spec=s['content_hash']),
            stage=stage,passed=True,batch_size=c.BATCH,evaluation_batch_size=c.EVAL_BATCH))
    monkeypatch.setattr(early_memory,'run',early)
    def start(s,stage,*args,remaining_epochs,**kw):
        return c.artifact('STARTUP',parents=dict(spec=s['content_hash']),stage=stage,
            main_head=c.main_policy(stage),installed_weaver_parity=True,finite_connected_gradients=True,
            classifier_objective_verified=True,native_deployment_parity=True,full_support=True,probe_discarded=True,
            integrated_two_epoch_miniature=True,matching_serial_parity=True,
            timing=startup.estimate(stage,.001,.001,0,0,remaining_epochs))
    monkeypatch.setattr(startup,'run',start)
    return s,new_jobs,record


def test_frozen_banks_worker_resume_publication_and_comparisons(tmp_path,monkeypatch,capsys):
    s,jobs,record=frozen_fixture(tmp_path,monkeypatch)
    # Exercise the actual original-artifact replay body, with site/accounting mocked.
    from hlt_classification import provenance
    monkeypatch.setattr(provenance,'capture_source_snapshot',lambda *a,**kw:{})
    monkeypatch.setattr(reuse.original_campaign,'terminal',lambda job:[job,'COMPLETED','0:0'])
    monkeypatch.setattr(sys,'argv',['replay',str(tmp_path/'old/campaign_spec.json'),json.dumps(c.JOBS)])
    exec(compile(reuse.REPLAY,'<reference replay>','exec'),{})
    line=next(x for x in capsys.readouterr().out.splitlines() if x.startswith('B128_REUSE='))
    assert json.loads(line.removeprefix('B128_REUSE='))==record['models']
    parent_files={p:sha256_file(p) for p in (tmp_path/'old').rglob('*') if p.is_file()}
    # Never train/export a teacher; original Bank validates its original parents and rows.
    monkeypatch.setattr(banks,'export',lambda *a,**kw:pytest.fail('No outgoing bank is allowed'))
    first=worker.run(s,'train_DE000',device='cpu')
    reference=artifacts.completed(s,'DE000')
    assert reference['report']['passes']==20
    assert reference['report']['validation_history'][-1]['update']==120
    assert not (Path(s['root'])/'train_DE000/runs/201/bank').exists()
    inspection=inspect.results(s);inspect.print_results(inspection);inspect.progress(s)
    assert set(inspection['models'])=={'M0HLT','OFFLINE','DE000 B256','DE000 B128'}
    assert not inspection['checkpoint_reselection']
    assert 'FULL VALIDATION' in capsys.readouterr().out
    # A fresh experiment interrupted before epoch publication restores model/optimizer/RNG exactly.
    retry=with_content_hash(dict(s,root=str(tmp_path/'retry')))
    write_immutable_json(Path(retry['root'])/'campaign_spec.json',retry)
    original=artifacts.save_epoch
    def interrupted(root,folder,stage,epoch,*args):
        if epoch==11:raise RuntimeError('injected interruption')
        return original(root,folder,stage,epoch,*args)
    monkeypatch.setattr(artifacts,'save_epoch',interrupted)
    with pytest.raises(RuntimeError,match='injected'):worker.run(retry,'train_DE000',device='cpu')
    assert len(list((Path(retry['root'])/'train_DE000/epochs').glob('*.json')))==10
    jobs.append(dict(task='train_DE000',job='202'));monkeypatch.setattr(artifacts,'save_epoch',original)
    final=worker.run(retry,'train_DE000',device='cpu');resumed=artifacts.completed(retry,'DE000')
    a=torch.load(first['files']['checkpoint']['path'],weights_only=True)
    b=torch.load(final['files']['checkpoint']['path'],weights_only=True)
    for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
    for key in ('validation','full_validation','full_hbb','sampling','losses'):
        assert [x[key] for x in reference['report']['validation_history']]==[x[key] for x in resumed['report']['validation_history']]
    assert parent_files=={p:sha256_file(p) for p in parent_files}
    broken=deepcopy(record);broken['models']['OFFLINE']['receipt_sha256']='0'*64
    with pytest.raises(ValueError,match='result/job'):reuse.check(with_content_hash(broken))
    # Registered reuse is not enough if payload bytes later disappear/change.
    r=reuse.result(s,'OFFLINE');path=r['folder']/'bank/targets.npy';path.write_bytes(path.read_bytes()+b'corrupt')
    tr=cache(coordinate='D000',rows=144)
    with pytest.raises(ValueError):banks.Bank(r['folder']/'bank',tr,'OFFLINE',r['refs'],r['spec'])
    with pytest.raises(ValueError):exec(compile(reuse.REPLAY,'<reference replay>','exec'),{})


def test_original_authentication_isolated_to_recorded_checkout(tmp_path,monkeypatch):
    old=spec_fixture(tmp_path);write_immutable_json(tmp_path/'campaign_spec.json',old)
    monkeypatch.setattr(reuse,'parent',lambda *a:old)
    monkeypatch.setattr(reuse,'check',lambda *a,**kw:old)
    calls=[]
    def run(args,**kw):calls.append((args,kw));return SimpleNamespace(stdout='B128_REUSE={}\n')
    monkeypatch.setattr(subprocess,'run',run)
    reuse.authenticate(tmp_path/'campaign_spec.json')
    args,kw=calls[0]
    assert args[0]==str(Path(old['environment_dir'])/'bin/python')
    assert kw['env']['PYTHONPATH']==str(Path(old['project'])/'src') and kw['env']['PYTHONNOUSERSITE']=='1'
    assert kw['env']['LD_LIBRARY_PATH']==str(Path(old['environment_dir'])/'lib')
    assert 'artifacts.completed(s,stage' in args[4] and 'validate_file_ref(ref' in args[4]
    assert not any(x in args[4] for x in ('scancel','sbatch','unlink','rmtree'))


def test_exact_slurm_allocation_and_persistent_runtime(tmp_path,monkeypatch):
    s=fixture_spec(tmp_path,spec_fixture(tmp_path/'old'))
    s['environment_dir']=sys.prefix
    monkeypatch.setenv('SLURM_JOB_ID','201');monkeypatch.setenv('PYTHONNOUSERSITE','1')
    monkeypatch.setenv('LD_LIBRARY_PATH',str(Path(sys.prefix)/'lib'))
    monkeypatch.setattr(campaign,'binding',lambda *a:None);monkeypatch.setattr(campaign,'runtime',lambda:{})
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True);monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(torch.cuda,'is_bf16_supported',lambda:True);monkeypatch.setattr(torch.cuda,'get_device_name',lambda i:'NVIDIA L40S')
    def response(args,**kw):
        out='ClusterName = slurmctld\n' if args[-1]=='config' else (
            'JobId=201 JobState=RUNNING Account=default QOS=norm-gpu Partition=gpu JobName=luka6b128_train_DE000 '
            f'Comment={s["content_hash"]}:train_DE000 WorkDir=/new-project NumCPUs=6 NumNodes=1 NumTasks=1 CPUs/Task=6 '
            'AllocTRES=cpu=6,mem=187.5G,node=1,gres/gpu=1 TimeLimit=2-00:00:00')
        return SimpleNamespace(stdout=out)
    monkeypatch.setattr(subprocess,'run',response)
    assert worker.allocation(s,'train_DE000')=='201'
    with pytest.raises(PermissionError):worker.allocation(s,'train_OFFLINE')
    s['minutes']['train_DE000']=2881
    with pytest.raises(PermissionError,match='Walltime'):worker.allocation(s,'train_DE000')


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA qualification requires a local GPU')
def test_real_production_model_b128_integrated_acceptance(tmp_path,monkeypatch):
    n=5400;tr=cache(coordinate='D000',rows=n);val=cache(role='validation',coordinate='D000')
    sampler=BalancedSampler(tr.labels,250+100*(np.arange(n)//6%24))
    rng=np.random.default_rng(72)
    targets={t:SimpleNamespace(targets=rng.normal(size=(n,128)).astype(np.float32),
        probabilities=np.full((n,6),1/6,np.float32)) for t in c.TEACHERS['DE000']}
    keys=rng.normal(size=(n,128)).astype(np.float32);keys/=np.linalg.norm(keys,axis=1,keepdims=True)
    matching=contrastive.Sampler(keys,tr.identities,tr.labels,device='cuda')
    monkeypatch.setattr(startup,'memory_snapshot',lambda _:dict(rss_bytes=2**30,peak_rss_bytes=2**30,
        gpu_peak_bytes=torch.cuda.max_memory_allocated()))
    monkeypatch.setattr(early_memory,'memory_snapshot',startup.memory_snapshot)
    s=fixture_spec(tmp_path,spec_fixture(tmp_path/'old'))
    monkeypatch.setattr(early_memory,'witnesses',lambda *a:({
        'train':cache(coordinate='D000',rows=1),
        'validation':cache(role='validation',coordinate='D000',rows=1),
        'outside_validation':cache(role='validation',coordinate='D000',rows=1)},[]))
    early=early_memory.run(s,'DE000',None,'cuda',tmp_path)
    assert early['batch_size']==128 and early['evaluation_batch_size']==256 and early['native_steps']==3
    proof=startup.run(s,'DE000',tr,val,targets,sampler,matching,'cuda',tmp_path,time.monotonic(),remaining_epochs=0,outside=val)
    assert proof['installed_weaver_parity'] and proof['matching_serial_parity']
    assert proof['classifier_objective_verified'] and proof['probe_discarded']
    mini=load_json(tmp_path/'startup_diagnostics/miniature.json')
    assert len(mini['history'])==2 and mini['checkpoint_reload_verified']


def test_real_bash_detachment_and_all_script_syntax(tmp_path):
    bash='C:/Program Files/Git/bin/bash.exe' if sys.platform=='win32' else 'bash'
    repo=Path(__file__).resolve().parents[1]
    def sp(path):
        p=Path(path).resolve();return '/'+p.drive[0].lower()+p.as_posix()[2:] if sys.platform=='win32' else str(p)
    for name in ('scripts/launch_luka_sixclass_b128_oscar.sh','sbatch/run_luka_sixclass_b128_oscar.sh','sbatch/luka_sixclass_b128_oscar_common.sh'):
        subprocess.run([bash,'-n',str(repo/name)],check=True)
    project=tmp_path/'project';(project/'scripts').mkdir(parents=True);(project/'sbatch').mkdir()
    script=project/'scripts/launch_luka_sixclass_b128_oscar.sh';script.write_bytes((repo/'scripts'/script.name).read_bytes())
    (project/'sbatch/luka_sixclass_b128_oscar_common.sh').write_bytes(b':\n')
    fake=tmp_path/'env';(fake/'bin').mkdir(parents=True)
    bindir=tmp_path/'bin';bindir.mkdir();calls=tmp_path/'calls'
    for path,body in {bindir/'git':'printf "%040d\\n" 1\n',bindir/'tail':'echo TAIL_ATTACHED\n',
                      fake/'bin/python':'sleep 1\nprintf "%s\\n" "$*" >> "$FIXTURE_CALLS"\n'}.items():
        path.write_bytes(('#!/usr/bin/env bash\n'+body).encode());path.chmod(0o755)
    envfile=tmp_path/'env.sh';envfile.write_bytes(b'export PATH="${FIXTURE_BIN}:${PATH}"\n')
    data=tmp_path/'data';data.mkdir();(data/'transfer_complete.json').write_text('{}');root=tmp_path/'result'
    env=dict(os.environ,BASH_ENV=sp(envfile),FIXTURE_BIN=sp(bindir),FIXTURE_CALLS=sp(calls))
    args=[bash,str(script),'detach',sp(project),sp(data),sp(root),'0'*39+'1','4',sp(fake),'--authorize',c.AUTH]
    result=subprocess.run(args,env=env,capture_output=True,text=True,timeout=10)
    assert result.returncode==0,result.stderr
    assert 'TAIL_ATTACHED' in result.stdout
    log=Path(str(root)+'.launch')/'launcher.log';deadline=time.monotonic()+10
    while (not log.exists() or 'LAUNCHER_EXIT=0' not in log.read_text()) and time.monotonic()<deadline:time.sleep(.05)
    assert 'LAUNCHER_EXIT=0' in log.read_text()
    lines=calls.read_text().splitlines();assert len(lines)==2 and ' register ' in lines[0] and ' queue ' in lines[1]
    assert '--authorize '+c.AUTH in lines[1] and '--execute' in lines[1]
    assert subprocess.run(args,env=env,capture_output=True,timeout=5).returncode!=0


def test_donor_git_bytes_are_pinned():
    repo=Path(__file__).resolve().parents[1]
    manifest=load_json(repo/'src/hlt_classification/luka_sixclass_b128_oscar/donors.json')
    import hashlib
    for path,digest in manifest['files'].items():
        value=subprocess.run(['git','show',c.PARENT_COMMIT+':'+path],cwd=repo,capture_output=True,check=True).stdout
        assert hashlib.sha256(value).hexdigest()==digest,path
    assert 'src/hlt_classification/luka_sixclass_wide_b256_oscar/model.py' in manifest['files']
