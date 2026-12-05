"""Uncapped EMA teacher ladder, midpoint continuation, dual readouts and queue tooling."""
from contextlib import nullcontext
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
from hlt_classification.data.cache_contracts import (
    load_json,write_immutable_json,with_content_hash,sha256_file,deterministic_npz_bytes)
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_sixclass_ema_ladder_oscar import (
    contracts as c,campaign,population,sampling,training,artifacts,model,worker,views,
    banks,startup,early_memory,inspect,execution)
from hlt_classification.luka_sixclass_ema_ladder_oscar.ema import Average
from hlt_classification.luka_sixclass_wide_b256_oscar import contracts as oldc
from hlt_classification.luka_sixclass_ema_ladder_oscar import contrastive
from test_luka_sixclass_wide_b256_oscar import cache,tiny
from test_luka_fullstat_balanced_ladder import threads


def spec_fixture(root,monkeypatch=None):
    pop=oldc.artifact('POPULATION',parents=dict(foundation=c.PARENT_HASH,role_population=c.ROLE_POPULATION_HASH),
        policy=c.population_policy(),counts=dict(c.COUNTS,unused=c.UNUSED),outside_counts=c.OUTSIDE)
    if monkeypatch is not None:monkeypatch.setattr(c,'POPULATION_HASH',pop['content_hash'])
    return c.artifact('SPEC',root=str(root),dataset='/dataset',project='/project',commit='f'*40,source={},
        environment_dir='/env',environment={},gpu='l40s',foundation_producer={},population=pop,
        population_root=str(root/'population'),recipe=c.recipe(),nodes={s:c.node(s) for s in c.STAGES},
        counts=c.COUNTS,cpus=6,memory_mb=192000,
        minutes={t:4320 if t=='train_CONCAT' else 2880 for t in c.tasks()},
        preparation_workers=4,candidate_workers=3,tasks=c.tasks(),
        storage=dict(declared_available_gib=24,new_results_budget_bytes=c.RESULT_GIB*2**30),
        execution_site=c.SITE,transfer_manifest_sha256=c.TRANSFER_HASH,backend=campaign.backend())


def test_registered_counts_schedule_and_ema_teachers():
    assert (c.DRAWS,c.BATCH,c.STEPS,c.DRAWS%c.BATCH)==(2488148,256,9720,84)
    assert c.STEPS*c.EPOCHS==194400 and c.EPOCHS*c.DRAWS==49762960 and c.CHECKS==40
    assert c.COUNTS==oldc.COUNTS and c.POPULATION_HASH==oldc.POPULATION_HASH
    assert c.cursor(1)==dict(check_index=1,epoch=1,epoch_fraction=.5,batch=4860,update=4860,
        draws_consumed=1244160,total_draws=1244160)
    assert c.cursor(40)['total_draws']==49762960 and c.cursor(40)['update']==194400
    assert c.learning_rate(2)==1e-4 and c.learning_rate(20)==5e-6
    assert c.ema_policy()['matched_ema_anchors'] and c.ema_policy()['teacher_readout']=='selected_ema_only'
    assert c.TEACHERS==oldc.TEACHERS and all(c.main_policy(stage)['kd_weight']==0 for stage in c.STAGES)
    assert c.recipe()['normalization']==oldc.recipe()['normalization'] and 'cap' not in c.recipe()
    assert c.recipe()['teacher_source']=='fresh_same_campaign_only'
    assert c.recipe()['contrastive_teacher_readout']=='same_selected_ema_OFFLINE_bank'
    assert c.valid_minutes(1,{t:4320 if t=='train_CONCAT' else 2880 for t in c.tasks()})
    assert not c.valid_minutes(1,{t:2880 for t in c.tasks()})


def population_fixture(monkeypatch):
    y=np.repeat(np.tile(np.arange(6),24),5).astype(np.int64)
    pt=np.repeat(np.repeat(np.arange(250,2600,100),6),5).astype(float)
    n=len(y)
    # Includes in/outside validation, test, and unused; these roles must be untouched.
    rs=np.r_[np.zeros(n,np.uint8),np.ones(12,np.uint8),np.full(12,2,np.uint8),np.full(12,3,np.uint8)]
    a=dict(labels=np.r_[y,np.tile(np.arange(6),6)],jet_pt=np.r_[pt,np.tile([500.,2800.],18)],
           roles=rs.copy(),jet_nparticles=np.full(len(rs),3),hlt_jet_nparticles=np.full(len(rs),2))
    f=dict(content_hash='a'*64,files=[dict(path='raw/x.root',sha256='b'*64,tree_key='tree;1')])
    parent=dict(content_hash='c'*64)
    def build(*args,**kw):write_immutable_json(Path(args[1])/'population.json',parent)
    monkeypatch.setattr(population.parent,'build',build)
    monkeypatch.setattr(population.parent,'load',lambda *args,**kw:(parent,f,[a],[rs],{},None))
    return a,rs,f


def test_uncapped_population_and_sealed_roles(tmp_path,monkeypatch):
    a,rs,f=population_fixture(monkeypatch);before=rs.copy()
    folder=tmp_path/'pop';p=population.build(tmp_path/'data',folder,production=False)
    result=population.load(tmp_path/'data',folder,production=False)
    assert p['counts']['train']==720 and np.array_equal(rs,before)
    assert np.all(np.asarray(p['class_bin_counts'])==5)
    assert not any('test' in key for key in result[4])
    assert result[-1].counts.sum()==720
    changed={k:v.copy() for k,v in result[4].items()};changed['train_identities'][0,0]^=1
    (folder/'rows.npz').write_bytes(deterministic_npz_bytes(changed))
    p['rows']=file_ref(folder/'rows.npz',root=folder)
    (folder/'population.json').write_text(json.dumps(with_content_hash(p)))
    with pytest.raises(ValueError,match='Canonical TRAIN'):population.load(tmp_path/'data',folder,production=False)


def test_actual_uncapped_audit_and_all_draws():
    from hlt_classification.luka_sixclass_cap50k_oscar import contracts as cap
    audited=load_json(Path(cap.__file__).with_name('population_audit.json'));cap.validate(audited,'POPULATION')
    assert audited['content_hash']==cap.POPULATION_HASH
    assert np.asarray(audited['original_class_bin_counts']).sum()==c.ELIGIBLE
    y=np.tile(np.arange(6),24);pt=np.repeat(np.arange(250,2600,100),6)
    sampler=sampling.BalancedSampler(y,pt);order=sampler.draw(1)
    batches=list(sampler.batches(order))
    assert len(batches)==9720 and len(batches[-1][1])==84
    assert np.array_equal(np.concatenate([ix for _,ix in batches]),order)
    assert np.array_equal(sampler.draw(1),order) and not np.array_equal(sampler.draw(2),order)
    assert np.array_equal(np.concatenate([ix for _,ix in sampler.batches(order,start_update=4860)]),order[1244160:])
    with pytest.raises(ValueError):sampling.BalancedSampler(y,pt,role='final_test')


@pytest.mark.parametrize('stage',['M0HLT','OFFLINE','CONCAT','UE100','DE050','DE000'])
def test_only_authorized_train_validation_particles_read(tmp_path,monkeypatch,stage):
    import uproot
    from test_luka_fullstat import write_root
    a,rs,f=population_fixture(monkeypatch)
    path=tmp_path/'raw/x.root';write_root(path,[161]*len(rs))
    f['files'][0].update(sha256=sha256_file(path),tree_key='tree',entries=len(rs),category='signal')
    folder=tmp_path/'pop';population.build(tmp_path,folder,production=False)
    loaded=population.load(tmp_path,folder,production=False)
    accepted=np.logical_or.reduce(list(population.masks(a,loaded[3][0]).values()))
    actual=uproot.behaviors.TBranch.HasBranches.arrays;reads=[]
    def guarded(tree,expressions,*args,**kw):
        lo,hi=kw['entry_start'],kw['entry_stop']
        assert np.all(accepted[lo:hi])
        if stage in ('M0HLT','DE000'):assert all(k.startswith('hlt_') for k in expressions)
        reads.append((lo,hi));return actual(tree,expressions,*args,**kw)
    monkeypatch.setattr(uproot.behaviors.TBranch.HasBranches,'arrays',guarded)
    s=dict(dataset=str(tmp_path),preparation_workers=1,memory_mb=192000,content_hash='f'*64)
    caches,proof=views.load(s,stage,loaded,workers=1)
    assert reads and len(caches['train'])==720 and proof['full_particle_support']
    assert np.array_equal(caches['train'].identities,loaded[4]['train_identities'])
    assert np.array_equal(caches['validation'].identities,loaded[4]['validation_identities'])


def test_matching_candidates_preserve_original_occurrence_identity():
    from hlt_classification.luka_sixclass_wide_b256_oscar import contrastive as old
    tr=cache(rows=5400);keys=np.zeros((5400,128),np.float32);keys[:,0]=1
    new=contrastive.Sampler(keys,tr.identities,tr.labels)
    original=old.Sampler(keys,tr.identities,tr.labels)
    ids=np.array([0,0,1,2]);positions=np.array([0,128,c.DRAWS-2,c.DRAWS-1])
    expected,_=original.sample(ids,3,positions)
    got,_=new.sample(ids,3,positions)
    assert np.array_equal(got,expected)
    with contrastive.CPUWorkers(new,workers=2):
        parallel,_=new.sample(ids,3,positions)
    assert np.array_equal(parallel,expected)
    with pytest.raises(ValueError):new.sample(np.array([0]),1,np.array([c.DRAWS]))


def worker_fixture(tmp_path,monkeypatch):
    tiny(monkeypatch)
    from hlt_classification.luka_sixclass_wide_b256_oscar import model as donor_model
    config=donor_model.old_config();config['pair_embed_dims']=[4,4,4]
    monkeypatch.setattr(donor_model,'old_config',lambda:deepcopy(config))
    for name,value in dict(DRAWS=26,BATCH=8,STEPS=4,ELIGIBLE=144).items():monkeypatch.setattr(c,name,value)
    monkeypatch.setattr(c,'COUNTS',dict(train=144,validation=12,final_test=6))
    monkeypatch.setattr(c,'OUTSIDE',dict(c.OUTSIDE,validation=12))
    tr=cache(coordinate='OFFLINE',rows=144);val=cache(role='validation',coordinate='OFFLINE',rows=12)
    val.identities[:,20]=1;outside=deepcopy(val);outside.identities[:,20]=2
    sampler=sampling.BalancedSampler(tr.labels,250+100*(np.arange(len(tr))//6))
    s=spec_fixture(tmp_path);write_immutable_json(tmp_path/'campaign_spec.json',s)
    monkeypatch.setattr(campaign,'check',lambda s,**kw:s);monkeypatch.setattr(campaign,'source',lambda *a:{})
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:{})
    accepted=[dict(task='train_'+stage,job=str(100+i)) for i,stage in enumerate(c.STAGES)]
    monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**kw:accepted)
    monkeypatch.setattr(worker,'allocation',lambda s,t:next(r['job'] for r in reversed(accepted) if r['task']==t))
    monkeypatch.setattr(worker.lineage,'verify',lambda *a:{})
    arrays=dict(validation_pt=np.full(12,650.),outside_validation_pt=np.full(12,2800.))
    monkeypatch.setattr(population,'load',lambda *a,**kw:(s['population'],None,None,None,arrays,sampler))
    def inputs(s,stage,*args,**kwargs):
        caches=dict(train=deepcopy(tr),validation=deepcopy(val),outside_validation=deepcopy(outside))
        for x in caches.values():x.coordinate_name=c.COORDINATES[stage]
        return caches,c.artifact('VIEW_BUILD',parents=dict(spec=s['content_hash']),stage=stage,mapping=[])
    monkeypatch.setattr(views,'load',inputs)
    monkeypatch.setattr(worker,'memory_snapshot',lambda _:dict(peak_rss_bytes=1024,rss_bytes=1024,gpu_peak_bytes=0))
    # Hardware acceptance is covered separately on real CUDA below.
    def early(s,stage,loaded,device,folder):
        write_immutable_json(folder/'early_memory.json',c.artifact('EARLY_MEMORY',parents=dict(spec=s['content_hash']),
            stage=stage,passed=True,batch_size=c.BATCH,evaluation_batch_size=c.EVAL_BATCH))
    monkeypatch.setattr(early_memory,'run',early)
    monkeypatch.setattr(startup,'run',lambda s,stage,*args,**kw:c.artifact('STARTUP',parents=dict(spec=s['content_hash']),stage=stage))
    monkeypatch.setattr(artifacts,'startup_evidence',lambda *a,**kw:None)
    class Match:
        def __init__(self,keys,identities,labels,**kw):self.keys=torch.from_numpy(keys);self.identities=identities;self.labels=labels
        def candidate_keys(self,ix):return self.keys[ix]
    def lookahead(match,order,epoch,*,batch_size,start_update=0):
        def rows():
            for _,ix in sampler.batches(order,batch_size=batch_size,start_update=start_update):
                candidates=np.tile(np.arange(1025)%len(tr),(len(ix),1));candidates[:,0]=ix
                yield ix,candidates
        return nullcontext(rows())
    monkeypatch.setattr(contrastive,'Sampler',Match)
    monkeypatch.setattr(contrastive,'CPUWorkers',lambda *a,**kw:nullcontext())
    monkeypatch.setattr(contrastive,'Lookahead',lookahead)
    return s,tr,val,sampler,accepted


def test_six_real_workers_ema_banks_both_readouts_and_matched_recovery(tmp_path,monkeypatch,capsys):
    s,tr,val,sampler,jobs=worker_fixture(tmp_path,monkeypatch);exposures=[]
    for stage in c.STAGES:
        receipt=worker.run(s,'train_'+stage,device='cpu');done=artifacts.completed(s,stage)
        assert done['report']['passes']==40 and done['report']['full_epochs']==20 and done['report']['validation_history'][-1]['update']==80
        exposures.append([row['sampling'] for row in done['report']['validation_history']])
        for name in ('checkpoint','ema_checkpoint'):
            state=torch.load(receipt['files'][name]['path'],weights_only=True)
            assert not any(k.startswith(('predictors.','logit_heads.','matching.')) for k in state)
        if stage!='DE000':
            bank=banks.Bank(done['folder']/'bank',tr,stage,done['refs'],s)
            assert bank.manifest['teacher_readout']=='ema' and bank.targets.shape==(144,128)
            native=model.new_model(stage).deployed();native.load_state_dict(torch.load(receipt['files']['ema_checkpoint']['path'],weights_only=True))
            native.requires_grad_(False)
            with torch.inference_mode():
                expected=(model.forward(native,tr.batch(np.arange(144)),'cpu',bf16=False)/2).softmax(-1).numpy()
                _,embedding=model.forward(native,tr.batch(np.arange(144)),'cpu',bf16=False,capture=True)
            np.testing.assert_allclose(bank.probabilities,expected,atol=2e-6,rtol=0)
            from hlt_classification.luka_embedding_aux.targets import standardize
            expected_targets,mean,scale=standardize(embedding.numpy())
            np.testing.assert_allclose(bank.targets,expected_targets,atol=2e-5,rtol=0)
            np.testing.assert_allclose(bank.mean,mean,atol=2e-6,rtol=0)
            np.testing.assert_allclose(bank.scale,scale,atol=2e-6,rtol=0)
            assert bank.manifest['selection']['check_index']==done['report']['ema_selected_pass']
            assert bank.manifest['selection']['epoch']==done['report']['ema_selected_epoch']
            if stage=='OFFLINE':
                raw_refs=dict(done['refs'],checkpoint=receipt['files']['checkpoint'])
                raw_state=torch.load(raw_refs['checkpoint']['path'],weights_only=True)
                assert training.state_hash(raw_state)!=done['report']['ema_selected_state_sha256']
                with pytest.raises(ValueError,match='not the selected EMA'):banks.selected_teacher(s,stage,raw_refs)
                wrong=load_json(done['folder']/'bank/manifest.json');wrong['teacher_readout']='normal'
                path=done['folder']/'bank/manifest.json';original=path.read_bytes()
                path.write_text(json.dumps(with_content_hash(wrong)))
                with pytest.raises(ValueError,match='definition'):banks.Bank(done['folder']/'bank',tr,stage,done['refs'],s)
                path.write_bytes(original)
    assert all(e==exposures[0] for e in exposures)
    r=inspect.results(s);assert set(r['readouts'])=={'normal','ema'} and r['matched_ema_anchors']
    for name,rows in r['readouts'].items():
        assert set(rows)==set(c.STAGES)
        for pop in ('in_range','outside_range','full_validation'):
            lo,hi=(rows[x]['metrics'][pop]['summary']['macro_ovr_auc'] for x in ('M0HLT','OFFLINE'))
            expected=inspect.reporting.recovery(rows['DE000']['metrics'][pop]['summary']['macro_ovr_auc'],lo,hi)
            assert rows['DE000']['recovery_percent'][pop]['macro_ovr_auc']==expected
    inspect.print_results(r);inspect.progress(s,'DE000')
    output=capsys.readouterr().out;assert 'FULL VALIDATION' in output and 'QCD passing' in output and 'EMA' in output
    path=tmp_path/'train_DE000/result.json';bad=load_json(path);bad['fit_parents']['teacher_OFFLINE']='wrong'
    path.write_text(json.dumps(with_content_hash(bad)))
    with pytest.raises(ValueError,match='lineage'):inspect.results(s)


@pytest.mark.parametrize('failed_check',[11,12,40])
def test_midpoint_resume_matches_raw_ema_and_optimizer(tmp_path,monkeypatch,failed_check):
    s,tr,val,sampler,jobs=worker_fixture(tmp_path/'reference',monkeypatch)
    first=worker.run(s,'train_OFFLINE',device='cpu');reference=artifacts.completed(s,'OFFLINE')
    retry=with_content_hash(dict(s,root=str(tmp_path/'retry')))
    original=artifacts.save_epoch
    def interrupted(root,folder,stage,epoch,*args):
        if epoch==failed_check:raise RuntimeError('interruption')
        return original(root,folder,stage,epoch,*args)
    monkeypatch.setattr(artifacts,'save_epoch',interrupted)
    with pytest.raises(RuntimeError,match='interruption'):worker.run(retry,'train_OFFLINE',device='cpu')
    jobs.append(dict(task='train_OFFLINE',job='201'));monkeypatch.setattr(artifacts,'save_epoch',original)
    final=worker.run(retry,'train_OFFLINE',device='cpu');resumed=artifacts.completed(retry,'OFFLINE')
    for name in ('checkpoint','ema_checkpoint'):
        a=torch.load(first['files'][name]['path'],weights_only=True);b=torch.load(final['files'][name]['path'],weights_only=True)
        for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    for key in ('validation','full_validation','full_hbb','losses','sampling','ema'):
        assert [r[key] for r in reference['report']['validation_history']]==[r[key] for r in resumed['report']['validation_history']]
    def final_state(spec):
        r=load_json(Path(spec['root'])/'train_OFFLINE/checks/40.json')
        return torch.load(r['state']['path'],weights_only=True)
    a,b=final_state(s),final_state(retry)
    assert a['cursor']==b['cursor'] and torch.equal(a['cpu_rng'],b['cpu_rng'])
    for key in a['student']:torch.testing.assert_close(a['student'][key],b['student'][key],rtol=0,atol=0)
    for index,values in a['optimizer']['state'].items():
        for key,value in values.items():torch.testing.assert_close(value,b['optimizer']['state'][index][key],rtol=0,atol=0)


def test_failed_ema_bank_export_resumes_without_more_training(tmp_path,monkeypatch):
    s,*_,jobs=worker_fixture(tmp_path,monkeypatch);original=banks.export
    monkeypatch.setattr(banks,'export',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('export failed')))
    with pytest.raises(RuntimeError,match='export failed'):worker.run(s,'train_OFFLINE',device='cpu')
    assert len(list((tmp_path/'train_OFFLINE/checks').glob('*.json')))==40
    jobs.append(dict(task='train_OFFLINE',job='201'));monkeypatch.setattr(banks,'export',original)
    monkeypatch.setattr(artifacts,'save_epoch',lambda *a,**kw:pytest.fail('No repeated optimizer updates'))
    receipt=worker.run(s,'train_OFFLINE',device='cpu')
    assert receipt['job_id']=='201' and artifacts.completed(s,'OFFLINE')['report']['passes']==40


@pytest.mark.parametrize('field,value',[('recipe',{}),('tasks',{}),('nodes',{}),('counts',{}),
    ('gpu','a40'),('memory_mb',1),('candidate_workers',0),('final_test_accessed',True)])
def test_rehashed_semantic_changes_rejected(tmp_path,monkeypatch,field,value):
    s=spec_fixture(tmp_path,monkeypatch);campaign.check(s,live=False)
    s[field]=value
    with pytest.raises(ValueError):campaign.check(with_content_hash(s),live=False)


def test_six_job_journal_dry_review_and_no_duplicate_submission(tmp_path,monkeypatch):
    s=spec_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:{})
    reviewed=[];monkeypatch.setattr(campaign,'site',lambda rows:reviewed.extend(rows))
    calls=[]
    def fake(args,**kw):calls.append(args);return SimpleNamespace(returncode=0,stdout=str(100+len(calls)),stderr='')
    monkeypatch.setattr(subprocess,'run',fake)
    plan=campaign.queue(s);assert plan['scientific_fits']==6 and plan['preflight_jobs']==0 and not calls
    campaign.queue(s,execute=True,authorization=c.AUTH)
    assert len(calls)==6 and len(campaign.accepted_jobs(s))==6
    assert '--time=4320' in calls[2] and all('--gres=gpu:l40s:1' in x for x in calls)
    assert '--dependency=afterok:101:103:104:105' in calls[5]
    with pytest.raises(FileExistsError):campaign.queue(s,execute=True,authorization=c.AUTH)
    assert len(calls)==6


def test_ambiguous_sbatch_is_not_retried(tmp_path,monkeypatch):
    s=spec_fixture(tmp_path);monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(campaign,'storage',lambda *a,**kw:{});monkeypatch.setattr(campaign,'site',lambda *a:None)
    calls=[]
    monkeypatch.setattr(subprocess,'run',lambda *a,**kw:(calls.append(a) or SimpleNamespace(returncode=0,stdout='unknown',stderr='')))
    with pytest.raises(RuntimeError):campaign.queue(s,execute=True,authorization=c.AUTH)
    with pytest.raises(ValueError,match='Ambiguous'):campaign.queue(s,execute=True,authorization=c.AUTH,resume=True)
    assert len(calls)==1


def test_timing_counts_forty_checks_and_uncapped_ema_export():
    t=startup.estimate('OFFLINE',.1,.2,.3,30)
    expected=math.ceil((30+3600+1.3*(20*9720*.1+2*41*(math.ceil(497954/256)+math.ceil(68078/256))*.2+math.ceil(2488148/128)*.3))/60)
    assert t['conservative_minutes']==expected and t['validation_readouts']==2
    tail=startup.estimate('OFFLINE',.1,.2,.3,30,remaining_checks=1)
    assert tail['remaining_updates']==4860 and tail['remaining_epochs']==.5
    done=startup.estimate('OFFLINE',.1,.2,.3,30,remaining_checks=0)
    assert done['remaining_updates']==0 and done['conservative_minutes']<tail['conservative_minutes']


def test_midpoint_lookahead_preserves_absolute_negative_occurrences():
    tr=cache(rows=5400);keys=np.zeros((5400,128),np.float32);keys[:,0]=1
    match=contrastive.Sampler(keys,tr.identities,tr.labels)
    order=np.array([0,1,0,2,0,1,2],dtype=np.int64)
    with contrastive.Lookahead(match,order,3,batch_size=2,start_update=2) as batches:
        rows=list(batches)
    assert np.array_equal(np.concatenate([ix for ix,_ in rows]),order[4:])
    expected,_=match.sample(order[4:],3,np.arange(4,7))
    assert np.array_equal(np.concatenate([value for _,value in rows]),expected)
    with pytest.raises(ValueError):contrastive.Lookahead(match,order,3,batch_size=2,start_update=5)


def test_midpoint_validation_preserves_raw_optimizer_trajectory(monkeypatch):
    tiny(monkeypatch)
    tr=cache(coordinate='OFFLINE');val=cache(role='validation',coordinate='OFFLINE')
    def run(check):
        net=model.new_model('OFFLINE').train();average=Average(net);opt=training.optimizer(net,c.recipe())
        for update in range(1,7):
            for group in opt.param_groups:group['lr']=c.learning_rate(update/6)
            opt.zero_grad(set_to_none=True)
            loss,_=model.objective(net,tr.batch(np.arange(12)),np.arange(12),{},update=update,steps=6,device='cpu')
            loss.backward();opt.step();average.update(net);net.clear()
            if check and update==3:training.validation_pair(net,average,val,val,'cpu')
            assert net.training
        return net.state_dict(),average.state(),torch.get_rng_state()
    a,ema_a,rng_a=run(False);b,ema_b,rng_b=run(True)
    assert torch.equal(rng_a,rng_b)
    for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    for key in ema_a['model']:torch.testing.assert_close(ema_a['model'][key],ema_b['model'][key],rtol=0,atol=0)


def test_test_only_review_checks_whole_dag_before_submission(tmp_path,monkeypatch):
    spec=spec_fixture(tmp_path);calls=[]
    def run(args,**kw):
        calls.append(args)
        return SimpleNamespace(returncode=0,stdout='ClusterName = slurmctld\n' if args[0]=='scontrol' else 'estimated',stderr='')
    monkeypatch.setattr(subprocess,'run',run)
    campaign.site(campaign.commands(spec,list(c.tasks())))
    assert len(calls)==7
    for args in calls[1:]:
        assert '--test-only' in args and '--gres=gpu:l40s:1' in args
        assert not any(x.startswith('--dependency=') for x in args)
    monkeypatch.setattr(subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=0,stdout='ClusterName = hydra\n',stderr=''))
    with pytest.raises(PermissionError):campaign.site(campaign.commands(spec,list(c.tasks())))


def test_ema_recovery_uses_ema_anchors_not_raw(tmp_path,monkeypatch):
    s=spec_fixture(tmp_path);monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    values={'M0HLT':(.6,.7),'OFFLINE':(.9,.8),'DE000':(.75,.79)}
    records={}
    for stage,pair in values.items():
        path=tmp_path/('train_'+stage)/'result.json';path.parent.mkdir();path.write_text('{}')
        metrics={}
        for readout,value in zip(('normal','ema'),pair):
            rejection={cls:dict(status='measured',rejection=value*100,background_count=10000,background_passing=100)
                       for cls in c.CLASS_NAMES[1:]}
            pop=dict(summary=dict(rows=12,accuracy=value,macro_ovr_auc=value),R50=rejection,R30=rejection)
            metrics[readout]={p:pop for p in ('in_range','outside_range','full_validation')}
        records[stage]=dict(report=dict(selected_epoch=4,ema_selected_epoch=7),metrics=metrics)
    monkeypatch.setattr(inspect,'completed_metadata',lambda spec,stage,memo:records[stage])
    result=inspect.results(s)
    for population_name in ('in_range','outside_range','full_validation'):
        raw=result['readouts']['normal']['DE000']['recovery_percent'][population_name]
        ema=result['readouts']['ema']['DE000']['recovery_percent'][population_name]
        assert raw['macro_ovr_auc']==pytest.approx(50.)
        assert ema['macro_ovr_auc']==pytest.approx(90.)
        assert ema['accuracy']==pytest.approx(90.) and ema['R50']['X_bb']==pytest.approx(90.)
    assert result['readouts']['normal']['DE000']['selected_epoch']==4
    assert result['readouts']['ema']['DE000']['selected_epoch']==7


def test_shell_syntax_and_scoped_runtime():
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    paths=['scripts/queue_luka_sixclass_ema_ladder_oscar.sh','scripts/launch_luka_sixclass_ema_ladder_oscar.sh',
           'sbatch/run_luka_sixclass_ema_ladder_oscar.sh','sbatch/luka_sixclass_ema_ladder_oscar_common.sh']
    for path in paths:subprocess.run([bash,'-n',path],check=True,capture_output=True)
    common=Path(paths[-1]).read_text()
    assert 'PYTHONNOUSERSITE=1' in common and 'LD_LIBRARY_PATH="${CONDA_PREFIX}/lib"' in common
    assert 'source "${PROJECT_DIR}/' in Path(paths[2]).read_text()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Requires installed-Weaver CUDA')
@pytest.mark.parametrize('stage',c.STAGES)
def test_production_architecture_b256_cuda_ema_and_84_jet_tail(stage,tmp_path,monkeypatch):
    n=5400;tr=cache(coordinate=c.COORDINATES[stage],rows=n)
    val=cache(role='validation',coordinate=c.COORDINATES[stage])
    sampler=sampling.BalancedSampler(tr.labels,250+100*(np.arange(n)//6%24))
    rng=np.random.default_rng(71)
    targets={t:SimpleNamespace(targets=rng.normal(size=(n,128)).astype(np.float32),
        probabilities=np.full((n,6),1/6,np.float32)) for t in c.TEACHERS[stage]}
    matching=None
    if stage=='DE000':
        keys=targets['OFFLINE'].targets.copy();keys/=np.linalg.norm(keys,axis=1,keepdims=True)
        matching=contrastive.Sampler(keys,tr.identities,tr.labels,device='cuda')
    monkeypatch.setattr(startup,'memory_snapshot',lambda _:dict(rss_bytes=2**30,peak_rss_bytes=2**30,
        gpu_peak_bytes=torch.cuda.max_memory_allocated()))
    # Exercise the exact fallback at small synthetic support, avoiding >2^31 arrays locally.
    factory=model.new_model
    def construct(stage,**kw):
        net=factory(stage,**kw)
        if net.pair_convolution is not None:net.pair_convolution.force=True
        return net
    monkeypatch.setattr(model,'new_model',construct)
    options=execution.model_options({},stage)
    s=spec_fixture(tmp_path)
    proof=startup.run(s,stage,tr,val,targets,sampler,matching,'cuda',tmp_path,time.monotonic(),
                      remaining_checks=0,outside=val,**options)
    assert proof['ema_reload_verified'] and proof['classifier_objective_verified']
    assert proof['installed_weaver_parity'] and proof['matching_serial_parity']==(stage=='DE000')
    mini=load_json(tmp_path/'startup_diagnostics/miniature.json')
    assert len(mini['history'])==4 and mini['ema_reload_verified'] and mini['checkpoint_reload_verified']
    net=construct(stage,**options).cuda().train();average=Average(net);opt=training.optimizer(net,c.recipe())
    ids=np.arange(84);candidates=matching.sample(ids,1,np.arange(c.DRAWS-84,c.DRAWS),evidence=False)[0] if matching else None
    loss,parts=model.objective(net,tr.batch(ids),ids,targets,update=c.STEPS,steps=c.STEPS,
        device='cuda',sampler=matching,candidates=candidates)
    loss.backward();training.finite_gradients(net);opt.step();average.update(net)
    assert torch.isfinite(loss) and average.updates==1
    torch.cuda.empty_cache()


def test_ema_arithmetic_buffers_rng_isolation_and_restore(monkeypatch):
    tiny(monkeypatch)
    net=model.new_model('DE000').train()
    before={k:v.clone() for k,v in net.state_dict().items()}
    rng=torch.get_rng_state().clone()
    average=Average(net)
    assert torch.equal(torch.get_rng_state(),rng) and net.training
    average.update(net)
    first=average.state()
    assert first['updates']==1 and all(not p.requires_grad for p in average.model.parameters())
    assert not any(k.startswith(('predictors.','logit_heads.','matching.')) for k in first['model'])
    for key,value in net.state_dict().items():torch.testing.assert_close(value,before[key],rtol=0,atol=0)
    with torch.no_grad():
        for key,value in net.state_dict().items():
            if key in first['model']:value.add_(1)
    second_source=net.state_dict()
    average.update(net)
    assert torch.equal(torch.get_rng_state(),rng) and net.training
    for key,value in average.state()['model'].items():
        expected=(first['model'][key]+(second_source[key]-first['model'][key])*(1-c.EMA_DECAY)
                  if value.is_floating_point() else second_source[key])
        torch.testing.assert_close(value,expected)
    restored=Average(net);restored.restore(average.state(),2)
    average.update(net);restored.update(net)
    for key,value in average.state()['model'].items():
        torch.testing.assert_close(value,restored.state()['model'][key],rtol=0,atol=0)
    with pytest.raises(ValueError,match='continuation'):restored.restore(average.state(),4)
    damaged=average.state();damaged['policy']['decay']=.9
    with pytest.raises(ValueError,match='policy'):restored.restore(damaged,3)

def test_ema_tracking_and_validation_do_not_change_normal_trajectory(monkeypatch):
    tiny(monkeypatch)
    tr=cache(coordinate='D000');val=cache(role='validation',coordinate='D000')
    def run(shadow):
        net=model.new_model('DE000').train();opt=training.optimizer(net,c.recipe())
        average=Average(net) if shadow else None
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            logits=model.forward(net,tr.batch(np.arange(12)),'cpu',bf16=False)
            loss=torch.nn.functional.cross_entropy(logits,torch.as_tensor(tr.labels))
            loss.backward();opt.step()
            if average:
                average.update(net)
                training.predict(average.model,val,'cpu')
            assert net.training
        return net.state_dict(),torch.get_rng_state()
    a,ar=run(False);b,br=run(True)
    assert torch.equal(ar,br)
    for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)

def test_real_bash_detachment_and_all_script_syntax(tmp_path):
    bash='C:/Program Files/Git/bin/bash.exe' if sys.platform=='win32' else 'bash'
    repo=Path(__file__).resolve().parents[1]
    def sp(path):
        p=Path(path).resolve();return '/'+p.drive[0].lower()+p.as_posix()[2:] if sys.platform=='win32' else str(p)
    for name in ('scripts/launch_luka_sixclass_ema_ladder_oscar.sh','sbatch/run_luka_sixclass_ema_ladder_oscar.sh','sbatch/luka_sixclass_ema_ladder_oscar_common.sh'):
        subprocess.run([bash,'-n',str(repo/name)],check=True)
    project=tmp_path/'project';(project/'scripts').mkdir(parents=True);(project/'sbatch').mkdir()
    script=project/'scripts/launch_luka_sixclass_ema_ladder_oscar.sh';script.write_bytes((repo/'scripts'/script.name).read_bytes())
    (project/'sbatch/luka_sixclass_ema_ladder_oscar_common.sh').write_bytes(b':\n')
    fake=tmp_path/'env';(fake/'bin').mkdir(parents=True)
    bindir=tmp_path/'bin';bindir.mkdir();calls=tmp_path/'calls'
    for path,body in {bindir/'git':'printf "%040d\\n" 1\n',bindir/'tail':'echo TAIL_ATTACHED\n',
                      fake/'bin/python':'sleep 1\nprintf "%s\\n" "$*" >> "$FIXTURE_CALLS"\n'}.items():
        path.write_bytes(('#!/usr/bin/env bash\n'+body).encode());path.chmod(0o755)
    envfile=tmp_path/'env.sh';envfile.write_bytes(b'export PATH="${FIXTURE_BIN}:${PATH}"\n')
    data=tmp_path/'data';data.mkdir();(data/'transfer_complete.json').write_text('{}');root=tmp_path/'result'
    env=dict(os.environ,BASH_ENV=sp(envfile),FIXTURE_BIN=sp(bindir),FIXTURE_CALLS=sp(calls))
    args=[bash,str(script),'detach',sp(project),sp(data),sp(root),'0'*39+'1','24',sp(fake),'--authorize',c.AUTH]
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
    manifest=load_json(repo/'src/hlt_classification/luka_sixclass_ema_ladder_oscar/donors.json')
    import hashlib
    for path,digest in manifest['files'].items():
        value=subprocess.run(['git','show',manifest['commit']+':'+path],cwd=repo,capture_output=True,check=True).stdout
        assert hashlib.sha256(value).hexdigest()==digest,path
    assert 'src/hlt_classification/luka_sixclass_wide_b256_oscar/model.py' in manifest['files']
