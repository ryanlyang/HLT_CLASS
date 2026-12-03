"""Reconstruction without teacher supervision, isolated full jobs and exact readouts."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,math,subprocess
import numpy as np
import pytest
import torch
from torch import nn
from hlt_classification.data.cache_contracts import load_json,write_immutable_json,sha256_file
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_subclass_ddp_hydra.distributed import Context
from hlt_classification.luka_next_supervision_hydra.reconstruction_model import Decoder
from hlt_classification.luka_next_supervision_hydra import reconstruction_batched as objective
from hlt_classification.luka_fullstat_readout.training import optimizer
from hlt_classification.luka_d20_full_hydra import contracts as parent,model as parent_model
from hlt_classification.luka_d20_emb0_hydra import (
    contracts as c,model,kernel,resources,artifacts,training,readouts,campaign,setup,reporting,
    storage,banks,inputs,population,launch,startup,decode,source)
from test_luka_balanced_reconstruction_hydra import ToyModule,ToyNative
from test_luka_direct_reconstruction import target
from test_luka_sixclass_balanced_oscar import cache
from test_luka_fullstat import write_root

@pytest.fixture(autouse=True)
def one_thread():
    prior=torch.get_num_threads();torch.set_num_threads(1)
    yield
    if objective.solver_pool.cache_info().currsize:objective.solver_pool().shutdown(wait=True)
    objective.solver_pool.cache_clear();torch.set_num_threads(prior)

class Tiny(nn.Module):
    def __init__(self,task,maximum):
        super().__init__();self.task=task;self.mod=ToyModule();self.capture=False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c.seeds(task)['predictor']);self.predictor=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,128))
        self.aux=Decoder(c.decoder_config(task),maximum);self.clear()
    def clear(self):self.jet=self.prediction=self.particle_tokens=self.particle_mask=None
    def forward(self,features,vectors,mask):
        self.particle_tokens=self.mod.encoder(features.transpose(1,2));self.particle_mask=mask[:,0].bool()
        self.jet=(self.particle_tokens*self.particle_mask[...,None]).sum(1)/self.particle_mask.sum(1)[:,None]
        return self.mod.fc(self.jet)
    def no_weight_decay(self):return set()
    def deployment_state(self):return {k:v.detach().cpu().clone() for k,v in self.state_dict().items() if k.startswith('mod.')}

def test_exact_three_seed_science_and_independent_single_job_dag():
    assert c.FITS==tuple(f'D20_EMB0_s{s}' for s in (20,21,22)) and c.FITS==c.GPU_TASKS
    assert c.COUNTS==dict(train=2488148,validation=497954) and (c.BATCH,c.EPOCHS)==(256,20)
    assert c.recipe()['segments']==1 and c.recipe()['epochs_per_segment']==20 and c.recipe()['primary']=='RAW'
    assert c.EDGES==tuple(range(200,2601,100)) and c.learning_rate(2)==1e-4 and c.learning_rate(20)==5e-6
    assert c.tasks()==dict(prepare=[],**{t:['prepare'] for t in c.FITS},report=list(c.FITS))
    for task in c.FITS:
        x=c.cell(task);base=parent.cell(c.base_task(task))
        assert x['embedding_weight']==0 and x['main_kd_weight']==0 and x['teacher'] is None
        assert x['ce_weight']==1 and x['reconstruction'] is True and x['coordinate']=='D000' and x['deployable'] is True
        assert {k:v for k,v in x.items() if v!=base[k]}==dict(arm='D20_EMB0',embedding_weight=0.,teacher=None)
        assert c.seeds(task)==parent.seeds(c.base_task(task)) and c.readouts(task)==('RAW','EMA05')
        assert [c.weights(task,p) for p in (1,3,6,9,20)]==[parent.weights(c.base_task(task),p) for p in (1,3,6,9,20)]
    with pytest.raises(ValueError):c.cell('D20_s20')

@pytest.mark.parametrize('seed',[20,21,22])
def test_real_weaver_start_components_match_parent_and_do_not_consume_rng(seed):
    pytest.importorskip('weaver');before=torch.get_rng_state().clone()
    a=model.fresh(f'D20_EMB0_s{seed}',4);b=parent_model.fresh(f'D20_s{seed}',4)
    assert artifacts.components(a.state_dict())==artifacts.components(b.state_dict())
    assert torch.equal(torch.get_rng_state(),before)

@pytest.mark.parametrize('position',[2.,6.,20.])
def test_zero_embedding_chunked_vjp_matches_independent_full_graph(position):
    task=c.FITS[0];torch.manual_seed(51);net=Tiny(task,4);kernel.disable_dropout(net);reference=deepcopy(net)
    raw=cache(rows=7).batch(np.arange(7));targets=[target(1+i%4) for i in range(7)]
    opt=optimizer(net,c.recipe()['optimizer']);ro=optimizer(reference,c.recipe()['optimizer'])
    expected=resources.independent_step(reference,ro,raw,None,None,targets,task,'cpu',position)
    losses=kernel.update(net,opt,raw,None,None,targets,task,Context(0,1,torch.device('cpu')),position)
    proof=resources.compare(expected,resources.snapshot(net,opt,losses['total']),resources.TOLERANCES)
    assert proof['passed'],proof
    assert losses['embedding']==losses['main_kd']==0 and losses['reconstruction']>0
    assert all(p.grad is None for p in net.predictor.parameters())
    assert losses['encoder_reconstruction']==(0 if position==2 else pytest.approx(c.weights(task,position)[0]*losses['reconstruction']))
    with pytest.raises(PermissionError):kernel.update(net,opt,raw,np.ones((7,128)),None,targets,task,Context(0,1,torch.device('cpu')),position)
    with pytest.raises(ValueError):kernel.update(net,opt,raw,None,None,None,task,Context(0,1,torch.device('cpu')),position)

def test_real_weaver_capture_and_reconstruction_encoder_gradient_without_predictor():
    pytest.importorskip('weaver');task=c.FITS[0];ctx=Context(0,1,torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    kernel.configure(1,1);net,opt=kernel.build(task,4,ctx,parity=True,checkpointing=True)
    # Any accidental predictor forward is an immediate failure.
    hook=net.predictor.register_forward_pre_hook(lambda *_:(_ for _ in ()).throw(AssertionError('predictor used')))
    raw=cache(rows=6).batch(np.arange(6));truth=[target(1+i%4) for i in range(6)]
    net.capture=True;logits=kernel.native(net,raw,ctx.device)
    assert net.prediction is None and net.jet.requires_grad and net.particle_tokens.requires_grad
    from hlt_classification.luka_next_supervision_hydra.reconstruction_training import decode_backward
    _,_,gh,gt,_=decode_backward(net.aux,net.jet,net.particle_tokens,net.particle_mask,truth,.3,chunk=8,consistency=False)
    assert gh.abs().sum()>0 and gt.abs().sum()>0
    torch.autograd.backward([net.jet,net.particle_tokens],[gh,gt])
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.mod.parameters())
    opt.zero_grad(set_to_none=True);net.clear()
    losses=kernel.update(net,opt,raw,None,None,truth,task,ctx,20.)
    assert losses['reconstruction']>0 and losses['embedding']==0
    assert all(p.grad is None for p in net.predictor.parameters());hook.remove()

def test_banks_are_forbidden():
    with pytest.raises(PermissionError):banks.Bank(None,None,None)
    with pytest.raises(PermissionError):banks.export(None,None,None)
    assert resources.target_values(c.FITS[0],np.arange(3))==(None,None)

@pytest.mark.parametrize('position',[2.,20.])
def test_installed_weaver_independent_real_graph_and_global256_cuda(position):
    pytest.importorskip('weaver')
    if not torch.cuda.is_available():pytest.skip('Local CUDA unavailable')
    task=c.FITS[0];ctx=Context(0,1,torch.device('cuda'));kernel.configure(1,1)
    net,opt=kernel.build(task,4,ctx,parity=True,checkpointing=True)
    reference,ro=kernel.build(task,4,ctx,net.state_dict(),parity=True,checkpointing=False)
    raw=cache(rows=16).batch(np.arange(16));truth=[target(1+i%4) for i in range(16)]
    expected=resources.independent_step(reference,ro,raw,None,None,truth,task,ctx.device,position)
    loss=kernel.update(net,opt,raw,None,None,truth,task,ctx,position)
    proof=resources.compare(expected,resources.snapshot(net,opt,loss['total']),resources.TOLERANCES)
    assert proof['passed'],proof
    del reference,ro
    raw=cache(rows=256).batch(np.arange(256));truth=[target(1+i%4) for i in range(256)]
    loss=kernel.update(net,opt,raw,None,None,truth,task,ctx,position)
    assert math.isfinite(loss['total']) and loss['embedding']==0 and all(p.grad is None for p in net.predictor.parameters())

def test_whole_fit_runtime_projection_and_no_silent_segment_fallback():
    m=dict(train_step_seconds=1.2,validation_pass_seconds=110.,bn_seconds=20.,input_build_seconds=7000.)
    minutes=c.fit_minutes(m)
    assert 4*24*60<minutes<=7*24*60 and minutes%60==0
    with pytest.raises(ValueError):c.fit_minutes(dict(m,train_step_seconds=20.))
    with pytest.raises(ValueError):c.fit_minutes(dict(m,train_step_seconds=float('nan')))
    with pytest.raises(ValueError):training.fit({},c.FITS[0],{},None,None,None,None,None,None,validation_pt=None,end_epoch=5)

def test_new_slurm_commands_have_only_owned_predecessors_and_direct_shebang_script():
    spec=dict(root='/study/d20_emb0_new',project=str(Path(__file__).resolve().parents[1]),content_hash='a'*64,resources=dict(c.RESOURCES,minutes=6000))
    rows=campaign.commands(spec,list(c.tasks()))
    assert len(rows)==5
    for r in rows:
        campaign.script_index(r['command']);args=r['command']
        assert not any('scancel' in x or '_p01' in x or 'lukadfull' in x for x in args)
        if r['task'] in c.FITS:
            assert '--time=6000' in args and '--gres=gpu:geforce_gtx_1080_ti:4' in args
            assert '--dependency=afterok:{prepare}' in args
    retried=campaign.commands(spec,[c.FITS[0],'report'],existing={'prepare':'1',c.FITS[1]:'2',c.FITS[2]:'3'})
    assert not any(x.startswith('--dependency=') for x in retried[0]['command'])
    assert not any(':1' in x or ':2' in x or ':3' in x for x in retried[1]['command'] if x.startswith('--dependency='))

def test_installed_torchrun_boundary_uses_owned_cli_and_four_ranks():
    cmd=launch.command('/project','/root',c.FITS[0],'/scratch')
    args=launch.validate(cmd)
    assert args['processes']=='4' and args['training_script'].endswith('luka_d20_emb0_hydra.py')
    with pytest.raises(ValueError):launch.command('/project','/root','qualify','/scratch')
    assert startup.probe_tasks(c.FITS[1])==[c.FITS[1]]

def test_copy_scalar_setup_validates_bytes_and_never_changes_parent(tmp_path):
    original=tmp_path/'parent';root=tmp_path/'followup';(original/'population').mkdir(parents=True)
    data=original/'population/rows.npz';data.write_bytes(b'frozen scalar rows')
    norm=c.artifact('TARGET_NORMALIZATION',parents=dict(population='b'*64),role='train')
    path=original/'normalizer.json';write_immutable_json(path,norm)
    spec=dict(root=str(root),content_hash='a'*64,parent_spec=dict(path=str(original/'campaign_spec.json')),
        setup_files=[file_ref(data,root=original/'population')],normalization_parent=dict(file_ref(path),sha256_content=norm['content_hash']))
    from unittest.mock import patch
    with patch.object(setup.normalization,'validate',side_effect=lambda r,*a,**k:r):setup.copy_setup(spec)
    assert data.read_bytes()==b'frozen scalar rows' and (root/'population/rows.npz').read_bytes()==data.read_bytes()
    data.write_bytes(b'changed')
    with patch.object(setup.normalization,'validate',side_effect=lambda r,*a,**k:r),pytest.raises(ValueError):setup.copy_setup(spec)

def test_start_comparison_rejects_a_different_seed():
    spec=dict(starting_components={'20':dict(native='a',predictor='b',decoder='c')})
    correct=dict(seeds={'20':dict(components=spec['starting_components']['20'])})
    assert setup.compare_starts(spec,correct)==correct
    changed=deepcopy(correct);changed['seeds']['20']['components']['native']='wrong'
    with pytest.raises(ValueError):setup.compare_starts(spec,changed)

def test_parent_evidence_accepts_extra_sealed_population_counts_and_projects_full_fit(tmp_path):
    # The canonical population records sealed TEST/unused counts as well as TRAIN/VAL.
    p=dict(content_hash=c.POPULATION_HASH,counts=dict(c.COUNTS,test=500000,unused=9000),
        role_particles=dict(train=dict(offline=100)))
    spec=parent.artifact('SPEC',root=str(tmp_path),commit=c.PARENT_COMMIT,recipe=parent.recipe(),population=p,
        maximum=316,transfer_manifest_sha256=c.population_parent.TRANSFER_HASH,environment=dict(version='pinned'))
    write_immutable_json(tmp_path/'campaign_spec.json',spec)
    norm=c.artifact('TARGET_NORMALIZATION',parents=dict(population=c.POPULATION_HASH),role='train',rows=c.COUNTS['train'],
        tokens=100,maximum=316,frame='paired_HLT_sum_p4_axis_and_vector_pt',mean=[0.]*22,scale=[1.]*22,support=[100]*22)
    write_immutable_json(tmp_path/'normalization/qualified.json',norm)
    measured=dict(train_step_seconds=1.2,validation_pass_seconds=110.,bn_seconds=20.,input_build_seconds=7000.,full_support=True)
    arm=parent.artifact('QUALIFIED_ARM',parents=dict(spec=spec['content_hash']),passed=True,measured=measured)
    write_immutable_json(tmp_path/'q/D20.json',arm)
    q=parent.artifact('QUALIFICATION',parents=dict(spec=spec['content_hash']),passed=True,world=4,
        files=dict(D20=file_ref(tmp_path/'q/D20.json')),arms=dict(D20=arm['content_hash']),
        target_normalization=file_ref(tmp_path/'normalization/qualified.json'),target_normalization_sha256=norm['content_hash'])
    write_immutable_json(tmp_path/'qualification.json',q)
    starts=parent.artifact('STARTS',parents=dict(spec=spec['content_hash']),seeds={str(s):dict(untrained=True,
        components=dict(native='a'*64,predictor='b'*64,decoder='c'*64)) for s in c.SEEDS})
    write_immutable_json(tmp_path/'starts/manifest.json',starts)
    (tmp_path/'population').mkdir();(tmp_path/'population/rows.npz').write_bytes(b'authenticated scalar setup')
    evidence=setup.parent_evidence(tmp_path)
    assert evidence['minutes']==c.fit_minutes(measured) and evidence['population']==p
    assert evidence['normalization']['sha256_content']==norm['content_hash']

def test_same_readout_recovery_and_censored_r50_remain_explicit():
    def m(auc,r):return dict(summary=dict(macro_ovr_auc=auc,accuracy=auc),
        **{eff:{label:dict(rejection=r) for label in c.CLASS_NAMES[1:]} for eff in ('R50','R30')})
    lo=dict(measurements=m(.8,10));hi=dict(measurements=m(.9,20))
    result=reporting.recovered(m(.85,15),lo,hi)
    assert result['auc']==pytest.approx(50) and result['R50']['X_bb']==50
    assert reporting.recovered(m(.85,None),lo,hi)['R50']['X_bb'] is None

def parent_ema_fixture(tmp_path,task='D20_s20'):
    from hlt_classification.luka_d20_input_recovery import contracts as rc
    root=tmp_path/'runs/parent';repair=root.parent/'d20_input_recovery_test';repair.mkdir(parents=True)
    (repair/'release-250332.out').write_text('saved release marker')
    science=parent.artifact('SPEC',root=str(root));write_immutable_json(root/'campaign_spec.json',science)
    rs=rc.artifact('SPEC',parent_spec=file_ref(root/'campaign_spec.json'));write_immutable_json(repair/'repair_spec.json',rs)
    raw=parent.artifact('RESULT',parents=dict(spec=science['content_hash'],report='b'*64),fit_parents=dict(spec=science['content_hash']),task=task)
    write_immutable_json(root/'fits'/task/'result.json',raw)
    parents=dict(repair=rs['content_hash'],science=science['content_hash'],policy='c'*64,fit=raw['fit_parents'])
    selected=dict(epoch=7);measure=dict(summary=dict(rows=c.COUNTS['validation'],macro_ovr_auc=.9))
    metric=rc.artifact('EMA_METRICS',parents=parents,task=task,readout='EMA05',selected=selected,measurements=measure)
    # The recovery owns the RESULT receipt, but the production fit owns its payloads.
    path=root/'fits'/task/'runs/501/fit/EMA05/metrics.json';write_immutable_json(path,metric)
    result=rc.artifact('EMA_RESULT',parents=parents,task=task,readout='EMA05',selected=selected,
        raw_report='b'*64,job='501',files=dict(metrics=file_ref(path)))
    write_immutable_json(repair/'ema'/task/'result.json',result)
    return root,repair,path,metric,result

def test_parent_ema_companion_binding_is_read_only_and_never_uses_raw_substitute(tmp_path):
    root,repair,path,metric,result=parent_ema_fixture(tmp_path)
    before={p:p.read_bytes() for p in tmp_path.rglob('*.json')}
    row=setup.companion_metric(root,'D20_s20')
    assert row['selected']==metric['selected'] and row['measurements']==metric['measurements']
    assert setup.companion_metric(root,'M0HLT_s20') is None
    assert all(p.read_bytes()==data for p,data in before.items())

@pytest.mark.parametrize('damage',['other_task','other_job','sealed','recovery','filename',
    'task','readout','science','repair','fit','raw_report','metric_task','metric_readout',
    'metric_parents','selected','rows','checksum','bad_job'])
def test_parent_ema_reader_rejects_unrelated_payloads_and_lineage(tmp_path,damage):
    from hlt_classification.data.cache_contracts import with_content_hash
    root,repair,path,metric,result=parent_ema_fixture(tmp_path)
    destinations=dict(other_task=root/'fits/M0HLT_s20/runs/501/fit/EMA05/metrics.json',
        other_job=root/'fits/D20_s20/runs/502/fit/EMA05/metrics.json',
        sealed=root/'sealed/metrics.json',recovery=repair/'ema/D20_s20/metrics.json',
        filename=path.with_name('other.json'))
    if damage in destinations:
        target_path=destinations[damage];write_immutable_json(target_path,metric)
        result['files']['metrics']=file_ref(target_path)
    elif damage=='task':result['task']='M0HLT_s20'
    elif damage=='readout':result['readout']='RAW'
    elif damage in ('science','repair','fit'):result['parents'][damage]='d'*64
    elif damage=='raw_report':result['raw_report']='d'*64
    elif damage=='bad_job':result['job']='../501'
    elif damage=='metric_task':metric['task']='M0HLT_s20'
    elif damage=='metric_readout':metric['readout']='RAW'
    elif damage=='metric_parents':metric['parents']['science']='d'*64
    elif damage=='selected':metric['selected']=dict(epoch=8)
    elif damage=='rows':metric['measurements']['summary']['rows']-=1
    elif damage=='checksum':path.write_bytes(path.read_bytes()+b' ')
    if damage.startswith('metric_') or damage in ('selected','rows'):
        path.write_text(json.dumps(with_content_hash({k:v for k,v in metric.items() if k!='content_hash'})))
        result['files']['metrics']=file_ref(path)
    result_path=repair/'ema/D20_s20/result.json'
    result_path.write_text(json.dumps(with_content_hash({k:v for k,v in result.items() if k!='content_hash'})))
    with pytest.raises((ValueError,PermissionError)):setup.companion_metric(root,'D20_s20')

def test_all_seed_anchor_registration_accepts_production_m0hlt_ema_payload(tmp_path):
    from hlt_classification.data.cache_contracts import with_content_hash
    root,repair,path,metric,result=parent_ema_fixture(tmp_path,task='M0HLT_s22')
    science=load_json(root/'campaign_spec.json')
    for seed in c.SEEDS:
        for arm in ('M0HLT','OFFLINE'):
            task=f'{arm}_s{seed}';fit=root/'fits'/task
            parents=dict(spec=science['content_hash']);selected=dict(epoch=7)
            measured=dict(summary=dict(rows=c.COUNTS['validation'],macro_ovr_auc=.9))
            streams={'RAW':selected,**({'EMA05':selected} if arm=='OFFLINE' else {})}
            report=parent.artifact('TRAINING_REPORT',parents=parents,task=task,selected=streams)
            write_immutable_json(fit/'report.json',report);files=dict(report=file_ref(fit/'report.json'))
            for name in streams:
                record=parent.artifact('METRICS',parents=parents,task=task,readout=name,selected=selected,measurements=measured)
                write_immutable_json(fit/(name+'.json'),record);files[name+'_metrics']=file_ref(fit/(name+'.json'))
            raw=parent.artifact('RESULT',parents=dict(spec=science['content_hash'],report=report['content_hash']),
                task=task,fit_parents=parents,files=files)
            # Complete the synthetic parent fixture before snapshotting the reader's writes.
            (fit/'result.json').write_text(json.dumps(raw))
            if task=='M0HLT_s22':result['raw_report']=report['content_hash']
    result_path=repair/'ema/M0HLT_s22/result.json'
    result_path.write_text(json.dumps(with_content_hash({k:v for k,v in result.items() if k!='content_hash'})))
    before={p:p.read_bytes() for p in tmp_path.rglob('*.json')}
    anchors=setup.anchors(root)
    assert len(anchors['models'])==6
    assert 'EMA05' not in anchors['models']['M0HLT_s20'] and 'EMA05' not in anchors['models']['M0HLT_s21']
    assert anchors['models']['M0HLT_s22']['EMA05']['lineage']==file_ref(path)
    assert all(p.read_bytes()==payload for p,payload in before.items())

def test_existing_ema_producer_finish_roundtrips_through_emb0_reader(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_input_recovery import contracts as rc,ema
    from hlt_classification.luka_d20_full_hydra import training as old_training,readouts as old_readouts
    root=tmp_path/'runs/parent';repair=root.parent/'d20_input_recovery_producer';repair.mkdir(parents=True)
    (repair/'release-250332.out').write_text('saved release marker')
    science=parent.artifact('SPEC',root=str(root));write_immutable_json(root/'campaign_spec.json',science)
    task='M0HLT_s22';job='501';fit_parents=dict(spec=science['content_hash'])
    execution=rc.artifact('SPEC',root=str(repair),parent_spec=file_ref(root/'campaign_spec.json'),future_ema_fits=[task])
    write_immutable_json(repair/'repair_spec.json',execution)
    val=cache(rows=12,role='validation');p=np.full((12,6),1/6,np.float32)
    measured=old_training.evaluate_probabilities(val.labels,p)
    old=SimpleNamespace(spec=science,contracts=parent,readouts=old_readouts,artifacts=artifacts,
        training=SimpleNamespace(readouts_native=lambda *_:object(),predict=lambda *_:p,
            evaluate_probabilities=old_training.evaluate_probabilities))
    companion=ema.Companion(execution,old,task,fit_parents,Context(0,1,torch.device('cpu')))
    companion.history=[dict(epoch=e) for e in range(1,21)]
    companion.selected=dict(epoch=7,update=7*9720,validation=measured)
    companion.best={'mod.weight':torch.ones(1)}
    report=parent.artifact('TRAINING_REPORT',parents=fit_parents,task=task)
    folder=root/'fits'/task/'runs'/job/'fit'
    folder.mkdir(parents=True)
    published=companion.finish(folder,val,np.full(12,650.),report,job)
    raw=parent.artifact('RESULT',parents=dict(spec=science['content_hash'],report=report['content_hash']),
        fit_parents=fit_parents,task=task)
    write_immutable_json(root/'fits'/task/'result.json',raw)
    monkeypatch.setitem(c.COUNTS,'validation',12)
    before={f:f.read_bytes() for f in tmp_path.rglob('*') if f.is_file()}
    row=setup.companion_metric(root,task)
    assert row['lineage']==published['files']['metrics']
    assert Path(row['lineage']['path'])==folder/'EMA05/metrics.json'
    assert row['measurements']['summary']==measured
    assert all(f.read_bytes()==payload for f,payload in before.items())

def test_clean_pushed_owned_source_snapshot_and_drift_rejection(tmp_path,monkeypatch):
    project=tmp_path/'source';pkg=project/'src/hlt_classification/luka_d20_emb0_hydra';pkg.mkdir(parents=True)
    (pkg/'source.py').write_text('# source entry\n');(project/'dependency.py').write_text('# pinned dependency\n')
    pins=dict(runtime_files={'dependency.py':sha256_file(project/'dependency.py')})
    (pkg/'donors.json').write_text(json.dumps(pins))
    def git(*args):return subprocess.check_output(['git','-c','core.autocrlf=false','-C',str(project),*args],stderr=subprocess.DEVNULL,text=True).strip()
    git('init');git('add','.');git('-c','user.name=EMB0 Test','-c','user.email=emb0@example.invalid','commit','-m','owned source fixture')
    commit=git('rev-parse','HEAD');git('update-ref','refs/remotes/origin/main',commit)
    monkeypatch.setattr(source,'__file__',str(pkg/'source.py'));monkeypatch.setattr(source,'REQUIRED',())
    snapshot=source.capture(project,commit)
    assert snapshot['commit']==commit and snapshot['pushed_origin_main'] and snapshot['clean_tracked_worktree']
    (project/'dependency.py').write_text('# drift\n')
    with pytest.raises(subprocess.CalledProcessError):source.capture(project,commit)

def test_dry_submission_and_failure_preserve_old_files_and_journal_without_more_jobs(tmp_path,monkeypatch):
    old=tmp_path/'old_campaign';old.mkdir();(old/'immutable.json').write_bytes(b'old artifact')
    root=tmp_path/'new';root.mkdir();spec=dict(root=str(root),project=str(Path(__file__).resolve().parents[1]),
        content_hash='a'*64,resources=dict(c.RESOURCES,minutes=6000))
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None);monkeypatch.setattr(campaign,'site',lambda r:None)
    plan=campaign.bootstrap(spec,execute=False)
    assert plan['scientific_fits']==3 and plan['scientific_segments']==0 and not (root/'submission').exists()
    with pytest.raises(PermissionError):campaign.bootstrap(spec,execute=True,authorization='bad')
    count=[]
    def sbatch(args,**kw):
        count.append(args)
        return SimpleNamespace(returncode=0,stdout='701\n',stderr='') if len(count)==1 else SimpleNamespace(returncode=1,stdout='',stderr='rejected')
    monkeypatch.setattr(campaign.subprocess,'run',sbatch)
    with pytest.raises(RuntimeError,match='preserve and reconcile'):campaign.bootstrap(spec,execute=True,authorization=c.AUTH)
    assert len(count)==2 and (old/'immutable.json').read_bytes()==b'old artifact'
    assert (root/'submission/attempt_001/prepare.submitted.json').exists()
    assert (root/'submission/attempt_001/D20_EMB0_s20.response.json').exists()
    assert len(campaign.accepted_jobs(spec,unambiguous=False))==1
    with pytest.raises(ValueError,match='Ambiguous'):campaign.accepted_jobs(spec)

def test_real_root_reads_remain_role_bounded_and_validation_has_no_offline(tmp_path,monkeypatch):
    path=tmp_path/'raw/a.root';write_root(path,[1]*6)
    record=dict(path='raw/a.root',sha256=sha256_file(path),tree_key='tree',entries=6)
    a=dict(labels=np.zeros(6,np.int64),jet_pt=np.full(6,250.),hlt_jet_nparticles=np.full(6,2),jet_nparticles=np.full(6,3))
    roles=np.array([0,1,2,3,4,0],np.uint8);p=(dict(content_hash='b'*64),dict(files=[record]),[a],[roles],{})
    spans=list(inputs.arguments(dict(dataset=str(tmp_path)),p,{},'D000',True));original=inputs.reader;reads=[]
    class Guard:
        def __init__(self,inner):self.inner=inner
        def __enter__(self):self.tree=self.inner.__enter__();self.num_entries=self.tree.num_entries;return self
        def __exit__(self,*a):return self.inner.__exit__(*a)
        def arrays(self,keys,**kw):
            lo,hi=kw['entry_start'],kw['entry_stop'];assert np.all(roles[lo:hi]==roles[lo]) and roles[lo] in (0,1)
            if roles[lo]==1:assert all(k.startswith('hlt_') for k in keys)
            reads.append(keys);return self.tree.arrays(keys,**kw)
    monkeypatch.setattr(inputs,'reader',lambda *a,**kw:Guard(original(*a,**kw)))
    try:
        rows=[inputs.work(arg) for arg in spans]
        assert reads and sum(len(t) for _,t in rows)==2
    finally:inputs.close_reader()

def test_spawned_native_full_input_builder_and_frozen_normalizer_roundtrip(tmp_path):
    from hlt_classification.data.cache_contracts import with_content_hash
    path=tmp_path/'raw/a.root';write_root(path,[1]*6)
    record=dict(path='raw/a.root',sha256=sha256_file(path),tree_key='tree',entries=6)
    roles=np.array([0,1,2,3,3,0],np.uint8)
    member=dict(labels=np.array([1,2,0,3,5,4]),jet_pt=np.full(6,250.),roles=roles,
        jet_nparticles=np.full(6,3),hlt_jet_nparticles=np.full(6,2))
    counts,_,particles,maxima,arrays,_=population.donor.inventory(dict(files=[record]),[member],[roles])
    p=with_content_hash(dict(counts=counts,role_particles=particles,maximum_support=maxima))
    parent=(p,dict(files=[record]),[member],[roles],arrays)
    spec=dict(root=str(tmp_path/'study'),dataset=str(tmp_path),population=p,maximum=3,content_hash='a'*64)
    one=inputs.prepare_node(spec,tmp_path/'node1','D000',targets=True,workers=2,loaded=(p,parent,arrays))
    two=inputs.prepare_node(spec,tmp_path/'node2','D000',targets=True,workers=2,loaded=(p,parent,arrays),
        frozen_normalization=one['normalization'],normalization_evidence=tmp_path/'moments.json')
    assert two['normalization']==one['normalization']
    assert one['normalization']['contract']=='LUKA_D20_FULL_HYDRA_TARGET_NORMALIZATION/v1'
    a,t,m=inputs.load_node(spec,tmp_path/'node2')
    assert m==two and t is not None and len(a['train'])==counts['train'] and len(a['validation'])==counts['validation']
    assert t.offsets[-1]==particles['train']['offline'] and not (tmp_path/'node2/target_raw.npy').exists()
    for name in (tmp_path/'node1').glob('*.npy'):
        assert name.read_bytes()==(tmp_path/'node2'/name.name).read_bytes()

def test_owned_decoder_retry_preserves_prefix_and_rechecks_replayed_raw(tmp_path,monkeypatch):
    import multiprocessing
    from test_luka_d20_input_recovery import FakeContext,arguments,singles,echo
    args=arguments(tmp_path);ctx=FakeContext(lambda g,i:multiprocessing.TimeoutError() if g==0 and i==1 else None)
    native=decode.sha256_file;hashes=[]
    monkeypatch.setattr(decode,'sha256_file',lambda p:(hashes.append(str(p)) or native(p)))
    rows=list(decode.decoded(args,workers=3,function=echo,batcher=singles,context=ctx))
    assert [r for _,r in rows]==list(range(6)) and len(hashes)==3
    assert sum(i==0 for _,i,_ in ctx.calls)==1 and len(ctx.pools)==2 and all(p.terminated for p in ctx.pools)
    bad=FakeContext(lambda *_:ValueError('invalid scientific input'))
    with pytest.raises(ValueError):list(decode.decoded(args,workers=2,function=echo,batcher=singles,context=bad))
    assert len(bad.pools)==1

def test_parent_reference_cannot_escape_to_another_directory(tmp_path):
    allowed=tmp_path/'allowed';allowed.mkdir();other=tmp_path/'sealed.json';other.write_bytes(b'sealed')
    ref=file_ref(other);ref['path']='../sealed.json'
    with pytest.raises(PermissionError):setup.checked_ref(ref,allowed)

def small_fixture(root,monkeypatch):
    root.mkdir(parents=True);monkeypatch.setattr(c,'COUNTS',dict(train=144,validation=12));monkeypatch.setattr(c,'BN_ROWS',128)
    monkeypatch.setattr(c,'SEEDS',(20,));monkeypatch.setitem(c.RESOURCES,'gpus',1)
    monkeypatch.setattr(model,'Student',Tiny);monkeypatch.setattr(model,'NativeParticleTransformer',ToyNative)
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    jobs=[dict(task=c.FITS[0],job='101')];monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**kw:jobs)
    spec=dict(root=str(root),content_hash='a'*64,population=dict(content_hash='b'*64),maximum=4)
    artifacts.prepare_starts(spec);tr=cache(rows=144);val=cache(rows=12,role='validation');val.identities[:,20]=1
    tr.coordinate_name=val.coordinate_name='D000'
    tr.foundation_sha256=val.foundation_sha256='b'*64
    norm=c.artifact('TARGET_NORMALIZATION',parents=dict(population='b'*64),role='train')
    class Targets:
        normalization=norm
        def batch(self,ix):return [target(1+int(i)%4) for i in ix]
    return spec,tr,val,np.repeat(np.arange(250,2600,100),6).astype(float),Targets(),jobs

def run_fit(value,job='101'):
    spec,tr,val,pt,truth,_=value;task=c.FITS[0]
    return training.fit(spec,task,dict(train=tr,validation=val),truth,None,pt,Context(0,1,torch.device('cpu')),
        artifacts.fit_root(spec,task)/'runs'/job/'fit',job,validation_pt=np.full(len(val),650.))

def test_real_decoder_raw_ema_serialization_exact_next_update(tmp_path,monkeypatch):
    spec,tr,val,pt,truth,_=small_fixture(tmp_path/'resume',monkeypatch)
    proof=resources.resume_probe(spec,c.FITS[0],dict(train=tr,validation=val),truth,None,pt,Context(0,1,torch.device('cpu')),tmp_path)
    assert proof['ranks'][0]['exact'] and proof['ranks'][0]['passed']
    state=torch.load(proof['state']['path'],weights_only=True)
    assert state['averages']['EMA05'] and all(k.startswith('mod.') for k in state['averages']['EMA05'])
    assert any(k.startswith('aux.') for k in state['model']) and state['optimizer']['state']

def test_full_twenty_epoch_raw_ema_publication_and_export_retry_without_retraining(tmp_path,monkeypatch):
    value=small_fixture(tmp_path/'study',monkeypatch);spec=value[0]
    real=training.atomic_publish_bytes;failed=[False]
    def fail_once(path,data):
        if Path(path).parent.name=='EMA05' and not failed[0]:failed[0]=True;raise OSError(28,'deliberate export interruption')
        return real(path,data)
    monkeypatch.setattr(training,'atomic_publish_bytes',fail_once)
    with pytest.raises(RuntimeError,match='export interruption'):run_fit(value)
    root=artifacts.fit_root(spec,c.FITS[0]);assert len(list((root/'epochs').glob('*.json')))==20
    assert not (root/'result.json').exists() and len(list(root.rglob('state_*.pt')))==1
    value[-1].append(dict(task=c.FITS[0],job='102'));monkeypatch.setattr(training,'atomic_publish_bytes',real)
    monkeypatch.setattr(kernel,'update',lambda *a,**k:(_ for _ in ()).throw(AssertionError('retrained after epoch20')))
    receipt=run_fit(value,'102');published=artifacts.completed(spec,c.FITS[0])
    assert set(published['report']['selected'])=={'RAW','EMA05'} and not list(root.rglob('state_*.pt'))
    assert receipt['job_id']=='102' and not any('bank' in k for k in receipt['files'])
    for name in c.READOUTS:
        state=torch.load(receipt['files'][name+'_checkpoint']['path'],weights_only=True)
        assert state and all(k.startswith('mod.') for k in state)
        m=load_json(receipt['files'][name+'_metrics']['path'])
        assert m['measurements']['summary']['rows']==12 and m['selected']==published['report']['selected'][name]

def test_missing_ema_anchor_is_not_replaced_by_raw_anchor():
    assert reporting.recovered({},None,None) is None
    assert c.FLAGS['final_test_sealed'] and c.FLAGS['final_test_accessed'] is False

def test_storage_inventory_has_no_teacher_banks_and_sufficient_allowance():
    pytest.importorskip('weaver');measured=storage.estimate(316)
    assert measured['teacher_bank_bytes']==0 and measured['conservative_output_bytes']<c.RESULT_BYTES==4*2**30
    assert storage.policy()['automatic_home_rechecks'] is False

def test_runtime_source_pins_are_committed_bytes_and_original_science_unmodified():
    root=Path(__file__).resolve().parents[1];pins=load_json(root/'src/hlt_classification/luka_d20_emb0_hydra/donors.json')
    for name,digest in pins['runtime_files'].items():
        # Git's committed LF bytes are authoritative across Windows CRLF checkouts.
        actual=subprocess.check_output(['git','-C',str(root),'show','HEAD:'+name])
        assert hashlib.sha256(actual).hexdigest()==digest,name
    assert 'src/hlt_classification/luka_d20_full_hydra/contracts.py' in pins['runtime_files']
