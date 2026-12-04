"""Literal replay, encoder-only controls, deterministic target assignment and lineage."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from hlt_classification.luka_d20_replay_hydra import contracts as c,kernel,model,identity,targets
from hlt_classification.luka_balanced_reconstruction_hydra import contracts as old,kernel as old_kernel
from hlt_classification.luka_fullstat.recipe import learning_rate as old_lr
from hlt_classification.luka_subclass_ddp_hydra.distributed import Context
from hlt_classification.luka_fullstat_readout.training import optimizer
from test_luka_balanced_reconstruction_hydra import Tiny,threads
from test_luka_sixclass_balanced_oscar import cache
from test_luka_direct_reconstruction import target


def test_matrix_is_two_original_seeds_with_13_named_runs_each():
    assert len(c.FITS)==26 and len(set(c.FITS))==26 and c.SEEDS==(10,11)
    for s in c.SEEDS:
        rows=[c.cell(t) for t in c.FITS if c.cell(t)['seed']==s]
        assert len(rows)==13 and all(x['teacher_seed']==s for x in rows)
        assert sum(x['repeat']==2 for x in rows)==2
        for switch in ('ON','OFF'):
            assert c.seeds(f'B5_{switch}_s{s}_r1')==c.seeds(f'B5_{switch}_s{s}_r2')==old.seeds(f'D20_s{s}')
    assert c.BATCH==128 and c.EPOCHS==20 and c.COUNTS==dict(train=600000,validation=150000)
    with pytest.raises(ValueError):c.cell('B5_ON_s12_r1')


@pytest.mark.parametrize('seed',c.SEEDS)
def test_original_clocks_are_literal_equal_and_independent_decoder_weights(seed):
    for position in np.linspace(.001,20,83):
        t=f'B5_ON_s{seed}_r1'
        assert c.learning_rate(t,float(position))==old_lr(float(position))
        assert c.weights(t,float(position))==old.weights(f'D20_s{seed}',float(position))
        assert c.weights(f'B5_OFF_s{seed}_r1',float(position))==(0.,.3)
        assert c.learning_rate(f'LR1_ON_s{seed}_r1',float(position))==old_lr(float(position))/3
    assert c.weights(f'STRONG_ON_s{seed}_r1',10)==(1.,.3)
    assert c.weights(f'EARLY_ON_s{seed}_r1',3)==(.3,.3)


def make(task):return Tiny(f'D20_s{c.cell(task)["seed"]}',4)


@pytest.mark.parametrize('seed',c.SEEDS)
@pytest.mark.parametrize('position',[2.,8.])
def test_original_on_update_and_saved_moments_match_original_kernel_exactly(seed,position):
    t=f'B5_ON_s{seed}_r1';torch.manual_seed(71);a=make(t);b=deepcopy(a)
    ao=optimizer(a,c.recipe()['optimizer']);bo=optimizer(b,old.recipe()['optimizer']);ctx=Context(0,1,torch.device('cpu'))
    raw=cache(rows=8).batch(np.arange(8));emb=np.random.default_rng(19).normal(size=(8,128)).astype(np.float32)
    truth=[target(1+i%4) for i in range(8)]
    x=kernel.update(a,ao,raw,emb,None,truth,t,ctx,position)
    y=old_kernel.update(b,bo,raw,emb,None,truth,f'D20_s{seed}',ctx,position)
    assert x==y and identity.tree_hash(a.state_dict())==identity.tree_hash(b.state_dict())
    assert identity.tree_hash(ao.state_dict())==identity.tree_hash(bo.state_dict())


def test_off_keeps_decoder_training_and_matches_on_before_nonzero_encoder_schedule():
    torch.manual_seed(72);a=make('B5_ON_s10_r1');b=deepcopy(a)
    ao=optimizer(a,c.recipe()['optimizer']);bo=optimizer(b,c.recipe()['optimizer']);ctx=Context(0,1,torch.device('cpu'))
    raw=cache(rows=8).batch(np.arange(8));emb=np.zeros((8,128),np.float32);truth=[target(1+i%4) for i in range(8)]
    before=identity.tree_hash(a.aux.state_dict())
    x=kernel.update(a,ao,raw,emb,None,truth,'B5_ON_s10_r1',ctx,2.)
    y=kernel.update(b,bo,raw,emb,None,truth,'B5_OFF_s10_r1',ctx,2.)
    assert x==y and identity.tree_hash(a.state_dict())==identity.tree_hash(b.state_dict())
    assert identity.tree_hash(a.aux.state_dict())!=before and all(float(bo.state[p]['step'])==1 for p in b.aux.parameters())
    kernel.update(a,ao,raw,emb,None,truth,'B5_ON_s10_r1',ctx,8.)
    kernel.update(b,bo,raw,emb,None,truth,'B5_OFF_s10_r1',ctx,8.)
    assert identity.tree_hash(a.mod.state_dict())!=identity.tree_hash(b.mod.state_dict())


def test_embedding_zero_has_no_teacher_or_predictor_gradients_but_encoder_reconstruction():
    task='E0_ON_s10_r1';net=make(task);opt=optimizer(net,c.recipe()['optimizer']);ctx=Context(0,1,torch.device('cpu'))
    raw=cache(rows=8).batch(np.arange(8));truth=[target(1+i%4) for i in range(8)]
    with pytest.raises(PermissionError):kernel.update(net,opt,raw,np.zeros((8,128),np.float32),None,truth,task,ctx,8.)
    result=kernel.update(net,opt,raw,None,None,truth,task,ctx,8.)
    assert result['embedding']==0 and result['encoder_reconstruction']>0
    assert all(p.grad is None and p not in opt.state for p in net.predictor.parameters())


def test_target_derangement_preserves_all_class_pt_cells_without_self_matches():
    labels=np.tile(np.repeat(np.arange(6),20),3);pt=np.tile(np.tile(np.arange(650,2600,100),6),3)
    a=targets.derangement(labels,pt);b=targets.derangement(labels,pt)
    assert np.array_equal(a,b) and np.array_equal(np.sort(a),np.arange(len(a)))
    assert np.all(a!=np.arange(len(a))) and np.array_equal(labels[a],labels) and np.array_equal(pt[a],pt)
    source=SimpleNamespace(normalization=dict(test=True),batch=lambda ix:list(ix))
    obj=targets.Shuffled(source,SimpleNamespace(role='train',labels=labels),pt)
    assert obj.batch([0,1])==list(a[:2])
    with pytest.raises(PermissionError):targets.Shuffled(source,SimpleNamespace(role='validation',labels=labels),pt)


def test_tree_hash_is_canonical_sensitive_to_optimizer_and_preserves_rng():
    rng=torch.get_rng_state().clone();value={1:dict(exp_avg=torch.tensor([1.]),step=3),'none':None}
    digest=identity.tree_hash(value)
    assert digest==identity.tree_hash(dict(reversed(list(value.items())))) and torch.equal(rng,torch.get_rng_state())
    value[1]['step']=4;assert digest!=identity.tree_hash(value)


def test_real_installed_weaver_original_kernel_and_control_parity_on_cuda():
    pytest.importorskip('weaver')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from hlt_classification.luka_balanced_reconstruction_hydra import model as old_model
    from hlt_classification.luka_fullstat_readout.training import cpu_state
    ctx=Context(0,1,torch.device('cuda'));kernel.configure(1,1)
    task='B5_ON_s10_r1';a,ao=kernel.build(task,4,ctx,parity=True);state=cpu_state(a.state_dict())
    b,bo=old_kernel.build('D20_s10',4,ctx,state,parity=True)
    assert identity.tree_hash(state)==identity.tree_hash(b.state_dict())
    raw=cache(rows=8).batch(np.arange(8));emb=np.random.default_rng(23).normal(size=(8,128)).astype(np.float32);truth=[target(1+i%4) for i in range(8)]
    x=kernel.update(a,ao,raw,emb,None,truth,task,ctx,8.)
    y=old_kernel.update(b,bo,raw,emb,None,truth,'D20_s10',ctx,8.)
    assert x==y
    for name,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[name],rtol=5e-5,atol=1e-6)
    del a,ao,b,bo;torch.cuda.empty_cache()


@pytest.mark.parametrize('task',[t for t in c.FITS if '_s10_' in t and t.endswith('_r1')])
@pytest.mark.parametrize('position',[2.,8.])
def test_each_mechanism_matches_independent_full_graph_loss_and_optimizer(task,position):
    from hlt_classification.luka_d20_replay_hydra import resources
    torch.manual_seed(71);actual=make(task);reference=deepcopy(actual)
    ao=optimizer(actual,c.recipe()['optimizer']);ro=optimizer(reference,c.recipe()['optimizer'])
    ctx=Context(0,1,torch.device('cpu'));raw=cache(rows=8).batch(np.arange(8))
    emb=None if c.cell(task)['embedding_weight']==0 else np.random.default_rng(19).normal(size=(8,128)).astype(np.float32)
    truth=[target(1+i%4) for i in range(8)]
    expected=resources.independent_step(reference,ro,raw,emb,None,truth,task,'cpu',position)
    losses=kernel.update(actual,ao,raw,emb,None,truth,task,ctx,position)
    result=resources.compare(expected,resources.snapshot(actual,ao,losses['total']),resources.TOLERANCES)
    assert result['passed'],result


def fit_fixture(root,monkeypatch):
    from pathlib import Path
    from test_luka_balanced_reconstruction_hydra import ToyStudent,ToyNative
    from hlt_classification.luka_d20_replay_hydra import campaign,artifacts
    from hlt_classification.data.cache_contracts import write_immutable_json
    from hlt_classification.cms_proxy_ladder.contracts import file_ref
    monkeypatch.setattr(c,'COUNTS',dict(train=320,validation=12));monkeypatch.setattr(c,'EPOCHS',4)
    monkeypatch.setattr(c,'BN_ROWS',128);monkeypatch.setattr(c,'SEEDS',(10,));monkeypatch.setitem(c.RESOURCES,'gpus',1)
    allowed=tuple(t for t in c.FITS if '_s10_' in t);monkeypatch.setattr(c,'FITS',allowed)
    monkeypatch.setattr(model,'Student',lambda task,maximum:ToyStudent('D20_s10',maximum));monkeypatch.setattr(model,'NativeParticleTransformer',ToyNative)
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    monkeypatch.setattr(c,'POPULATION_HASH','b'*64)
    from hlt_classification.luka_sixclass_balanced_oscar.reporting import summary
    y=np.arange(12)%6;uniform=np.full((12,6),1/6);good=.5*uniform+.5*np.eye(6)[y]
    low,high=summary(y,uniform),summary(y,good)
    historical={f'{arm}_s10':dict(metrics={name:dict(value=dict(measurements=high if arm=='OFFLINE' else low)) for name in c.READOUTS})
        for arm in ('OFFLINE','M0HLT','U100_W5','D20')}
    root.mkdir(parents=True);spec=c.artifact('SPEC',root=str(root),maximum=4,population=dict(content_hash='b'*64),historical=historical)
    net=model.fresh('B5_ON_s10_r1',4);path=root/'starts/seed_10.pt';artifacts.save_state(path,net.state_dict())
    starts=c.artifact('STARTS',parents=dict(spec=spec['content_hash']),seeds={'10':dict(state=file_ref(path),components=artifacts.components(net.state_dict()),untrained=True)})
    write_immutable_json(root/'starts/manifest.json',starts)
    jobs=[];monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**kw:jobs)
    tr=cache(coordinate='D000',rows=320);val=cache(role='validation',coordinate='D000',rows=12)
    val.identities[:,20]=1;tr.foundation_sha256=val.foundation_sha256='b'*64
    pt=np.resize(np.repeat(np.arange(650,2600,100),6),320).astype(float)
    normal=old.artifact('TARGET_NORMALIZATION',parents=dict(population='b'*64),role='train')
    class Targets:
        normalization=normal
        def batch(self,ix):return [target(1+int(i)%4) for i in ix]
    bank=SimpleNamespace(targets=np.random.default_rng(19).normal(size=(320,128)).astype(np.float32),
        identities=tr.identities,labels=tr.labels,manifest=dict(content_hash='c'*64),teacher_receipt='d'*64)
    return spec,tr,val,pt,Targets(),bank,jobs


def run_fit(value,task,job):
    from hlt_classification.luka_d20_replay_hydra import training,artifacts
    spec,tr,val,pt,tg,bank,jobs=value;jobs.append(dict(task=task,job=job))
    truth=targets.Shuffled(tg,tr,pt) if c.cell(task)['block']=='SHUFFLE' else tg
    return training.fit(spec,task,dict(train=tr,validation=val),truth,bank if c.cell(task)['teacher'] else None,
        pt,Context(0,1,torch.device('cpu')),artifacts.fit_root(spec,task)/'runs'/job/'fit',job,validation_pt=np.full(len(val),650.))


def test_production_training_readouts_repeats_and_state_retention(tmp_path,monkeypatch):
    from hlt_classification.data.cache_contracts import load_json
    from hlt_classification.luka_d20_replay_hydra import artifacts
    value=fit_fixture(tmp_path/'study',monkeypatch)
    a=run_fit(value,'B5_ON_s10_r1','101');b=run_fit(value,'B5_ON_s10_r2','102')
    ar=artifacts.completed(value[0],'B5_ON_s10_r1');br=artifacts.completed(value[0],'B5_ON_s10_r2')
    assert ar['report']['primary']=='RAW' and set(ar['report']['selected'])==set(c.READOUTS)
    for epoch in range(1,5):
        x=load_json(ar['root']/'epochs'/f'{epoch:02d}.json');y=load_json(br['root']/'epochs'/f'{epoch:02d}.json')
        assert x['trajectory']==y['trajectory'] and x['row']['readouts']==y['row']['readouts']
    assert (ar['root']/'runs/101/fit/state_03.pt').exists()
    assert list((ar['root']/'first_update').glob('101.json'))
    for name in c.READOUTS:
        state=torch.load(a['files'][name+'_checkpoint']['path'],map_location='cpu',weights_only=True)
        assert state and all(n.startswith('mod.') for n in state)
    from hlt_classification.luka_d20_replay_hydra import reporting
    result=reporting.table(value[0],'RAW',rejections=True)
    assert result['repeatability']['B5_ON_s10_r2']['exact_through_shared_epochs'] is True
    assert result['models']['B5_ON_s10_r1']['readouts']['RAW']['final_measurements']['R30']
    reporting.curves(value[0],'B5_ON_s10_r1','EMA05')


def test_resume_preserves_original_updates_and_all_readouts(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_replay_hydra import artifacts
    a=fit_fixture(tmp_path/'reference',monkeypatch);expected=run_fit(a,'B5_ON_s10_r1','101')
    b=fit_fixture(tmp_path/'resume',monkeypatch);real=artifacts.commit_epoch
    def fail(spec,task,folder,row,state,parents,job):
        if row['epoch']==2:raise OSError(28,'deliberate output interruption')
        return real(spec,task,folder,row,state,parents,job)
    monkeypatch.setattr(artifacts,'commit_epoch',fail)
    with pytest.raises(RuntimeError,match='deliberate output'):run_fit(b,'B5_ON_s10_r1','201')
    monkeypatch.setattr(artifacts,'commit_epoch',real);actual=run_fit(b,'B5_ON_s10_r1','202')
    for name in c.READOUTS:
        x=torch.load(expected['files'][name+'_checkpoint']['path'],weights_only=True);y=torch.load(actual['files'][name+'_checkpoint']['path'],weights_only=True)
        assert identity.tree_hash(x)==identity.tree_hash(y)


def test_whole_fit_dag_has_no_serial_edges_and_direct_batch_script():
    from hlt_classification.luka_d20_replay_hydra import campaign,worker
    spec=dict(root='/study',project='/project',content_hash='a'*64)
    rows=campaign.commands(spec,(*campaign.BOOT,*c.FITS,'report'))
    for row in rows:
        args=row['command'];script=next(a for a in args[1:] if not a.startswith('-'))
        assert script.endswith('run_luka_d20_replay_hydra.sh')
        if row['task'] in c.FITS:
            assert '--time=2880' in args and '--gres=gpu:geforce_gtx_1080_ti:4' in args
            assert not any(a.startswith('--dependency=') for a in args)
    assert '--dependency=afterok:{prepare}' in rows[1]['command']
    assert '--dependency=afterok:{accept}' in rows[2]['command']
    args=worker.command(spec,c.FITS[0],'/dev/shm/owned',startup_only=True);worker.validate_command(args)
    assert args[args.index('--')+2]=='rank'


def test_submission_failure_is_durable_and_never_touches_parent(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_replay_hydra import campaign
    root=tmp_path/'own';root.mkdir();other=tmp_path/'parent.json';other.write_bytes(b'parent artifact')
    spec=dict(root=str(root),project=str(tmp_path/'source'),content_hash='a'*64)
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None);monkeypatch.setattr(campaign,'review',lambda rows:None)
    plan=campaign.submit(spec,campaign.BOOT)
    assert plan['scientific_segments']==0 and not (root/'submission').exists()
    calls=[]
    def sbatch(args,**kw):
        calls.append(args)
        return SimpleNamespace(returncode=0,stdout='701\n',stderr='') if len(calls)==1 else SimpleNamespace(returncode=1,stdout='',stderr='rejected')
    monkeypatch.setattr(campaign.subprocess,'run',sbatch)
    with pytest.raises(RuntimeError,match='Uncertain'):campaign.submit(spec,campaign.BOOT,execute=True,authorization=c.AUTH)
    assert len(campaign.accepted_jobs(spec,unambiguous=False))==1 and other.read_bytes()==b'parent artifact'
    with pytest.raises(RuntimeError,match='Uncertain'):campaign.submit(spec,campaign.BOOT,execute=True,authorization=c.AUTH)
    assert len(calls)==2 and (root/'submission/attempt_001/accept.response.json').exists()


def test_allocation_guard_accepts_only_registered_gpu_request(monkeypatch):
    from hlt_classification.luka_d20_replay_hydra import worker,campaign
    task=c.FITS[0];spec=dict(root='/study',project='/project',environment_dir='/runtime',content_hash='a'*64)
    monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**kw:[dict(task=task,job='701')])
    fields=dict(JobId='701',JobState='RUNNING',Account='default',QOS='normal',Partition='gpus',JobName='lukar600_'+task,
        Comment=spec['content_hash']+':'+task,WorkDir='/project',NumNodes='1',NumTasks='1',NumCPUs='12',TimeLimit='2-00:00:00',
        AllocTRES='cpu=12,mem=96000M,gres/gpu=4,gres/gpu:geforce_gtx_1080_ti=4',**{'CPUs/Task':'12'})
    monkeypatch.setattr(worker,'controller',lambda args:'ClusterName = hydra\n' if args==['show','config'] else ' '.join(k+'='+v for k,v in fields.items()))
    monkeypatch.setenv('SLURM_JOB_ID','701');monkeypatch.setenv('PYTHONNOUSERSITE','1');monkeypatch.setenv('LD_LIBRARY_PATH','/runtime/lib');monkeypatch.setenv('NCCL_P2P_DISABLE','1')
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True);monkeypatch.setattr(torch.cuda,'device_count',lambda:4)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda i:'GeForce GTX 1080 Ti');monkeypatch.setattr(torch.cuda,'get_device_capability',lambda i:(6,1))
    assert worker.allocation(spec,task)=='701'
    fields['AllocTRES']='cpu=12,mem=64000M,gres/gpu=4'
    with pytest.raises(PermissionError,match='Memory'):worker.allocation(spec,task)


def test_reconstruction_target_shuffle_is_only_declared_for_the_negative_control():
    from hlt_classification.luka_d20_replay_hydra import training
    tr=cache(coordinate='D000',rows=120);val=cache(role='validation',coordinate='D000',rows=12);val.identities[:,20]=1
    spec=dict(population=dict(content_hash=tr.foundation_sha256));pt=np.repeat(np.arange(650,2600,100),6)
    bank=SimpleNamespace(identities=tr.identities,labels=tr.labels)
    truth=SimpleNamespace(mapping_sha256='a'*64)
    # Scope/row guards reject passing deranged targets to ordinary D20.
    with pytest.raises((ValueError,PermissionError)):
        training.check_inputs(spec,'B5_ON_s10_r1',tr,val,pt,bank,truth)


def test_real_root_full_builder_parity_and_small_acceptance_scope(tmp_path,monkeypatch):
    from pathlib import Path
    from hlt_classification.luka_d20_replay_hydra import inputs,probe,setup,population
    from hlt_classification.luka_balanced_reconstruction_hydra import inputs as donor_inputs
    from hlt_classification.data.cache_contracts import with_content_hash,sha256_file
    from test_luka_fullstat import write_root
    monkeypatch.setattr(c,'COUNTS',dict(train=320,validation=12))
    path=tmp_path/'data/raw/a.root';write_root(path,[1]*336)
    record=dict(path='raw/a.root',sha256=sha256_file(path),tree_key='tree',entries=336)
    roles=np.r_[np.zeros(320,np.uint8),np.ones(12,np.uint8),np.array([2,2,3,3],np.uint8)]
    member=dict(labels=np.arange(336)%6,jet_pt=np.r_[np.resize(np.repeat(np.arange(650,2600,100),6),320),np.full(16,650.)],
        roles=roles,jet_nparticles=np.full(336,3),hlt_jet_nparticles=np.full(336,2))
    counts,_,particles,maxima,a,_=population.original.donor.inventory(dict(files=[record]),[member],[roles])
    arrays=dict(a,train_parent_indices=np.arange(320),validation_parent_indices=np.arange(12))
    p=with_content_hash(dict(counts=dict(c.COUNTS),particles={r:particles[r] for r in c.COUNTS},maximum_support=maxima))
    parent=(dict(content_hash='a'*64),dict(files=[record]),[member],[roles],a)
    loaded=(p,parent,arrays);spec=dict(root=str(tmp_path/'study'),dataset=str(tmp_path/'data'),population=p,maximum=3,content_hash='b'*64)
    chosen=probe.selection(loaded);args=list(probe.selected_arguments(spec,loaded,chosen))
    assert all(a[5] in (0,1) and a[8]==(a[5]==0) for a in args) and all(a[3]<332 for a in args)
    original=donor_inputs.prepare_node(spec,tmp_path/'original','D000',targets=True,workers=1,loaded=loaded)
    actual=inputs.prepare_node(spec,tmp_path/'owned','D000',targets=True,workers=2,loaded=loaded,frozen_normalization=original['normalization'])
    assert actual['normalization']==original['normalization']
    for path in (tmp_path/'original').glob('*.npy'):assert path.read_bytes()==(tmp_path/'owned'/path.name).read_bytes()
    spec['normalization']=original['normalization']
    monkeypatch.setattr(setup,'bank',lambda spec,seed,ids,labels:SimpleNamespace(targets=np.zeros((len(ids),128),np.float32)))
    record=probe.prepare(spec,loaded);caches,truth,banks,pt,valpt=probe.load(spec)
    assert record['technical_only'] and not record['validation_targets']
    assert set(banks)=={10,11} and len(caches['train'])==len(chosen['train']) and len(caches['validation'])==len(chosen['validation'])
    assert len(truth.batch([0])[0]['values'])==3 and np.all((pt>=600)&(pt<2600))


def test_original_teacher_producer_layout_and_bank_reuse_roundtrip(tmp_path,monkeypatch):
    from test_luka_balanced_reconstruction_hydra import fit_fixture as old_fixture,run_fit as old_fit
    from hlt_classification.luka_d20_replay_hydra import setup
    from hlt_classification.cms_proxy_ladder.contracts import file_ref
    oldspec,tr,val,pt,truth,jobs=old_fixture(tmp_path/'parent',monkeypatch)
    old_fit(oldspec,'OFFLINE_s10',tr,val,pt,truth,'100')
    result=old_fit(oldspec,'U100_s10',tr,val,pt,truth,'102')
    parsed,report,initial=setup.old_result(oldspec,'U100_s10')
    assert parsed==result and report['primary']=='EMA05' and initial['task']=='U100_s10'
    monkeypatch.setattr(c,'COUNTS',dict(train=120,validation=12));monkeypatch.setattr(c,'PARENT',oldspec['root'])
    spec=dict(banks={'10':dict(manifest=result['files']['bank'],
        content_hash=__import__('json').loads(__import__('pathlib').Path(result['files']['bank']['path']).read_text())['content_hash'],
        result=file_ref(__import__('pathlib').Path(oldspec['root'])/'fits/U100_s10/result.json'))})
    actual=setup.bank(spec,10,tr.identities,tr.labels)
    assert actual.targets.shape==(120,128) and actual.manifest['readout']=='EMA05'
    with pytest.raises(ValueError,match='Canonical'):setup.bank(spec,10,tr.identities[::-1],tr.labels)


def test_scoped_clean_pushed_source_and_pin_drift_guard(tmp_path,monkeypatch):
    import json,subprocess
    from pathlib import Path
    from hlt_classification.data.cache_contracts import sha256_file
    from hlt_classification.luka_d20_replay_hydra import source
    root=tmp_path/'repo';pkg=root/'src/hlt_classification/luka_d20_replay_hydra';pkg.mkdir(parents=True)
    (pkg/'source.py').write_text('# source\n');(root/'dependency.py').write_text('# reused\n')
    (pkg/'donors.json').write_text(json.dumps(dict(runtime_files={'dependency.py':sha256_file(root/'dependency.py')})))
    def git(*args):return subprocess.check_output(['git','-c','core.autocrlf=false','-C',str(root),*args],text=True,stderr=subprocess.DEVNULL).strip()
    git('init');git('add','.');git('-c','user.name=Replay Test','-c','user.email=replay@example.invalid','commit','-m','fixture')
    commit=git('rev-parse','HEAD');git('update-ref','refs/remotes/origin/main',commit)
    monkeypatch.setattr(source,'__file__',str(pkg/'source.py'));monkeypatch.setattr(source,'REQUIRED',())
    assert source.capture(root,commit)['commit']==commit
    (root/'dependency.py').write_text('# changed\n')
    with pytest.raises(subprocess.CalledProcessError):source.capture(root,commit)


def test_all_frozen_runtime_dependencies_are_committed_donor_bytes():
    from pathlib import Path
    import json,hashlib,subprocess
    from hlt_classification.luka_d20_replay_hydra import source
    pins=json.loads(Path(source.__file__).with_name('donors.json').read_text());names=pins['runtime_files']
    refs=[pins['donor_commit']+':'+name for name in names]
    stream=subprocess.check_output(['git','cat-file','--batch'],input=('\n'.join(refs)+'\n').encode());cursor=0
    for name,digest in names.items():
        end=stream.index(b'\n',cursor);header=stream[cursor:end].split();assert header[1]==b'blob'
        count=int(header[2]);data=stream[end+1:end+1+count];cursor=end+count+2
        assert hashlib.sha256(data).hexdigest()==digest,name
    assert cursor==len(stream) and pins['historical_commit']==c.PARENT_COMMIT


def test_release_requires_actual_coverage_and_tolerates_accounting_lag_without_quality_gate(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_replay_hydra import campaign,admission,resources
    from hlt_classification.data.cache_contracts import write_immutable_json,with_content_hash
    spec=dict(root=str(tmp_path),content_hash='a'*64)
    compare=dict(position=2.,tolerances=resources.TOLERANCES,ranks=[dict(passed=True) for _ in range(4)])
    proof=dict(conservative_seconds=1000.,technical_only=True,parity=[compare,dict(compare,position=8.)],
        miniature=dict(discarded=True,partial_global_batch=64,native_reload=True,epochs=[{},{}]))
    receipt=c.artifact('ACCEPTANCE',parents=dict(spec=spec['content_hash']),world=4,passed=True,
        technical_updates_discarded=True,probe_particle_inputs_only=True,installed_weaver=['b'*64]*4,
        delayed_pairs={name:[dict(comparison=dict(passed=True),rng_equal=True) for _ in range(4)] for name in ('B5','E0','E25','LR1')},
        proofs={task:deepcopy(proof) for task in admission.tasks()})
    write_immutable_json(tmp_path/'acceptance.json',receipt)
    monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**kw:[dict(task='accept',job='701')])
    states=[None,['701','COMPLETED','0:0']]
    def terminal(job):
        value=states.pop(0)
        if value is None:raise ValueError('Accounting not published yet')
        return value
    monkeypatch.setattr(campaign,'terminal',terminal);monkeypatch.setattr(campaign.time,'sleep',lambda _:None)
    calls=[];monkeypatch.setattr(campaign,'submit',lambda spec,tasks,**kw:calls.append(tasks))
    campaign.release(spec)
    assert calls==[(*c.FITS,'report')]
    bad=deepcopy(receipt);bad['proofs'][admission.tasks()[0]]['miniature']['partial_global_batch']=63
    (tmp_path/'acceptance.json').write_text(__import__('json').dumps(with_content_hash(bad)))
    monkeypatch.setattr(campaign,'terminal',lambda _:['701','COMPLETED','0:0'])
    with pytest.raises(ValueError,match='coverage'):campaign.release(spec)
    assert len(calls)==1
