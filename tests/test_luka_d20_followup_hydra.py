"""New 600k controls: numerical mechanisms, six readouts, isolation and queue journals."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch
from hlt_classification.luka_d20_followup_hydra import contracts as c, kernel, optimization as optim, resources, readouts
from hlt_classification.luka_subclass_ddp_hydra.distributed import Context
from hlt_classification.luka_d20_replay_hydra.identity import tree_hash
from test_luka_balanced_reconstruction_hydra import Tiny, threads
from test_luka_sixclass_balanced_oscar import cache
from test_luka_direct_reconstruction import target


def make(task):
    return Tiny(f'D20_s{c.cell(task)["seed"]}',4)


def batch(rows=8):
    raw=cache(rows=rows).batch(np.arange(rows))
    emb=np.random.default_rng(19).normal(size=(rows,128)).astype(np.float32)
    truth=[target(1+i%4) for i in range(rows)]
    return raw,emb,truth


def test_matrix_and_independent_schedule_boundaries():
    assert len(c.FITS)==26 and len(set(c.FITS))==26 and c.SEEDS==(10,11)
    assert c.COUNTS==dict(train=600000,validation=150000) and c.BATCH==128
    assert 600000%c.BATCH==64 and c.READOUTS[-2:]==('EMA05_START9','EMA10_START9')
    for seed in c.SEEDS:
        assert c.weights(f'W003_s{seed}',9)==(.03,.3)
        assert c.weights(f'W010_s{seed}',9)==(.1,.3)
        assert c.weights(f'STOP9_s{seed}',9)==(.3,.3)
        assert c.weights(f'STOP9_s{seed}',9.0001)==(0.,.3)
        assert c.weights(f'FADE9_15_s{seed}',15)==(0.,.3)
        assert c.weights(f'DELAY9_s{seed}',9)==(0.,.3)
        assert c.weights(f'DELAY9_s{seed}',15)==(.3,.3)
        assert c.weights(f'SLOW12_s{seed}',9)==pytest.approx((.15,.3))
        assert c.weights(f'SLOW12_s{seed}',15)==(.3,.3)
        assert c.encoder_multiplier(f'ELR33_ON_s{seed}',3)==1
        assert c.encoder_multiplier(f'ELR33_ON_s{seed}',4)==pytest.approx(1/3)
    assert c.eligible('EMA05_START9',9) is False and c.eligible('EMA05_START9',10)
    with pytest.raises(ValueError):c.cell('W003_s12')


@pytest.mark.parametrize('task',c.FITS[:13])
@pytest.mark.parametrize('position',[2.,8.,10.,16.])
def test_chunked_methods_against_independent_full_graph(task,position):
    torch.manual_seed(71);a=make(task);b=deepcopy(a)
    ao=optim.build(a,task);bo=optim.build(b,task)
    raw,emb,truth=batch();ctx=Context(0,1,torch.device('cpu'))
    expected=resources.independent_step(b,bo,raw,emb,None,truth,task,'cpu',position)
    losses=kernel.update(a,ao,raw,emb,None,truth,task,ctx,position)
    actual=resources.snapshot(a,ao,losses['total'])
    result=resources.compare(expected,actual,resources.TOLERANCES)
    assert result['passed'],result
    assert set(ao.followup_state)==set(bo.followup_state)
    for key in ao.followup_state:
        assert ao.followup_state[key]==pytest.approx(bo.followup_state[key],rel=5e-4,abs=1e-9)


def test_controller_can_amplify_and_has_global_instantaneous_guard():
    b=[torch.tensor([1.,0.])];weak=[torch.tensor([.01,0.])];strong=[torch.tensor([10.,0.])]
    _,small=optim.transform(b,weak,'BAL30_s10',9.,{},128)
    _,large=optim.transform(b,strong,'BAL30_s10',9.,{},128)
    assert small['effective_coefficient']>.3
    assert large['effective_coefficient']<.3
    assert small['injected_to_base_norm']<=.3+1e-12
    assert large['injected_to_base_norm']<=.3+1e-12
    _,zero=optim.transform([torch.zeros(2)],weak,'BAL30_s10',9.,{},128)
    assert zero['effective_coefficient']==0 and zero['injected_to_base_norm'] is None
    _,empty=optim.transform(b,[torch.zeros(2)],'BAL30_s10',9.,{},128)
    assert empty['effective_coefficient']==0
    out,projected=optim.transform(b,[torch.tensor([-2.,1.])],'BAL30_PROJ_s10',9.,{},128)
    assert projected['projected'] and out[0][0]==b[0][0]


def test_observational_component_and_adamw_probes_preserve_training():
    task='BAL30_s10';torch.manual_seed(77);a=make(task);b=deepcopy(a)
    ao=optim.build(a,task);bo=optim.build(b,task);raw,emb,truth=batch()
    ctx=Context(0,1,torch.device('cpu'))
    for position in (2.,8.,10.):
        state=torch.get_rng_state().clone()
        x=kernel.update(a,ao,raw,emb,None,truth,task,ctx,position,observe=True)
        after=torch.get_rng_state().clone();torch.set_rng_state(state)
        y=kernel.update(b,bo,raw,emb,None,truth,task,ctx,position)
        assert torch.equal(after,torch.get_rng_state())
        assert x==y and tree_hash(a.state_dict())==tree_hash(b.state_dict())
        assert tree_hash(ao.state_dict())==tree_hash(bo.state_dict())
        assert ao.last_probe['updates']['updates_discarded']
        assert ao.last_probe['production_counterfactual_max_abs_error']<=1e-6


def test_encoder_lr_groups_and_decoder_catchup_native_moment_counts():
    raw,emb,truth=batch();ctx=Context(0,1,torch.device('cpu'))
    for task in ('ELR33_ON_s10','CATCH2_s10'):
        torch.manual_seed(79);net=make(task);opt=optim.build(net,task)
        kernel.update(net,opt,raw,emb,None,truth,task,ctx,8.)
        for name,p in net.named_parameters():
            if p in opt.state:
                assert int(opt.state[p]['step'])==(3 if task.startswith('CATCH2') and name.startswith('aux.') else 1)
        if task.startswith('ELR33'):
            for group in opt.param_groups:
                multiplier=1/3 if group['owner']=='encoder' else 1
                assert group['lr']==pytest.approx(c.learning_rate(task,8.)*multiplier)


def test_delayed_ema_initialization_is_raw_and_not_selectable():
    net=make('W003_s10');averages=readouts.Averages()
    averages.update(net,3.,128)
    assert set(averages.values)=={'EMA05','EMA10'}
    with torch.no_grad():
        for p in net.mod.parameters():p.add_(.01)
    old=tree_hash(averages.values)
    averages.update(net,9.,64)
    assert set(averages.values)==set(readouts.HORIZONS)
    for n,p in net.named_parameters():
        if n.startswith('mod.'):
            assert torch.equal(averages.values['EMA05_START9'][n],p)
    assert not c.eligible('EMA05_START9',9)
    state=deepcopy(averages.values);restored=readouts.Averages();restored.restore(state,'cpu')
    assert tree_hash(restored.values)==tree_hash(state)
    assert old!=tree_hash(averages.values)


def fit_fixture(root,monkeypatch):
    from test_luka_balanced_reconstruction_hydra import ToyStudent,ToyNative
    from hlt_classification.luka_d20_followup_hydra import model,campaign,artifacts
    from hlt_classification.luka_balanced_reconstruction_hydra import contracts as original
    from hlt_classification.data.cache_contracts import write_immutable_json
    from hlt_classification.cms_proxy_ladder.contracts import file_ref
    from hlt_classification.luka_sixclass_balanced_oscar.reporting import summary
    monkeypatch.setattr(c,'COUNTS',dict(train=192,validation=12));monkeypatch.setattr(c,'BN_ROWS',128)
    monkeypatch.setattr(c,'SEEDS',(10,));monkeypatch.setitem(c.RESOURCES,'gpus',1)
    monkeypatch.setattr(c,'POPULATION_HASH','b'*64)
    monkeypatch.setattr(model,'Student',lambda task,maximum:ToyStudent('D20_s10',maximum))
    monkeypatch.setattr(model,'NativeParticleTransformer',ToyNative)
    monkeypatch.setattr(campaign,'check',lambda *a,**kw:None)
    root.mkdir(parents=True)
    y=np.arange(12)%6;p=np.full((12,6),1/6);q=.5*p+.5*np.eye(6)[y]
    historical={f'{arm}_s10':dict(metrics={name:dict(value=dict(measurements=summary(y,q if arm=='OFFLINE' else p)))
        for name in c.BASE_READOUTS}) for arm in ('OFFLINE','M0HLT','U100_W5','D20')}
    spec=c.artifact('SPEC',root=str(root),maximum=4,population=dict(content_hash=c.POPULATION_HASH),historical=historical)
    net=model.fresh('W003_s10',4);path=root/'starts/seed_10.pt';artifacts.save_state(path,net.state_dict())
    write_immutable_json(root/'starts/manifest.json',c.artifact('STARTS',parents=dict(spec=spec['content_hash']),
        seeds={'10':dict(state=file_ref(path),components=artifacts.components(net.state_dict()),untrained=True)}))
    jobs=[];monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**kw:jobs)
    tr=cache(coordinate='D000',rows=192);val=cache(role='validation',coordinate='D000',rows=12)
    val.identities[:,20]=1;tr.foundation_sha256=val.foundation_sha256=c.POPULATION_HASH
    pt=np.resize(np.repeat(np.arange(650,2600,100),6),len(tr)).astype(float)
    normal=original.artifact('TARGET_NORMALIZATION',parents=dict(population=c.POPULATION_HASH),role='train')
    class Targets:
        normalization=normal
        def batch(self,ix):return [target(1+int(i)%4) for i in ix]
    bank=SimpleNamespace(targets=np.random.default_rng(19).normal(size=(len(tr),128)).astype(np.float32),
        identities=tr.identities,labels=tr.labels,manifest=dict(content_hash='c'*64),teacher_receipt='d'*64)
    return spec,tr,val,pt,Targets(),bank,jobs


def run_fit(value,task,job):
    from hlt_classification.luka_d20_followup_hydra import training,artifacts
    spec,tr,val,pt,tg,bank,jobs=value;jobs.append(dict(task=task,job=job))
    return training.fit(spec,task,dict(train=tr,validation=val),tg,bank,pt,
        Context(0,1,torch.device('cpu')),artifacts.fit_root(spec,task)/'runs'/job/'fit',job,
        validation_pt=np.full(len(val),650.))


@pytest.mark.parametrize('task,interruption',[('BAL30_s10',9),('CATCH2_s10',7),('ELR33_ON_s10',10)])
def test_production_twenty_epoch_resume_delayed_exports_and_compaction(tmp_path,monkeypatch,task,interruption):
    from hlt_classification.luka_d20_followup_hydra import training,artifacts,reporting
    from hlt_classification.data.cache_contracts import load_json
    reference=fit_fixture(tmp_path/'reference',monkeypatch);expected=run_fit(reference,task,'101')
    rr=artifacts.completed(reference[0],task)
    assert set(rr['report']['selected'])==set(c.READOUTS)
    assert all(rr['report']['selected'][n]['epoch']>=10 for n in c.DELAYED_READOUTS)
    assert all(row['epoch']>=10 for row in rr['report']['common_window_selection'].values())
    state9=load_json(rr['root']/'epochs/09.json')['row']
    assert set(state9['readouts'])==set(c.READOUTS)
    assert not list((rr['root']/'runs').glob('*/fit/state_*.pt'))
    interrupted=fit_fixture(tmp_path/'interrupted',monkeypatch);real=artifacts.commit_epoch
    def fail(spec,task,folder,row,state,parents,job):
        if row['epoch']==interruption:raise OSError(28,'deliberate checkpoint interruption')
        return real(spec,task,folder,row,state,parents,job)
    monkeypatch.setattr(artifacts,'commit_epoch',fail)
    with pytest.raises(RuntimeError,match='deliberate checkpoint'):run_fit(interrupted,task,'201')
    monkeypatch.setattr(artifacts,'commit_epoch',real)
    actual=run_fit(interrupted,task,'202')
    ar=artifacts.completed(interrupted[0],task)
    for name in c.READOUTS:
        x=torch.load(expected['files'][name+'_checkpoint']['path'],weights_only=True)
        y=torch.load(actual['files'][name+'_checkpoint']['path'],weights_only=True)
        assert tree_hash(x)==tree_hash(y)
        assert all(k.startswith('mod.') for k in y)
        assert ar['report']['selected'][name]==rr['report']['selected'][name]
    for epoch in range(1,21):
        a=load_json(rr['root']/'epochs'/f'{epoch:02d}.json')
        b=load_json(ar['root']/'epochs'/f'{epoch:02d}.json')
        assert a['trajectory']==b['trajectory'] and a['row']['readouts']==b['row']['readouts']
    # Metadata reporting is allowed to show unfinished rows but never a finished causal effect.
    monkeypatch.setattr(reporting.parents,'history',lambda *a,**k:[])
    view=reporting.results(interrupted[0])
    assert view['models'][task]['readouts']['RAW']['delta_to_encoder_off'] is None
    reporting.table(interrupted[0],'EMA05_START9',common=True,rejections=True)


@pytest.mark.parametrize('task',c.FITS[:13])
def test_real_installed_weaver_followup_graph_and_adamw_parity_on_cuda(task):
    pytest.importorskip('weaver')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    kernel.configure(1,1);ctx=Context(0,1,torch.device('cuda'));raw,emb,truth=batch(8)
    net,opt=kernel.build(task,4,ctx,parity=True)
    local=deepcopy(net);reference=optim.build(local,task)
    expected=resources.independent_step(local,reference,raw,emb,None,truth,task,ctx.device,8.)
    losses=kernel.update(net,opt,raw,emb,None,truth,task,ctx,8.,observe=True)
    compared=resources.compare(expected,resources.snapshot(net,opt,losses['total']),resources.TOLERANCES)
    assert compared['passed'],compared
    assert opt.last_probe['production_counterfactual_max_abs_error']<=1e-6
    del net,opt,local,reference;torch.cuda.empty_cache()


def test_mixtures_use_parameters_only_and_aligned_probability_endpoints():
    from hlt_classification.luka_d20_followup_hydra import mixing
    left={'weight':torch.tensor([1.,3.]),'running_mean':torch.tensor([9.]),'num_batches_tracked':torch.tensor(4)}
    right={'weight':torch.tensor([5.,7.]),'running_mean':torch.tensor([1.]),'num_batches_tracked':torch.tensor(9)}
    frozen=tree_hash((left,right))
    for alpha in c.MIX_ALPHAS:
        out=mixing.interpolate(left,right,alpha,{'weight'})
        torch.testing.assert_close(out['weight'],left['weight']*(1-alpha)+right['weight']*alpha)
        assert torch.equal(out['running_mean'],left['running_mean'])
        assert out['num_batches_tracked'].item()==4 and tree_hash((left,right))==frozen
    p=np.full((12,6),1/6,np.float32);q=.5*p+.5*np.eye(6,dtype=np.float32)[np.arange(12)%6]
    assert np.array_equal(mixing.probability_mixture(p,q,0),p)
    assert np.array_equal(mixing.probability_mixture(p,q,1),q)
    with pytest.raises(ValueError):mixing.probability_mixture(p,q[:6],.5)
    with pytest.raises(ValueError):mixing.interpolate(left,right,.1,{'weight'})
    measured=dict(macro_ovr_auc=.4,accuracy=.1,cross_entropy=2.,rows=150000)
    mixing.verify_endpoint(measured,dict(measured))
    with pytest.raises(ValueError,match='reproduces'):mixing.verify_endpoint(measured,dict(measured,macro_ovr_auc=.5))


def test_source_shell_entrypoints_are_unix_and_torchrun_boundary_is_exact():
    import subprocess
    from hlt_classification.luka_d20_followup_hydra import worker
    root=Path(__file__).resolve().parents[1]
    bash=Path('C:/Program Files/Git/bin/bash.exe')
    for name in ('scripts/launch_luka_d20_followup_hydra.sh','sbatch/run_luka_d20_followup_hydra.sh',
                 'sbatch/luka_d20_followup_hydra_common.sh'):
        data=(root/name).read_bytes()
        assert data.startswith(b'#!/usr/bin/env bash\n') and b'\r' not in data
        if bash.is_file():subprocess.run([str(bash),'-n',str(root/name)],check=True)
    spec=dict(project='/absolute/source',root='/owned')
    for task in (*c.FITS,*c.MIX_TASKS):
        args=worker.command(spec,task,'/dev/shm/owned',startup_only=True)
        worker.validate_command(args)
        assert args[args.index('--')+2]=='rank'


def test_registered_graph_is_parallel_and_only_live_parent_ids_are_referenced(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_followup_hydra import campaign,parents
    spec=dict(project='/source',root=str(tmp_path),content_hash='a'*64)
    monkeypatch.setattr(parents,'active_dependencies',lambda spec,seed:[] if seed==10 else ['297972','297973'])
    commands=campaign.commands(spec,(*campaign.BOOT,*c.FITS,*c.MIX_PREPARE_TASKS,*c.MIX_TASKS,'report'))
    assert len(commands)==34
    by={r['task']:r['command'] for r in commands}
    assert all(not any(x.startswith('--dependency') for x in by[t]) for t in c.FITS)
    assert '--dependency=afterany:297972:297973' in by['MIX_PREPARE_s11']
    assert not any(x.startswith('--dependency') for x in by['MIX_PREPARE_s10'])
    assert '--dependency=afterok:{MIX_PREPARE_s10}' in by['MIX_s10']
    assert not any(x.startswith('--dependency') for x in campaign.commands(spec,('report',))[0]['command'])
    assert all(campaign.request(t)['minutes']>2880 for t in c.FITS)


def test_uncertain_submission_is_durable_and_prevents_blind_retry(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_followup_hydra import campaign,parents
    spec=dict(project='/source',root=str(tmp_path/'own'),content_hash='a'*64)
    Path(spec['root']).mkdir();sentinel=tmp_path/'parent';sentinel.write_text('immutable')
    monkeypatch.setattr(parents,'active_dependencies',lambda *a:[])
    monkeypatch.setattr(campaign,'check',lambda *a,**k:None);reviews=[]
    monkeypatch.setattr(campaign,'review',lambda rows:reviews.append(rows))
    calls=[]
    def run(args,**kw):
        calls.append(args)
        return SimpleNamespace(returncode=0,stdout='701\n',stderr='') if len(calls)==1 else SimpleNamespace(returncode=1,stdout='',stderr='rejected')
    monkeypatch.setattr(campaign.subprocess,'run',run)
    with pytest.raises(RuntimeError,match='Uncertain'):
        campaign.submit(spec,campaign.BOOT[:2],execute=True,authorization=c.AUTH)
    assert len(reviews[0])==34 and len(campaign.accepted_jobs(spec,unambiguous=False))==1
    with pytest.raises(RuntimeError,match='Uncertain'):
        campaign.submit(spec,campaign.BOOT[:2],execute=True,authorization=c.AUTH)
    assert len(calls)==2 and sentinel.read_text()=='immutable'
    assert (Path(spec['root'])/'submission/attempt_001/accept.response.json').is_file()


def test_acceptance_requires_each_mechanism_not_a_scientific_score(tmp_path):
    from hlt_classification.luka_d20_followup_hydra import admission
    spec=dict(root=str(tmp_path),content_hash='a'*64,
              parent_measured=dict(input_build_seconds=10.,validation_pass_seconds=1.,bn_seconds=1.))
    proof=dict(parity=[dict(position=p,tolerances=resources.TOLERANCES,ranks=[dict(passed=True)]*4)
                       for p in admission.POSITIONS],
        early_control=[dict(comparison=dict(passed=True),rng_equal=True)]*4,
        miniature=dict(discarded=True,native_reload=True,gradient_counterfactual_checked=True,partial_global_batch=64,
            optimizer_averages_unchanged_by_evaluation=True,sampler_order_unchanged=True,
            positions=[2.,8.,9.,10.],epochs=[{n:dict(macro_ovr_auc=.1) for n in c.expected_readouts(ep)} for ep in (2,8,9,10)]),
        train_step_seconds=.1,probe_seconds=10.,conservative_seconds=admission.envelope(spec['parent_measured'],.1,10.),
        memory=dict(host_peak_bytes=1000),gpu_peak_bytes=100,gpu_total_bytes=1000,technical_only=True)
    value=c.artifact('ACCEPTANCE',parents=dict(spec=spec['content_hash']),world=4,passed=True,job='701',
        technical_updates_discarded=True,installed_weaver=['b'*64]*4,proofs={t:deepcopy(proof) for t in admission.tasks()},
        mixing=dict(passed=True,world=4,optimizer_updates=0,discarded=True))
    assert admission.validate(spec,value)==value
    from hlt_classification.data.cache_contracts import with_content_hash
    bad=deepcopy(value);bad['proofs'][admission.tasks()[0]]['parity'].pop()
    with pytest.raises(ValueError):admission.validate(spec,with_content_hash(bad))


def test_real_root_builder_and_probe_preserve_original_roles(tmp_path,monkeypatch):
    import test_luka_d20_replay_hydra as donor_test
    from hlt_classification.luka_d20_followup_hydra import inputs,probe,setup,population
    monkeypatch.setattr(donor_test,'c',c)
    # Invoke the same adversarial real-ROOT fixture through this campaign's modules.
    monkeypatch.setattr(__import__('hlt_classification.luka_d20_replay_hydra',fromlist=['inputs']),'inputs',inputs)
    monkeypatch.setattr(__import__('hlt_classification.luka_d20_replay_hydra',fromlist=['probe']),'probe',probe)
    monkeypatch.setattr(__import__('hlt_classification.luka_d20_replay_hydra',fromlist=['setup']),'setup',setup)
    monkeypatch.setattr(__import__('hlt_classification.luka_d20_replay_hydra',fromlist=['population']),'population',population)
    donor_test.test_real_root_full_builder_parity_and_small_acceptance_scope(tmp_path,monkeypatch)


def _global_followup_rank(rank,init):
    from datetime import timedelta
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=init,rank=rank,world_size=4,timeout=timedelta(minutes=5))
    try:
        raw,emb,truth=batch(10)
        for task in ('BAL30_s10','BAL30_PROJ_s10','CATCH2_s10','ELR33_ON_s10'):
            torch.manual_seed(71);actual=make(task);reference=deepcopy(actual)
            ao=optim.build(actual,task);ro=optim.build(reference,task)
            # Uneven rank shards prove sample weighting precedes norms/transforms.
            for position in (2.,8.,10.):
                expected=resources.independent_step(reference,ro,raw,emb,None,truth,task,'cpu',position)
                losses=kernel.update(actual,ao,raw,emb,None,truth,task,Context(rank,4,torch.device('cpu')),position,observe=True)
                compared=resources.compare(expected,resources.snapshot(actual,ao,losses['total']),resources.TOLERANCES)
                assert compared['passed'],(task,position,rank,compared)
                assert ao.last_probe['production_counterfactual_max_abs_error']<=1e-6
    finally:dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(),reason='Gloo required')
def test_four_rank_sample_weighted_adaptation_projection_catchup_and_actual_steps(tmp_path):
    torch.multiprocessing.spawn(_global_followup_rank,args=((tmp_path/'four_rank_store').as_uri(),),nprocs=4,join=True)


def test_authenticated_parent_milestones_and_production_mixing_roundtrip(tmp_path,monkeypatch):
    import test_luka_d20_replay_hydra as old_test
    from hlt_classification.luka_d20_replay_hydra import contracts as old_c
    from hlt_classification.luka_d20_followup_hydra import parents,mix_inputs,mixing,campaign,model
    from hlt_classification.data.cache_contracts import load_json
    value=old_test.fit_fixture(tmp_path/'parent',monkeypatch)
    monkeypatch.setattr(old_c,'EPOCHS',20)
    rp,tr,val,pt,tg,bank,jobs=value
    old_test.run_fit(value,'B5_ON_s10_r1','101');old_test.run_fit(value,'B5_OFF_s10_r1','102')
    monkeypatch.setattr(c,'COUNTS',dict(train=len(tr),validation=len(val)));monkeypatch.setattr(c,'BN_ROWS',128)
    monkeypatch.setattr(c,'POPULATION_HASH','b'*64)
    monkeypatch.setattr(c,'SEEDS',(10,));monkeypatch.setattr(c,'REPLAY_PARENT',rp['root'])
    monkeypatch.setattr(parents,'specification',lambda *a:rp)
    monkeypatch.setattr(model,'NativeParticleTransformer',old_test.model.NativeParticleTransformer)
    own=tmp_path/'own';own.mkdir()
    spec=c.artifact('SPEC',root=str(own),population=rp['population'])
    accepted=[dict(task='MIX_PREPARE_s10',job='201'),dict(task='MIX_s10',job='202')]
    monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**k:accepted)
    source=parents.freeze(spec,10,'201');loaded,states=parents.native_states(spec,10)
    assert loaded==source and set(states['ON'])=={'3','7','9','EMA05_7','EMA10_7'}
    hashes={str(p):p.read_bytes() for p in (Path(rp['root'])/'fits').glob('B5_*/epochs/*.json')}
    selection=mix_inputs.selection(spec,10,dict(train_labels=tr.labels,train_identities=tr.identities,train_pt=pt))
    indices=np.asarray(selection['unique_train_rows'])
    subset=resources.Subset(tr,indices);subset.foundation_sha256=c.POPULATION_HASH
    val.foundation_sha256=c.POPULATION_HASH
    result=mixing.run(spec,10,dict(train=subset,validation=val),Context(0,1,torch.device('cpu')),'202')
    assert len(result['points'])==50 and result['optimizer_updates']==0 and not result['originals_mutated']
    assert mixing.completed(spec,10)==result
    assert hashes=={name:Path(name).read_bytes() for name in hashes}
    with np.load(result['files']['predictions']['path']) as data:
        assert np.array_equal(data['identities'],val.identities) and len(data.files)==52
    accepted.pop(0)
    with pytest.raises(ValueError,match='writer'):parents.load_sources(spec,10)


def test_runtime_and_all_adapted_donors_match_registered_git_blobs():
    import json,hashlib,subprocess
    from hlt_classification.luka_d20_followup_hydra import source
    pins=json.loads(Path(source.__file__).with_name('donors.json').read_text())
    entries=[(pins['runtime_commit'],name,digest) for name,digest in pins['runtime_files'].items()]
    entries += [(row['commit'],name,row['sha256']) for name,row in pins['adapted_files'].items()]
    stream=subprocess.check_output(['git','cat-file','--batch'],input=('\n'.join(ref+':'+name for ref,name,_ in entries)+'\n').encode())
    cursor=0
    for ref,name,digest in entries:
        end=stream.index(b'\n',cursor);header=stream[cursor:end].split();assert header[1]==b'blob',name
        count=int(header[2]);blob=stream[end+1:end+1+count];cursor=end+count+2
        assert hashlib.sha256(blob).hexdigest()==digest,name
    assert pins['followup_donor_commit']==c.REPLAY_COMMIT and cursor==len(stream)


def test_paired_saved_prediction_uncertainty_is_deterministic_and_conditional(monkeypatch):
    from hlt_classification.luka_d20_followup_hydra import uncertainty
    monkeypatch.setattr(uncertainty,'REPETITIONS',20)
    labels=np.arange(120)%6;p=np.full((120,6),1/6,np.float32)
    q=.5*p+.5*np.eye(6,dtype=np.float32)[labels]
    a=uncertainty.paired(labels,q,p);b=uncertainty.paired(labels,q,p)
    assert a==b and a['AUC']['lower']>0 and a['AUC']['finite_replicates']==20
    assert uncertainty.paired(labels,p,p)['AUC']['upper']==0
    with pytest.raises(ValueError):uncertainty.paired(labels,p,q[:6])


def test_clean_pushed_source_guard_and_required_docs(tmp_path,monkeypatch):
    import json,subprocess
    from hlt_classification.data.cache_contracts import sha256_file
    from hlt_classification.luka_d20_followup_hydra import source
    workspace=Path(__file__).resolve().parents[1]
    assert all((workspace/name).is_file() for name in source.REQUIRED)
    root=tmp_path/'repo';pkg=root/'src/hlt_classification/luka_d20_followup_hydra';pkg.mkdir(parents=True)
    (pkg/'source.py').write_text('# source\n');(root/'dependency.py').write_text('# reused\n')
    (pkg/'donors.json').write_text(json.dumps(dict(runtime_files={'dependency.py':sha256_file(root/'dependency.py')})))
    def git(*args):
        return subprocess.check_output(['git','-c','core.autocrlf=false','-C',str(root),*args],text=True,stderr=subprocess.DEVNULL).strip()
    git('init');git('add','.');git('-c','user.name=Followup Test','-c','user.email=followup@example.invalid','commit','-m','fixture')
    commit=git('rev-parse','HEAD');git('update-ref','refs/remotes/origin/main',commit)
    monkeypatch.setattr(source,'__file__',str(pkg/'source.py'));monkeypatch.setattr(source,'REQUIRED',())
    assert source.capture(root,commit)['pushed_origin_main']
    (root/'dependency.py').write_text('# changed\n')
    with pytest.raises(subprocess.CalledProcessError):source.capture(root,commit)


def test_actual_parent_dependencies_skip_completed_artifacts_and_bind_live_ids(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_followup_hydra import parents,worker
    rp=dict(root=str(tmp_path),project='/old_project',content_hash='b'*64)
    own=dict(content_hash='a'*64);on=tmp_path/'fits/B5_ON_s10_r1/result.json';on.parent.mkdir(parents=True);on.write_text('{}')
    monkeypatch.setattr(parents,'specification',lambda *a:rp)
    monkeypatch.setattr(parents.rc,'accepted_jobs',lambda *a,**kw:[
        dict(task='B5_ON_s10_r1',job='1'),dict(task='B5_OFF_s10_r1',job='2')])
    checked=[];monkeypatch.setattr(parents,'completed',lambda spec,task:checked.append(task))
    fields=dict(JobId='2',JobName='lukar600_B5_OFF_s10_r1',Comment=rp['content_hash']+':B5_OFF_s10_r1',
                WorkDir='/old_project',Account='default',Partition='gpus',JobState='PENDING')
    queries=[]
    def controller(args):
        queries.append(args)
        return ' '.join(k+'='+v for k,v in fields.items())
    monkeypatch.setattr(worker,'controller',controller)
    assert parents.active_dependencies(own,10)==['2'] and checked==['B5_ON_s10_r1']
    assert queries==[['show','job','-o','2']]
    fields['Comment']='another_campaign'
    with pytest.raises(RuntimeError,match='exact bound'):parents.active_dependencies(own,10)


def test_production_startup_miniature_exercises_partial_batch_and_six_streams(tmp_path,monkeypatch):
    value=fit_fixture(tmp_path/'study',monkeypatch)
    spec,tr,val,pt,tg,bank,jobs=value
    proof=resources.miniature(spec,'BAL30_PROJ_s10',dict(train=tr,validation=val),tg,bank,pt,
                             Context(0,1,torch.device('cpu')))
    assert proof['positions']==[2.,8.,9.,10.] and proof['partial_global_batch']==64
    assert proof['discarded'] and proof['gradient_counterfactual_checked'] and proof['native_reload']
    assert proof['optimizer_averages_unchanged_by_evaluation'] and proof['sampler_order_unchanged']
    assert set(proof['epochs'][-1])==set(c.READOUTS)


def test_mixing_subset_root_reads_exact_calibration_and_validation_hlt_only(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_followup_hydra import population,inputs
    from hlt_classification.luka_balanced_reconstruction_hydra import basket_reader
    from hlt_classification.data.cache_contracts import with_content_hash,sha256_file
    from test_luka_fullstat import write_root
    monkeypatch.setattr(c,'COUNTS',dict(train=320,validation=12))
    path=tmp_path/'data/raw/a.root';write_root(path,[1]*336)
    record=dict(path='raw/a.root',sha256=sha256_file(path),tree_key='tree',entries=336)
    roles=np.r_[np.zeros(320,np.uint8),np.ones(12,np.uint8),np.array([2,2,3,3],np.uint8)]
    member=dict(labels=np.arange(336)%6,jet_pt=np.r_[np.resize(np.repeat(np.arange(650,2600,100),6),320),np.full(16,650.)],
        roles=roles,jet_nparticles=np.full(336,3),hlt_jet_nparticles=np.full(336,2))
    _,_,particles,maxima,a,_=population.original.donor.inventory(dict(files=[record]),[member],[roles])
    chosen=np.arange(0,320,10)
    arrays={k:(v[chosen] if k.startswith('train_') else v) for k,v in a.items()}
    arrays.update(train_parent_indices=chosen,validation_parent_indices=np.arange(12))
    full=with_content_hash(dict(counts=dict(c.COUNTS),particles={r:particles[r] for r in c.COUNTS},maximum_support=maxima))
    parent=(dict(content_hash='a'*64),dict(files=[record]),[member],[roles],a)
    spec=dict(root=str(tmp_path/'own'),dataset=str(tmp_path/'data'),population=full,maximum=3,content_hash='b'*64)
    subset=c.artifact('MIX_INPUT_POPULATION',parents=dict(spec=spec['content_hash'],population=full['content_hash']),
        counts=dict(train=len(chosen),validation=12),
        particles={r:dict(hlt=n*2,offline=n*3) for r,n in [('train',len(chosen)),('validation',12)]},
        selection='c'*64,coordinate='D000',offline_particle_targets=False)
    permitted=set(chosen.tolist())|set(range(320,332));reads=[];original=basket_reader.Reader.arrays
    def guarded(tree,expressions,*args,**kw):
        assert all(name.startswith('hlt_') for name in expressions)
        assert set(range(kw['entry_start'],kw['entry_stop']))<=permitted
        reads.append((kw['entry_start'],kw['entry_stop']))
        return original(tree,expressions,*args,**kw)
    monkeypatch.setattr(basket_reader.Reader,'arrays',guarded)
    # This audit observes every logical read in-process; the adjacent full-builder
    # test separately exercises the genuine spawned-worker path.
    monkeypatch.setattr(inputs,'decoded',lambda arguments,workers:((arg,inputs.work(arg)) for arg in arguments))
    inputs.prepare_node(spec,tmp_path/'node','D000',workers=1,targets=False,
        loaded=(subset,parent,arrays),subset_population=subset)
    caches,truth,manifest=inputs.load_node(spec,tmp_path/'node')
    assert reads and truth is None and len(caches['train'])==len(chosen) and len(caches['validation'])==12
    assert np.array_equal(caches['train'].identities,arrays['train_identities'])


@pytest.mark.parametrize('task',['W003_s10','BAL30_PROJ_s10','ELR33_ON_s10','CATCH2_s10'])
def test_real_weaver_pre_injection_matches_pinned_original_control_and_rng(task,monkeypatch):
    pytest.importorskip('weaver')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from hlt_classification.luka_d20_followup_hydra import admission,model,artifacts
    kernel.configure(1,1)
    net=model.fresh(task,4);state=net.state_dict();del net
    monkeypatch.setattr(artifacts,'start',lambda *a:(state,{}))
    raw,emb,truth=batch(8);tr=cache(rows=8)
    tg=SimpleNamespace(batch=lambda ix:[truth[i] for i in ix])
    proof=admission.early_control(dict(maximum=4),task,tr,tg,{10:emb},Context(0,1,torch.device('cuda')))
    assert proof[0]['comparison']['passed'] and proof[0]['rng_equal']
    torch.cuda.empty_cache()


def test_registered_existing_references_complete_strength_grid_without_new_fits(tmp_path,monkeypatch,capsys):
    from hlt_classification.luka_d20_followup_hydra import reporting,parents
    from hlt_classification.luka_d20_replay_hydra import contracts as replay
    from hlt_classification.luka_sixclass_balanced_oscar.reporting import summary
    assert len(c.reference_tasks())==22 and set(c.reference_tasks())<=set(replay.FITS)
    assert set(c.queue_order())==set(c.FITS) and len(c.queue_order())==26
    assert c.queue_order()[:8]==('BAL10_s10','BAL10_s11','BAL30_s10','BAL30_s11',
        'ELR33_ON_s10','ELR33_ON_s11','ELR33_OFF_s10','ELR33_OFF_s11')
    assert not set(c.reference_tasks())&set(c.FITS) and not any(t.endswith('_r2') for t in c.reference_tasks())
    labels=np.arange(12)%6;uniform=np.full((12,6),1/6)
    good=.5*uniform+.5*np.eye(6)[labels];lo,hi=summary(labels,uniform),summary(labels,good)
    historical={f'{arm}_s{seed}':dict(metrics={name:dict(value=dict(measurements=hi if arm=='OFFLINE' else lo))
        for name in c.BASE_READOUTS}) for seed in c.SEEDS for arm in ('M0HLT','OFFLINE')}
    spec=c.artifact('SPEC',root=str(tmp_path/'new'),historical=historical)
    monkeypatch.setattr(c,'REPLAY_PARENT',str(tmp_path/'references'))
    def records(metric,task):
        return [dict(content_hash=str(ep)*64,row=dict(epoch=ep,update=ep*4688,
            readouts={n:deepcopy(metric) for n in ('RAW','RAW_BN')},
            encoder_statistics=dict(effective_coefficient=dict(mean=.01)),
            losses=dict(ce=1.,embedding=.1,encoder_reconstruction=.02))) for ep in (1,2)]
    def old_history(spec,task):
        if task in ('B5_OFF_s10_r1','B5_ON_s10_r1','STRONG_ON_s10_r1'):
            return records(lo['summary'] if task.startswith('B5_OFF') else hi['summary'],task)
        return []
    monkeypatch.setattr(parents,'history',old_history)
    monkeypatch.setattr(reporting,'rows',lambda spec,task:records(hi['summary'],task) if task=='W003_s10' else [])
    value=reporting.table(spec,'RAW',references=True,rejections=True)
    reporting.curves(spec,'W003_s10','RAW',rejections=True)
    assert len(value['reference_models'])==22 and value['scientific_fits']==26
    sweep=value['strength_sweep']['10']
    assert [r['weight'] for r in sweep]==[0.,.03,.1,.3,1.]
    assert sweep[-1]['task']=='STRONG_ON_s10_r1' and sweep[-1]['completed_epochs']==2
    assert value['models']['W003_s10']['readouts']['RAW']['delta_to_encoder_off'] is None
    assert value['models']['W003_s10']['readouts']['RAW']['shared_prefix_comparison']['provisional']
    output=capsys.readouterr().out
    assert 'STRONG_ON_s10_r1' in output and 'Strength sweep' in output and 'delta_ON' in output
    assert 'same_epoch_OFF_delta=' in output and 'passing=' in output


def test_replay_source_authentication_rejects_different_producer_bytes(tmp_path,monkeypatch):
    import json
    from hlt_classification.data.cache_contracts import with_content_hash
    from hlt_classification.luka_d20_followup_hydra import parents
    from hlt_classification.luka_d20_replay_hydra import contracts as replay
    pins=json.loads(Path(parents.__file__).with_name('donors.json').read_text())
    monkeypatch.setattr(c,'REPLAY_PARENT',str(tmp_path))
    producer=replay.artifact('SOURCE',commit=c.REPLAY_COMMIT,clean_tracked_worktree=True,pushed_origin_main=True,
        files={name:row['sha256'] for name,row in pins['adapted_files'].items()})
    value=replay.artifact('SPEC',root=str(tmp_path),commit=c.REPLAY_COMMIT,recipe=replay.recipe(),
        population=dict(content_hash=c.POPULATION_HASH),normalization=dict(content_hash=c.NORMALIZATION_HASH),
        parent_spec=dict(path=str(Path(c.PARENT)/'campaign_spec.json')),source=producer)
    path=tmp_path/'campaign_spec.json';path.write_text(json.dumps(value))
    assert parents.specification()==json.loads(json.dumps(value))
    bad=deepcopy(value);name=next(iter(producer['files']))
    bad['source']['files'][name]='0'*64;bad['source']=with_content_hash(bad['source'])
    path.write_text(json.dumps(with_content_hash(bad)))
    with pytest.raises(ValueError,match='producer source'):parents.specification()


def test_reference_history_checks_accepted_epochs_and_completed_report(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_followup_hydra import parents
    from hlt_classification.luka_d20_replay_hydra import reporting as old_reporting
    task='STRONG_ON_s10_r1';rp=dict(root=str(tmp_path),content_hash='a'*64)
    records=[dict(parents=dict(spec=rp['content_hash']),row=dict(epoch=1))]
    monkeypatch.setattr(parents,'specification',lambda *a:rp)
    monkeypatch.setattr(old_reporting,'rows',lambda *a:records)
    calls=[]
    monkeypatch.setattr(parents.ra,'history',lambda *a:(calls.append(a[1]) or [r['row'] for r in records],records))
    folder=tmp_path/'fits'/task;folder.mkdir(parents=True);(folder/'result.json').write_text('{}')
    monkeypatch.setattr(parents.ra,'completed',lambda *a,**kw:dict(report=dict(history=[r['row'] for r in records])))
    assert parents.history({},task)==records and calls==[task]
    monkeypatch.setattr(parents.ra,'completed',lambda *a,**kw:dict(report=dict(history=[])))
    with pytest.raises(ValueError,match='reference history'):parents.history({},task)
    with pytest.raises(PermissionError):parents.history({},'STRONG_ON_s12_r1')


def test_projection_diagnostics_record_absolute_removed_norm_and_zero_events():
    _,value=optim.transform([torch.tensor([1.,0.])],[torch.tensor([-2.,1.])],
        'BAL30_PROJ_s10',9.,{},128)
    assert value['removed_norm']==pytest.approx(2.)
    assert value['projected_reconstruction_norm']==pytest.approx(1.)
    assert not value['base_zero'] and not value['reconstruction_zero']
    _,zero=optim.transform([torch.zeros(2)],[torch.ones(2)],'BAL30_s10',9.,{},128)
    assert zero['base_zero'] and not zero['reconstruction_zero'] and zero['effective_coefficient']==0


def test_six_readouts_preserve_raw_optimizer_rng_and_sampler_on_installed_weaver(tmp_path,monkeypatch):
    pytest.importorskip('weaver')
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from hlt_classification.luka_d20_followup_hydra import model,training
    from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
    student,native=model.Student,model.NativeParticleTransformer
    spec,tr,val,pt,truth,bank,_=fit_fixture(tmp_path/'study',monkeypatch)
    monkeypatch.setattr(model,'Student',student);monkeypatch.setattr(model,'NativeParticleTransformer',native)
    kernel.configure(1,1);ctx=Context(0,1,torch.device('cuda'));task='BAL30_PROJ_s10'
    a,ao=kernel.build(task,4,ctx);b=deepcopy(a);bo=optim.build(b,task)
    aa,ba=readouts.Averages(),readouts.Averages()
    sampler_a=BalancedSampler(tr.labels,pt,seed=c.seeds(task)['sampler'])
    sampler_b=BalancedSampler(tr.labels,pt,seed=c.seeds(task)['sampler'])
    membership=readouts.membership(tr,pt,c.POPULATION_HASH)
    base_horizons={k:v for k,v in readouts.HORIZONS.items() if k in c.BASE_READOUTS}
    for epoch,position in enumerate((2.,8.,9.,10.),1):
        order_a=sampler_a.draw(epoch,draws=len(tr));order_b=sampler_b.draw(epoch,draws=len(tr))
        assert np.array_equal(order_a,order_b)
        raw=tr.batch(order_a[:128]);emb=bank.targets[order_a[:128]];tg=truth.batch(order_a[:128])
        cpu_rng=torch.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state(ctx.device).clone()
        left=kernel.update(a,ao,raw,emb,None,tg,task,ctx,position);aa.update(a,position,128)
        measured_a=readouts.evaluate_all(a,aa,tr,val,membership,ctx,training.evaluate,kernel.native,native)
        after_cpu=torch.get_rng_state().clone();after_gpu=torch.cuda.get_rng_state(ctx.device).clone()
        torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng,ctx.device)
        with monkeypatch.context() as m:
            m.setattr(c,'READOUTS',c.BASE_READOUTS);m.setattr(readouts,'HORIZONS',base_horizons)
            right=kernel.update(b,bo,raw,emb,None,tg,task,ctx,position);ba.update(b,position,128)
            measured_b=readouts.evaluate_all(b,ba,tr,val,membership,ctx,training.evaluate,kernel.native,native)
        assert left==right and tree_hash(a.state_dict())==tree_hash(b.state_dict())
        assert tree_hash(ao.state_dict())==tree_hash(bo.state_dict())
        assert ao.followup_state==bo.followup_state
        assert torch.equal(after_cpu,torch.get_rng_state()) and torch.equal(after_gpu,torch.cuda.get_rng_state(ctx.device))
        assert measured_a['RAW'][0]==measured_b['RAW'][0]
        for name in ba.values:assert tree_hash(aa.values[name])==tree_hash(ba.values[name])
    assert set(aa.values)==set(readouts.HORIZONS) and set(ba.values)=={'EMA05','EMA10'}
    del a,b,ao,bo,aa,ba;torch.cuda.empty_cache()


def test_measured_science_plan_is_permanently_dry_run(monkeypatch):
    from hlt_classification.luka_d20_followup_hydra import campaign
    calls=[];proof=dict(passed=True)
    monkeypatch.setattr(campaign,'admitted',lambda spec:calls.append('accepted') or proof)
    monkeypatch.setattr(campaign,'submit',lambda spec,tasks,**kw:calls.append((tasks,kw)) or dict(plan=True))
    assert campaign.science_plan({})==dict(plan=True)
    assert calls[0]=='accepted' and calls[1][1]==dict(execute=False)
    assert calls[1][0]==(*c.queue_order(),*c.MIX_PREPARE_TASKS,*c.MIX_TASKS,'report')


def test_science_plan_cli_cannot_accept_live_submission_flag():
    import subprocess,sys
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-B','-s',str(root/'scripts/luka_d20_followup_hydra.py'),
        'science-plan','--spec','unused.json','--execute'],capture_output=True,text=True)
    assert result.returncode==2 and 'unrecognized arguments: --execute' in result.stderr


def test_measured_plan_requires_successful_exact_acceptance_job(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_followup_hydra import campaign,admission
    from hlt_classification.data.cache_contracts import write_immutable_json
    spec=dict(root=str(tmp_path),content_hash='a'*64)
    proof=c.artifact('ACCEPTANCE',parents=dict(spec=spec['content_hash']),world=4,passed=True,
                     technical_updates_discarded=True,job='701')
    write_immutable_json(tmp_path/'acceptance.json',proof)
    monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**k:[dict(task='accept',job='701')])
    monkeypatch.setattr(campaign.time,'sleep',lambda _:None)
    validated=[];submitted=[]
    monkeypatch.setattr(admission,'validate',lambda spec,value:validated.append(value) or value)
    monkeypatch.setattr(campaign,'submit',lambda spec,tasks,**kw:submitted.append(kw) or dict(plan=True))
    monkeypatch.setattr(campaign,'terminal',lambda job:[job,'FAILED','1:0'])
    with pytest.raises(ValueError,match='accounting'):campaign.science_plan(spec)
    assert not validated and not submitted
    monkeypatch.setattr(campaign,'terminal',lambda job:[job,'COMPLETED','0:0'])
    assert campaign.science_plan(spec)==dict(plan=True)
    assert validated==[proof] and submitted==[dict(execute=False)]
    monkeypatch.setattr(campaign,'accepted_jobs',lambda *a,**k:[dict(task='accept',job='702')])
    with pytest.raises(ValueError,match='writer'):campaign.science_plan(spec)
    assert len(submitted)==1


def test_paired_rejection_differences_keep_negative_zero_and_censored_results():
    from hlt_classification.luka_d20_followup_hydra.reporting import rejection_effect
    def row(r50,r30):
        return dict(metrics=dict(per_class={name:dict(rejection_at_50pct=value) for name,value in r50.items()}),
                    final_measurements=dict(R30={name:dict(rejection=value) for name,value in r30.items()}))
    model=row(dict(X_bb=80.,X_cc=20.,X_gg=None),dict(X_bb=400.,X_cc=50.,X_gg=None))
    baseline=row(dict(X_bb=100.,X_cc=20.,X_gg=10.),dict(X_bb=300.,X_cc=None,X_gg=20.))
    result=rejection_effect(model,baseline)
    assert result==dict(R50=dict(X_bb=-20.,X_cc=0.,X_gg=None),R30=dict(X_bb=100.,X_cc=None,X_gg=None))
