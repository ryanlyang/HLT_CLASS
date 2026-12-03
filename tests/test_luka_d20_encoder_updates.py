"""Analytical gradient geometry, saved-moment counterfactuals and production parity."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from hlt_classification.luka_d20_encoder_updates_hydra import contracts as c,measure as m
from hlt_classification.luka_d20_full_hydra import contracts as science,kernel,model
from hlt_classification.luka_subclass_ddp_hydra.distributed import Context
from hlt_classification.luka_fullstat_readout.training import cpu_state
from test_luka_d20_full_hydra import Tiny,single_thread
from test_luka_sixclass_balanced_oscar import cache
from test_luka_direct_reconstruction import target


def test_coefficient_probe_preserves_donor_globals_and_only_changes_tap_gate():
    import ast,inspect
    before=dict(kernel.update.__globals__)
    variant=m.production_variant(0.,.2)
    assert variant.__globals__ is not kernel.update.__globals__
    assert variant.__globals__['c'].cell('D20_s20')['embedding_weight']==0
    assert variant.__globals__['c'].weights('D20_s20',8)[0]==.2
    assert all(kernel.update.__globals__[k] is v for k,v in before.items())
    # Compile-time AST guard rejects a donor that no longer has one capture gate.
    assert sum(isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='capture' for t in n.targets)
        for n in ast.walk(ast.parse(inspect.getsource(kernel.update))))==1


def test_none_and_zero_gradients_have_different_optimizer_participation():
    a={'x':None,'y':torch.tensor([0.])};b={'x':torch.tensor([1.]),'y':None}
    assert m.difference(a,b)['x'].item()==-1
    assert m.combine((1,a))['x'] is None and m.combine((1,a))['y'].item()==0


def test_probe_contract_rejects_holdout_scope_and_nonreconstruction_task():
    from hlt_classification.data.cache_contracts import with_content_hash
    x=c.artifact('INPUTS',role='train');c.validate(x,'INPUTS')
    x['final_test_accessed']=True;x=with_content_hash(x)
    with pytest.raises(ValueError):c.validate(x,'INPUTS')
    with pytest.raises(PermissionError):c.task('M0HLT_s20')

def test_zero_norm_geometry_is_reported_not_rejected():
    a={'x':torch.tensor([1.,0.])};b={'x':torch.tensor([-1.,0.])};z={'x':torch.zeros(2)}
    assert m.cosine(a,b,['x'])==-1 and m.norm(z,['x'])==0
    assert m.cosine(a,z,['x']) is None and m.ratio(1,0) is None
    assert torch.equal(m.combine((1,a),(1,b))['x'],z['x'])
    assert m.combine((0,a))['x'] is None

def test_encoder_group_excludes_predictor_decoder_and_classifier():
    names=['mod.embed.weight','mod.blocks.0.weight','mod.blocks.7.weight','mod.cls_blocks.0.weight',
        'mod.fc.0.weight','predictor.0.weight','aux.jet.weight']
    g=m.groups(names)
    assert len(g['encoder'])==4 and g['particle_blocks_1_4']==['mod.blocks.0.weight']
    assert g['particle_blocks_5_8']==['mod.blocks.7.weight'] and g['classifier']==['mod.fc.0.weight']

@pytest.mark.parametrize('task',['D20_s20','D20_EMB25_s20','D20_NO_PREP_s20'])
@pytest.mark.parametrize('position',[3.,8.,12.])
def test_true_saved_adamw_steps_match_production_and_leave_snapshot_unchanged(monkeypatch,task,position):
    monkeypatch.setattr(model,'Student',Tiny);ctx=Context(0,1,torch.device('cpu'))
    net,opt=kernel.build(task,4,ctx,parity=True)
    raw=cache(rows=256).batch(np.arange(256));truth=[target(1+i%4) for i in range(256)]
    emb=np.random.default_rng(42).normal(size=(256,128)).astype(np.float32)
    kernel.update(net,opt,raw,emb,None,truth,task,ctx,2.)
    state=cpu_state(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=[dict(cpu=torch.get_rng_state())]))
    before=deepcopy(state)
    result=m.measure(net,opt,state,raw,emb,truth,task,ctx,position)
    assert all(v['passed'] for v in result['production_parity']) and result['updates_discarded']
    assert set(result['counterfactuals'])=={'0.0','2.5','5.0'}
    for weight,row in result['counterfactuals'].items():
        update=row['updates']['encoder'];grad=row['gradients']['encoder']
        assert update['base_update_norm']>0 and grad['ce_norm']>0
        if position==3.:
            assert grad['reconstruction_weighted_norm']==0 and update['reconstruction_increment_norm']==0
        else:assert grad['reconstruction_weighted_norm']>0 and update['reconstruction_increment_norm']>0
    from hlt_classification.luka_d20_input_recovery.ema import equal
    assert equal(before,state)
    assert all(torch.equal(net.state_dict()[k].cpu(),v) for k,v in state['model'].items())

def test_installed_weaver_component_and_adamw_parity_with_recomputed_graph():
    pytest.importorskip('weaver')
    if not torch.cuda.is_available():pytest.skip('Local CUDA unavailable')
    ctx=Context(0,1,torch.device('cuda'));kernel.configure(1,1)
    net,opt=kernel.build('D20_s20',4,ctx,parity=False)
    raw=cache(rows=256).batch(np.arange(256));truth=[target(1+i%4) for i in range(256)]
    emb=np.random.default_rng(43).normal(size=(256,128)).astype(np.float32)
    kernel.update(net,opt,raw,emb,None,truth,'D20_s20',ctx,6.)
    state=cpu_state(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=[dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())]))
    result=m.measure(net,opt,state,raw,emb,truth,'D20_s20',ctx,8.)
    assert result['production_parity'][0]['passed']
    assert result['counterfactuals']['5.0']['gradients']['encoder']['reconstruction_weighted_norm']>0


def snapshot_fixture(tmp_path,monkeypatch):
    from pathlib import Path
    from hlt_classification.data.cache_contracts import write_immutable_json
    from hlt_classification.cms_proxy_ladder.contracts import file_ref
    from hlt_classification.luka_d20_encoder_updates_hydra import snapshot as snap
    root=tmp_path/'parent';task='D20_s20';parent=dict(root=str(root),content_hash='a'*64,population=dict(content_hash='b'*64))
    starts=science.artifact('STARTS',parents=dict(spec=parent['content_hash']),seeds={'20':dict(components=dict(native='1',predictor='2',decoder='3'))})
    write_immutable_json(root/'starts/manifest.json',starts)
    state=dict(model={'aux.weight':torch.tensor([1.]),'mod.weight':torch.tensor([2.])},optimizer=dict(state={0:dict(step=torch.tensor(4.))}),
        rng=[dict(cpu=torch.get_rng_state(),cuda=torch.tensor([1,2,3],dtype=torch.uint8)) for _ in range(4)],
        epoch=1,history=[dict(epoch=1)],initial_components=starts['seeds']['20']['components'])
    path=root/'fits'/task/'runs/101/fit/state_01.pt';path.parent.mkdir(parents=True);torch.save(state,path)
    row=science.artifact('EPOCH',parents=dict(spec=parent['content_hash'],population='b'*64,starts=starts['content_hash']),
        task=task,epoch=1,job_id='101',row=state['history'][0],state=file_ref(path))
    write_immutable_json(root/'fits'/task/'epochs/01.json',row)
    monkeypatch.setattr(snap.old_campaign,'accepted_jobs',lambda *a,**kw:[dict(job='101',task=task+'_p01')])
    monkeypatch.setattr(snap.training,'check_row',lambda value,task,epoch,parent:None)
    return parent,path,row,state


def test_capture_survives_parent_retirement_and_keeps_exact_full_state(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_encoder_updates_hydra import snapshot as snap
    parent,path,row,state=snapshot_fixture(tmp_path,monkeypatch);probe=tmp_path/'probe'
    value=snap.capture(parent,'D20_s20',probe/'snapshots')
    assert path.read_bytes()==(probe/'snapshots/D20_s20'/(row['content_hash']+'.pt')).read_bytes()
    path.unlink()  # Simulate the independent trainer retiring its own old state.
    loaded=snap.load(value,parent,probe)
    assert loaded['optimizer']['state'][0]['step'].item()==4 and loaded['initial_components']==state['initial_components']
    from hlt_classification.data.cache_contracts import with_content_hash
    with pytest.raises(ValueError,match='cursor/scope'):snap.load(with_content_hash(dict(value,position=8)),parent,probe)


def test_capture_retries_retired_filename_without_taking_parent_lock(tmp_path,monkeypatch):
    from pathlib import Path
    from hlt_classification.luka_d20_encoder_updates_hydra import snapshot as snap
    parent,path,_,_=snapshot_fixture(tmp_path,monkeypatch);real=Path.read_bytes;reads=[]
    def race(p):
        if p==path:
            reads.append(p)
            if len(reads)==1:raise FileNotFoundError('writer retired filename')
        return real(p)
    monkeypatch.setattr(Path,'read_bytes',race);monkeypatch.setattr(snap.time,'sleep',lambda _:None)
    result=snap.capture(parent,'D20_s20',tmp_path/'probe/snapshots',attempts=2)
    assert len(reads)==2 and result['source_read_only'] and not list(path.parents[3].glob('*.lock'))


def test_capture_rejects_corruption_native_only_completed_and_wrong_start(tmp_path,monkeypatch):
    from hlt_classification.luka_d20_encoder_updates_hydra import snapshot as snap
    parent,path,row,state=snapshot_fixture(tmp_path,monkeypatch)
    with path.open('ab') as stream:stream.write(b'corrupt')
    with pytest.raises(ValueError,match='bytes differ'):snap.capture(parent,'D20_s20',tmp_path/'probe')
    (path.parents[3]/'result.json').write_text('{}')
    with pytest.raises(ValueError,match='Fit completed'):snap.capture(parent,'D20_s20',tmp_path/'probe')
    state['initial_components']['native']='wrong'
    with pytest.raises(ValueError,match='lineage'):snap.state_contract(state,row,parent)


def test_two_job_submission_and_uncertain_response_never_retry_or_touch_old_jobs(tmp_path,monkeypatch):
    from pathlib import Path
    from hlt_classification.luka_d20_encoder_updates_hydra import campaign as op
    old=tmp_path/'old';old.mkdir();(old/'result.json').write_bytes(b'old bytes')
    root=tmp_path/'probe';root.mkdir();spec=dict(root=str(root),project=str(tmp_path/'project'),content_hash='a'*64)
    monkeypatch.setattr(op,'check',lambda *a,**kw:None);monkeypatch.setattr(op,'review',lambda rows:None)
    plan=op.queue(spec)
    assert plan['scientific_fits']==plan['parent_jobs_modified']==0 and not (root/'submission').exists()
    assert '--dependency=afterok:{prepare}' in plan['commands'][1]['command']
    assert all(row['command'][0]=='sbatch' for row in plan['commands'])
    calls=[]
    def submit(args,**kw):
        calls.append(args)
        return SimpleNamespace(returncode=0,stdout='701\n',stderr='') if len(calls)==1 else SimpleNamespace(returncode=1,stdout='',stderr='rejected')
    monkeypatch.setattr(op.subprocess,'run',submit)
    with pytest.raises(RuntimeError,match='Uncertain'):op.queue(spec,execute=True,authorization=c.AUTH)
    assert len(calls)==2 and '--dependency=afterok:701' in calls[1]
    assert len(op.accepted(spec,unambiguous=False))==1
    with pytest.raises(RuntimeError,match='Uncertain'):op.queue(spec,execute=True,authorization=c.AUTH)
    assert len(calls)==2 and (old/'result.json').read_bytes()==b'old bytes'


def test_torchrun_boundary_and_global_batch_are_explicit():
    from hlt_classification.luka_d20_encoder_updates_hydra import worker
    args=worker.command(dict(project='/project',root='/probe'))
    worker.validate_command(args)
    from pathlib import Path
    assert Path(args[args.index('--')+1]).as_posix()=='/project/scripts/luka_d20_encoder_updates.py'
    assert c.BATCH==256 and c.RESOURCES['gpus']==4 and c.BATCHES==4


def test_pushed_source_and_clean_dependency_bytes_required(tmp_path,monkeypatch):
    import json,subprocess
    from hlt_classification.data.cache_contracts import sha256_file
    from hlt_classification.luka_d20_encoder_updates_hydra import source
    project=tmp_path/'source';pkg=project/'src/hlt_classification/luka_d20_encoder_updates_hydra';pkg.mkdir(parents=True)
    (pkg/'source.py').write_text('# diagnostic\n');(project/'dependency.py').write_text('# dependency\n')
    (pkg/'donors.json').write_text(json.dumps(dict(runtime_files={'dependency.py':sha256_file(project/'dependency.py')})))
    def git(*args):return subprocess.check_output(['git','-c','core.autocrlf=false','-C',str(project),*args],stderr=subprocess.DEVNULL,text=True).strip()
    git('init');git('add','.');git('-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','fixture')
    commit=git('rev-parse','HEAD');git('update-ref','refs/remotes/origin/main',commit)
    monkeypatch.setattr(source,'__file__',str(pkg/'source.py'));monkeypatch.setattr(source,'REQUIRED',())
    result=source.capture(project,commit)
    assert result['commit']==commit and result['pushed_origin_main']
    (project/'dependency.py').write_text('# drift\n')
    with pytest.raises(subprocess.CalledProcessError):source.capture(project,commit)


def test_real_root_prepare_only_selected_train_rows_and_numeric_roundtrip(tmp_path,monkeypatch):
    from pathlib import Path
    from hlt_classification.data.cache_contracts import with_content_hash,write_immutable_json,sha256_file,load_json
    from hlt_classification.cms_proxy_ladder.contracts import file_ref
    from hlt_classification.luka_d20_encoder_updates_hydra import inputs
    from test_luka_fullstat import write_root
    path=tmp_path/'data/raw/a.root';write_root(path,[1]*148)
    record=dict(path='raw/a.root',sha256=sha256_file(path),tree_key='tree',entries=148)
    roles=np.r_[np.zeros(144,np.uint8),np.array([1,2,3,3],np.uint8)]
    member=dict(labels=np.r_[np.repeat(np.arange(6),24),np.zeros(4,np.int64)],jet_pt=np.r_[np.tile(np.arange(250,2600,100),6),np.full(4,250.)],
        roles=roles,jet_nparticles=np.full(148,3),hlt_jet_nparticles=np.full(148,2))
    counts,_,particles,maxima,arrays,_=inputs.population.donor.inventory(dict(files=[record]),[member],[roles])
    sampler=inputs.BalancedSampler(arrays['train_labels'],arrays['train_pt'],seed=c.SAMPLER_SEED)
    p=with_content_hash(dict(counts=counts,role_particles=particles,maximum_support=maxima,class_bin_counts=sampler.counts.tolist()))
    monkeypatch.setattr(science,'COUNTS',dict(train=144,validation=1));monkeypatch.setattr(science,'POPULATION_HASH',p['content_hash'])
    parent=dict(root=str(tmp_path/'parent'),dataset=str(tmp_path/'data'),population=p,maximum=3,content_hash='a'*64)
    write_immutable_json(Path(parent['root'])/'campaign_spec.json',parent)
    loaded=(p,(p,dict(files=[record]),[member],[roles],arrays),arrays)
    monkeypatch.setattr(inputs.population,'load',lambda *a:loaded)
    norm=science.artifact('TARGET_NORMALIZATION',parents=dict(population=p['content_hash']),role='train',
        mean=[0.]*22,scale=[1.]*22,support=[432]*22,maximum=3,rows=144,tokens=432,frame='paired_HLT_sum_p4_axis_and_vector_pt')
    norm_path=Path(parent['root'])/'normalization.json';write_immutable_json(norm_path,norm)
    q=science.artifact('QUALIFICATION',parents=dict(spec=parent['content_hash']),target_normalization=file_ref(norm_path),target_normalization_sha256=norm['content_hash'])
    write_immutable_json(Path(parent['root'])/'qualification.json',q)
    spec=dict(root=str(tmp_path/'probe'),content_hash='b'*64,parent_spec=file_ref(Path(parent['root'])/'campaign_spec.json'),
        snapshots={'D20_s20':dict(epoch_record=dict(parents=dict(reconstruction_normalization=norm['content_hash'])))})
    def bank(parent,snapshot,indices,arrays):return np.zeros((len(indices),128),np.float32),dict(test_fixture=True)
    monkeypatch.setattr(inputs,'bank',bank);monkeypatch.setattr(c,'PARENT',parent['root'])
    args=list(inputs.selected_arguments(parent,loaded,np.array([0,10,143])))
    assert [a[3] for a in args]==[0,10,143] and all(a[5]==0 and a[4]==a[3]+1 for a in args)
    result=inputs.prepare(spec,parent)
    assert result['validation_rows']==result['test_rows']==0 and result['draws']==1024
    evidence,cache,truth,emb,draws=inputs.load(spec,'D20_s20')
    assert evidence==result and len(cache)==result['rows'] and np.array_equal(cache.identities,arrays['train_identities'][np.unique(sampler.draw(1,draws=1024))])
    assert cache.role=='train' and all(t['values'].shape==(3,22) for t in truth.batch(draws[0]))
    assert emb.shape==(len(cache),128) and draws.shape==(4,256)
    from hlt_classification.data.cache_contracts import load_npz_arrays
    a=load_npz_arrays(result['files']['probe']['path']);a['draw_rows'][0,0]=-1
    with pytest.raises(ValueError,match='scope'):inputs.validate_arrays(result,a,emb)


def test_bank_join_reuses_full_train_standardization_and_rejects_other_teacher(tmp_path,monkeypatch):
    from pathlib import Path
    from hlt_classification.data.cache_contracts import write_immutable_json,atomic_publish_bytes,with_content_hash
    from hlt_classification.cms_proxy_ladder.contracts import file_ref
    from hlt_classification.luka_d20_encoder_updates_hydra import inputs
    monkeypatch.setattr(science,'COUNTS',dict(train=4,validation=1))
    parent=dict(root=str(tmp_path),content_hash='a'*64,population=dict(content_hash='b'*64))
    root=tmp_path/'fits/U100_s20';folder=root/'runs/701/fit/bank';folder.mkdir(parents=True)
    ids=np.arange(128,dtype=np.uint8).reshape(4,32);labels=np.arange(4,dtype=np.int64)
    targets=np.arange(512,dtype=np.float32).reshape(4,128)/100
    payloads={}
    for name,value in [('identities',ids),('labels',labels),('targets',targets)]:
        path=folder/(name+'.npy');np.save(path,value);payloads[name]=file_ref(path,root=folder)
    manifest=science.artifact('BANK',parents=dict(spec='a'*64,population='b'*64,checkpoint='c'*64,report='d'*64),
        task='U100_s20',role='train',rows=4,width=128,coordinate='U100',readout='EMA05',payloads=payloads)
    write_immutable_json(folder/'manifest.json',manifest)
    result=science.artifact('RESULT',parents=dict(spec='a'*64,report='d'*64),task='U100_s20',
        files=dict(bank=file_ref(folder/'manifest.json'),EMA05_checkpoint=dict(sha256='c'*64)))
    write_immutable_json(root/'result.json',result)
    snap=dict(task='D20_s20',epoch_record=dict(parents=dict(teacher=result['content_hash'],bank=manifest['content_hash'])))
    rows=np.array([1,3]);arrays=dict(train_identities=ids,train_labels=labels)
    actual,lineage=inputs.bank(parent,snap,rows,arrays)
    assert np.array_equal(actual,targets[rows]) and lineage['content_hash']==manifest['content_hash']
    bad=deepcopy(snap);bad['epoch_record']['parents']['teacher']='e'*64
    with pytest.raises(ValueError,match='binding'):inputs.bank(parent,bad,rows,arrays)
    arrays['train_identities']=ids[::-1]
    with pytest.raises(ValueError,match='join'):inputs.bank(parent,snap,rows,arrays)


def test_runtime_pins_are_exact_committed_donor_blobs():
    import hashlib,json,subprocess
    from pathlib import Path
    from hlt_classification.luka_d20_encoder_updates_hydra import source
    pins=json.loads(Path(source.__file__).with_name('donors.json').read_text())
    refs=[pins['donor_commit']+':'+name for name in pins['runtime_files']]
    stream=subprocess.check_output(['git','cat-file','--batch'],input=('\n'.join(refs)+'\n').encode());cursor=0
    for name,expected in pins['runtime_files'].items():
        end=stream.index(b'\n',cursor);header=stream[cursor:end].split();assert header[1]==b'blob'
        size=int(header[2]);data=stream[end+1:end+1+size];cursor=end+size+2
        assert hashlib.sha256(data).hexdigest()==expected,name
    assert cursor==len(stream) and len(refs)>100


def test_summary_accepts_zero_effect_and_null_cosines(tmp_path,capsys):
    from hlt_classification.data.cache_contracts import write_immutable_json
    from hlt_classification.luka_d20_encoder_updates_hydra import reporting
    spec=c.artifact('SPEC',root=str(tmp_path),snapshots={'D20_s20':dict(epoch=3,content_hash='a'*64)})
    measurements={str(w):dict(gradients=dict(encoder=dict(reconstruction_to_base_norm=0.,base_reconstruction_cosine=None)),
        updates=dict(encoder=dict(reconstruction_increment_to_base=0.,base_with_reconstruction_cosine=1.))) for w in c.EMBEDDING_WEIGHTS}
    record=c.artifact('MEASUREMENT',parents=dict(spec=spec['content_hash'],snapshot='a'*64),task='D20_s20',batch=1,
        measurement=dict(encoder_reconstruction_weight=0.,counterfactuals=measurements))
    write_immutable_json(tmp_path/'measurements/D20_s20/01.json',record)
    reporting.table(spec);output=capsys.readouterr().out
    assert 'null' in output and '1/4 batches' in output


def test_owned_scripts_are_unix_and_worker_sources_absolute_project():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    for rel in ('scripts/launch_luka_d20_encoder_updates.sh','sbatch/luka_d20_encoder_updates_common.sh','sbatch/run_luka_d20_encoder_updates.sh'):
        data=(root/rel).read_bytes()
        assert data.startswith(b'#!/usr/bin/env bash\n') and b'\r' not in data
    text=(root/'sbatch/run_luka_d20_encoder_updates.sh').read_text()
    assert 'source "${PROJECT_DIR}/sbatch/luka_d20_encoder_updates_common.sh"' in text


def test_registration_accepts_real_population_count_inventory_and_fresh_attempt(tmp_path,monkeypatch):
    import sys
    from pathlib import Path
    from hlt_classification.data.cache_contracts import write_immutable_json
    from hlt_classification.luka_d20_encoder_updates_hydra import campaign as op
    base=tmp_path/'base';parent_root=base/'runs/parent';parent_root.mkdir(parents=True)
    commit='1'*40;project=base/('code_d20_encoder_updates_'+commit[:8]);project.mkdir()
    monkeypatch.setattr(c,'BASE',str(base));monkeypatch.setattr(c,'PARENT',str(parent_root));monkeypatch.setattr(op,'ENVIRONMENT',str(Path(sys.prefix)))
    environment=dict(test_runtime=True);monkeypatch.setattr(op,'runtime',lambda:environment)
    monkeypatch.setattr(op.source,'capture',lambda *a:c.artifact('SOURCE',commit=commit))
    parent=science.artifact('SPEC',root=str(parent_root),recipe=science.recipe(),maximum=316,environment=environment,
        population=dict(content_hash=science.POPULATION_HASH,counts=dict(science.COUNTS,final_test=1,unused=1)))
    write_immutable_json(parent_root/'campaign_spec.json',parent)
    captures=[]
    def capture(p,task,folder):
        captures.append((task,folder))
        return c.artifact('SNAPSHOT',parents=dict(science=p['content_hash']),task=task,epoch=8)
    monkeypatch.setattr(op.snapshot,'capture',capture)
    root=base/'runs'/('d20_encoder_updates_'+commit[:8]+'_r2')
    spec=op.create(root,project,commit,tasks=['D20_s20'])
    assert len(captures)==1 and captures[0][1]==root/'snapshots' and op.check(spec)==parent
    assert not (parent_root/'submission').exists() and not (root/'submission').exists()
