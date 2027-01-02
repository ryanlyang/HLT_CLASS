"""HLT leaf isolation/parity, real ROOT membership, training and grid contracts."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest
import torch

from hlt_classification.run2_hlt_graph import contracts as c,data,parity,training,reporting,oscar,qualification
from hlt_classification.run2_t02 import training as donor,models
from hlt_classification.run2_campaign import data as packed,training as native,ema
from hlt_classification.run3_pilot import reporting as metrics
from test_run2_t02 import raw as offline_raw,tiny_tree

CPU=torch.device('cpu')


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1);parity.block.cache_clear()
    yield
    parity.block.cache_clear()


def raw(n):
    return {k.replace('part_','hlt_part_',1):v for k,v in offline_raw(n).items()}


def parent_cache(root,source,groups,roles,labels=None,*,name='original',entry_offset=0):
    n=len(roles);rows=[];labels=np.arange(n,dtype=np.int64)%6 if labels is None else labels
    for role in ('train','validation'):
        ix=np.flatnonzero(roles==(0 if role=='train' else 1))
        if not len(ix):continue
        directory=root/'shards'/name/role
        entries=ix+entry_offset
        common=dict(source_entry=entries,identities=packed.identity_keys(source['sha256'],entries),labels=labels[ix])
        refs={}
        for group,(g,width) in enumerate(zip(groups,(19,7))):
            values=[g.vectors[i].T[g.mask[i,0]] for i in ix]
            offsets=np.r_[0,np.cumsum([len(v) for v in values])].astype(np.int64)
            arr=np.column_stack((np.zeros((offsets[-1],width),np.float32),np.concatenate(values)))
            for key,a in (('offsets'+str(group),offsets),('values'+str(group),arr)):
                refs[key]=packed.save_npy(directory/'hlt'/(key+'.npy'),a)
        rows.append(dict(role=role,common=c.save_arrays(directory/'rows.npz',common),views=dict(hlt=refs)))
    return dict(cache=str(root)),dict(shards=[dict(name=name,source=source['sha256'],start=entry_offset,stop=entry_offset+n,roles=rows)])


def test_hlt_only_leaves_ignore_offline_and_exactly_match_native_caps(tmp_path):
    a=raw(2);groups=data.leaves(a);ref={'sha256':'a'*64}
    assert [int(g.mask[0].sum()) for g in groups]==[90,60]
    parent,pop=parent_cache(tmp_path,ref,groups,np.array([0,1]))
    parity.verify(parent,pop,ref,np.array([0,1]),groups,np.array([0,1]))
    from hlt_classification.run2_inputs import inputs as native_inputs
    q=ak.to_numpy(ak.flatten(a['hlt_part_charge'][:1]));p4=np.column_stack([ak.to_numpy(ak.flatten(a['hlt_part_'+k][:1])) for k in ('px','py','pz','energy')])
    for i,(charged,width,cap) in enumerate(((True,19,90),(False,7,60))):
        v=p4[(q!=0) if charged else (q==0)].astype(np.float32)
        native_group=native_inputs._pack(native_inputs._sort([np.column_stack((np.zeros((len(v),width),np.float32),v))]),width,cap)
        assert np.array_equal(native_group.vectors,groups[i].vectors[:1]) and np.array_equal(native_group.mask,groups[i].mask[:1])
    before=data.graphs.trees(groups)
    a.update(part_px=ak.Array([[float('nan')]]*2),losttrack_px=ak.Array([[1e20]]*2),sv_pt=ak.Array([[1e30]]*2))
    after=data.graphs.trees(data.leaves(a))
    assert all(np.array_equal(before[k],after[k]) for k in before)
    groups[0].vectors[0,0,0]+=1
    with pytest.raises(ValueError,match='M0HLT p4'):parity.verify(parent,pop,ref,np.array([0,1]),groups,np.array([0,1]))
    with pytest.raises(ValueError):data.leaves(offline_raw(2))
    assert c.FITS==('T02',) and c.WEIGHTS==()
    assert 'Offline' not in c.policy()['leaves'] and c.policy()['per_class_weight_search'] is False


def test_real_root_cut_excludes_poisoned_test_rows_and_restarts_cache(tmp_path,monkeypatch):
    import uproot
    n=68;a=raw(n)
    for k in a:a[k]=a[k][:,[0,1,94]]
    groups=data.leaves(a)
    labels=np.r_[np.repeat(np.arange(6),8),np.repeat(np.arange(6),2),np.zeros(8)].astype(np.int64)
    roles=np.r_[np.zeros(48),np.ones(12),np.full(8,2)].astype(np.uint8)
    a['hlt_part_energy']=ak.Array([([float('nan')]*3 if i>=60 else ak.to_list(a['hlt_part_energy'][i])) for i in range(n)])
    a.update(jet_label=labels,hlt_matched=np.ones(n,bool))
    root=tmp_path/'raw';root.mkdir();path=root/'source.root'
    with uproot.recreate(path) as f:f.mktree('tree',a)
    ref=dict(path=path.name,sha256=c.sha256_file(path),bytes=path.stat().st_size,rows=n,tree='tree')
    parent,pop=parent_cache(tmp_path/'parent',ref,groups,roles,labels);parent.update(raw=str(root),foundation='frozen')
    members=dict(jet_label=labels,labels=labels,roles=roles)
    monkeypatch.setattr(data.old,'membership_arrays',lambda *a:members)
    r=c.recipe('mini');r['quotas']=dict(train=[8]*6,validation=[2]*6)
    s=c.record('SPEC',{},cache=str(tmp_path/'cache'),recipe=r)
    chosen=dict(train=np.arange(48),validation=np.arange(48,60))
    args=(s,parent,pop,ref,0,n,chosen)
    shard=data._shard(args);assert data._shard(args)==shard and shard['native_hlt_p4_parity_verified']
    monkeypatch.setattr(data,'selection',lambda *a:({'files':[ref]},{}))
    c.publish(Path(s['cache'])/'tree_sources/0.json','TREE_SOURCE',dict(spec=s['content_hash'],source=ref['sha256']),shards=[shard],seconds=1.)
    cache=data.seal(s,parent,dict(id='1',attempt=1));assert data.cache(s)==cache
    assert len(data.load(s,cache,'train').ids)==48 and len(data.load(s,cache,'validation').ids)==12
    with pytest.raises(PermissionError):data.load(s,cache,'final_test')
    with pytest.raises(PermissionError):data._shard((s,parent,pop,ref,0,n,dict(train=np.arange(60,68))))


def test_source_wrapper_publishes_intervals_and_dense_benchmark_from_real_root(tmp_path,monkeypatch):
    """Cover the coordinator after real shard work, not just _shard in isolation."""
    import uproot
    labels=np.r_[np.repeat(np.arange(6),20),np.repeat(np.arange(6),4),np.zeros(8)].astype(np.int64)
    n=len(labels);a=raw(n)
    for key in a:a[key]=a[key][:,[0,1,94]]
    groups=data.leaves(a)
    a['hlt_part_energy']=ak.Array([([float('nan')]*3 if i>=144 else ak.to_list(a['hlt_part_energy'][i])) for i in range(n)])
    a.update(jet_label=labels,hlt_matched=np.ones(n,bool))
    root=tmp_path/'raw';root.mkdir();path=root/'source.root'
    with uproot.recreate(path) as f:f.mktree('tree',a)
    ref=dict(path=path.name,sha256=c.sha256_file(path),bytes=path.stat().st_size,rows=n,tree='tree')
    roles=np.r_[np.zeros(120),np.ones(24),np.full(8,2)].astype(np.uint8)
    parent,pop=parent_cache(tmp_path/'parent',ref,groups,roles,labels)
    parent.update(raw=str(root),foundation='frozen')
    members=dict(jet_label=labels,labels=labels,roles=roles,hlt_jet_nparticles=np.full(n,3,np.int64))
    monkeypatch.setattr(data.old,'membership_arrays',lambda *a:members)
    from hlt_classification.run2_campaign import oscar as base_site
    monkeypatch.setattr(base_site,'_population',lambda _:pop)
    # Resource RSS is fixture data; this local test cannot grant real qualification.
    monkeypatch.setattr(data,'host_peak',lambda:100*1024**2)
    r=c.recipe('mini');r['quotas']=dict(train=[20]*6,validation=[4]*6)
    s=c.record('SPEC',{},root=str(tmp_path/'study'),cache=str(tmp_path/'cache'),mode='benchmark',recipe=r)
    chosen=dict(train=np.arange(120),validation=np.arange(120,144))
    monkeypatch.setattr(data,'selection',lambda *a:({'files':[ref]},{ref['sha256']:chosen}))
    calls=[]
    class SerialPool:
        def __init__(self,**kwargs):
            assert kwargs['max_workers']==8;calls.append('pool')
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def map(self,fn,work):return map(fn,work)
    monkeypatch.setattr(data,'ProcessPoolExecutor',SerialPool)
    job=dict(id='source',attempt=1)
    row=data.prepare_source(s,parent,0,job,benchmark=True)
    assert row['raw_interval_rows']==n and row['ordinary_rows']==144
    assert row['job']==job and row['benchmark'] is True and row['shards'][0]['native_hlt_p4_parity_verified']
    saved=Path(s['cache'])/'benchmark_sources/0.json'
    assert c.read(saved,'TREE_SOURCE')==row
    assert data.prepare_source(s,parent,0,job,benchmark=True)==row and calls==['pool']
    report=oscar.benchmark_report(s,parent,dict(id='report',attempt=1))
    assert report['sources'][0]['benchmark']==row['content_hash'] and report['sources'][0]['rows']==144
    assert report['qualification_granted'] is False


def test_parity_windows_can_cross_parent_shard_boundaries(tmp_path):
    groups=data.leaves(raw(4));ref={'sha256':'b'*64}
    def subset(lo,hi):return [SimpleNamespace(vectors=g.vectors[lo:hi],mask=g.mask[lo:hi]) for g in groups]
    parent,a=parent_cache(tmp_path,ref,subset(0,2),np.array([0,1]),name='left')
    _,b=parent_cache(tmp_path,ref,subset(2,4),np.array([0,1]),labels=np.array([2,3]),name='right',entry_offset=2)
    pop={'shards':a['shards']+b['shards']}
    parity.verify(parent,pop,ref,np.arange(4),groups,np.arange(4))
    with pytest.raises(ValueError,match='missing'):parity.verify(parent,a,ref,np.arange(4),groups,np.arange(4))


def test_tree_teacher_epoch_is_bitwise_equal_to_original():
    r=c.recipe('mini');r.update(batch=8,draws_per_epoch=48,quotas=dict(train=[8]*6,validation=[2]*6))
    tree=tiny_tree('train');native._seed(r['seed']);a=models.teacher();native._seed(r['seed']);b=models.teacher()
    aa,bb=ema.Average(a),ema.Average(b)
    options=dict(lr=r['peak_lr'],betas=tuple(r['betas']),eps=r['eps'],weight_decay=r['weight_decay'],foreach=False,fused=False)
    oa,ob=torch.optim.AdamW(a.parameters(),**options),torch.optim.AdamW(b.parameters(),**options)
    old=donor.epoch(a,oa,'T02',tree,{},None,None,r,1,CPU,aa)
    new=training.epoch(b,ob,'T02',tree,{},None,None,r,1,CPU,bb)
    assert old==new and all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    assert all(torch.equal(v,bb.model.state_dict()[k]) for k,v in aa.model.state_dict().items())


def test_actual_teacher_raw_ema_replay_and_exact_restart(tmp_path,monkeypatch):
    r=c.recipe('mini');r.update(batch=8,draws_per_epoch=48,quotas=dict(train=[8]*6,validation=[2]*6))
    trees={role:tiny_tree(role) for role in ('train','validation')}
    monkeypatch.setattr(data,'load',lambda s,k,role:trees[role])
    ref=metrics.metrics(trees['validation'].labels,np.zeros((12,6),np.float32))
    fits={n:dict(validation=ref,ema=dict(validation=ref)) for n in ('M0HLT','OFFLINE')}
    def spec(root):return c.record('SPEC',{},root=str(root),mode='mini',recipe=r,parent_evidence=dict(content_hash='parents'))
    s=spec(tmp_path/'resumed');cache=c.record('TREE_CACHE',{})
    assert training.fit(s,cache,{}, {},fits,'T02',CPU,dict(id='1',attempt=1),stop_after=1) is None
    fit=training.fit(s,cache,{}, {},fits,'T02',CPU,dict(id='2',attempt=1))
    assert fit['restored_epoch']==1 and training.completed(s,cache,'T02')==fit
    assert all(fit[m]['replay_exact'] for m in ('raw','ema'))
    other=spec(tmp_path/'uninterrupted');training.fit(other,cache,{}, {},fits,'T02',CPU,dict(id='3',attempt=1))
    a=c.read(Path(s['root'])/'T02/epoch_02.json','EPOCH');b=c.read(Path(other['root'])/'T02/epoch_02.json','EPOCH')
    assert all(a[k]==b[k] for k in ('losses','raw','ema','sampling'))
    ac=training.checkpoint(Path(s['root'])/'T02',a);bc=training.checkpoint(Path(other['root'])/'T02',b)
    assert all(torch.equal(v,bc['net'][k]) for k,v in ac['net'].items())
    assert all(torch.equal(v,bc['ema']['tensors'][k]) for k,v in ac['ema']['tensors'].items())
    with pytest.raises(ValueError):training.fit(s,cache,{}, {},fits,'W1',CPU,dict(id='bad'))


def scores():
    rng=np.random.default_rng(10);y=np.repeat(np.arange(6),[1000,200,200,200,200,200])
    h=rng.normal(size=(len(y),6));o=h+np.eye(6)[y]*.6;g=rng.normal(size=h.shape)+np.eye(6)[y]*.3
    return y,h,g,o


def test_sweep_all_101_rows_shared_weights_exact_endpoints_and_thresholds():
    y,h,g,o=scores();result=reporting.sweep(y,h,g,o)
    assert len(result['rows'])==101 and result['rows'][0]['alpha']==0 and result['rows'][-1]['alpha']==1
    assert result['best_alpha'] is not None and all(r['status']=='ranked' for r in result['rows'])
    expected=min(result['rows'],key=lambda r:(-r['mean_recovery_pct'],r['alpha']))
    assert result['best_alpha']==expected['alpha']
    for alpha in (0.,.19,.7,1.):
        row=result['rows'][round(alpha*100)];z=(1-alpha)*h+alpha*g
        assert row['r50']==metrics.metrics(y,z)['R50']
    assert result['selected']['0.0']['metrics']==metrics.metrics(y,h)
    assert result['selected']['1.0']['metrics']==metrics.metrics(y,g)
    assert result['alpha_shared_across_classes']


def test_unresolved_or_poor_recovery_never_fails_sweep_and_ties_choose_smallest():
    y,h,g,o=scores();unresolved=reporting.sweep(y,h,g,h)
    assert unresolved['best_alpha'] is None and all(r['status']=='unranked' for r in unresolved['rows'])
    tied=reporting.sweep(y,h,h,o);assert tied['best_alpha']==0
    broken=g.copy();broken[0,0]=np.nan
    with pytest.raises(ValueError):reporting.sweep(y,h,broken,o)


def test_report_authenticates_paired_predictions_and_records_two_network_control(tmp_path,monkeypatch):
    y,h,g,o=scores();ids=np.array([f'validation-{i}'.encode() for i in range(len(y))],'S64')
    role=data.Trees('validation',dict(identities=ids,labels=y))
    root,parent=tmp_path/'control',dict(root=str(tmp_path/'parent'));fits={};graph={}
    for name,z in (('M0HLT',h),('OFFLINE',o),('DE000',(h+o)/2),('T02',g)):
        selected={};folder=root/name if name=='T02' else Path(parent['root'])/name
        for mode in ('raw','ema'):
            suffix='_ema' if mode=='ema' else ''
            pred=c.save_arrays(folder/('validation'+suffix+'.npz'),dict(identities=ids,labels=y,logits=z.astype(np.float32)))
            selected[mode]=dict(epoch=3,predictions=pred,validation=metrics.metrics(y,z.astype(np.float32)))
        if name=='T02':graph=dict(selected,content_hash='graph')
        else:fits[name]=dict(selected['raw'],ema=selected['ema'])
    s=c.record('SPEC',{},root=str(root),mode='full');cache={'content_hash':'trees'}
    monkeypatch.setattr(data,'load',lambda *a:role);monkeypatch.setattr(training,'completed',lambda *a:graph)
    result=reporting.run(s,cache,parent,fits,dict(id='report',attempt=1))
    assert result['inference_networks']==2 and result['final_test_accessed'] is False
    assert result['validation_rows']==len(y) and result['readouts']['raw']['original_DE000']
    assert all(len(result['readouts'][m]['rows'])==101 for m in ('raw','ema'))
    assert 'HLT-only T02' in (root/'results.txt').read_text()


def test_execution_proof_requires_matching_completion_result(queue,monkeypatch):
    s,calls=queue;p=oscar.review(s,6,16)
    ledger=oscar.review(s,6,16,execute=p['content_hash'],authorization=oscar.TECHNICAL)
    job=ledger['jobs']['T02'];monkeypatch.setattr(oscar,'terminal',lambda *a,**k:None)
    path=Path(s['root'])/'submit_1/T02.complete.json'
    c.publish(path,'COMPLETION',dict(spec=s['content_hash']),task='T02',job={'id':job,'attempt':1},result='fit')
    oscar._successful(s,'T02',job,'fit')
    with pytest.raises(ValueError,match='execution result'):oscar._successful(s,'T02',job,'other')


@pytest.fixture
def queue(tmp_path,monkeypatch):
    monkeypatch.setattr(oscar,'_site',lambda:None);monkeypatch.setattr(oscar,'validate',lambda *a,**k:None)
    monkeypatch.setattr(oscar.site,'BASE',tmp_path);monkeypatch.setattr(oscar.site,'SCRATCH',tmp_path)
    monkeypatch.setattr(oscar.shutil,'disk_usage',lambda _:SimpleNamespace(free=1000*2**30))
    spec=c.record('SPEC',{},root=str(tmp_path/'root'),mode='mini',sources=2,source={'project':str(tmp_path/'source')})
    calls=[]
    def run(args):calls.append(args);return 'estimate' if '--test-only' in args else str(3000+len(calls))
    monkeypatch.setattr(oscar.site,'_run',run)
    return spec,calls


def test_exact_mini_dag_gpu_roles_tokens_and_no_old_jobs_touched(queue):
    s,calls=queue;graph=oscar.dependencies(s)
    assert tuple(graph)==('prepare_00','prepare_01','seal','capacity','T02_stop','T02','report')
    assert graph['T02']==['T02_stop'] and graph['report']==['T02']
    for task,cmd in oscar.commands(s).items():
        gpu=task in ('capacity','T02_stop','T02')
        assert ('--gres=gpu:l40s:1' in cmd)==gpu
        if gpu:assert '--exclude=gpu3003,gpu3105' in cmd
    p=oscar.review(s,6,16)
    with pytest.raises(PermissionError):oscar.review(s,6,16,execute=p['content_hash'],authorization=oscar.AUTHORIZE)
    ledger=oscar.review(s,6,16,execute=p['content_hash'],authorization=oscar.TECHNICAL)
    assert set(ledger['jobs'])==set(graph)
    for task,job in ledger['jobs'].items():oscar.accepted(s,task,1,job)
    assert not any(cmd[0] in ('scancel','scontrol') for cmd in calls)
    assert not any('116940' in x for cmd in calls for x in cmd)
    with pytest.raises(FileExistsError):oscar.review(s,6,16)
    full=dict(s,mode='full',qualification=dict(resources=dict(fit_hours={'T02':6})))
    assert tuple(oscar.dependencies(full))==('prepare_00','prepare_01','seal','T02','report')
    assert '--time=6:00:00' in oscar.commands(full)['T02']


def test_benchmark_first_source_passes_before_other_probes_are_released(queue):
    spec,calls=queue
    fields={k:v for k,v in spec.items() if k not in ('content_hash','contract','schema_version','parents')}
    s=c.record('SPEC',{},**dict(fields,mode='benchmark'))
    assert oscar.dependencies(s)=={'prepare_00':[],'prepare_01':['prepare_00'],
        'benchmark_report':['prepare_00','prepare_01']}
    p=oscar.review(s,6,12)
    ledger=oscar.review(s,6,12,execute=p['content_hash'],authorization=oscar.TECHNICAL)
    command=c.read(Path(s['root'])/'submit_1/prepare_01.request.json','REQUEST')['command']
    assert '--dependency=afterok:'+ledger['jobs']['prepare_00'] in command
    assert '--kill-on-invalid-dep=yes' in command
    assert all('--partition=batch' in cmd for cmd in calls)
    assert not any(cmd[0] in ('scancel','scontrol') for cmd in calls)


def test_worker_bad_gpu_stops_before_parent_or_data_reads(queue,monkeypatch):
    s,calls=queue;root=Path(s['root']);c.write_immutable_json(root/'campaign_spec.json',s)
    monkeypatch.setenv('SLURM_JOB_NAME','r2hgraph_T02');monkeypatch.setenv('SLURM_JOB_NODELIST','gpu3003')
    with pytest.raises(PermissionError):oscar.worker(root,'T02',1)


def test_full_requires_new_genuine_qualification_not_offline_teacher_evidence(monkeypatch):
    with pytest.raises(FileNotFoundError):qualification.qualify('absent-benchmark','absent-mini',{}, {}, {})
    assert oscar.AUTHORIZE=='AUTHORIZE_RUN2_HLT_GRAPH_FULL_V1'
    assert c.PREFIX!='RUN2_T02_' and c.recipe('full')['epochs']==20


def test_dense_cpu_probe_includes_highest_hlt_multiplicity_not_offline_peak(monkeypatch):
    ref=dict(sha256='a'*64,rows=10000);ordinary=np.arange(10,9990,dtype=np.int64)
    monkeypatch.setattr(data,'selection',lambda *a:({'files':[ref]},{ref['sha256']:{'train':ordinary,'validation':np.array([],np.int64)}}))
    counts=np.zeros(10000,np.int64);counts[7777]=500
    monkeypatch.setattr(data.old,'membership_arrays',lambda *a:{'hlt_jet_nparticles':counts})
    from hlt_classification.run2_campaign import oscar as base_site
    monkeypatch.setattr(base_site,'_population',lambda _:{'shards':[]})
    tasks=data.tasks({}, {'foundation':'frozen'},0,benchmark=True)
    assert any(t[4]<=7777<t[5] for t in tasks)
    assert all(set(t[6])=={'train','validation'} for t in tasks)


@pytest.fixture
def qualified(tmp_path,monkeypatch):
    monkeypatch.setattr(oscar.site,'BASE',tmp_path);monkeypatch.setattr(oscar.site,'SCRATCH',tmp_path)
    src={'commit':'a'*40,'project':str(tmp_path/'source')};env={'runtime':'same'};parents={'content_hash':'parents'}
    specs={}
    for mode in ('benchmark','mini'):
        root,cache=oscar.roots(src['commit'],mode,'r1')
        s=c.publish(root/'campaign_spec.json','SPEC',{},root=str(root),cache=str(cache),mode=mode,run='r1',source=src,
            environment=env,parent_evidence=parents,recipe=c.recipe(mode),policy=c.policy(),sources=1,final_test_accessed=False)
        specs[mode]=s
    bs,ms=specs['benchmark'],specs['mini'];br,mr=Path(bs['root']),Path(ms['root'])
    source=c.publish(Path(bs['cache'])/'benchmark_sources/0.json','TREE_SOURCE',{},job={'id':'source'},benchmark=True)
    c.publish(br/'benchmark.json','BENCHMARK',{'spec':bs['content_hash']},job={'id':'benchmark'},workers=8,
        final_test_accessed=False,sources=[{'source':0,'benchmark':source['content_hash'],'scheduled_seconds':1000}])
    cache=c.record('TREE_CACHE',{},job={'id':'seal'})
    fit=dict(content_hash='fit',job={'id':'fit'},restored_epoch=1,device={'type':'cuda','name':'NVIDIA L40S'},
        gpu_reserved_bytes=2**30,train_seconds=4.,validation_seconds=2.,checkpoint_seconds=.2,replay_seconds=2.,epoch_checkpoint_bytes=1024**2)
    monkeypatch.setattr(data,'cache',lambda _:cache);monkeypatch.setattr(training,'completed',lambda *a:fit)
    c.publish(mr/'T02/epoch_01.json','EPOCH',{},job={'id':'stop'})
    c.publish(mr/'capacity.json','CAPACITY',{'spec':ms['content_hash']},job={'id':'capacity'},batch=128,caps=[90,60],
        tree_internal_nodes=149,synthetic=True,device='NVIDIA L40S',results={'T02':{'gpu_reserved_bytes':2**30}})
    report=c.publish(mr/'results.json','SWEEP_RESULT',dict(spec=ms['content_hash'],trees=cache['content_hash'],fit=fit['content_hash']),
        fits={'T02':fit['content_hash']},seconds=1.,readouts={m:dict(rows=[dict(alpha=a,status='unranked') for a in c.policy()['alpha_grid']],
        alpha_shared_across_classes=True) for m in ('raw','ema')})
    c.publish(mr/'miniature.json','MINIATURE',dict(spec=ms['content_hash'],results=report['content_hash']),
        job={'id':'report'},fits=report['fits'],final_test_accessed=False)
    seen=[];monkeypatch.setattr(oscar,'_successful',lambda *a:seen.append(a))
    return br,mr,src,env,parents,fit,seen


def test_qualification_requires_real_restart_gpu_and_exact_101_grid_without_quality_gate(qualified):
    br,mr,src,env,parents,fit,seen=qualified
    q=qualification.qualify(br,mr,src,env,parents)
    assert q['quality_gate'] is False and q['resources']['fit_hours']['T02']<=96
    assert {a[1] for a in seen}=={'prepare_00','benchmark_report','seal','T02','T02_stop','report','capacity'}
    assert all(len(a)==4 for a in seen if a[1]!='T02_stop')
    fit['restored_epoch']=0
    with pytest.raises(ValueError,match='restart'):qualification.qualify(br,mr,src,env,parents)
    fit['restored_epoch']=1;fit['device']['type']='cpu'
    with pytest.raises(ValueError,match='L40S'):qualification.qualify(br,mr,src,env,parents)
    fit['device']['type']='cuda';fit['train_seconds']=1e9
    with pytest.raises(ValueError,match='projection'):qualification.qualify(br,mr,src,env,parents)
