"""Paired gradients, donor equivalence, scheduler order and locked synthetic test."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import uproot

from test_luka_attention import cache
from test_luka_embedding_aux import tiny
from test_luka_fullstat import fullstat
from test_luka_fullstat_seed_repeats import spec_fixture
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, deterministic_npz_bytes, with_content_hash, write_immutable_json)
from hlt_classification.jetclass2_delphes.model import DelphesParticleTransformer
from hlt_classification.jetclass2_delphes.runner import train_kernel, predict
from hlt_classification.luka_fullstat import data
from hlt_classification.luka_fullstat_seed_repeats import contracts as repeats
from hlt_classification.luka_fullstat_offline_kd import (
    contracts as c, evaluation as ev, registration, reporting, submission, training, worker)


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def example(tmp_path):
    p = spec_fixture(tmp_path)
    p.update(root=str(tmp_path/c.PARENT_NAME),runtime='/runtime',environment={},
             cudnn_v8_disabled='unset',foundation={},raw_source_binding={})
    p = with_content_hash(p)
    return c.artifact('SPEC',parents=dict(repeats=p['content_hash']),parent=p,
        nodes={k:c.node(k) for k in c.FITS},counts=c.COUNTS,recipe=c.recipe(),root=str(tmp_path.resolve()),
        source=dict(project='/project',commit='a'*40),source_commit='a'*40,authorization=c.AUTHORIZE,
        home_gib=4,environment={},runtime='/runtime',cudnn_v8_disabled='unset',prepared_hash=p['prepared_hash'],
        inputs=dict(manifest=dict(sha256='b'*64)))


def arrays(tr):
    return dict(identities=tr.identities,labels=tr.labels,
                probabilities=np.random.default_rng(2).dirichlet(np.ones(11),size=len(tr)).astype(np.float32))


def small(tmp_path):
    s = example(tmp_path)
    tr = cache('train','D000',132)
    val = cache('validation','D000',44)
    s.update(counts=dict(train=len(tr),validation=len(val)),prepared_hash=tr.foundation_sha256)
    return with_content_hash(s), tr,val,arrays(tr)


def test_exact_pairs_and_protocol(tmp_path):
    spec = c.check_spec(example(tmp_path))
    assert c.TASKS == ('preflight','aux_1101','aux_1102','main_1101','main_1102','test')
    assert spec['counts']['final_test'] == 1500000
    for t in c.FITS:
        assert c.node(t)['teacher']=='OFFLINE' and c.node(t)['coordinate']=='D000'
    for field,value in [('teacher','U000'),('kd_head','main'),('sampler_seed',1)]:
        bad = deepcopy(spec)
        bad['nodes']['aux_1101'][field] = value
        with pytest.raises(ValueError):
            c.check_spec(with_content_hash(bad))
    bad = deepcopy(spec)
    bad['recipe']['test_protocol']['models'].pop()
    with pytest.raises(ValueError):
        c.check_spec(with_content_hash(bad))


def test_paired_native_rng_and_init():
    for seed in repeats.SEEDS:
        a = training.Student(f'aux_{seed}')
        state = torch.get_rng_state()
        b = training.Student(f'main_{seed}')
        assert torch.equal(state,torch.get_rng_state())
        assert a.aux.in_features==128 and a.aux.out_features==11 and b.aux is None
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.native_state().items())
        assert len(a.state_dict()) == len(b.state_dict())+2


@pytest.mark.parametrize('task',['aux_1101','main_1101'])
def test_route_and_native_only(task,monkeypatch):
    tiny(monkeypatch)
    tr = cache(coordinate='D000')
    raw = tr.batch(np.arange(11))
    net = training.Student(task)
    q = arrays(tr)['probabilities'][:11]
    total,ce,kd = training.losses(net,raw,q,'cpu')
    assert torch.equal(total,.25*ce+.75*kd)
    w = net.mod.fc[0].weight
    g,k = torch.autograd.grad(kd,(w,net.mod.cls_token),allow_unused=True,retain_graph=True)
    assert k.abs().sum()>0
    if task.startswith('aux'):
        assert g is None
        assert torch.autograd.grad(kd,net.aux.weight,retain_graph=True)[0].abs().sum()>0
        assert torch.autograd.grad(ce,net.aux.weight,retain_graph=True,allow_unused=True)[0] is None
        torch.testing.assert_close(torch.autograd.grad(total,w,retain_graph=True)[0],
                                   .25*torch.autograd.grad(ce,w)[0])
    else:
        assert g.abs().sum()>0
    native = DelphesParticleTransformer()
    native.load_state_dict(net.native_state(),strict=True)
    if net.aux is not None:
        net.aux.weight.data.fill_(float('nan'))
    np.testing.assert_array_equal(predict(net,tr,device='cpu'),predict(native,tr,device='cpu'))


@pytest.mark.parametrize('task',['aux_1102','main_1102'])
def test_twenty_epochs_selection_and_direct_kernel_equivalence(task,tmp_path,monkeypatch):
    tiny(monkeypatch)
    s,tr,v,target = small(tmp_path)
    r,state = training.fit(s,task,tr,v,target,'cpu')
    training.validate_report(s,task,r)
    assert len(r['validation_history'])==20 and set(state)==set(DelphesParticleTransformer().state_dict())
    bad = deepcopy(r)
    bad['selected_pass'] = r['selected_pass']%20+1
    with pytest.raises(ValueError,match='selection'):
        training.validate_report(s,task,with_content_hash(bad))
    if task.startswith('main'):
        torch.manual_seed(c.node(task)['initialization_seed'])
        native = DelphesParticleTransformer()
        old,weights = train_kernel(native,tr,v,node=c.node(task),device='cpu',
            teacher_probabilities=target['probabilities'],teacher_identities=target['identities'],
            training_recipe=c.recipe()['base'])
        assert old['selected_pass']==r['selected_pass'] and old['validation']==r['validation']
        assert all(torch.equal(weights[k],w) for k,w in state.items())


def test_forbidden_inputs(tmp_path):
    s,tr,v,target = small(tmp_path)
    with pytest.raises(PermissionError):
        registration.targets(s,v)
    with pytest.raises(PermissionError):
        training.fit(s,'main_1101',v,tr,target,'cpu')
    for key in ('identities','labels'):
        bad = dict(target,**{key:target[key][::-1]})
        with pytest.raises(ValueError,match='join'):
            training.fit(s,'main_1101',tr,v,bad,'cpu')
    target['probabilities'][0,0] = np.nan
    with pytest.raises(ValueError):
        training.fit(s,'aux_1101',tr,v,target,'cpu')


def scheduler(monkeypatch, fail=None):
    calls = []
    def run(cmd,**kwargs):
        if cmd[0]=='scontrol':
            return SimpleNamespace(stdout='ClusterName = slurmctld')
        calls.append(cmd)
        return SimpleNamespace(stdout=str(800+len(calls)),stderr='',returncode=int(len(calls)==fail))
    monkeypatch.setattr(submission.subprocess,'run',run)
    monkeypatch.setattr(registration,'check_inputs',lambda *a,**kw:None)
    return calls


@pytest.mark.parametrize('fail',[None,6,7,12,14])
def test_authorized_serial_dag(tmp_path,monkeypatch,fail):
    s = example(tmp_path)
    write_immutable_json(tmp_path/'campaign_spec.json',s)
    calls = scheduler(monkeypatch,fail)
    with pytest.raises(PermissionError):
        submission.submit(tmp_path,authorization='train_only')
    assert not calls
    def accounting(task,job):
        assert task=='preflight' and job=='807' and len(calls) in (7,14)
        (tmp_path/'preflight').mkdir(exist_ok=True)
        receipt = c.artifact('TASK',parents=dict(spec=s['content_hash']),task_id=task,job_id=job)
        write_immutable_json(tmp_path/'preflight/task_receipt.json',receipt)
        return 'COMPLETED','0:0'
    monkeypatch.setattr(submission,'accounting',accounting)
    monkeypatch.setattr(worker,'completed',lambda spec,task:submission.accepted(spec,task,'807'))
    if fail is not None:
        with pytest.raises(RuntimeError):
            submission.launch(tmp_path,authorization=c.AUTHORIZE)
        assert len(calls)==fail
        if fail in (7,14):
            with pytest.raises(ValueError,match='Ambiguous'):
                submission.submit(tmp_path,authorization=c.AUTHORIZE,resume=True)
        return
    jobs = submission.launch(tmp_path,authorization=c.AUTHORIZE)['jobs']
    assert all('--test-only' in cmd for cmd in calls[:6]+calls[7:12])
    assert '--time=04:00:00' in calls[6]
    assert [cmd[-1] for cmd in calls if '--test-only' not in cmd]==list(c.TASKS)
    for i,cmd in enumerate(calls[12:]):
        task = c.TASKS[i+1]
        submission.accepted(s,task,jobs[task])
        assert '--gres=gpu:l40s:1' in cmd
        assert [x for x in cmd if x.startswith('--dependency')] == (
            [] if not i else ['--dependency=afterok:'+jobs[c.TASKS[i]]])
    assert '--mem=64000M' in calls[-1]
    with pytest.raises(ValueError):
        submission.accepted(s,'test',jobs['main_1102'])


@pytest.mark.parametrize('task,minutes,mem',[
    ('preflight','04:00:00','192000'),('aux_1101','2-00:00:00','192000'),('test','2-00:00:00','64000')])
def test_oscar_execution_checks_job_and_resources(tmp_path,monkeypatch,task,minutes,mem):
    from hlt_classification.jetclass2_delphes import model
    s = example(tmp_path)
    s['runtime'] = submission.sys.prefix
    env = dict(SLURM_JOB_ID='807',SLURM_CLUSTER_NAME='slurmctld',SLURM_CPUS_PER_TASK='6',
               SLURM_MEM_PER_NODE=mem,PYTHONNOUSERSITE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    for name,value in env.items():
        monkeypatch.setenv(name,value)
    monkeypatch.delenv('TORCH_CUDNN_V8_API_DISABLED',raising=False)
    monkeypatch.setattr(submission,'accepted',lambda *a:[dict(job_id='807')])
    output = SimpleNamespace(stdout=f'JobId=807 JobName=lukafskd_{task} Account=default Partition=gpu '
        f'QOS=norm-gpu NumNodes=1 NumTasks=1 NumCPUs=6 TimeLimit={minutes}')
    monkeypatch.setattr(submission.subprocess,'run',lambda *a,**k:output)
    monkeypatch.setattr(model,'installed_environment',lambda:s['environment'])
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'is_bf16_supported',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda i:'NVIDIA L40S')
    assert submission.execution(s,task)=='807'
    output.stdout = output.stdout.replace('JobId=807','JobId=808')
    with pytest.raises(PermissionError):
        submission.execution(s,task)


@pytest.mark.parametrize('state',[('FAILED','1:0'),('COMPLETED','0:0')])
def test_failed_or_missing_probe_blocks_submission(tmp_path,monkeypatch,state):
    s = example(tmp_path)
    write_immutable_json(tmp_path/'campaign_spec.json',s)
    calls = scheduler(monkeypatch)
    monkeypatch.setattr(submission,'accounting',lambda *a:state)
    with pytest.raises(RuntimeError,match='Preflight'):
        submission.launch(tmp_path,authorization=c.AUTHORIZE)
    assert [cmd[-1] for cmd in calls if '--test-only' not in cmd]==['preflight']


def test_read_before_locks_forbidden(tmp_path,monkeypatch):
    monkeypatch.setattr(uproot,'open',lambda *a,**kw:pytest.fail('unauthorized particle read'))
    for role in (0,2,3):
        with pytest.raises(PermissionError):
            list(ev.decode_entries('absent',{}, {},[0],{},role=role))
    with pytest.raises(PermissionError):
        list(ev.decode_entries('absent',{}, {'roles':np.array([2])},[0],{},role=1))
    s = example(tmp_path)
    with pytest.raises((KeyError,FileNotFoundError)):
        ev.locks(s,create=True)
    assert not (tmp_path/'test/finalist_lock.json').exists()


def test_censoring_and_negative_recovery():
    y = np.arange(22)%11
    good = np.eye(11)[y]
    high = reporting.metrics(y,good,14)
    assert all(r['rejection'] is None for r in high['R50'].values())
    low = reporting.metrics(y,np.ones_like(good)/11,14)
    assert low['R50']['X_bb']['qcd_passing']==2
    rows = reporting.compare(dict(M0HLT=low,OFFLINE=high,aux_1101=deepcopy(low)))
    assert rows['aux_1101']['R50']['X_bb']['recovery_pct'] is None
    assert 'censored' in reporting.render(rows,'TEST')
    assert reporting.recovery(.5,.6,.7)==pytest.approx(-100)


@pytest.mark.parametrize('task',['aux_1101','main_1101'])
def test_real_startup_probes(tmp_path,monkeypatch,task):
    tiny(monkeypatch)
    from hlt_classification.jetclass2_delphes import acceptance, model
    monkeypatch.setattr(acceptance,'model_config',model.model_config)
    s,tr,v,t = small(tmp_path)
    net = DelphesParticleTransformer()
    worker.save_state(tmp_path/'m.pt',net.state_dict())
    p = predict(net,v,device='cpu',batch_size=128)
    atomic_publish_bytes(tmp_path/'p.npz',deterministic_npz_bytes(dict(
        identities=v.identities,labels=v.labels,probabilities=p)))
    s['parent']['references'] = dict(M0HLT=dict(refs=dict(
        checkpoint=file_ref(tmp_path/'m.pt'),predictions=file_ref(tmp_path/'p.npz')),batch_size=128))
    monkeypatch.setattr(worker,'memory_snapshot',lambda _:dict(peak_rss_bytes=1,gpu_peak_bytes=0))
    proof = worker.startup(s,task,tr,v,t,'cpu',worker.time.monotonic(),tmp_path)
    worker.verify_probe(s,task,proof)
    with pytest.raises(ValueError):
        worker.verify_probe(s,task,with_content_hash(dict(proof,measured_updates=0)))
    assert len(proof['miniature']['validation_history'])==2
    assert proof['probe_discarded'] and not proof['miniature']['scientific_fit']


def test_real_root_four_fits_through_locked_test(fullstat,tmp_path,monkeypatch):
    """Real ROOT, native HLT cache, registered KD bank, CPU training and six-model test."""
    tiny(monkeypatch)
    raw,froot,foundation = fullstat
    _,members = data.load(froot)
    counts = foundation['counts']
    monkeypatch.setattr(c,'COUNTS',counts)
    spec = example(tmp_path)
    parent = spec['parent']
    parent.update(raw_container=str(raw),counts=counts,references={})
    config = ev.conventions(foundation['content_hash'])
    rows = []
    for r,m in zip(foundation['files'],members):
        ids = np.flatnonzero(m['roles']==1)
        if len(ids):
            rows.extend(ev.decode_entries(data.authenticate_source(raw,r),r,m,ids,config,role=1))
    nets = {n:DelphesParticleTransformer().eval() for n in c.MODELS}
    batch = dict.fromkeys(c.MODELS,128)
    saved = ev.predict(nets,rows,batch,'cpu')
    altered = deepcopy(rows)
    for row in altered:
        row['offline'].features[:] *= 10
        row['label'] = 0
        row['pt'] = 1.
    other = ev.predict(nets,altered,batch,'cpu')
    for name in (*c.FITS,'M0HLT'):
        np.testing.assert_array_equal(saved[name],other[name])
    for name in c.ANCHORS:
        model = tmp_path/(name+'.pt')
        preds = tmp_path/(name+'.npz')
        worker.save_state(model,nets[name].state_dict())
        atomic_publish_bytes(preds,deterministic_npz_bytes(dict(
            probabilities=saved[name],labels=saved['labels'],identities=saved['identities'])))
        parent['references'][name] = dict(refs=dict(checkpoint=file_ref(model),
            predictions=file_ref(preds),report=file_ref(preds)),epoch=14,batch_size=128)
    worker.cache.prepare(parent,foundation,members,workers=1)
    tr,val,_ = worker.cache.load(parent,foundation,members)
    folder = Path(parent['work_root'])/'banks/kd/OFFLINE'
    payload = folder/'probabilities.npz'
    atomic_publish_bytes(payload,deterministic_npz_bytes(arrays(tr)))
    refs = parent['references']['OFFLINE']['refs']
    kd = registration.kd_banks.inherited_kd
    manifest = kd.artifact('KD_BANK',parents=kd.parents(parent['prepared_hash'],refs,'OFFLINE'),
        role='train',coordinate='OFFLINE',teacher='OFFLINE',rows=len(tr),temperature=2.,class_count=11,
        checkpoint=refs['checkpoint'],report=refs['report'],payload=file_ref(payload,root=folder))
    write_immutable_json(folder/'manifest.json',manifest)
    parent['banks'] = {'kd/OFFLINE':dict(manifest=file_ref(folder/'manifest.json'),
                                       manifest_hash=manifest['content_hash'],refs=refs)}
    files = [Path(parent['work_root'])/'hlt_cache/manifest.json',folder/'manifest.json',payload]
    receipt = repeats.artifact('TASK',parents=dict(spec=parent['content_hash']),task_id='prepare',
                               job_id='42',outputs=[file_ref(p) for p in files])
    write_immutable_json(Path(parent['root'])/'prepare/task_receipt.json',receipt)
    monkeypatch.setattr(registration.prior_jobs,'accepted',lambda *a:True)
    spec['inputs'] = registration.input_refs(parent,foundation)
    spec = with_content_hash(spec)
    assert registration.targets(spec,tr)['probabilities'].shape==(len(tr),11)
    bad = deepcopy(parent)
    bad['banks']['kd/OFFLINE']['refs'] = dict(bad['references']['M0HLT']['refs'])
    with pytest.raises(ValueError,match='teacher'):
        registration.input_refs(bad,foundation)
    monkeypatch.setattr(registration,'check_inputs',lambda *a,**kw:(foundation,members))
    monkeypatch.setattr(submission,'accepted',lambda *a:True)
    monkeypatch.setattr(submission,'execution',lambda *a:'73')
    monkeypatch.setattr(worker,'memory_snapshot',lambda _:dict(peak_rss_bytes=1,gpu_peak_bytes=0))
    monkeypatch.setattr(ev,'memory_snapshot',worker.memory_snapshot)
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda _:SimpleNamespace(total_memory=100,major=8,minor=9))
    def probe(spec,task,*args):
        mini = c.artifact('MINIATURE',parents=dict(spec=spec['content_hash'],teacher=spec['inputs']['manifest']['sha256']),
            scientific_fit=False,node=spec['nodes'][task],validation_history=[dict(pass_number=n) for n in (1,2)])
        proof = c.artifact('STARTUP',parents=dict(spec=spec['content_hash']),task_id=task,
            probe_discarded=True,conservative_minutes=40,miniature=mini,historical_replay=True,
            train_step=.1,validation_step=.05,measured_updates=64,installed_parity=dict(passed=True))
        write_immutable_json(args[-1]/'startup_measurements.json',proof)
        return proof
    monkeypatch.setattr(worker,'startup',probe)
    for task in ('preflight',*c.FITS):
        worker.train(spec,task,'73','cpu',worker.time.monotonic())
    result = ev.evaluate(spec,'73','cpu')
    assert result==ev.published(spec)
    assert result['rows']==counts['final_test'] and set(result['results'])==set(c.MODELS)
    assert set(reporting.validation(spec))==set(c.MODELS)
    f,x = ev.locks(spec)
    proof = c.read(tmp_path/'test/acceptance/73.json','ACCEPTANCE')
    with pytest.raises(PermissionError):
        ev.require_access(f,x,with_content_hash(dict(proof,passed=False)))
    with pytest.raises(PermissionError):
        ev.require_access(f,x,with_content_hash(dict(proof,errors=dict(proof['errors'],OFFLINE=.5))))
    with pytest.raises(PermissionError):
        ev.require_access(f,with_content_hash(dict(x,authorization='changed')),proof)
    with pytest.raises(PermissionError):
        list(ev.decode_entries('never',{},dict(roles=np.array([1])),[0],{},role=2,permission=(f,x,proof)))
    key,fi,entries = next(ev.expected_shards(foundation,members))
    (tmp_path/'test/predictions'/key/'predictions.npz').write_bytes(b'broken')
    with pytest.raises(ValueError):
        ev.check_shard(spec,f,x,key,foundation['files'][fi],members[fi],entries)
    with pytest.raises(ValueError):
        ev.published(spec)
    (tmp_path/'aux_1101/runs/73/selected.pt').write_bytes(b'broken')
    with pytest.raises(ValueError):
        ev.published(spec)
