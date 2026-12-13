"""Paired gradients, donor equivalence, scheduler order and locked synthetic test."""
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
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


def test_powershell_quota_gate_without_remote_terminal():
    """Execute the real preview's quota check in a pipe, stopping before remote Git."""
    shell = shutil.which('powershell.exe') or shutil.which('pwsh')
    git_bash = Path('C:/Program Files/Git/bin/bash.exe')
    bash = str(git_bash) if git_bash.is_file() else shutil.which('bash')
    if not shell or not bash:
        pytest.skip('PowerShell and Bash are required to exercise the Windows launcher')
    launcher = Path(__file__).resolve().parents[1]/'scripts/queue_luka_fullstat_offline_kd.ps1'
    preview = subprocess.run(
        [shell,'-NonInteractive','-NoProfile','-ExecutionPolicy','RemoteSigned','-File',str(launcher),
         '-Mode','Preview','-Commit','a'*40],check=True,capture_output=True,text=True).stdout
    script = preview[preview.index('set -euo pipefail'):]
    assert '/dev/tty' not in script and c.AUTHORIZE in script
    gate = script[:script.index('REPO=')]
    scratch = 'rlyang /oscar/scratch 198.81 38.83 512 10240'
    home = 'rlyang /oscar/home 73.37 73.37 100 125 352527 2000000 3000000 OK None'
    for row,expected in [(home,26),(home.replace('73.37','96.00'),4),
                         (home.replace('73.37','96.01'),None),('',None),
                         (home.replace('73.37','N/A'),None),(home+'\n'+home,None)]:
        fake = "checkquota() { printf '%s\\n' '"+scratch+"\n"+row+"'; }\n"
        result = subprocess.run([bash,'-s'],input=fake+gate+'echo "PASSED $HOME_GIB"\n',
                                text=True,capture_output=True)
        if expected is None:
            assert result.returncode != 0 and 'PASSED' not in result.stdout
        else:
            assert result.returncode == 0, result.stderr
            assert f'HOME has {expected} whole GiB free' in result.stdout
            assert 'PASSED 4' in result.stdout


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
        direct=dict(epoch=20,teacher='U000',coordinate='D000',validation_auc=.96602829),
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
    assert c.TASKS == ('direct_test','preflight','aux_1101','aux_1102','main_1101','main_1102','test')
    assert c.HISTORICAL == ('M0HLT','OFFLINE','DIRECT_D000')
    assert spec['counts']['final_test'] == 1500000
    for t in c.FITS:
        assert c.node(t)['teacher']=='OFFLINE' and c.node(t)['coordinate']=='D000'
    for field,value in [('teacher','U000'),('kd_head','main'),('sampler_seed',1)]:
        bad = deepcopy(spec)
        bad['nodes']['aux_1101'][field] = value
        with pytest.raises(ValueError):
            c.check_spec(with_content_hash(bad))
    bad = deepcopy(spec)
    bad['recipe']['test_protocol']['test']['models'].pop()
    with pytest.raises(ValueError):
        c.check_spec(with_content_hash(bad))
    with pytest.raises(ValueError):
        c.check_spec(with_content_hash(dict(spec,direct=dict(spec['direct'],teacher='OFFLINE'))))
    with pytest.raises(ValueError):
        c.check_spec(with_content_hash(dict(spec,schema_version=1,contract=c.PREFIX+'SPEC/v1')))


@pytest.mark.parametrize('batch',[128,256])
def test_historical_direct_owner_and_payload(tmp_path,monkeypatch,batch):
    from hlt_classification.jetclass2_delphes.contracts import artifact
    from hlt_classification.luka_fullsim.regular_campaign import nodes
    from hlt_classification.luka_fullstat.recipe import learning_rate
    from hlt_classification.scouting.hcwdl_recovery import build_submission_ledger
    root = tmp_path/'luka_fullstat_recovery_9bc3cae0_r1/science'
    task = 'train_DIRECT_D000'
    d = root/task
    d.mkdir(parents=True)
    a = arrays(cache('validation','D000',44))
    metrics = registration.evaluate_probabilities(a['labels'],a['probabilities'])
    monkeypatch.setattr(c,'COUNTS',dict(c.COUNTS,validation=44))
    monkeypatch.setattr(c,'DIRECT_AUC',metrics['macro_ovr_auc'])
    owner = registration.historical.artifact('RECOVERY_SPEC',root=str(root),counts=c.COUNTS,
        prepared_sha256='c'*64,source_commit='9bc3cae082915259ad569a46eefa348ddce74ea3',
        nodes=nodes(),training_recipe=c.kernel_recipe(batch))
    write_immutable_json(root/'campaign_spec.json',owner)
    ledger = build_submission_ledger(campaign_spec_sha256=owner['content_hash'],
        jobs={task:'100'},commands={task:['sbatch','worker.sh']},dry_run=False)
    write_immutable_json(root/'submission/submission_ledger.json',ledger)
    anchor = dict(owner=file_ref(root/'campaign_spec.json'),batch_size=batch,
                  ledger=file_ref(root/'submission/submission_ledger.json'))
    parent = dict(root=str(tmp_path/c.PARENT_NAME),references=dict(M0HLT=anchor),prepared_hash='c'*64)
    history = [dict(pass_number=i,learning_rate=learning_rate(i),update=100*i,
                    validation=metrics if i==20 else dict(metrics,macro_ovr_auc=c.DIRECT_AUC-.01))
               for i in range(1,21)]
    node, = [n for n in owner['nodes'] if n['node_id']==c.DIRECT]
    report = artifact('KERNEL_TRAINING_REPORT',node=node,recipe_sha256=owner['training_recipe']['content_hash'],
        foundation_sha256='c'*64,scientific_fit=True,acceptance_only=False,final_test_accessed=False,
        selected_weights_restored=True,passes=20,validation_history=history,validation=metrics,selected_pass=20)
    write_immutable_json(d/'training_report.json',report)
    atomic_publish_bytes(d/'validation_predictions.npz',deterministic_npz_bytes(a))
    (d/'selected.pt').write_bytes(b'checkpoint bytes')
    receipt = registration.historical.artifact('TASK',parents=dict(spec=owner['content_hash']),
        task_id=task,source_commit=owner['source_commit'],job_id='100',final_test_accessed=False,
        result=dict(report_sha256=report['content_hash']),dependencies={'reduce_U000':'d'*64},
        outputs=[file_ref(d/name,root=root) for name in ('selected.pt','training_report.json','validation_predictions.npz')])
    write_immutable_json(d/'receipt.json',receipt)
    ref = registration.direct_reference(parent,a['identities'],a['labels'])
    assert (ref['batch_size'],ref['epoch'],ref['job_id'],ref['teacher']) == (batch,20,'100','U000')
    with pytest.raises(ValueError,match='validation differs'):
        registration.direct_reference(parent,a['identities'][::-1],a['labels'])
    (d/'selected.pt').write_bytes(b'wrong weights')
    with pytest.raises(ValueError,match='payload differs'):
        registration.direct_reference(parent,a['identities'],a['labels'])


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


@pytest.mark.parametrize('fail',[None,7,8,14,15,20,22])
def test_authorized_serial_dag(tmp_path,monkeypatch,fail):
    s = example(tmp_path)
    write_immutable_json(tmp_path/'campaign_spec.json',s)
    calls = scheduler(monkeypatch,fail)
    with pytest.raises(PermissionError):
        submission.submit(tmp_path,authorization='train_only')
    assert not calls
    ids = {'direct_test':'808','preflight':'815'}
    def accounting(task,job):
        assert ids[task]==job
        (tmp_path/task).mkdir(exist_ok=True)
        kind = 'TEST_REPORT' if task=='direct_test' else 'TASK'
        receipt = c.artifact(kind,parents=dict(spec=s['content_hash']),task_id=task,job_id=job)
        write_immutable_json(tmp_path/task/'task_receipt.json',receipt)
        return 'COMPLETED','0:0'
    monkeypatch.setattr(submission,'accounting',accounting)
    monkeypatch.setattr(worker,'completed',lambda spec,task:submission.accepted(spec,task,ids[task]))
    if fail is not None:
        with pytest.raises(RuntimeError):
            submission.launch(tmp_path,authorization=c.AUTHORIZE)
        assert len(calls)==fail
        if fail in (8,15,22):
            with pytest.raises(ValueError,match='Ambiguous'):
                submission.submit(tmp_path,authorization=c.AUTHORIZE,resume=True)
        return
    jobs = submission.launch(tmp_path,authorization=c.AUTHORIZE)['jobs']
    assert all('--test-only' in cmd for cmd in calls[:7]+calls[8:14]+calls[15:20])
    assert '--mem=64000M' in calls[7] and '--time=04:00:00' in calls[14]
    assert [cmd[-1] for cmd in calls if '--test-only' not in cmd]==list(c.TASKS)
    for i,cmd in enumerate(calls[20:]):
        task = c.TASKS[i+2]
        submission.accepted(s,task,jobs[task])
        assert '--gres=gpu:l40s:1' in cmd
        assert [x for x in cmd if x.startswith('--dependency')] == (
            [] if not i else ['--dependency=afterok:'+jobs[c.TASKS[i+1]]])
    assert '--mem=64000M' in calls[-1]
    with pytest.raises(ValueError):
        submission.accepted(s,'test',jobs['main_1102'])
    (tmp_path/'direct_test/task_receipt.json').write_bytes(b'changed')
    with pytest.raises(ValueError):
        submission.accepted(s,'aux_1101',jobs['aux_1101'])


@pytest.mark.parametrize('task,minutes,mem',[
    ('direct_test','2-00:00:00','64000'),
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
@pytest.mark.parametrize('gate',c.GATES)
def test_failed_or_missing_gate_blocks_submission(tmp_path,monkeypatch,state,gate):
    s = example(tmp_path)
    write_immutable_json(tmp_path/'campaign_spec.json',s)
    calls = scheduler(monkeypatch)
    def accounting(task,job):
        if task==gate:
            return state
        receipt = c.artifact('TEST_REPORT',parents=dict(spec=s['content_hash']),job_id=job)
        write_immutable_json(tmp_path/task/'task_receipt.json',receipt)
        return 'COMPLETED','0:0'
    monkeypatch.setattr(submission,'accounting',accounting)
    monkeypatch.setattr(worker,'completed',lambda spec,task:submission.accepted(spec,task,'808'))
    with pytest.raises(RuntimeError,match=gate):
        submission.launch(tmp_path,authorization=c.AUTHORIZE)
    assert [cmd[-1] for cmd in calls if '--test-only' not in cmd]==list(c.GATES[:c.GATES.index(gate)+1])


def test_read_before_locks_forbidden(tmp_path,monkeypatch):
    monkeypatch.setattr(uproot,'open',lambda *a,**kw:pytest.fail('unauthorized particle read'))
    for role in (0,2,3):
        with pytest.raises(PermissionError):
            list(ev.decode_entries('absent',{}, {},[0],{},role=role))
    with pytest.raises(PermissionError):
        list(ev.decode_entries('absent',{}, {'roles':np.array([2])},[0],{},role=1))
    s = example(tmp_path)
    for task in c.EVALUATIONS:
        with pytest.raises((KeyError,FileNotFoundError)):
            ev.locks(s,task,create=True)
        assert not (tmp_path/task/'finalist_lock.json').exists()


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
    """Real ROOT, separate locks, native HLT cache, four fits and seven-model comparison."""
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
    for name in (*c.FITS,'M0HLT',c.DIRECT):
        np.testing.assert_array_equal(saved[name],other[name])
    for name in c.HISTORICAL:
        model = tmp_path/(name+'.pt')
        preds = tmp_path/(name+'.npz')
        worker.save_state(model,nets[name].state_dict())
        atomic_publish_bytes(preds,deterministic_npz_bytes(dict(
            probabilities=saved[name],labels=saved['labels'],identities=saved['identities'])))
        parent['references'][name] = dict(refs=dict(checkpoint=file_ref(model),
            predictions=file_ref(preds),report=file_ref(preds)),epoch=14,batch_size=128)
    spec['direct'] = dict(parent['references'].pop(c.DIRECT),**spec['direct'])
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
    first = ev.evaluate(spec,'73','cpu','direct_test')
    assert first == ev.published(spec,'direct_test')
    assert set(first['results']) == set(c.HISTORICAL)
    assert set(reporting.validation(spec)) == set(c.HISTORICAL)
    for task in ('preflight',*c.FITS):
        worker.train(spec,task,'73','cpu',worker.time.monotonic())
    result = ev.evaluate(spec,'73','cpu','test')
    assert result==ev.published(spec,'test')
    assert all(result['results'][n]==first['results'][n] for n in c.HISTORICAL)
    assert result['rows']==counts['final_test'] and set(result['results'])==set(c.MODELS)
    assert set(reporting.validation(spec))==set(c.MODELS)
    f,x = ev.locks(spec,'test')
    assert set(f['models']) == set(c.FITS)
    proof = c.read(tmp_path/'test/acceptance/73.json','ACCEPTANCE')
    with pytest.raises(PermissionError):
        ev.require_access(f,x,with_content_hash(dict(proof,passed=False)))
    with pytest.raises(PermissionError):
        ev.require_access(f,x,with_content_hash(dict(proof,errors=dict(proof['errors'],aux_1101=.5))))
    with pytest.raises(PermissionError):
        ev.require_access(f,with_content_hash(dict(x,authorization='changed')),proof)
    with pytest.raises(PermissionError):
        list(ev.decode_entries('never',{},dict(roles=np.array([1])),[0],{},role=2,permission=(f,x,proof)))
    key,fi,entries = next(ev.expected_shards(foundation,members))
    previous = tmp_path/'direct_test/predictions'/key/'predictions.npz'
    original = previous.read_bytes()
    previous.write_bytes(b'broken')
    with pytest.raises(ValueError):
        ev.published(spec,'test')
    previous.write_bytes(original)
    (tmp_path/'test/predictions'/key/'predictions.npz').write_bytes(b'broken')
    with pytest.raises(ValueError):
        ev.check_shard(spec,f,x,key,foundation['files'][fi],members[fi],entries)
    with pytest.raises(ValueError):
        ev.published(spec,'test')
    (tmp_path/'aux_1101/runs/73/selected.pt').write_bytes(b'broken')
    with pytest.raises(ValueError):
        ev.published(spec,'test')
