"""Offline tests of the exact scheduler argument vectors, scopes and failure protocols."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import hashlib
import sys
import subprocess

import numpy as np
import pytest
import torch

from test_run3_hydra_cycle import tiny, CPU
from hlt_classification.run3_hydra import (registry as reg, campaign as cp, cli, contracts as c, scheduler as s,
    resources as r, stage, restart, workflow, training, qualification, native, site, banks)


def local(root,tech=False,mode='operator'):
    limits = r.quota(36*r.GIB,100000,3,2880,196608,'cpu')
    return cp.bind(root,cp.TECH if tech else cp.SCIENCE,dict(project='/tmp/code',commit='1'*40),
                   {},'/tmp/bundle',SimpleNamespace(fingerprints={}),limits,mode,r.technical(limits),{})


def test_design_lock():
    filename = 'RUN3_SCOUTING_OFFLINE_SUPERVISION_HYDRA_IMPLEMENTATION_PLAN.md'
    plan = (Path(__file__).resolve().parents[1]/'docs/plans'/filename).read_text(encoding='utf8')
    values = json.loads(plan.split('```json\n',1)[1].split('```',1)[0],object_pairs_hook=reg.unique)
    assert reg.compile_registry(values)==reg.FITS
    ids = set()
    for key,fit in reg.FITS.items():
        assert set(fit.parents)<=ids
        ids.add(key)
        if fit.student:
            assert fit.parents[:3]==reg.CORE
            total = sum(w for k,w in fit.terms)
            expected = dict(R00=0,C03=2,M01=20,M03=22,M06=20,M08=30,M13=20,M15=22)
            if key.startswith(('R06','R07','R08')):
                assert float(total)=={'':2,'W0p5':.5,'W05':5,'W10':10,'W30':30}[key.partition('_')[2]]
            else:
                assert total==expected.get(key,10)
    assert len(ids)==60 and len(reg.SLOTS)==15 and len(r.PROFILES)==48
    assert len(cp.tasks(cp.TECH))==110
    for field in ('producers','students'):
        data = reg.design()
        data[field] = dict(reversed(list(data[field].items())))
        with pytest.raises(ValueError):
            reg.compile_registry(data)
    obj = reg.design()
    obj['students']['R01'][1]['sv_summary']='1'
    with pytest.raises(ValueError):
        reg.compile_registry(obj)


def test_preview_is_scoped_no_submission(tmp_path,monkeypatch):
    monkeypatch.setattr(subprocess,'run',lambda *args,**kw:pytest.fail('unexpected submission'))
    p = cli.preview()['plan']['data']
    assert len(p['commands'])==61
    for key,cmd in p['commands'].items():
        assert ('--gres='+r.GPU in cmd)==(key!='report')
        assert '--ntasks=1' in cmd and '--export=NONE' in cmd and '--cpus-per-task=8' in cmd
        assert cmd[-2:]==[key,'1']
        assert all('\\' not in arg for arg in cmd)
    spec = local(tmp_path)
    with pytest.raises(ValueError):
        s.advance(spec,approval='bad')
    assert not (tmp_path/'approval.json').exists()
    assert '--dependency=afterany:1:2' in cp.command(spec,'release',1,['1','2'])


def test_immutable_envelopes_and_payload(tmp_path):
    obj = c.record('PROOF','technical','b'*64,dict(c='a'*64),k=5)
    f = tmp_path/'proof.json'
    c.publish(f,obj)
    c.publish(f,obj)
    with pytest.raises(ValueError):
        c.read(f,'PROOF','development_validation','b'*64)
    with pytest.raises(ValueError):
        c.read(f,'PROOF','technical','b'*64,dict(c='c'*64))
    with pytest.raises(ValueError):
        c.publish(f,dict(obj,data={}))
    f.write_text('{"x":1,"x":2}')
    with pytest.raises(ValueError):
        c.parse(f)
    p = tmp_path/'payload.npz'
    v = c.arrays(p,{'a':np.arange(8)})
    p.write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        c.load(tmp_path,v)
    with pytest.raises(ValueError):
        c.verify(tmp_path,{'name':'../x'})


def test_admission_and_limits():
    t = dict(startup=2.,build=3.,warmup=16,blocks=[.2,.3,.2,.4],tail=.3,probe=3.,
             validation=12.,commit=8.,replay=9.,export=12.,teardown=1.)
    cache = dict(cold=60.,warm=10.,write=9.,peak_bytes=r.GIB//4)
    def sample(k):
        return dict(runs=[t]*3,selected=4000000,unpublished=5000000,state=20000000,
                    benchmark={'ref':{'bytes':r.GIB//4}},
                    cache=cache if k in reg.SLOTS and k not in reg.CORE else None,
                    devices=[dict(total=11*r.GIB,allocated=4*r.GIB,reserved=6*r.GIB,peak=7*r.GIB)]*4,
                    host_peak=64*r.GIB)
    limits = r.quota(30*r.GIB,50000,3,2880,196608,'test')
    evidence = {k:sample(k) for k in r.PROFILES}
    out = r.admit(evidence,limits,3)
    assert len(out['fits'])==60 and out['cache_bytes']<=2*r.GIB
    assert {'OFFLINE','DE050','CONCAT','M0HLT','FROZEN'}<=set(out['cache'])
    assert out['fits']['R07_W30']==out['fits']['R07']
    assert out['fits']['R00']['minutes']==r.duration(r.forecast(evidence['R00']))
    with pytest.raises(ValueError):
        r.admit(evidence,limits,2)
    evidence['Q07']['devices'][0]['peak'] = 10*r.GIB
    with pytest.raises(ValueError):
        r.admit(evidence,limits,4)
    with pytest.raises(ValueError):
        r.choose_cache({'M0HLT':cache},{},budget=1)
    assert r.memory(110*1024*r.MIB)==147456


def test_charge_storage_once(tmp_path,monkeypatch):
    spec = local(tmp_path)
    limits = spec['data']['limits']
    rows = s.state(spec)
    cost = s.reservation(spec,rows,['R00'])
    folder = tmp_path/'fits'/'R00'/'live'
    folder.mkdir(parents=True)
    (folder/'epoch-01.pt').write_bytes(b'abcd')
    assert s.reservation(spec,rows,['R00'])==cost-4
    monkeypatch.setattr(r.shutil,'disk_usage',lambda path:SimpleNamespace(free=limits['reserve']+123))
    r.headroom(tmp_path,limits,123)
    with pytest.raises(ValueError):
        r.headroom(tmp_path,limits,124)


def fake_scheduler(monkeypatch,events):
    def submit(argv,**kwargs):
        job = str(len(events)+1)
        assert kwargs['check'] is False
        values = dict(x.split('=',1) for x in argv if '=' in x)
        events[job] = dict(job=job,name=values['--job-name'],comment=values['--comment'],
                           state='PENDING',code='0:0')
        return SimpleNamespace(stdout=job+';cluster\n',stderr='',returncode=0)
    monkeypatch.setattr(s,'accounting',lambda jobs:{k:events[k] for k in jobs if k in events})
    monkeypatch.setattr(s,'matching_jobs',lambda *args:set(events))
    monkeypatch.setattr(subprocess,'run',submit)
    monkeypatch.setattr(r,'headroom',lambda *args,**kw:dict(free=99))


def test_recovery_and_no_unreviewed_retries(tmp_path,monkeypatch):
    spec = local(tmp_path,tech=True)
    events = {}
    fake_scheduler(monkeypatch,events)
    first = s.advance(spec,approval=s.token(spec))
    assert first['submitted']==['mechanics']
    assert s.status(spec)['tasks']['M0HLT']['missing']==['mechanics']
    with pytest.raises(ValueError):
        s.advance(spec,approval=s.token(spec))
    assert len(events)==1
    events['1']['state']='FAILED'
    plan = s.recovery(spec,'mechanics')
    assert plan['data']['next']['data']['attempt']==2
    retry = s.advance(spec,approval='RETRY_'+plan['content_hash'],retry='mechanics')
    assert retry['jobs']==['2']
    events['2']['state']='COMPLETED'
    f = cp.folder_for(spec,'mechanics',2)
    c.publish(f/'result.json',s.record(spec,'RESULT',key='mechanics',attempt=2,output={},
               accepted=c.parse(f/'accepted.json')['content_hash']))
    assert s.advance(spec,approval=s.token(spec))['submitted']==['OFFLINE','M0HLT','CONCAT']
    events['3']['comment']='foreign'
    with pytest.raises(ValueError,match='Slurm job'):
        s.state(spec)


@pytest.mark.parametrize('technical',[True,False])
def test_all_reviewed_waves(tmp_path,monkeypatch,technical):
    """Drive the real journal with fake Slurm and tiny inert artifacts, never call sbatch."""
    events = {}
    fake_scheduler(monkeypatch,events)
    spec = local(tmp_path,technical,'auto')
    # Keep this test fast on Windows by batching ready fits in wider waves.
    limits = r.quota(36*r.GIB,100000,20,2880,196608,'cpu-long')
    spec = cp.bind(tmp_path,spec['scope'],dict(project='/tmp/code',commit='1'*40),{},'/tmp/bundle',
                   SimpleNamespace(fingerprints={}),limits,'auto',r.technical(limits),{})
    graph = cp.tasks(spec['scope'])
    complete = set()
    accepted = s.record(spec,'QUALIFICATION',fixture=True)
    def finish(k,n,value):
        folder = cp.folder_for(spec,k,n)
        acc = c.parse(folder/'accepted.json')
        c.publish(folder/'result.json',s.record(spec,'RESULT',key=k,attempt=n,hardware='mock',output=value,
                  accepted=acc['content_hash']))
        events[acc['data']['job']]['state']='COMPLETED'
    wave = s.advance(spec,approval=s.token(spec))
    n = 0
    while wave['submitted']:
        n += 1
        keys = set(wave['submitted'])
        assert keys.isdisjoint(complete) and len(keys)<=limits['writers']
        assert all(set(graph[k])<=complete for k in keys)
        for k in keys:
            out = {}
            if k in reg.FITS:
                obj = s.record(spec,'FIT',id=k)
                c.publish(tmp_path/'fits'/k/'fit.json',obj)
                out = obj['content_hash']
            if k.startswith(cp.TASK) and k[len(cp.TASK):] in reg.SLOTS:
                path = cp.folder_for(spec,k,1)/'benchmark.npz'
                path.write_bytes(b'fixture')
                out = dict(benchmark=dict(ref=c.ref(path)))
            if k=='accept':
                c.publish(tmp_path/'accepted.json',accepted)
                out = accepted['content_hash']
            finish(k,1,out)
        complete.update(keys)
        dep = c.parse(cp.folder_for(spec,'release',n)/'intent.json')['data']['dependencies']
        assert dep==wave['jobs']
        wave = s.advance(spec,helper=n)
        finish('release',n,wave)
    assert complete==set(graph)
    assert all(v['state']=='done' for v in s.state(spec).values())
    if not technical:
        with pytest.raises(ValueError):
            workflow.retire_profiles(spec)
        return
    monkeypatch.setattr(workflow,'acceptance',lambda x:accepted)
    dry = workflow.retire_profiles(spec)
    assert dry['remaining']==len(reg.SLOTS)*len(b'fixture')
    with pytest.raises(ValueError):
        workflow.retire_profiles(spec,'bad')
    target = cp.folder_for(spec,'profile-Q07',1)/'benchmark.npz'
    target.write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        workflow.retire_profiles(spec,dry['approval'])
    assert len(list(tmp_path.rglob('benchmark.npz')))==len(reg.SLOTS)
    target.write_bytes(b'fixture')
    workflow.retire_profiles(spec,dry['approval'])
    assert workflow.retire_profiles(spec)['remaining']==0
    assert len(list(tmp_path.rglob('fit.json')))==60


def test_numeric_guard():
    values = [torch.tensor([1.,2.]),torch.tensor([torch.finfo(torch.float32).max])]
    training.finite(values,'example')
    for bad in (float('nan'),float('inf'),-float('inf')):
        with pytest.raises(ValueError):
            training.finite([*values,torch.tensor([1.,bad,0.])],'example')


@pytest.mark.parametrize('lost',['before','during','after'])
def test_interrupted_submission(tmp_path,monkeypatch,lost):
    spec = local(tmp_path,tech=True)
    events = {}
    fake_scheduler(monkeypatch,events)
    exchange = subprocess.run
    def submit(argv,**kwargs):
        assert (cp.folder_for(spec,'mechanics',1)/'intent.json').exists()
        if lost=='before':
            raise TimeoutError()
        response = exchange(argv,**kwargs)
        if lost=='during':
            raise TimeoutError()
        response.stdout='contact lost'
        return response
    monkeypatch.setattr(subprocess,'run',submit)
    with pytest.raises((TimeoutError,ValueError)):
        s.advance(spec,approval=s.token(spec))
    assert s.state(spec)['mechanics']['state']=='uncertain'
    with pytest.raises(ValueError):
        s.advance(spec,approval=s.token(spec))
    if events:
        events['2'] = dict(events['1'],job='2')
        with pytest.raises(ValueError,match='exactly one'):
            s.reconcile(spec,'mechanics','1')
        del events['2']
        s.reconcile(spec,'mechanics','1')
        assert s.state(spec)['mechanics']['state']=='active'
    else:
        proof = dict(intent=c.parse(cp.folder_for(spec,'mechanics',1)/'intent.json')['content_hash'],
                     confirmed_not_accepted=True,operator=s.getpass.getuser(),queue_review='clear',accounting_review='clear')
        path = tmp_path/'negative.json'
        c.publish(path,proof)
        s.reject(spec,'mechanics',path,'REJECT_'+c.digest(proof))
        assert s.state(spec)['mechanics']['state']=='failed'


def test_live_accounting_comments_and_terminal_identity(tmp_path,monkeypatch):
    """Hydra records the job comment at completion. In-flight comments come from Slurm."""
    spec = local(tmp_path,tech=True,mode='auto')
    user = s.getpass.getuser()
    prefix = spec['content_hash'][:24]
    for job,key,deps in [('364381','mechanics',[]),('364382','release',['364381'])]:
        folder = cp.folder_for(spec,key,1)
        intent = c.publish(folder/'intent.json',s.propose(spec,key,1,deps))
        s.seal(spec,intent,folder,job)
    views = {
        'sacct':f'364381|{user}|r3h_mechanics||RUNNING|0:0\n364382|{user}|r3h_release||PENDING|0:0\n',
        'squeue':f'364381|{user}|r3h_mechanics|{prefix}-mechanics-1\n364382|{user}|r3h_release|{prefix}-release-1\n',
    }
    calls = []
    def invoke(argv,**kwargs):
        calls.append(argv[0])
        if argv[0]=='squeue':
            assert '--format=%i|%u|%j|%k' in argv and '--user='+user in argv
        return views[argv[0]]
    monkeypatch.setattr(subprocess,'check_output',invoke)
    rows = s.state(spec,persist=True)
    assert calls==['sacct','squeue']
    assert rows['mechanics']['slurm']=='RUNNING' and rows['release']['slurm']=='PENDING'
    assert not list(tmp_path.rglob('outcome.json'))
    good = views['squeue']
    for wrong in [good.replace(prefix,'foreign'),good.replace('r3h_release','other'),
                  good.replace('|'+user+'|','|other|'),good+good,'']:
        views['squeue'] = wrong
        with pytest.raises(ValueError):
            s.state(spec,persist=True)
    views['squeue'] = good
    for state,comment in [('RUNNING','foreign'),('COMPLETED',''),('FAILED','foreign')]:
        views['sacct'] = f'364381|{user}|r3h_mechanics|{comment}|{state}|0:0\n'
        calls.clear()
        with pytest.raises(ValueError,match='364381'):
            s.state(spec,persist=True)
        assert calls==['sacct']
    assert not list(tmp_path.rglob('outcome.json'))
    views['sacct'] = (f'364381|{user}|r3h_mechanics|{prefix}-mechanics-1|FAILED|1:0\n'
                      f'364382|{user}|r3h_release|{prefix}-release-1|FAILED|1:0\n')
    calls.clear()
    rows = s.state(spec,persist=True)
    assert rows['mechanics']['state']==rows['release']['state']=='failed'
    assert calls==['sacct'] and len(list(tmp_path.rglob('outcome.json')))==2


def test_accounting_finishes_during_controller_lookup(monkeypatch):
    user = s.getpass.getuser()
    def run(argv,**kwargs):
        return next(replies)
    monkeypatch.setattr(subprocess,'check_output',run)
    for final in (f'123|{user}|r3h_release|tag|COMPLETED|0:0\n',''):
        replies = iter([f'123|{user}|r3h_release||RUNNING|0:0\n','',final])
        if final:
            assert s.accounting(['123'])['123']==dict(job='123',name='r3h_release',comment='tag',
                                                     state='COMPLETED',code='0:0')
        else:
            with pytest.raises(ValueError,match='123'):
                s.accounting(['123'])


def test_live_and_historical_reconciliation_and_gpu_contract(tmp_path,monkeypatch):
    spec = local(tmp_path,tech=True)
    key = 'mechanics'
    folder = cp.folder_for(spec,key,1)
    intent = c.publish(folder/'intent.json',s.propose(spec,key,1,[]))
    tag = next(x.split('=',1)[1] for x in intent['data']['argv'] if x.startswith('--comment='))
    job = '315'
    title = 'r3h_'+key
    fields = dict(JobId=job,Comment=tag,Command='/tmp/code/sbatch/run3_hydra_worker.sh',JobName=title,
                  WorkDir='/tmp/code',StdOut=(folder/'slurm-315.out').as_posix(),NumTasks='1',Partition='gpus',
                  NumNodes='1',Account='default',QOS='normal',JobState='RUNNING',TresPerNode='gres/'+r.GPU)
    def invoke(args,**kw):
        if args[0]=='scontrol':
            return ' '.join(f'{k}={v}' for k,v in fields.items())
        if args[0]=='squeue':
            return f'315|{tag}\n'
        assert args[0]=='sacct'
        return f'315|{s.getpass.getuser()}|{title}|{tag}\n'
    monkeypatch.setattr(subprocess,'check_output',invoke)
    assert s.matching_jobs(folder,intent)=={job}
    monkeypatch.setenv('SLURM_MEM_PER_NODE','196608')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','8')
    monkeypatch.setenv('SLURM_JOB_ID',job)
    c.publish(tmp_path/'approval.json',s.record(spec,'APPROVAL',token=s.token(spec)))
    s.seal(spec,intent,folder,job)
    assert s.allocation(spec,key,1)==folder
    fields['TresPerNode']='gres/gpu:geforce_gtx_1080_ti:2'
    with pytest.raises(ValueError,match='typed GPU'):
        s.allocation(spec,key,1)


def test_receiver(tmp_path,monkeypatch):
    # Exercise the exact embedded receiver. No network.
    monkeypatch.setattr(stage,'receive_files',stage.transfer.receive,raising=False)
    payload = b'npz'
    header = (json.dumps([['row',len(payload),hashlib.sha256(payload).hexdigest()]])+'\n').encode()
    digest = hashlib.sha256(header).hexdigest()
    for data in (payload,b''):
        replies = io.StringIO()
        stage.receive(str(tmp_path),digest,32*r.GIB,io.BytesIO(header+data),replies)
        assert replies.getvalue().strip().endswith(digest)
    with pytest.raises(ValueError,match='trailing'):
        stage.receive(str(tmp_path),digest,32*r.GIB,io.BytesIO(header+b'x'),io.StringIO())
    with pytest.raises(ValueError):
        stage.receive(str(tmp_path),'f'*64,32*r.GIB,io.BytesIO(header+payload),io.StringIO())


def test_stage_identity_and_local_roundtrip(tmp_path,monkeypatch,capsys):
    """Run the exact remote command locally with a tiny fixture and no SSH."""
    import shlex
    destination = tmp_path/'remote'
    source = tmp_path/'source'
    source.mkdir()
    key = tmp_path/'test identity'
    key.touch()
    payload = b'binary\x00\xff\n'
    (source/'train_00.npz').write_bytes(payload)
    items = [('train_00.npz',len(payload),hashlib.sha256(payload).hexdigest())]
    monkeypatch.setattr(stage,'DEST',str(destination))
    monkeypatch.setattr(stage,'inventory',lambda *args,**kw:({},items))
    launch = subprocess.Popen
    calls = []
    def simulate_ssh(args,**kw):
        calls.append(args)
        assert args[0]=='ssh' and 'StrictHostKeyChecking=yes' in args
        assert args[-2]=='user@cluster' and str(key) not in args[-1]
        command = shlex.split(args[-1])
        return launch([sys.executable,*command[1:]],**kw)
    monkeypatch.setattr(subprocess,'Popen',simulate_ssh)
    base = ['stage','--bundle',str(source),'--host','user@cluster','--free-bytes',str(20*r.GIB),'--upload']
    with pytest.raises(ValueError,match='identity'):
        cli.dispatch(cli.parser().parse_args(base+['--identity',str(tmp_path/'missing')]),0)
    assert not calls
    for extra in (['--identity',str(key)],[]):
        assert cli.dispatch(cli.parser().parse_args(base+extra),0)==str(destination)
        assert (destination/'train_00.npz').read_bytes()==payload
    assert calls[0][-6:-2]==['-o','IdentitiesOnly=yes','-i',str(key)]
    assert '-i' not in calls[1]
    assert 'Sending 0.' in capsys.readouterr().out


def site_proofs(folder,commit):
    proofs = {}
    for name in ('installed_weaver','site_inventory','read_burst'):
        path = folder/(name+'.log')
        path.write_bytes(name.encode())
        proofs[name] = dict(file=str(path),sha256=c.sha256_file(path),commit=commit,passed=True)
    proofs['read_burst']['concurrent'] = 3
    return proofs


def test_hydra_site_evidence(tmp_path):
    commit = 'a'*40
    proofs = site_proofs(tmp_path,commit)
    single = {k:proofs[k] for k in ('installed_weaver','site_inventory')}
    assert cp.provenance(single,commit,dict(writers=1))==single
    assert cp.provenance(proofs,commit,dict(writers=3))==proofs
    for k in single:
        with pytest.raises(ValueError,match='evidence keys'):
            cp.provenance({k:single[k]},commit,dict(writers=1))
        for change in (dict(commit='b'*40),dict(passed=False),dict(sha256='0'*64),dict(file='relative')):
            with pytest.raises(ValueError,match='evidence'):
                cp.provenance({**single,k:{**single[k],**change}},commit,dict(writers=1))
    with pytest.raises(ValueError,match='evidence keys'):
        cp.provenance(dict(single,tigris=dict(site='tigris',job='1')),commit,dict(writers=1))
    with pytest.raises(ValueError,match='evidence keys'):
        cp.provenance(single,commit,dict(writers=2))
    for n in (2,3.5,True):
        with pytest.raises(ValueError,match='read-burst'):
            cp.provenance(dict(proofs,read_burst=dict(proofs['read_burst'],concurrent=n)),
                          commit,dict(writers=3))


def test_hydra_qualification_registration_and_drift(tmp_path,monkeypatch):
    from hlt_classification.run3_hydra import population
    bundle = tmp_path/'bundle'
    monkeypatch.setattr(stage,'HOME',str(tmp_path))
    monkeypatch.setattr(stage,'DEST',str(bundle))
    commit = 'a'*40
    sources = dict(commit=commit,project='/tmp/code')
    limits = r.quota(30*r.GIB,100000,3,2880,196608,'compute')
    monkeypatch.setattr(site,'source',lambda p,commit:sources)
    monkeypatch.setattr(site,'environment',lambda:{})
    monkeypatch.setattr(population,'register',lambda *_:SimpleNamespace(fingerprints={}))
    monkeypatch.setattr(r,'headroom',lambda *_:None)
    design = cli.dispatch(cli.parser().parse_args(['design','--commit',commit]),None)
    assert design['site_evidence']['contract']=='SCOUTING_RUN3_HYDRA_SITE_EVIDENCE/v1'
    root = tmp_path/'campaigns'/('tech_'+design['technical_prefix']+'_r1')
    index = tmp_path/'review.json'
    evidence = site_proofs(tmp_path,commit)
    c.publish(index,evidence)
    spec = cp.register(root,cp.TECH,bundle,commit,limits,'operator',index)
    assert cp.load(root)==spec
    graph = cp.plan(spec)['data']['graph']
    assert set(graph['accept'])=={'mechanics',*reg.FITS,*(cp.TASK+k for k in r.PROFILES)}
    assert [k for k,parents in graph.items() if not parents]==['mechanics']
    # Site proofs alone must never qualify a science root.
    science = root.parent/('science_'+design['development_validation_prefix']+'_r1')
    with pytest.raises(ValueError,match='technical admission'):
        cp.register(science,cp.SCIENCE,bundle,commit,limits,'operator',index)
    assert not science.exists()
    (tmp_path/'installed_weaver.log').write_bytes(b'changed')
    with pytest.raises(ValueError,match='installed_weaver'):
        cp.load(root)
    (tmp_path/'installed_weaver.log').write_bytes(b'installed_weaver')
    (root/'plan.json').write_text('{}')
    with pytest.raises(ValueError,match='Plan or spec mismatch'):
        cp.load(root)


def test_science_needs_completed_hydra_acceptance(tmp_path,monkeypatch):
    tech = local(tmp_path,tech=True)
    inputs = dict(project='/tmp/code',commit='1'*40)
    args = (tmp_path/'accepted.json',inputs,{},tech['data']['limits'],'operator')
    obj = c.publish(args[0],c.record('QUALIFICATION',cp.TECH,tech['source'],
                                   dict(spec=tech['content_hash']),admission={}))
    monkeypatch.setattr(cp,'load',lambda _:tech)
    monkeypatch.setattr(workflow,'acceptance',lambda _:obj)
    row = dict(state='active',attempt=1)
    monkeypatch.setattr(workflow,'state',lambda _:dict(accept=row))
    result = dict(output='0'*64)
    monkeypatch.setattr(s,'result',lambda *_:result)
    with pytest.raises(ValueError,match='Incomplete scheduler closure'):
        cp.check_qualification(*args)
    row['state']='done'
    with pytest.raises(ValueError,match='Technical acceptance failed'):
        cp.check_qualification(*args)
    result['output']=obj['content_hash']
    assert cp.check_qualification(*args)==obj


def test_restart_and_export_only(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    run = tiny(tmp_path,monkeypatch)
    run.cfg['epochs']=2
    key = 'M0HLT'
    train,val = (run.store(key,x) for x in ('train','validation'))
    states = []
    for mode in ('regular','resumed'):
        for stop in ([None] if mode=='regular' else [1,None]):
            net = run.create(key,{})
            journal = restart.Journal(tmp_path/mode,run.scope,run.source,dict(spec=run.lock),run.cfg)
            training.train(net,train,val,{},journal,CPU,stop_after=stop)
        last = journal.chain[-1]['data']
        blob = restart.load(journal.live,last['state'],'epoch-02.pt')
        blob.pop('parents')
        states.append(blob)
    qualification.equal(*states)
    original = run.replay
    monkeypatch.setattr(run,'replay',lambda *args:(_ for _ in ()).throw(RuntimeError('lost')))
    with pytest.raises(RuntimeError,match='lost'):
        run.execute(key,CPU)
    monkeypatch.setattr(run,'replay',original)
    monkeypatch.setattr(training,'update',lambda *args,**kw:pytest.fail('Unexpected retraining'))
    run.execute(key,CPU)
    assert run.verify(key,{})['fit']['data']['id']==key
