"""Recovery must not turn old failures into approvals or reset a science fit."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from test_run3_hydra_cycle import tiny,CPU
from test_run3_hydra_ops import fake_scheduler,hardware,local
from hlt_classification.run3_hydra import (
    campaign as cp, contracts as c, host_memory as hm, paired, placement, recovery,
    registry, resources as r, scheduler as s, segments, site, stage, workflow,
)


def samples():
    def sample(key):
        trial = dict(startup=90.,build=352.,warmup=16,blocks=[.3]*4,tail=1.4,probe=4.,
                     validation=84.,commit=3.,replay=500.,export=513.,teardown=3.)
        if key=='CONCAT':
            trial['blocks'] = [2.659,2.685,2.804,2.714]
        cache = dict(cold=240.,warm=5.,write=3.,peak_bytes=r.GIB//4)
        return dict(runs=[trial]*3,selected=4000000,unpublished=5000000,state=20000000,
                    benchmark={'ref':{'bytes':r.GIB//4}},
                    cache=cache if key in registry.SLOTS and key not in registry.CORE else None,
                    devices=[dict(total=11*r.GIB,allocated=4*r.GIB,reserved=6*r.GIB,peak=7*r.GIB)]*4,
                    host_peak=64*r.GIB)
    return {key:sample(key) for key in r.PROFILES}


def amended(root,tech=False):
    base = local(root,tech)
    limits = base['data']['limits']
    budget = r.technical(limits) if tech else r.admit(samples(),limits,3,split_concat=True)
    budget['recovery'] = dict(contract=recovery.CONTRACT,memory_mib=114688)
    if not tech:
        budget['recovery'].update(node='gpu1703')
    return cp.bind(root,base['scope'],dict(project='/tmp/code',commit='1'*40),
                   {},'/tmp/bundle',SimpleNamespace(fingerprints={}),limits,'operator',budget,{})


def test_split_requires_two_independently_sized_requests(tmp_path):
    limits = local(tmp_path)['data']['limits']
    data = samples()
    with pytest.raises(ValueError,match='CONCAT exceeds'):
        r.admit(data,limits,3)
    budget = r.admit(data,limits,3,split_concat=True)
    info = budget['fits']['CONCAT']
    a,b = info['segments']
    assert 15*60 < b['minutes'] < a['minutes'] <= 2880
    assert a['minutes']+b['minutes']==info['minutes']>r.duration(r.forecast(data['CONCAT']))
    assert b['seconds']>r.forecast(data['CONCAT'],epochs=7)
    assert budget['gpu_hours']==sum(v['minutes'] for v in budget['fits'].values())/15
    data['CONCAT']['runs'][2]['blocks'][0] = 5
    with pytest.raises(ValueError,match='epochs 1-8'):
        r.admit(data,limits,3,split_concat=True)
    data['CONCAT']['runs'][2]['blocks'][0] = 2.68
    data['R19']['runs'][2]['blocks'][0] = 4
    with pytest.raises(ValueError,match='R19 exceeds'):
        r.admit(data,limits,3,split_concat=True)


def test_graph_keeps_sixty_fits(tmp_path,monkeypatch):
    spec = amended(tmp_path)
    graph = cp.graph(spec)
    assert len(graph)==62 and set(graph['report'])==set(registry.FITS)
    assert graph['CONCAT']==[segments.FIRST] and 'CONCAT' in graph['DE050']
    assert 'R00' in graph['C03']
    for k in ('CONCAT_first','CONCAT','R00','C03'):
        assert '--nodelist=gpu1703' in cp.command(spec,k,2)
    assert not any('--nodelist' in arg for arg in cp.command(spec,'R08',1))
    calls = []
    monkeypatch.setattr(recovery.subprocess,'run',lambda argv,**kw:calls.append(argv))
    recovery.probe_pinned(spec)
    assert len(calls)==4 and all(a[:2]==['sbatch','--test-only'] and '--nodelist=gpu1703' in a
                                 and '--wrap=true' in a for a in calls)
    for i,key in enumerate(('CONCAT_first','CONCAT')):
        minutes = spec['data']['resources']['fits']['CONCAT']['segments'][i]['minutes']
        assert '--time='+str(minutes) in cp.command(spec,key,1)
    rows = s.state(spec)
    assert s.reservation(spec,rows,[segments.FIRST])==s.reservation(spec,rows,['CONCAT'])
    assert segments.FIRST in s.ready(spec,rows) and 'CONCAT' not in s.ready(spec,rows)
    rows[segments.FIRST]['state']='done'
    assert 'CONCAT' in s.ready(spec,rows) and 'DE050' not in s.ready(spec,rows)
    spec['data']['resources']['recovery']['node']='gpu1703,gpu1704'
    with pytest.raises(ValueError,match='control node'):
        cp.command(spec,'R00',1)


def test_no_reuse_of_approval_and_no_handoff_on_failed_pair(tmp_path,monkeypatch):
    spec = amended(tmp_path,tech=True)
    old = local(tmp_path,tech=True)
    assert len(cp.graph(spec))==4 and s.token(old)!=s.token(spec)
    events = {}
    fake_scheduler(monkeypatch,events)
    with pytest.raises(ValueError):
        s.advance(spec,approval=s.token(old))
    assert not events
    first = s.advance(spec,approval=s.token(spec))
    for job,key in zip(first['jobs'],first['submitted'],strict=True):
        events[job]['state']='COMPLETED'
        f = cp.folder_for(spec,key,1)
        c.publish(f/'result.json',s.record(spec,'RESULT',key=key,attempt=1,output={},
                  accepted=c.parse(f/'accepted.json')['content_hash']))
    assert s.status(spec)['ready']==['paired']
    assert s.advance(spec,approval=s.token(spec))['submitted']==['paired']
    events['3'].update(state='FAILED',code='1:0')
    assert not s.status(spec)['ready']
    assert s.status(spec)['tasks']['accept']['missing']==['paired']


def test_protect_unchanged_code_and_control_diagnostics():
    path = 'src/hlt_classification/run3_hydra/'
    original = {'files':{path+'training.py':'a'}}
    allowed = {'files':{**original['files'],path+'paired.py':'b'}}
    assert recovery.changed_files(original,allowed)==[path+'paired.py']
    with pytest.raises(ValueError,match='Unexpected source'):
        recovery.changed_files(original,{'files':{path+'training.py':'b'}})
    with pytest.raises(ValueError,match='step 1.*adam'):
        paired.compare([{},dict(adam='a')],[{},dict(adam='b')])
    diag = {paired.PROBE:{k:dict(norm=0.) for k in ('encoder','class','particle')}}
    paired.detached(diag)
    diag[paired.PROBE]['particle']['norm']=1e-30
    with pytest.raises(ValueError,match='decoder gradient'):
        paired.detached(diag)


def test_rebuild_legacy_and_lock_recovery_without_writing_old_root(tmp_path,monkeypatch):
    """Real spec, plan, attempts and results. Synthetic costs and site observations."""
    old_root = tmp_path/'old'
    new_root = tmp_path/'repair'
    manifest = tmp_path/'bundle/manifest.json'
    c.publish(manifest,{})
    monkeypatch.setattr(stage,'DEST',str(manifest.parent))
    monkeypatch.setattr(recovery,'ROOT',old_root)
    sources = dict(project=str(tmp_path/'code'),files={},commit=recovery.COMMIT)
    environment = dict(runtime='example')
    monkeypatch.setattr(site,'snapshot',lambda *_:sources)
    checks = dict(requests=[dict(command=v,code=0) for v in placement.probe_commands()],
                  inventory='a|'+placement.GRES['1080ti']+'\nb|'+placement.GRES['2080ti'],parity=[True]*3)
    monkeypatch.setattr(recovery,'preflight',lambda:checks)
    def evidence(file,**kwargs):
        path = tmp_path/file
        c.publish(path,dict(commit=recovery.COMMIT,**kwargs))
        return dict(file=str(path),sha256=c.sha256_file(path),commit=recovery.COMMIT,passed=True)
    external = dict(site_inventory=evidence('site.json',contract=cp.SITE_EVIDENCE,requests=checks['requests']),
                    installed_weaver=evidence('installed.json',passed=True,runtime=environment),
                    read_burst=dict(evidence('burst.json',job='366642',manifest=c.sha256_file(manifest),
                               cross_host_lock_and_link=True,overlap_seconds=10,concurrent=6),concurrent=6))
    limits = r.quota(35*r.GIB,100000,6,2880,196608,'compute')

    def write(root,source,external,budget):
        spec = cp.bind(root,cp.TECH,source,environment,stage.DEST,SimpleNamespace(fingerprints={}),
                       limits,'auto',budget,external)
        for name,obj in dict(spec=spec,source=source,environment=environment,design=cp.design(),
                             plan=cp.plan(spec),evidence=external,
                             approval=s.record(spec,'APPROVAL',token=s.token(spec))).items():
            c.publish(root/(name+'.json'),obj)
        return cp.validate(root,source,environment)

    monkeypatch.setattr(s,'accounting',lambda jobs:{})
    def emit(spec,key,job,output,failed=False):
        path = cp.folder_for(spec,key,1)
        intent = c.publish(path/'intent.json',s.propose(spec,key,1,[]))
        accepted = s.seal(spec,intent,path,job)
        accounting = dict(job=job,name='r3h_'+key,comment=spec['content_hash'][:24]+'-'+key+'-1',
                          state='FAILED' if failed else 'COMPLETED',code='1:0' if failed else '0:0')
        c.publish(path/'outcome.json',s.record(spec,'OUTCOME',accounting=accounting))
        if failed:
            (path/'slurm-368670.out').write_text("('R00','C03')\nValueError: Replica or continuation differs")
            return
        if key not in registry.FITS:
            output['host_counter'] = dict(contract=hm.JOB_MEMORY,job=job,peak_bytes=64*r.GIB,
                                         path=f'/sys/fs/cgroup/slurm/job_{job}/memory.peak')
        c.publish(path/'result.json',s.record(spec,'RESULT',key=key,attempt=1,output=output,
                  hardware=None if key in r.CPU_TASKS else hardware(key),accepted=accepted['content_hash']))

    old = write(old_root,sources,external,r.technical(limits))
    costs = samples()
    for idx,key in enumerate([*cp.graph(old),'release']):
        output = {}
        if key in registry.FITS:
            c.publish(old_root/'fits'/key/'fit.json',{})
            output = 'a'*64
        if key.startswith(cp.TASK):
            output = dict(costs[key[len(cp.TASK):]],host_peak=66*r.GIB)
        emit(old,key,recovery.JOBS.get(key,str(10000+idx)),output,key=='accept')
    def snapshot():
        return {p:c.ref(p) for p in old_root.rglob('*') if p.is_file()}
    before = snapshot()
    current = dict(sources,commit='e'*40)
    info = recovery.inventory(current,environment,limits)
    tech = write(new_root,current,info,recovery.budget(info,limits))
    for idx,key in enumerate(cp.graph(tech)['accept']):
        output = {}
        if key=='paired':
            final = dict.fromkeys(('network','winner','adam','rng','negative','sampling'),'f'*64)
            step = dict.fromkeys(('network','gradients','adam','rng','negative'),'e'*64)
            controls = dict.fromkeys(paired.PAIR,dict(steps=[step]*9,final=final))
            concat = dict(epochs=15,updates=30,cut=8,continuous='b'*64,resumed='b'*64,
                          boundary=dict(data=dict(update=16)))
            output = dict(controls=controls,concat=concat,node='gpu1704')
        emit(tech,key,str(40000+idx),output)
    # Recompute the receipt reader path. Full archive audit runs in the accept worker.
    accepted = workflow.acceptance(tech)
    plan = accepted['data']['admission']
    assert plan['recovery']['node']=='gpu1704'
    assert len(plan['fits'])==60 and len(plan['fits']['CONCAT']['segments'])==2
    assert snapshot()==before
    path = cp.folder_for(old,'R19',1)/'result.json'
    path.write_bytes(c.encode(s.record(old,'RESULT',**dict(c.parse(path)['data'],output='c'*64))))
    with pytest.raises(ValueError,match='Archived evidence changed'):
        workflow.acceptance(tech)


def test_one_fit_resume_interruption_and_retirement(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    run = tiny(tmp_path/'split',monkeypatch)
    run.cfg['epochs']=15
    a = run.execute('CONCAT',CPU,segment=segments.FIRST)
    folder = run.folder('CONCAT')
    assert a['data']['epoch']==a['data']['update']==8
    assert sorted(p.name for p in (folder/'live').glob('*'))==['epoch-07.pt','epoch-08.pt']
    assert not any((folder/file).exists() for file in ('fit.json','selected.pt','bank.npz'))
    assert run.execute('CONCAT',CPU,segment=segments.FIRST)==a
    bad = deepcopy(a)
    bad['data']['states'][1]['bytes']+=1
    with pytest.raises(ValueError,match='Changed CONCAT boundary'):
        run.execute('CONCAT',CPU,segment=bad)
    def interrupt():
        if (folder/'epochs/11.json').exists():
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run.execute('CONCAT',CPU,segment=a,guard=interrupt)
    assert not (folder/'live/epoch-08.pt').exists()
    with pytest.raises(ValueError,match='Advanced'):
        run.execute('CONCAT',CPU,segment=segments.FIRST)
    fit = run.execute('CONCAT',CPU,segment=a)
    assert fit==run.execute('CONCAT',CPU,segment=a)
    assert len(list((folder/'retired').glob('*.json')))==15
    assert not list((folder/'live').glob('*.pt'))
    ref = tiny(tmp_path/'uninterrupted',monkeypatch)
    ref.cfg['epochs']=15
    want = ref.execute('CONCAT',CPU)
    assert want['data']['replay']==fit['data']['replay']
    for file in ('selected.pt','bank.npz','validation.npz'):
        assert c.ref(ref.folder('CONCAT')/file)==c.ref(folder/file)
    for i in range(1,16):
        def metrics(run):
            d = c.parse(run.folder('CONCAT')/f'epochs/{i:02d}.json')['data']
            return d['sampling'],d['validation'],d['best'],d['diagnostics']['means']
        assert metrics(run)==metrics(ref)


def test_corrupt_boundary_cannot_restart(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    run = tiny(tmp_path,monkeypatch)
    run.cfg['epochs']=15
    seal = run.execute('CONCAT',CPU,segment=segments.FIRST)
    run.spec['data']['resources'] = dict(recovery={})
    with pytest.raises(ValueError,match='segment required'):
        run.execute('CONCAT',CPU)
    del run.spec['data']['resources']
    (run.folder('CONCAT')/'live/epoch-08.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Payload changed'):
        run.execute('CONCAT',CPU,segment=seal)
    assert not (run.folder('CONCAT')/'epochs/09.json').exists()


def test_paired_real_training_functions(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    run = tiny(tmp_path,monkeypatch)
    run.cfg.update(probes=[1])
    for k in ('M0HLT','OFFLINE','CONCAT','DE050','R00','C03'):
        run.execute(k,CPU)
    # Build the full/tail fixture with repeated draws from the tiny population.
    diag = tiny(tmp_path/'diagnostic',monkeypatch)
    diag.cfg.update(probes=[1],draws_per_epoch=960)
    result = paired.controls(diag,run,tmp_path/'pair',CPU)
    assert result['R00']==result['C03']
    trial = paired.concat(diag,tmp_path/'split',CPU)
    paired.check(dict(controls=result,concat=trial))
    trial['resumed']='x'
    with pytest.raises(ValueError,match='continuation'):
        paired.check(dict(controls=result,concat=trial))
