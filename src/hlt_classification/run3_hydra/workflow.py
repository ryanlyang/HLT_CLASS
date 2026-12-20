"""Production entry points use a distinct process for selected-model replay."""
import os
from pathlib import Path
import subprocess
import sys
import time

from . import campaign as cp, contracts as c, host_memory, placement, registry, resources, scheduler as s, site

state = s.state


def runtime(spec):
    from . import artifacts,population
    d = spec['data']
    pop = population.register(d['bundle'],d['recipe'])
    return artifacts.Run(Path(d['root']),spec,pop,workers=d['workers'])


def outputs(spec,rows,keys):
    out = {}
    for k in keys:
        c.require(rows[k]['state']=='done','Incomplete scheduler closure '+k)
        folder = s.path_for(spec,rows,k)
        out[k] = s.result(spec,k,folder)
    return out


def verify_parents(spec,rows,children):
    graph = cp.graph(spec)
    pending = {p for k in children for p in graph[k]}
    # Check the publication seals here. Full tensor and ancestor checks run on compute nodes.
    for k,data in outputs(spec,rows,pending).items():
        if k in registry.FITS:
            fit = c.read(s.root(spec)/'fits'/k/'fit.json','FIT',spec['scope'],spec['source'])
            c.require(fit['content_hash']==data['output'] and fit['data']['id']==k,'Parent changed')


def audit_fits(spec,rows,run):
    results = outputs(spec,rows,registry.FITS)
    checked = {}
    if spec['scope']==cp.SCIENCE:
        references = c.parse(s.root(spec)/'evidence.json')['data']['hardware']
        for k,item in results.items():
            family = placement.family(k)
            placement.check_compatibility(item['hardware'],references[family],family,k)
    for k,receipt in results.items():
        fit = run.verify(k,checked)['fit']
        c.require(fit['content_hash']==receipt['output'],'Slurm and fit disagree')
        binding = c.parse(run.folder(k)/'parents.json')
        journal = run.journal(k,dict(binding=binding['content_hash']))
        journal.scan(run.pop.indices['train'],run._samples)
        for epoch in journal.chain:
            state = epoch['data']['state']
            c.require(not (journal.live/state['name']).exists(),'Unretired rolling state')
            audit = c.read(journal.path/'retired'/(state['name']+'.json'),'RETIRE',
                           run.scope,run.source,dict(epoch=epoch['content_hash']))
            c.require(audit['data']['state']==state,'Retirement differs')
    return checked


def verify(spec,rows,run):
    from .qualification import equal
    checked = audit_fits(spec,rows,run)
    if 'CONCAT_first' in rows:
        from . import segments
        first = outputs(spec,rows,[segments.FIRST])[segments.FIRST]
        reference = c.parse(s.root(spec)/'evidence.json')['data']['hardware'][placement.PASCAL]
        placement.check_compatibility(first['hardware'],reference,placement.PASCAL,segments.FIRST)
        segments.verify(run,first['output'])
    equal(*(run.state(k,checked[k]['selected']) for k in ('R00','C03')))
    return {k:v['fit']['content_hash'] for k,v in checked.items()}


def acceptance(spec,run=None):
    c.require(spec['scope']==cp.TECH,'Need technical evidence')
    if 'recovery' in spec['data']['resources']:
        from . import recovery
        return recovery.acceptance(spec,run)
    rows = state(spec)
    graph = cp.tasks(cp.TECH)
    records = outputs(spec,rows,graph['accept'])
    hardware,drivers = check_hardware(records)
    if run:
        verify(spec,rows,run)
    samples = measurements(spec,rows,records,spec['data']['limits'])
    limits = spec['data']['limits']
    admission = resources.admit(samples,limits,limits['writers'])
    parents = {k:c.parse(s.path_for(spec,rows,k)/'result.json')['content_hash'] for k in graph['accept']}
    return c.record('QUALIFICATION',cp.TECH,spec['source'],dict(spec=spec['content_hash'],**parents),
                    hardware=hardware,admission=admission,scope_of_check='technical',
                    observed_drivers={f:sorted(v) for f,v in drivers.items()},
                    mechanics={f:records[k]['output'] for k,f in placement.MECHANICS.items()})


def check_hardware(records):
    hardware = {family:records[k]['hardware'] for k,family in placement.MECHANICS.items()}
    drivers = {f:set() for f in hardware}
    for key,item in records.items():
        family = placement.family(key)
        placement.check_compatibility(item['hardware'],hardware[family],family,key)
        drivers[family].update(item['hardware']['driver'])
    return hardware,drivers


def measurements(spec,rows,records,limits):
    for k in registry.FITS:
        c.require((s.root(spec)/'fits'/k/'fit.json').is_file(),'Missing technical publication')
    samples = {k:records[cp.TASK+k]['output'] for k in resources.PROFILES}
    for task in placement.MECHANICS:
        resources.check_host_budget(records[task]['output'].get('host_counter'),rows[task]['job'],limits)
    for key,sample in samples.items():
        peak = resources.check_host_budget(sample.get('host_counter'),rows[cp.TASK+key]['job'],limits)
        c.require(sample['host_peak']==peak,'Profile memory differs from the measured peak for '+key)
    return samples


def child_command(spec,key,n):
    return [str(site.PY),'-I','-B','-u',str(site.ROOT/'scripts/run3_hydra.py'),
            'replay',str(s.root(spec)),spec['content_hash'],key,str(n)]


def retire_profiles(spec,approval=None):
    """Optional, explicit reclamation of disposable cost fixtures after closed qualification."""
    from .restart import exclusive
    c.require(spec['scope']==cp.TECH,'Science files cannot be retired by this command')
    c.require('recovery' not in spec['data']['resources'],'No disposable profiles in a recovery root')
    root = s.root(spec)
    with exclusive(root/'submission'):
        s.approved(spec)
        rows = state(spec)
        c.require(rows['accept']['state']=='done' and rows['release']['state'] in ('new','done'),
                  'Technical phase has not closed')
        receipt = acceptance(spec)
        c.require(c.parse(root/'accepted.json')==receipt and
                  outputs(spec,rows,['accept'])['accept']['output']==receipt['content_hash'],
                  'Acceptance evidence changed')
        tasks = [cp.TASK+p for p in registry.SLOTS]
        data = outputs(spec,rows,tasks)
        files = {k:data[k]['output']['benchmark']['ref'] for k in tasks}
        plan = s.record(spec,'PROFILE_RETIREMENT',accepted=receipt['content_hash'],files=files,
                        attempts={k:rows[k]['attempt'] for k in tasks})
        token = 'RETIRE_'+plan['content_hash']
        journal = root/'profile-retirement.json'
        prior = journal.exists()
        if prior:
            c.require(c.parse(journal)==plan,'Retirement plan changed')
        pending = []
        for k,ref in files.items():
            folder = s.path_for(spec,rows,k)
            p = c.plain(folder/'benchmark.npz')
            if p.exists():
                pending.append((folder,ref))
            else:
                c.require(prior,'Missing unretired benchmark')
        if approval is None:
            return dict(plan=plan,remaining=sum(ref['bytes'] for _,ref in pending),approval=token)
        c.require(approval==token,'Review benchmark retirement first')
        # Authenticate every candidate before removing even one. The durable intent
        # makes an interruption resumable without ever globbing for payloads.
        verified = [c.verify(folder,ref,'benchmark.npz') for folder,ref in pending]
        c.publish(journal,plan)
        for path in verified:
            path.unlink()
            c.sync(path.parent)
        return c.publish(root/'profile-retired.json',s.record(spec,'PROFILES_RETIRED',
                         plan=plan['content_hash'],bytes=sum(x['bytes'] for x in files.values())))


@host_memory.capture_loaders()
def worker(spec,key,n,started,replay=False):
    from . import parallel,qualification,reporting
    c.require(key in cp.graph(spec) or key=='release','Unknown task')
    folder = s.allocation(spec,key,n)
    hardware = None
    if key not in resources.CPU_TASKS:
        family = placement.family(key)
        hardware = site.qualify_devices(family)
        summary = {k:v for k,v in hardware.items() if k!='numerical'}
        print('Device conformance',dict(summary,numerical_hash=c.digest(hardware['numerical'])),flush=True)
        if key not in placement.MECHANICS:
            if spec['scope']==cp.SCIENCE:
                expected = c.parse(s.root(spec)/'evidence.json')['data']['hardware'][family]
            else:
                task = placement.mechanics(key)
                expected = outputs(spec,state(spec),[task])[task]['hardware']
            placement.check_compatibility(hardware,expected,family,key)
    if replay:
        c.require(key in registry.FITS,'Unexpected replay')
        return runtime(spec).replay(key,parallel.DEVICES)
    if key=='release':
        # Allow scheduler accounting a bounded propagation delay.
        ids = c.parse(folder/'intent.json')['data']['dependencies']
        for _ in range(20):
            events = s.accounting(ids)
            if len(events)==len(ids) and all(v['state'] in s.FAILED|{'COMPLETED'} for v in events.values()):
                break
            time.sleep(3)
        else:
            raise RuntimeError('Accounting has not settled. Reconcile before operator advance.')
        output = s.advance(spec,helper=n)
    else:
        rows = state(spec)
        verify_parents(spec,rows,[key])
        active = [k for k,item in rows.items() if k!='release' and item['state']=='active']
        def guard():
            resources.headroom(s.root(spec),spec['data']['limits'],s.reservation(spec,rows,active))
        guard()
        run = runtime(spec)
        if key in placement.MECHANICS:
            output = qualification.mechanics(run)
        elif key=='paired':
            from . import recovery,paired
            old = recovery.reopen(spec)[0]
            archive = type(run)(s.root(old),old,run.pop,workers=run.workers)
            output = paired.execute(run,archive,folder)
        elif key.startswith(cp.TASK):
            ident = key[len(cp.TASK):]
            parents = {}
            for p in registry.FITS[ident].parents:
                task = cp.TASK+p
                f = s.path_for(spec,rows,task)
                parents[p] = f,s.result(spec,task,f)['output']['benchmark']
            output = qualification.profile(run,ident,time.monotonic()-started,folder,parents)
        elif key=='accept':
            obj = acceptance(spec,run)
            for fit,info in obj['data']['admission']['fits'].items():
                if info['memory_mib']>placement.TARGET_MIB:
                    print('Host memory exception',fit,placement.family(fit),info['memory_mib'],
                          'MiB',info['host_sizing'],flush=True)
            c.publish(run.root/'accepted.json',obj)
            output = obj['content_hash']
        elif key=='report':
            verify(spec,rows,run)
            path = reporting.publish(run)
            output = {f.name:c.ref(f) for f in sorted(path.iterdir())}
            print('Report',path,flush=True)
        elif key=='CONCAT_first':
            output = run.execute('CONCAT',parallel.DEVICES,segment=key,guard=guard)
        else:
            options = {}
            if key=='CONCAT' and 'CONCAT_first' in rows:
                first = outputs(spec,rows,['CONCAT_first'])['CONCAT_first']
                placement.check_compatibility(first['hardware'],expected,family,'CONCAT_first')
                options['segment'] = first['output']
            fit = run.execute(key,parallel.DEVICES,replay_command=child_command(spec,key,n),guard=guard,**options)
            if key=='C03' and 'CONCAT_first' in rows:
                checked = {}
                qualification.equal(*(run.state(k,run.verify(k,checked)['selected']) for k in ('R00','C03')))
            output = fit['content_hash']
        guard()
    c.require(cp.load(s.root(spec),spec['content_hash'])==spec,'Release changed during the job')
    result = s.record(spec,'RESULT',key=key,attempt=n,hardware=hardware,output=output,
                      accepted=c.parse(folder/'accepted.json')['content_hash'])
    c.publish(folder/'result.json',result)
    return result['content_hash']


def finish(spec):
    rows = state(spec)
    run = runtime(spec)
    if spec['scope']==cp.TECH and 'recovery' in spec['data']['resources']:
        c.require(acceptance(spec,run)==c.parse(run.root/'accepted.json'),'Recovery acceptance changed')
        verified = registry.FITS
    else:
        verified = verify(spec,rows,run)
    if spec['scope']==cp.TECH:
        cp.check_qualification(run.root/'accepted.json',c.parse(run.root/'source.json'),
                               c.parse(run.root/'environment.json'),spec['data']['limits'],spec['data']['mode'])
    else:
        from .reporting import FILES
        refs = outputs(spec,rows,['report'])['report']['output']
        folders = list((run.root/'report').glob('*/results.json'))
        c.require(len(folders)==1,'Missing or ambiguous report')
        c.require(set(refs)==FILES=={p.name for p in folders[0].parent.iterdir()},'Incomplete report')
        for k,ref in refs.items():
            c.verify(folders[0].parent,ref,k)
        doc = c.read(folders[0],'REPORT',run.scope,run.source,verified)
        c.require(doc['content_hash']==folders[0].parent.name and
                  {k:v['receipt'] for k,v in doc['data']['fits'].items()}==verified,'Wrong report closure')
    return dict(verified=len(verified),scope=run.scope,epochs=len(verified)*run.cfg['epochs'])
