"""Slurm exchange journal. An uncertain submission stays blocked pending reconciliation."""
from pathlib import Path
import getpass
import os
import re
import subprocess
import time

from . import contracts as c, campaign as cp, placement, restart, resources as r

FAILED = {'FAILED','CANCELLED','TIMEOUT','PREEMPTED','OUT_OF_MEMORY','BOOT_FAIL','NODE_FAIL','DEADLINE'}


def root(spec):
    return Path(spec['data']['root'])


def record(spec,kind,**fields):
    return c.record(kind,spec['scope'],spec['source'],dict(spec=spec['content_hash']),**fields)


def read(spec,path,kind):
    return c.read(path,kind,spec['scope'],spec['source'],dict(spec=spec['content_hash']))


def token(spec):
    return ('QUALIFY_' if spec['scope']==cp.TECH else 'SCIENCE_')+cp.plan(spec)['content_hash']


def approved(spec):
    path = root(spec)/'approval.json'
    c.require(c.parse(path)==record(spec,'APPROVAL',token=token(spec)),'Missing approval')


def history(spec,key):
    parent = root(spec)/'attempts'/key
    items = sorted(parent.glob('*'),key=lambda x:int(x.name))
    c.require([f.name for f in items]==[str(i+1) for i in range(len(items))],'Attempt sequence changed')
    return items


def propose(spec,key,n,deps):
    c.require(all(re.fullmatch('[1-9][0-9]*',x) for x in deps),'Invalid dependency ID')
    return record(spec,'INTENT',key=key,attempt=n,dependencies=list(deps),argv=cp.command(spec,key,n,deps))


def seal(spec,intent,folder,job):
    c.require(re.fullmatch('[1-9][0-9]*',job),'Invalid accepted job ID')
    return c.publish(folder/'accepted.json',record(spec,'ACCEPTED',intent=intent['content_hash'],job=job,
                     response=c.ref(folder/'response.json') if (folder/'response.json').exists() else None))


def issue(spec,key,n,deps=()):
    folder = cp.folder_for(spec,key,n)
    folder.mkdir(parents=True,exist_ok=False)
    obj = c.publish(folder/'intent.json',propose(spec,key,n,deps))
    env = {k:v for k,v in os.environ.items() if not k.startswith(('SBATCH_','SLURM_'))}
    res = subprocess.run(obj['data']['argv'],text=True,capture_output=True,check=False,env=env,timeout=90)
    c.publish(folder/'response.json',record(spec,'RESPONSE',intent=obj['content_hash'],
              stdout=res.stdout,stderr=res.stderr,exit=res.returncode))
    match = re.fullmatch(r'([1-9][0-9]*)(?:;[a-zA-Z0-9_.-]+)?',res.stdout.strip())
    c.require(res.returncode==0 and match,'Uncertain submission. Inspect '+str(folder))
    job = match[1]
    seal(spec,obj,folder,job)
    print(key,'attempt',n,'accepted',job,flush=True)
    return job


def _sacct(jobs):
    if not jobs:
        return {}
    text = subprocess.check_output(['sacct','-n','-X','-P','-j',','.join(jobs),
             '--format=JobIDRaw,User,JobName%90,Comment%100,State%60,ExitCode'],text=True,timeout=45)
    records = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        job,user,name,comment,status,code = line.strip().split('|')
        c.require(job in jobs and job not in records and user==getpass.getuser(),'Ambiguous scheduler accounting')
        state = status.split()[0]
        records[job] = dict(job=job,name=name,comment=comment,state=state,code=code)
    return records


def accounting(jobs):
    """Keep sacct authoritative for state and exit code, including on every terminal row.

    Slurm can store Comment only at job completion. Get a missing live tag from
    the controller in one query per wave. Never invent it from the intent, replace
    a conflicting value, or persist a controller response as evidence of success.
    """
    records = _sacct(jobs)
    live = {'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED','RESIZING'}
    absent = {'','(null)','N/A'}
    missing = {job for job,row in records.items()
               if row['state'] in live and row['comment'] in absent}
    if not missing:
        return records
    owner = getpass.getuser()
    text = subprocess.check_output(['squeue','--noheader','--user='+owner,
                                    '--format=%i|%u|%j|%k'],text=True,timeout=45)
    found = set()
    for line in text.splitlines():
        fields = line.split('|',3)
        job = fields[0]
        if job not in missing:
            continue
        c.require(len(fields)==4 and job not in found,'Ambiguous live Slurm row for '+job)
        _,user,name,comment = fields
        row = records[job]
        c.require(user==owner and name==row['name'] and comment not in absent,
                  f'Live Slurm identity missing or inconsistent for {job} ({row["state"]})')
        row['comment'] = comment
        found.add(job)
    # The job may have finished after sacct's first snapshot. Require a new,
    # complete record for the exact ID. Do not turn a vanished job into success.
    lost = missing-found
    if lost:
        refreshed = _sacct(sorted(lost))
        for job in lost:
            row = refreshed.get(job)
            c.require(row and row['name']==records[job]['name'] and row['comment'] not in absent,
                      'Cannot verify Slurm identity after live lookup for '+job)
            records[job] = row
    return records


def check_identity(intent,account):
    argv = intent['data']['argv']
    opts = dict(x.split('=',1) for x in argv if x.startswith('--') and '=' in x)
    for field,option in [('name','--job-name'),('comment','--comment')]:
        c.require(account[field]==opts[option],
                  f"Slurm job {account.get('job','(live)')} {account.get('state','')} "
                  f"{field} differs: expected {opts[option]!r}, observed {account[field]!r}")


def authenticate(spec,key,folder):
    n = int(folder.name)
    obj = read(spec,folder/'intent.json','INTENT')
    c.require(obj==propose(spec,key,n,obj['data']['dependencies']),'Altered scheduler intent')
    acc = read(spec,folder/'accepted.json','ACCEPTED')['data']
    c.require(re.fullmatch('[1-9][0-9]*',acc['job']) and acc['intent']==obj['content_hash'],'Wrong acceptance')
    if acc['response']:
        c.verify(folder,acc['response'],'response.json')
    return acc['job'],obj


def job_info(job):
    info = subprocess.check_output(['scontrol','show','job','-o',job],text=True,timeout=30)
    return dict(x.split('=',1) for x in info.split() if '=' in x)


def matching_jobs(folder,intent):
    """Check both scheduler views even when the caller knows one exact ID."""
    argv = intent['data']['argv']
    opts = dict(x.split('=',1) for x in argv if x.startswith('--') and '=' in x)
    name,comment = opts['--job-name'],opts['--comment']
    owner = getpass.getuser()
    # Time limits search cost only. It is never a scientific identity.
    start = time.strftime('%Y-%m-%d',time.localtime((folder/'intent.json').stat().st_mtime-86400))
    history = subprocess.check_output(['sacct','-n','-X','-P','--user='+owner,'--name='+name,
             '--starttime='+start,'--format=JobIDRaw,User,JobName%90,Comment%100'],text=True,timeout=45)
    jobs = set()
    for line in history.splitlines():
        if line.strip():
            job,user,title,tag = line.strip().split('|')
            if (user,title,tag)==(owner,name,comment):
                c.require(job.isdigit() and job not in jobs,'Ambiguous accounting rows')
                jobs.add(job)
    live = subprocess.check_output(['squeue','--noheader','--user='+owner,'--name='+name,
                                    '--format=%i|%k'],text=True,timeout=45)
    for line in live.splitlines():
        if not line.strip():
            continue
        job,tag = line.strip().split('|')
        if tag!=comment:
            continue
        c.require(job.isdigit(),'Ambiguous live allocation')
        fields = job_info(job)
        c.require(fields['JobId']==job and fields['Comment']==comment and fields['JobName']==name
                  and fields['Command']==argv[-6] and fields['WorkDir']==opts['--chdir']
                  and fields['StdOut']==opts['--output'].replace('%j',job),'Unexpected live job binding')
        jobs.add(job)
    return jobs


def reconcile(spec,key,job):
    """Recover an accepted job after e.g. a lost submission response. Never resubmits."""
    c.require(key in {*cp.graph(spec),'release'} and re.fullmatch('[1-9][0-9]*',job),
              'Expected one exact task and numeric Slurm ID')
    with restart.exclusive(root(spec)/'submission'):
        approved(spec)
        folder = history(spec,key)[-1]
        c.require(not any((folder/k).exists() for k in ('accepted.json','rejected.json')),
                  'Attempt has already been resolved')
        intent = read(spec,folder/'intent.json','INTENT')
        c.require(intent==propose(spec,key,int(folder.name),intent['data']['dependencies']),'Wrong attempt')
        c.require(matching_jobs(folder,intent)=={job},'Need exactly one matching submission')
        check_identity(intent,accounting([job])[job])
        return seal(spec,intent,folder,job)


def reject(spec,key,proof,approval):
    """A site/operator can resolve proven non-acceptance after an interrupted exchange."""
    c.require(key in {*cp.graph(spec),'release'},'Unknown attempt')
    with restart.exclusive(root(spec)/'submission'):
        approved(spec)
        folder = history(spec,key)[-1]
        c.require(not (folder/'accepted.json').exists(),'Cannot reject an accepted job')
        path = folder/'intent.json'
        if not path.exists():
            # mkdir is before the journal sync. No call can precede the journal.
            c.require(not list(folder.iterdir()),'Incomplete scheduler journal')
            c.publish(path,propose(spec,key,int(folder.name),[]))
        evidence = c.parse(proof)
        intent = read(spec,path,'INTENT')
        c.require(intent==propose(spec,key,int(folder.name),intent['data']['dependencies']),'Wrong attempt')
        c.require(evidence['intent']==intent['content_hash'] and
                  evidence['confirmed_not_accepted'] is True and evidence['accounting_review']
                  and evidence['queue_review'] and evidence['operator']==getpass.getuser()
                  and approval=='REJECT_'+c.digest(evidence),'Require reviewed non-acceptance evidence')
        c.require(not matching_jobs(folder,intent),'Matching Slurm record exists')
        obj = record(spec,'REJECTED',folder=str(folder),intent=c.ref(path),evidence=evidence)
        return c.publish(folder/'rejected.json',obj)


def result(spec,key,folder):
    item = read(spec,folder/'result.json','RESULT')
    c.require(item['data']['key']==key and item['data']['attempt']==int(folder.name)
              and item['data']['accepted']==c.parse(folder/'accepted.json')['content_hash'],'Wrong worker result')
    return item['data']


def state(spec,*,persist=False):
    rows,pending,events = {},{},{}
    for key in [*cp.graph(spec),'release']:
        attempts = history(spec,key)
        row = rows[key] = dict(state='new',attempt=len(attempts))
        if not attempts:
            continue
        f = attempts[-1]
        if not (f/'accepted.json').exists():
            row['state'] = 'uncertain'
            row['intent'] = (read(spec,f/'intent.json','INTENT') if (f/'intent.json').exists()
                             else propose(spec,key,len(attempts),[]))['content_hash']
            if (f/'rejected.json').exists():
                rej = read(spec,f/'rejected.json','REJECTED')['data']
                c.require(rej['folder']==str(f) and rej['intent']==c.ref(f/'intent.json'),
                          'Invalid operator rejection')
                row['state'] = 'failed'
            continue
        job,intent = authenticate(spec,key,f)
        c.require(job not in pending,'Duplicate Slurm job')
        pending[job] = key,f,intent
        row['job'] = job
        if (f/'outcome.json').exists():
            events[job] = read(spec,f/'outcome.json','OUTCOME')['data']['accounting']
    events.update(accounting([j for j in pending if j not in events]))
    for job,(key,f,intent) in pending.items():
        row = rows[key]
        row['state'] = 'active'
        if job not in events:
            continue
        event = events[job]
        check_identity(intent,event)
        c.require(event['job']==job,'Mismatched job')
        row['slurm'] = event['state']
        if row['slurm'] in FAILED|{'COMPLETED'}:
            if persist:
                c.publish(f/'outcome.json',record(spec,'OUTCOME',accounting=event))
            row['state'] = 'failed'
            if row['slurm']=='COMPLETED' and event['code']=='0:0' and (f/'result.json').is_file():
                result(spec,key,f)
                row['state'] = 'done'
    return rows


def path_for(spec,rows,key):
    return cp.folder_for(spec,key,rows[key]['attempt'])


def recovery(spec,key):
    rows = state(spec)
    c.require(key in cp.graph(spec) and rows[key]['state']=='failed',
              'Only a confirmed failed attempt may be retried')
    i = rows[key]['attempt']+1
    return record(spec,'RECOVERY',root=str(root(spec)),key=key,previous=rows[key],
                  next=propose(spec,key,i,[]))


def reservation(spec,rows,active):
    budget = spec['data']['resources']
    if 'CONCAT_first' in active:
        active = [*active,'CONCAT']
    done = {k for k,v in rows.items() if v['state']=='done'}
    # Account occupied portions of each budget exactly once, including failed allocations.
    def occupied(folder):
        used = 0
        for p in folder.rglob('epoch-*.pt'):
            try:
                used += p.stat().st_size
            except FileNotFoundError:
                continue
        return used
    missing = set(budget['fits'])-done
    required = 0
    cache = budget['cache_bytes']
    for k in budget['fits']:
        folder = root(spec)/'fits'/k
        path = folder/'bank.npz'
        if k in budget['cache'] and k not in cp.registry.CORE and path.exists():
            cache = max(0,cache-path.stat().st_size)
        if k in missing:
            req = budget['fits'][k]
            required += max(0,req['durable']-sum((folder/file).stat().st_size
                    for file in ('selected.pt','validation.npz') if (folder/file).is_file()))
            if k in active:
                # The state allowance is three simultaneous generations.
                required += max(0,req['live']-occupied(folder/'live'))
    if spec['scope']==cp.TECH:
        used = sum((path_for(spec,rows,k)/'benchmark.npz').stat().st_size for k in done
                   if k.startswith(cp.TASK) and (path_for(spec,rows,k)/'benchmark.npz').exists())
        if 'accept' not in done:
            required += max(0,r.BENCHMARKS-used)
        required += sum((2 if k=='profile-Q07' else 1)*r.GIB for k in active if k not in budget['fits'])
    return required+cache+budget['helpers']


def ready(spec,rows,retry=None):
    graph = cp.graph(spec)
    waiting = [k for k in graph if rows[k]['state']=='new' or k==retry]
    return sorted((k for k in waiting if all(rows[p]['state']=='done' for p in graph[k])),key=cp.priority)


def advance(spec,*,approval=None,retry=None,helper=None):
    from .workflow import verify_parents
    d = spec['data']
    with restart.exclusive(root(spec)/'submission'):
        if approval is not None and retry is None:
            c.require(approval==token(spec),'Approval does not bind reviewed dry plan')
            c.publish(root(spec)/'approval.json',record(spec,'APPROVAL',token=approval))
        approved(spec)
        rows = state(spec,persist=True)
        c.require(not any(v['state']=='uncertain' for v in rows.values()),'Outstanding uncertain attempt')
        if helper is not None:
            c.require(rows['release']['attempt']==helper,'Superseded helper')
        else:
            c.require(rows['release']['state']!='active','Release already active')
        if retry:
            expected = recovery(spec,retry)
            c.require(approval=='RETRY_'+expected['content_hash'],'Review the current recovery plan')
            c.publish(root(spec)/'submission'/(expected['content_hash']+'.json'),expected)
        active = [k for k,v in rows.items() if k!='release' and v['state']=='active']
        c.require(not active,'Wave still running or accounting unknown. Check status before advancing.')
        available = ready(spec,rows,retry)
        if retry:
            c.require(retry in available and len(active)<d['limits']['writers'],'Retry unavailable')
            available = [retry]
        chosen = []
        counts = dict.fromkeys(placement.GRES,0)
        for key in available:
            if len(active)+len(chosen)>=d['limits']['writers']:
                break
            family = None if key in r.CPU_TASKS else placement.family(key)
            if family and counts[family]>=placement.PER_FAMILY:
                continue
            try:
                info = r.headroom(root(spec),d['limits'],reservation(spec,rows,[*active,*chosen,key]))
            except ValueError as exc:
                if str(exc)!='Insufficient unreserved disk quota' or not (active or chosen):
                    raise
                break
            chosen.append(key)
            if family:
                counts[family] += 1
        if chosen:
            verify_parents(spec,rows,chosen)
            receipt = record(spec,'RESERVATION',rows=rows,chosen=chosen,headroom=info)
            c.publish(root(spec)/'submission'/(receipt['content_hash']+'.json'),receipt)
        jobs = [rows[k]['job'] for k in active]
        for key in chosen:
            jobs.append(issue(spec,key,rows[key]['attempt']+1))
        if jobs and d['mode']=='auto' and (chosen or helper is None):
            issue(spec,'release',rows['release']['attempt']+1,jobs)
        return dict(submitted=chosen,jobs=jobs,failed=[k for k,v in rows.items() if v['state']=='failed'],
                    remaining=[k for k,v in rows.items() if v['state']=='new' and k not in chosen])


def allocation(spec,key,n):
    approved(spec)
    folder = cp.folder_for(spec,key,n)
    for _ in range(120):
        if (folder/'accepted.json').exists():
            break
        time.sleep(1)
    job,intent = authenticate(spec,key,folder)
    c.require(os.environ['SLURM_JOB_ID']==job and len(history(spec,key))==n,'Invalid attempt or Slurm ID')
    fields = job_info(job)
    argv = intent['data']['argv']
    check_identity(intent,dict(name=fields['JobName'],comment=fields['Comment']))
    c.require(fields['JobId']==job and fields['JobState']=='RUNNING' and fields['NumNodes']=='1'
              and fields['NumTasks']=='1' and fields['Account']=='default' and fields['QOS']=='normal'
              and '--partition='+fields['Partition'] in argv
              and fields['Command']==argv[-6] and fields['WorkDir']==spec['data']['project']
              and '--mem='+os.environ['SLURM_MEM_PER_NODE']+'M' in argv
              and fields['StdOut']==(folder/f'slurm-{job}.out').as_posix()
              and os.environ['SLURM_CPUS_PER_TASK']=='8','Unqualified allocation')
    if key not in r.CPU_TASKS:
        family = placement.family(key)
        expected = placement.GRES[family]
        node = fields.get('NodeList')
        c.require(isinstance(node,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',node)
                  and fields.get('BatchHost',node)==node and os.getenv('SLURMD_NODENAME',node)==node,
                  'Unexpected GPU allocation host')
        requested = cp.gpu_request(spec,key)
        c.require([x for x in argv if x.startswith(('--gres=','--exclude=','--nodelist='))]
                  ==requested,'GPU placement differs from typed request')
        c.require(all(x=='--nodelist='+node for x in requested if x.startswith('--nodelist=')),
                  'Allocation differs from the paired qualification host')
        gpu = [k.removeprefix('gres/') for k in fields.get('TresPerNode','').split(',')
               if k.removeprefix('gres/').startswith('gpu:')]
        c.require(gpu==[expected] and '--gres='+expected in argv,'Wrong typed GPU request')
    return folder


def status(spec):
    rows = state(spec)
    graph = cp.graph(spec)
    h,o = None,None
    for k in ('M0HLT','OFFLINE'):
        if k in rows and rows[k]['state']=='done':
            path = root(spec)/'fits'/k/'selected.json'
            auc = c.read(path,'SELECTED',spec['scope'],spec['source'])['data']['validation']['macro_ovr_auc']
            if k=='M0HLT':
                h = auc
            else:
                o = auc
    for k in graph:
        info = rows[k]
        info['missing'] = [p for p in graph[k] if rows[p]['state']!='done']
        if k not in cp.registry.FITS:
            continue
        folder = root(spec)/'fits'/k
        if not (folder/'parents.json').exists():
            continue
        binding = c.read(folder/'parents.json','PARENTS',spec['scope'],spec['source'])
        c.require(binding['parents']['spec']==spec['content_hash'] and binding['data']['id']==k,'Wrong binding')
        parents = dict(binding=binding['content_hash'])
        for i,path in enumerate(sorted((folder/'epochs').glob('*.json')),1):
            epoch = c.read(path,'EPOCH',spec['scope'],spec['source'],parents)
            v = epoch['data']
            c.require(v['epoch']==i and path.name==f'{i:02d}.json','Epoch chain differs')
            parents['previous'] = epoch['content_hash']
            auc = v['validation']['macro_ovr_auc']
            info.update(epoch=i,best=v['best'],last_auc=auc,provisional=info['state']!='done',
                        recovery=100*(auc-h)/(o-h) if o is not None and h is not None and o>h else None)
    active = [k for k in graph if rows[k]['state'] in ('active','uncertain')]
    return dict(tasks=rows,ready=ready(spec,rows),reserved_bytes=reservation(spec,rows,active))
