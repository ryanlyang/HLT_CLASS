"""Exact-source Oscar journals, technical qualification and gated whole-fit jobs."""
import math
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from ..data.cache_contracts import write_immutable_json
from ..run2_campaign import oscar as site, contracts as base, ema
from . import contracts as c, parents, data, training, banks, reporting, capacity

PROJECT=Path(__file__).resolve().parents[3]
WORKER='sbatch/run_run2_t02.sh'
AUTHORIZE='AUTHORIZE_RUN2_T02_FULL_SCIENCE_V1'
TECHNICAL='AUTHORIZE_RUN2_T02_TECHNICAL_V1'
REQUIRED=(WORKER,'scripts/run2_t02.py','scripts/queue_run2_t02.sh',
    'docs/plans/RUN2_T02_GRAPH_TEACHER_OSCAR_PLAN.md','docs/contracts/RUN2_T02_GRAPH_TEACHER.md',
    'docs/RUN2_T02_OSCAR_RUNBOOK.md','tests/test_run2_t02.py','tests/test_run2_t02_parents.py')


def source(commit):
    src=site.source(commit)
    if Path(src['project'])!=PROJECT:raise ValueError('Unexpected executing checkout')
    paths=set(REQUIRED)|{p.relative_to(PROJECT).as_posix() for p in Path(__file__).parent.glob('*.py')}
    paths|={'src/hlt_classification/run3_hydra/'+name for name in ('graphs.py','native.py','contracts.py')}
    tracked=set(site._run(['git','-C',str(PROJECT),'ls-files']).splitlines())
    if not paths.issubset(tracked):raise ValueError('T02 source files are not tracked at the pushed commit')
    return dict(src,t02_files={p:c.sha256_file(PROJECT/p) for p in sorted(paths)})


def roots(commit,mode,run):
    if mode not in ('benchmark','mini','full') or not re.fullmatch(r'r[1-9][0-9]*',run):
        raise ValueError('Expected benchmark/mini/full and r1-style run name')
    name='run2_t02_'+commit[:8]+'_'+run
    return site.BASE/'checkpoints'/name/mode,site.SCRATCH/'caches'/name/mode


def register(commit,mode,run,parent_root,benchmark=None,miniature=None):
    src=source(commit);env=site.environment()
    parent,population,fits,evidence=parents.authenticate(parent_root,env)
    root,cache=roots(commit,mode,run)
    proof=None
    if mode=='full':
        if benchmark is None or miniature is None:raise ValueError('Full registration requires benchmark and genuine miniature')
        proof=qualification(benchmark,miniature,src,env,evidence)
    spec=c.record('SPEC',dict(parent=parent['content_hash'],population=population['content_hash'],membership=base.MEMBERSHIP),
        root=str(root),cache=str(cache),mode=mode,run=run,source=src,environment=env,parent_root=str(parent_root),
        parent_evidence=evidence,policy=c.policy(),recipe=c.recipe(mode),ema=ema.policy(),
        qualification=proof,sources=len(data.old.foundation(parent['foundation'])['files']),
        final_test_accessed=False,evaluation_scope='development_validation')
    write_immutable_json(root/'campaign_spec.json',spec)
    print('REGISTERED '+str(root)+' '+spec['content_hash'],flush=True)
    return spec


def validate(spec,*,parent_check=True):
    root,cache=roots(spec['source']['commit'],spec['mode'],spec['run'])
    if (spec['source']!=source(spec['source']['commit']) or spec['environment']!=site.environment()
            or spec['root']!=str(root) or spec['cache']!=str(cache) or root.resolve()!=root or cache.resolve()!=cache
            or spec['recipe']!=c.recipe(spec['mode']) or spec['policy']!=c.policy() or spec['ema']!=ema.policy()
            or spec['final_test_accessed'] is not False or spec['evaluation_scope']!='development_validation'):
        raise ValueError('Changed T02 recipe, source, runtime or paths')
    result=None
    if parent_check:
        result=(parents.reuse(spec['parent_root'],spec['environment'],spec['parent_evidence'])
                if parent_check=='used' else parents.authenticate(spec['parent_root'],spec['environment']))
        parent,population,_,evidence=result
        if (evidence!=spec['parent_evidence'] or spec['parents']!=dict(parent=parent['content_hash'],population=population['content_hash'],membership=base.MEMBERSHIP)
                or spec['sources']!=len(data.old.foundation(parent['foundation'])['files'])):
            raise ValueError('Changed T02 scientific parents')
    if spec['mode']=='full':
        p=spec['qualification']
        if p is None or p!=qualification(p['benchmark_root'],p['miniature_root'],spec['source'],spec['environment'],spec['parent_evidence']):
            raise ValueError('Full resource qualification changed')
    elif spec['qualification'] is not None:raise ValueError('Technical evidence cannot carry a full qualification')
    return result


def dependencies(spec):
    sources=spec['sources'];graph={f'prepare_{i:02d}':[] for i in range(sources)}
    if spec['mode']=='benchmark':
        graph['benchmark_report']=list(graph);return graph
    graph['seal']=list(graph)
    if spec['mode']=='mini':
        graph['capacity']=['seal'];graph['T02_stop']=['capacity'];graph['T02']=['T02_stop']
    else:graph['T02']=['seal']
    graph['bank']=['T02'];previous='bank'
    for task in c.FITS[1:]:
        if spec['mode']=='mini' and task=='W1':
            graph['W1_stop']=[previous];previous='W1_stop'
        graph[task]=[previous];previous=task
    graph['report']=[previous]
    return graph


def resources(spec,task):
    cpu=task.startswith('prepare_') or task in ('seal','benchmark_report','report')
    if cpu:
        hours=48 if task.startswith('prepare_') else 12
        return dict(gpu=False,cpus=12 if task.startswith('prepare_') else 4,memory_mib=64000,hours=hours)
    hours=8 if spec['mode']=='mini' else spec['qualification']['resources']['fit_hours'][task]
    return dict(gpu=True,cpus=6,memory_mib=192000,hours=hours)


def commands(spec):
    out={}
    for task in dependencies(spec):
        r=resources(spec,task)
        cmd=['sbatch','--parsable','--no-requeue','--nodes=1','--ntasks=1','--export=NONE','--account=default',
             '--cpus-per-task='+str(r['cpus']),'--mem='+str(r['memory_mib'])+'M','--time='+str(r['hours'])+':00:00',
             '--partition='+('gpu' if r['gpu'] else 'batch'),'--job-name=r2t02_'+task,
             '--chdir='+spec['source']['project'],'--output='+str(Path(spec['root'])/(task+'-%j.out'))]
        if r['gpu']:cmd+=['--qos=norm-gpu','--gres=gpu:l40s:1','--exclude=gpu3105']
        out[task]=cmd+[(Path(spec['source']['project'])/WORKER).as_posix(),spec['source']['project'],spec['root'],str(site.RUNTIME),task]
    return out


def _command(template,deps,attempt):
    # Slurm options precede the script; its final argument is the journal attempt.
    pos=next(i for i,x in enumerate(template) if x.endswith('/'+WORKER))
    extra=[] if not deps else ['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
    return template[:pos]+extra+template[pos:]+[str(attempt)]


def budget(spec):
    if spec['mode']=='full':return spec['qualification']['resources']
    return dict(required_home_gib=6,required_scratch_gib=12 if spec['mode']=='benchmark' else 16)


def _site():
    if os.environ.get('USER')!='rlyang' or not re.search(r'(?m)^\s*ClusterName\s*=\s*slurmctld\s*$',site._run(['scontrol','show','config'])):
        raise PermissionError('Expected the authorized Oscar account/site')


def terminal(spec,task,job,success=False):
    out=site._run(['sacct','-S','now-60days','-n','-X','-P','-j',job,'-o','JobIDRaw,JobName%80,User,State%40,ExitCode'])
    fields=out.split('|')
    states={'COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','PREEMPTED','NODE_FAIL','DEPENDENCY_NEVER_SATISFIED'}
    if (len(out.splitlines())!=1 or len(fields)<5 or fields[:3]!=[job,'r2t02_'+task,'rlyang']
            or fields[3].split()[0] not in states or success and fields[3:5]!=['COMPLETED','0:0']):
        raise ValueError('Job is not in the required terminal state: '+out)


def accepted(spec,task,attempt,job):
    folder=Path(spec['root'])/f'submit_{attempt}'
    plan=c.read(folder/'review.json','REVIEW',dict(spec=spec['content_hash']))
    row=c.read(folder/(task+'.json'),'JOB',dict(review=plan['content_hash']))
    request=c.read(folder/(task+'.request.json'),'REQUEST',dict(review=plan['content_hash']))
    deps=[c.read(folder/(t+'.json'),'JOB')['job'] for t in dependencies(spec)[task]]
    if (plan['commands']!=commands(spec) or plan['attempt']!=attempt or plan['graph']!=dependencies(spec)
            or row['task']!=task or row['attempt']!=attempt or row['job']!=job or row['dependencies']!=deps
            or request['command']!=_command(commands(spec)[task],deps,attempt)):
        raise ValueError('Unbound T02 job/command')
    return row


def review(spec,home_gib,scratch_gib,attempt=1,execute=None,authorization=None):
    _site();validate(spec)
    if type(attempt) is not int or not 1<=attempt<=20:raise ValueError('Invalid attempt')
    root=Path(spec['root']);folder=root/f'submit_{attempt}'
    for number in range(1,attempt):
        ledger=c.read(root/f'submit_{number}/ledger.json','LEDGER',dict(spec=spec['content_hash']))
        if set(ledger['jobs'])!=set(dependencies(spec)):
            raise ValueError('Partial submission requires exact-job reconciliation, not a new attempt')
        for task,job in ledger['jobs'].items():accepted(spec,task,number,job);terminal(spec,task,job)
    need=budget(spec)
    print('RESOURCE_BUDGET '+json.dumps(need,sort_keys=True),flush=True)
    for path,key,available in ((site.BASE,'required_home_gib',home_gib),(site.SCRATCH,'required_scratch_gib',scratch_gib)):
        if available<need[key] or shutil.disk_usage(path).free<need[key]*2**30:
            raise ValueError('Insufficient unreserved quota for '+str(path)+': need '+str(need[key])+' GiB')
    if (folder/'claimed').exists() or (root/f'submit_{attempt+1}').exists():
        raise FileExistsError('Attempt already submitted or superseded')
    plan=c.record('REVIEW',dict(spec=spec['content_hash']),attempt=attempt,commands=commands(spec),graph=dependencies(spec),budget=need)
    if execute is None:
        for task,cmd in commands(spec).items():
            print(task+' '+site._run([cmd[0],'--test-only',*cmd[1:],str(attempt)]),flush=True)
        write_immutable_json(folder/'review.json',plan)
        print('REVIEW '+plan['content_hash']+' | no jobs submitted',flush=True);return plan
    expected=AUTHORIZE if spec['mode']=='full' else TECHNICAL
    if execute!=plan['content_hash'] or c.read(folder/'review.json','REVIEW')!=plan or authorization!=expected:
        raise PermissionError('Supply the exact review hash and phase authorization token')
    (folder/'claimed').mkdir();jobs={}
    for task,template in commands(spec).items():
        deps=[jobs[t] for t in dependencies(spec)[task]];command=_command(template,deps,attempt)
        c.publish(folder/(task+'.request.json'),'REQUEST',dict(review=execute),command=command)
        job=site._run(command).split(';')[0]
        if not re.fullmatch(r'[1-9][0-9]*',job):raise RuntimeError('Ambiguous submission reply; reconcile request before retrying')
        c.publish(folder/(task+'.json'),'JOB',dict(review=execute),task=task,attempt=attempt,job=job,dependencies=deps)
        jobs[task]=job;print('QUEUED '+task+' '+job,flush=True)
    return c.publish(folder/'ledger.json','LEDGER',dict(spec=spec['content_hash']),jobs=jobs,review=execute)


def benchmark_report(spec,parent,job):
    sources=[];m,plan=data.selection(spec,parent)
    for i,ref in enumerate(m['files']):
        row=c.read(Path(spec['cache'])/'benchmark_sources'/(str(i)+'.json'),'TREE_SOURCE',dict(spec=spec['content_hash'],source=ref['sha256']))
        if row['ordinary_rows']<128 or not row['benchmark']:raise ValueError('Insufficient dense source benchmark')
        total=sum(len(x) for x in plan[ref['sha256']].values())
        seconds=1.5*row['seconds']*total/row['ordinary_rows']
        # Extra full BLOCK workspace beyond the smaller dense probe windows.
        host=1.3*(row['parent_peak_bytes']+8*(row['worker_peak_bytes']+3*data.BLOCK*(149*5*8+149*2*2)))
        if row['parent_peak_bytes']<=0 or row['worker_peak_bytes']<=0 or host>.9*64000*1024**2:
            raise ValueError('Source preparation lacks safe measured host-memory evidence')
        sources.append(dict(source=i,rows=total,benchmark=row['content_hash'],projected_seconds=seconds,
                            scheduled_seconds=1.3*seconds+1200,projected_host_bytes=host))
    return c.publish(Path(spec['root'])/'benchmark.json','BENCHMARK',dict(spec=spec['content_hash']),
        sources=sources,job=job,workers=8,final_test_accessed=False,qualification_granted=False)


def _successful(spec,task,job):
    matches=[]
    for p in sorted(Path(spec['root']).glob('submit_*/ledger.json')):
        ledger=c.read(p,'LEDGER',dict(spec=spec['content_hash']))
        if ledger['jobs'].get(task)==job:
            attempt=int(p.parent.name.removeprefix('submit_'));accepted(spec,task,attempt,job)
            terminal(spec,task,job,success=True);matches.append(attempt)
    if len(matches)!=1:raise ValueError('Missing or duplicate successful execution binding')


def qualification(benchmark_root,miniature_root,src,env,parent_evidence):
    br=Path(benchmark_root);mr=Path(miniature_root)
    bs=c.read(br/'campaign_spec.json','SPEC');ms=c.read(mr/'campaign_spec.json','SPEC')
    for s,mode in ((bs,'benchmark'),(ms,'mini')):
        if (s['mode']!=mode or s['source']!=src or s['environment']!=env or s['parent_evidence']!=parent_evidence
                or s['recipe']!=c.recipe(mode) or s['policy']!=c.policy() or s['final_test_accessed'] is not False):
            raise ValueError('Resource evidence source, recipe or parent mismatch')
    bench=c.read(br/'benchmark.json','BENCHMARK',dict(spec=bs['content_hash']))
    _successful(bs,'benchmark_report',bench['job']['id'])
    if bench['workers']!=8 or bench['final_test_accessed'] is not False or len(bench['sources'])!=bs['sources']:
        raise ValueError('Incomplete or wrong CPU benchmark coverage')
    for i,row in enumerate(bench['sources']):
        source_row=c.read(Path(bs['cache'])/'benchmark_sources'/(str(i)+'.json'),'TREE_SOURCE')
        if row['source']!=i or source_row['content_hash']!=row['benchmark'] or source_row['benchmark'] is not True:
            raise ValueError('CPU source benchmark binding differs')
        _successful(bs,f'prepare_{i:02d}',source_row['job']['id'])
    tc=data.cache(ms);train=data.load(ms,tc,'train');tf=training.completed(ms,tc,'T02')
    bank,_=banks.read(ms,tc,tf,train);fits={'T02':tf}
    _successful(ms,'seal',tc['job']['id']);_successful(ms,'bank',bank['job']['id'])
    for task in c.FITS[1:]:fits[task]=training.completed(ms,tc,task,bank)
    result=c.read(mr/'results.json','RESULTS',dict(spec=ms['content_hash'],trees=tc['content_hash'],bank=bank['content_hash']))
    miniature=c.read(mr/'miniature.json','MINIATURE',dict(spec=ms['content_hash'],results=result['content_hash']))
    _successful(ms,'report',miniature['job']['id'])
    if miniature['fits']!={k:v['content_hash'] for k,v in fits.items()} or miniature['final_test_accessed'] is not False:
        raise ValueError('Miniature execution proof differs')
    cap=c.read(mr/'capacity.json','CAPACITY',dict(spec=ms['content_hash']))
    _successful(ms,'capacity',cap['job']['id'])
    if cap['batch']!=128 or cap['caps']!=[90,60] or cap['tree_internal_nodes']!=149 or cap['synthetic'] is not True or 'L40S' not in cap['device']:
        raise ValueError('Missing full-capacity production GPU probe')
    if result['fits']!={k:v['content_hash'] for k,v in fits.items()}:raise ValueError('Miniature report bindings differ')
    for task,fit in fits.items():
        _successful(ms,task,fit['job']['id'])
        if fit['device']['type']!='cuda' or 'L40S' not in fit['device']['name'] or fit['gpu_reserved_bytes']<=0 or fit['gpu_reserved_bytes']>40*2**30:
            raise ValueError('Miniature lacks safe measured L40S memory evidence')
    for task in ('T02','W1'):
        if fits[task]['restored_epoch']!=1:raise ValueError('Independent epoch restart was not exercised')
        first=c.read(mr/task/'epoch_01.json','EPOCH')
        _successful(ms,task+'_stop',first['job']['id'])
        if first['job']['id']==fits[task]['job']['id']:raise ValueError('Restart used the same process/job')
    # Conservative whole-fit projection, including both validation readouts and
    # native export replays. Full uses unique TRAIN only for teacher bank export.
    nt=sum(base.QUOTAS['train']);nv=sum(base.QUOTAS['validation']);mini=c.recipe('mini')
    tr=base.recipe('full')['draws_per_epoch']/mini['draws_per_epoch'];vr=nv/sum(mini['quotas']['validation'])
    hours={};seconds={}
    for task,fit in fits.items():
        projected=1.3*((fit['train_seconds']*tr+fit['checkpoint_seconds'])*10+
                       fit['validation_seconds']*vr*10+fit['replay_seconds']*vr)+1800
        # Each fit remains one job. No unsafe >96-hour extrapolation.
        h=max(4,math.ceil(projected/3600));hours[task]=h;seconds[task]=projected
        if h>96:raise ValueError('Measured '+task+' whole-fit projection exceeds 96h; revise resources and requalify')
    # Reuse measured T02 eval time for unique TRAIN target generation.
    bank_seconds=1.3*bank['seconds']*(nt/sum(mini['quotas']['train']))+1800
    hours['bank']=max(4,math.ceil(bank_seconds/3600))
    if hours['bank']>96 or max(x['scheduled_seconds'] for x in bench['sources'])>48*3600:
        raise ValueError('Tree preparation or frozen-bank export exceeds its allocation')
    fullrows=nt+nv
    pop=site._population(base.read(Path(ms['parent_root'])/'campaign_spec.json','SPEC'))
    host=2.2*pop['view_bytes']['hlt']+20*2**30
    student_gpu=max(cap['results']['W50']['gpu_reserved_bytes'],*(fits[t]['gpu_reserved_bytes'] for t in c.FITS[1:]))+(nt-sum(mini['quotas']['train']))*(3*134+128)*4+2*2**30
    if host>.9*192000*1024**2 or student_gpu>43*2**30 or cap['results']['T02']['gpu_reserved_bytes']>43*2**30:
        raise ValueError('Projected full HLT/bank host or GPU memory exceeds allocation')
    scratch=math.ceil((1.5*fullrows*(149*5*12+149*2*2*2+160)+nt*128*8+4*2**30)/2**30)
    home=math.ceil((1.5*sum(x['epoch_checkpoint_bytes'] for x in fits.values())*22+
                    nv*6*4*12+4*2**30)/2**30)
    budget=dict(required_home_gib=home,required_scratch_gib=scratch,fit_hours=hours,projected_seconds=seconds,
                prepared_source_hours=48,student_memory_mib=192000,
                projected_host_bytes=host,projected_student_gpu_bytes=student_gpu)
    return c.record('QUALIFICATION',dict(benchmark=bench['content_hash'],miniature=miniature['content_hash'],capacity=cap['content_hash']),
        benchmark_root=str(br),miniature_root=str(mr),source=src,parent=parent_evidence['content_hash'],
        resources=budget,quality_gate=False,final_test_accessed=False)


def worker(root,task,attempt):
    root=Path(root);spec=c.read(root/'campaign_spec.json','SPEC');_site()
    if task not in dependencies(spec) or os.environ.get('SLURM_JOB_NAME')!='r2t02_'+task or 'gpu3105' in os.environ.get('SLURM_JOB_NODELIST',''):
        raise PermissionError('Unexpected T02 worker task or job')
    job=dict(id=os.environ['SLURM_JOB_ID'],attempt=attempt)
    for _ in range(30):
        if (root/f'submit_{attempt}'/(task+'.json')).exists():break
        time.sleep(1)
    accepted(spec,task,attempt,job['id'])
    # Device health check precedes expensive parent/cache hashing.
    device=None
    if resources(spec,task)['gpu']:
        import torch
        device=site.gpu_device();torch.ones(1,device=device).add_(1);torch.cuda.synchronize(device)
    parent,population,fits,_=validate(spec,parent_check='used')
    marker=root/f'submit_{attempt}'/(task+'.started')
    marker.mkdir()
    if task.startswith('prepare_'):
        result=data.prepare_source(spec,parent,int(task.removeprefix('prepare_')),job,benchmark=spec['mode']=='benchmark')
    elif task=='benchmark_report':result=benchmark_report(spec,parent,job)
    elif task=='seal':result=data.seal(spec,parent,job)
    else:
        tc=data.cache(spec)
        if task=='capacity':result=capacity.run(spec,device,job)
        elif task=='bank':result=training.export_bank(spec,tc,device,job)
        elif task=='report':
            result=reporting.run(spec,tc,parent,fits)
            if spec['mode']=='mini':
                c.publish(root/'miniature.json','MINIATURE',dict(spec=spec['content_hash'],results=result['content_hash']),
                          job=job,fits=result['fits'],final_test_accessed=False,quality_gate=False)
        else:
            stage=task.removesuffix('_stop')
            result=training.fit(spec,tc,parent,population,fits,stage,device,job,
                                stop_after=1 if task.endswith('_stop') else None)
    c.publish(root/f'submit_{attempt}'/(task+'.complete.json'),'COMPLETION',dict(spec=spec['content_hash']),
              task=task,job=job,result=None if result is None else result['content_hash'],final_test_accessed=False)
