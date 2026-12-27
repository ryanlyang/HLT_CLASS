"""Execution-only continuation after the gpu3003 ECC health-check failure."""
import math
import os
from pathlib import Path
import re
import subprocess
import time

from ..data.cache_contracts import write_immutable_json
from ..run2_campaign import dense_execution as dense
from . import contracts as c, oscar, data, training, banks, reporting, parents

COMMIT='4e435357d161151d8706f59a8c6c4ff5c36ec9fd'
ORIGINAL='cd883901d6bdde841ab8d4c355e0d4d4536ab480d5caf83a94fb484b73804864'
FAILED='11389546'
EXCLUDE='gpu3003,gpu3105'
TASKS=('W5','W10','W20','W50','report')
PREFIX='r2t02r_'
WORKER='sbatch/run_run2_t02_recovery.sh'
REQUIRED=(WORKER,'scripts/run2_t02_recovery.py','src/hlt_classification/run2_t02/recovery.py',
          'tests/test_run2_t02_recovery.py','docs/contracts/RUN2_T02_ECC_RECOVERY.md',
          'docs/RUN2_T02_ECC_RECOVERY_OSCAR_RUNBOOK.md')


def read(path,kind,bindings=None):
    return c.read(path,'ECC_RECOVERY_'+kind,bindings)


def publish(path,kind,bindings=None,**fields):
    return c.publish(path,'ECC_RECOVERY_'+kind,bindings,**fields)


def source(commit):
    src=oscar.site.source(commit)
    tracked=set(oscar.site._run(['git','-C',src['project'],'ls-files']).splitlines())
    if not set(REQUIRED).issubset(tracked):raise ValueError('Recovery files missing from exact pushed source')
    return dict(src,recovery_files={p:c.sha256_file(Path(src['project'])/p) for p in REQUIRED})


def science_compatibility(original):
    checkout=dense._checkout(original['source'])
    for name,digest in original['source']['t02_files'].items():
        if name.endswith(('.py','.sh')) and c.sha256_file(oscar.PROJECT/name)!=digest:
            raise ValueError('Original T02 code changed: '+name)
    current=dense.scientific_source(oscar.PROJECT)
    if dense.scientific_source(checkout)!=current:
        raise ValueError('Original Run2 scientific implementation changed')
    return dict(original=original['source'],base_science=current,
                t02_code={k:v for k,v in original['source']['t02_files'].items() if k.endswith(('.py','.sh'))})


def old_qualification(original):
    # Import through the old source path so its closed source inventory still
    # means precisely what the original registered SPEC recorded.
    code=("import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]+'/src');"
          "from hlt_classification.run2_t02 import contracts as c,oscar;"
          "s=c.read(Path(sys.argv[2])/'campaign_spec.json','SPEC');oscar.validate(s);"
          "print(json.dumps({'spec':s['content_hash'],'qualification':s['qualification']['content_hash']}))")
    result=subprocess.run([str(oscar.site.RUNTIME/'bin/python'),'-I','-u','-B','-c',code,
                           original['source']['project'],original['root']],text=True,capture_output=True)
    if result.returncode:
        raise RuntimeError('Original qualification replay failed:\n'+result.stderr[-6000:])
    import json
    proof=json.loads(result.stdout.splitlines()[-1])
    if proof!=dict(spec=original['content_hash'],qualification=original['qualification']['content_hash']):
        raise ValueError('Original qualification replay differs')
    return proof


def original_jobs(original):
    root=Path(original['root'])
    if {p.name for p in root.glob('submit_*') if p.is_dir()}!={'submit_1'}:
        raise ValueError('Expected the original single submission attempt')
    ledger=c.read(root/'submit_1/ledger.json','LEDGER',dict(spec=original['content_hash']))
    if set(ledger['jobs'])!=set(oscar.dependencies(original)) or ledger['jobs']['W5']!=FAILED:
        raise ValueError('Original failed job/ledger differs')
    remaining=set(TASKS)
    for task,job in ledger['jobs'].items():
        oscar.accepted(original,task,1,job)
        oscar.terminal(original,task,job,success=task not in remaining)
    allocation=oscar.site._run(['sacct','-S','now-60days','-n','-X','-P','-j',FAILED,
                                '-o','JobIDRaw,State%40,ExitCode,NodeList%80']).split('|')
    if allocation[:4]!=[FAILED,'FAILED','1:0','gpu3003']:
        raise ValueError('Failed ECC allocation state/node differs')
    path=root/('W5-'+FAILED+'.out');text=path.read_text(encoding='utf-8',errors='replace')
    if ('uncorrectable ECC error' not in text or 'gpu3003' not in text
            or (root/'submit_1/W5.started').exists()):
        raise ValueError('Failure is not the reported pre-training gpu3003 ECC incident')
    return ledger,dict(job=FAILED,node='gpu3003',path=str(path),payload=c.ref(path))


def basis(root,*,qualification=True):
    root=Path(root);original=c.read(root/'campaign_spec.json','SPEC')
    if (original['content_hash']!=ORIGINAL or original['source']['commit']!=COMMIT
            or original['root']!=str(root) or root.resolve()!=root or original['mode']!='full'
            or original['recipe']!=c.recipe('full') or original['policy']!=c.policy()
            or original['environment']!=oscar.site.environment() or original['final_test_accessed'] is not False):
        raise ValueError('Unexpected original qualified full campaign')
    compat=science_compatibility(original)
    if qualification:old_qualification(original)
    ledger,failure=original_jobs(original)
    print('Authenticating preserved tree cache, T02, bank and W1...',flush=True)
    tc=data.cache(original);train=data.load(original,tc,'train')
    teacher=training.completed(original,tc,'T02')
    bank,_=banks.read(original,tc,teacher,train)
    w1=training.completed(original,tc,'W1',bank)
    kept=dict(seal=tc,T02=teacher,bank=bank,W1=w1)
    for task,value in kept.items():
        job=ledger['jobs'][task]
        if value['job']!=dict(id=job,attempt=1):raise ValueError('Preserved job binding differs: '+task)
        done=c.read(root/'submit_1'/(task+'.complete.json'),'COMPLETION',dict(spec=ORIGINAL))
        if done['task']!=task or done['job']!=value['job'] or done['result']!=value['content_hash']:
            raise ValueError('Preserved completion receipt differs: '+task)
    evidence=c.record('ECC_RECOVERY_BASIS',dict(original=ORIGINAL),
        compatibility=compat,ledger=ledger['content_hash'],failure=failure,
        preserved={k:v['content_hash'] for k,v in kept.items()})
    return original,tc,bank,w1,evidence


def progress(original,tc,bank):
    result={}
    for task in TASKS[:-1]:
        folder=Path(original['root'])/task
        if (folder/'training_report.json').exists():
            fit=training.completed(original,tc,task,bank)
            result[task]=dict(epochs=20,fit=fit['content_hash'])
        else:
            rows,_=training.history(folder,training.parents(original,tc,task,bank),original['recipe'],task)
            result[task]=dict(epochs=len(rows),fit=None)
    return result


def budget(original,w1,state):
    remaining=sum(20-state[t]['epochs'] for t in TASKS[:-1] if state[t]['fit'] is None)
    n=sum(c.base.QUOTAS['validation'])
    # Existing caches and frozen banks are read-only: no bulk scratch copy.
    home=math.ceil((1.3*remaining*w1['epoch_checkpoint_bytes']+n*6*4*8+2*2**30)/2**30)
    return dict(required_home_gib=max(2,home),required_scratch_gib=1,
                fit_hours={t:original['qualification']['resources']['fit_hours'][t] for t in TASKS[:-1]},
                memory_mib=192000)


def specification(commit,parent_root,run='r1'):
    if not re.fullmatch(r'r[1-9][0-9]*',run):raise ValueError('Expected an rN recovery name')
    src=source(commit);env=oscar.site.environment()
    original,tc,bank,w1,evidence=basis(parent_root)
    state=progress(original,tc,bank)
    if any(v['epochs'] or v['fit'] is not None for v in state.values()):
        raise ValueError('Initial recovery expects W5/W10/W20/W50 unstarted')
    root=oscar.site.BASE/'checkpoints'/('run2_t02_ecc_recovery_'+commit[:8]+'_'+run)
    return c.record('ECC_RECOVERY_SPEC',dict(original=ORIGINAL,trees=tc['content_hash'],bank=bank['content_hash']),
        root=str(root),parent_root=str(parent_root),run=run,source=src,environment=env,basis=evidence,
        tasks=list(TASKS),exclude=EXCLUDE,initial_progress=state,resources=budget(original,w1,state),
        original_qualification=original['qualification']['content_hash'],final_test_accessed=False,
        evaluation_scope='development_validation',scientific_recipe='unchanged')


def policy(spec):
    expected=oscar.site.BASE/'checkpoints'/('run2_t02_ecc_recovery_'+spec['source']['commit'][:8]+'_'+spec['run'])
    if (not re.fullmatch(r'r[1-9][0-9]*',spec['run']) or spec['root']!=str(expected)
            or expected.resolve()!=expected or spec['tasks']!=list(TASKS)
            or spec['exclude']!=EXCLUDE or spec['final_test_accessed'] is not False
            or spec['scientific_recipe']!='unchanged' or spec['evaluation_scope']!='development_validation'):
        raise ValueError('Changed ECC recovery policy/root')


def commands(spec):
    out={}
    for task in TASKS:
        gpu=task!='report';hours=spec['resources']['fit_hours'][task] if gpu else 12
        cmd=['sbatch','--parsable','--no-requeue','--nodes=1','--ntasks=1','--export=NONE','--account=default',
             '--partition='+('gpu' if gpu else 'batch'),'--cpus-per-task='+('6' if gpu else '4'),
             '--mem='+('192000M' if gpu else '64000M'),'--time='+str(hours)+':00:00',
             '--job-name='+PREFIX+task,'--chdir='+spec['source']['project'],
             '--output='+str(Path(spec['root'])/(task+'-%j.out'))]
        if gpu:cmd+=['--qos=norm-gpu','--gres=gpu:l40s:1','--exclude='+EXCLUDE]
        out[task]=cmd+[(Path(spec['source']['project'])/WORKER).as_posix(),spec['source']['project'],
                       spec['root'],str(oscar.site.RUNTIME),task]
    return out


def command(template,deps,attempt):
    pos=next(i for i,x in enumerate(template) if x.endswith('/'+WORKER))
    extra=[] if not deps else ['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
    return template[:pos]+extra+template[pos:]+[str(attempt)]


def accepted(spec,task,attempt,job):
    folder=Path(spec['root'])/f'submit_{attempt}'
    plan=read(folder/'review.json','REVIEW',dict(spec=spec['content_hash']))
    row=read(folder/(task+'.json'),'JOB',dict(review=plan['content_hash']))
    request=read(folder/(task+'.request.json'),'REQUEST',dict(review=plan['content_hash']))
    previous=TASKS[TASKS.index(task)-1] if task!=TASKS[0] else None
    deps=[] if previous is None else [read(folder/(previous+'.json'),'JOB')['job']]
    if (plan['commands']!=commands(spec) or plan['attempt']!=attempt or row['task']!=task
            or row['job']!=job or row['attempt']!=attempt or row['dependencies']!=deps
            or request['command']!=command(commands(spec)[task],deps,attempt)):
        raise ValueError('Unbound ECC recovery execution')
    return row


def terminal(task,job):
    out=oscar.site._run(['sacct','-S','now-60days','-n','-X','-P','-j',job,
                         '-o','JobIDRaw,JobName%80,User,State%40,ExitCode'])
    f=out.split('|');states={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','PREEMPTED','NODE_FAIL'}
    if len(out.splitlines())!=1 or len(f)<5 or f[:3]!=[job,PREFIX+task,'rlyang'] or f[3].split()[0] not in states:
        raise ValueError('Recovery job is not terminal: '+out)


def review(spec,home_gib,scratch_gib,attempt=1,execute=None):
    oscar._site();policy(spec)
    if type(attempt) is not int or not 1<=attempt<=20:raise ValueError('Invalid attempt')
    if spec['source']!=source(spec['source']['commit']) or spec['environment']!=oscar.site.environment():
        raise ValueError('Recovery source/runtime changed')
    original,tc,bank,w1,evidence=basis(spec['parent_root'])
    if evidence!=spec['basis'] or spec['parents']!=dict(original=ORIGINAL,trees=tc['content_hash'],bank=bank['content_hash']):
        raise ValueError('Recovery parents changed')
    if (spec['resources']!=budget(original,w1,spec['initial_progress'])
            or spec['original_qualification']!=original['qualification']['content_hash']):
        raise ValueError('Recovery resource/qualification binding changed')
    root=Path(spec['root']);folder=root/f'submit_{attempt}'
    if attempt==1 and progress(original,tc,bank)!=spec['initial_progress']:
        raise ValueError('Initial progress changed before recovery submission')
    for number in range(1,attempt):
        ledger=read(root/f'submit_{number}/ledger.json','LEDGER',dict(spec=spec['content_hash']))
        if set(ledger['jobs'])!=set(TASKS):raise ValueError('Partial submission needs reconciliation')
        for task,job in ledger['jobs'].items():accepted(spec,task,number,job);terminal(task,job)
    need=spec['resources']
    import shutil,json
    print('RECOVERY_RESOURCE_BUDGET '+json.dumps(need,sort_keys=True),flush=True)
    for path,key,available in ((oscar.site.BASE,'required_home_gib',home_gib),(oscar.site.SCRATCH,'required_scratch_gib',scratch_gib)):
        if available<need[key] or shutil.disk_usage(path).free<need[key]*2**30:
            raise ValueError('Insufficient unreserved quota: '+key+' requires '+str(need[key]))
    if (folder/'claimed').exists() or (root/f'submit_{attempt+1}').exists():raise FileExistsError('Attempt already submitted')
    if execute is None and attempt==1:write_immutable_json(root/'recovery_spec.json',spec)
    if read(root/'recovery_spec.json','SPEC')!=spec:raise ValueError('Changed recovery spec')
    plan=c.record('ECC_RECOVERY_REVIEW',dict(spec=spec['content_hash']),attempt=attempt,commands=commands(spec))
    if execute is None:
        for task,cmd in commands(spec).items():
            print(task+' '+oscar.site._run([cmd[0],'--test-only',*cmd[1:],str(attempt)]),flush=True)
        write_immutable_json(folder/'review.json',plan)
        print('REVIEW '+plan['content_hash']+' | no jobs submitted',flush=True);return plan
    if execute!=plan['content_hash'] or read(folder/'review.json','REVIEW')!=plan:
        raise PermissionError('Supply the exact reviewed recovery hash')
    (folder/'claimed').mkdir();jobs={}
    for task,template in commands(spec).items():
        deps=list(jobs.values())[-1:];cmd=command(template,deps,attempt)
        publish(folder/(task+'.request.json'),'REQUEST',dict(review=execute),command=cmd)
        job=oscar.site._run(cmd).split(';')[0]
        if not re.fullmatch(r'[1-9][0-9]*',job):raise RuntimeError('Ambiguous submission; inspect the request journal')
        publish(folder/(task+'.json'),'JOB',dict(review=execute),task=task,attempt=attempt,job=job,dependencies=deps)
        jobs[task]=job;print('QUEUED '+task+' '+job,flush=True)
    return publish(folder/'ledger.json','LEDGER',dict(spec=spec['content_hash']),jobs=jobs,review=execute)


def worker(root,task,attempt):
    root=Path(root);spec=read(root/'recovery_spec.json','SPEC');policy(spec);oscar._site()
    if (task not in TASKS or spec['source']!=source(spec['source']['commit'])
            or spec['environment']!=oscar.site.environment() or os.environ.get('SLURM_JOB_NAME')!=PREFIX+task
            or any(n in os.environ.get('SLURM_JOB_NODELIST','') for n in EXCLUDE.split(','))):
        raise ValueError('Unexpected recovery source, runtime, node or job')
    job=dict(id=os.environ['SLURM_JOB_ID'],attempt=attempt)
    for _ in range(30):
        if (root/f'submit_{attempt}'/(task+'.json')).exists():break
        time.sleep(1)
    accepted(spec,task,attempt,job['id'])
    device=None
    if task!='report':
        import torch
        device=oscar.site.gpu_device();torch.ones(1,device=device).add_(1);torch.cuda.synchronize(device)
    original,tc,bank,w1,evidence=basis(spec['parent_root'],qualification=False)
    if evidence!=spec['basis']:raise ValueError('Preserved recovery basis changed')
    (root/f'submit_{attempt}'/(task+'.started')).mkdir()
    parent,population,fits,_=parents.reuse(original['parent_root'],spec['environment'],original['parent_evidence'])
    if task=='report':result=reporting.run(original,tc,parent,fits)
    else:result=training.fit(original,tc,parent,population,fits,task,device,job)
    publish(root/f'submit_{attempt}'/(task+'.complete.json'),'COMPLETION',
            dict(spec=spec['content_hash'],original=ORIGINAL),task=task,job=job,result=result['content_hash'],
            final_test_accessed=False,scientific_recipe='unchanged')
