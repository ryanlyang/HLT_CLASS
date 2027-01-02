"""Independent exact-source technical and full Oscar refinement queues."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

from ..data.cache_contracts import write_immutable_json
from ..run2_t02 import oscar as oldsite, recovery, contracts as old
from . import contracts as c, inputs, training, qualification as certificates

PROJECT=Path(__file__).resolve().parents[3]
WORKER='sbatch/run_run2_t02_fine.sh'
AUTH_FULL='AUTHORIZE_RUN2_T02_FINE_FULL_V1'
REQUIRED=(WORKER,'scripts/run2_t02_fine.py','scripts/queue_run2_t02_fine.sh',
    'docs/plans/RUN2_T02_FINE_WEIGHT_OSCAR_PLAN.md','docs/contracts/RUN2_T02_FINE_WEIGHTS.md',
    'docs/RUN2_T02_FINE_WEIGHT_OSCAR_RUNBOOK.md','tests/test_run2_t02_fine.py',
    'src/hlt_classification/operations/run2_t02_fine_pivot.py','tests/test_run2_t02_fine_pivot.py')


def source(commit):
    src=oldsite.site.source(commit)
    paths=set(REQUIRED)|{p.relative_to(PROJECT).as_posix() for p in Path(__file__).parent.glob('*.py')}
    tracked=set(oldsite.site._run(['git','-C',src['project'],'ls-files']).splitlines())
    if Path(src['project'])!=PROJECT or not paths.issubset(tracked):raise ValueError('Missing exact pushed refinement source')
    return dict(src,fine_files={p:c.sha256_file(PROJECT/p) for p in sorted(paths)})


def locations(commit,mode,run):
    if mode!='full' or not re.fullmatch(r'r[1-9][0-9]*',run):raise ValueError('Expected full and rN')
    return oldsite.site.BASE/'checkpoints'/('run2_t02_fine_weights_'+commit[:8]+'_'+run)/mode


def budget(recipe,reuse):
    n=sum(recipe['quotas']['validation'])
    size=reuse['resources']['epoch_checkpoint_bytes']
    home=math.ceil((1.4*size*recipe['epochs']*len(c.FITS)+n*6*4*2*len(c.FITS)+2*2**30)/2**30)
    return dict(required_home_gib=max(3,home),required_scratch_gib=1)


def register(commit,run,prior_root):
    src=source(commit);env=oldsite.site.environment();retained=certificates.original(prior_root)
    parent_root=retained['parent_root']
    original,tc,bank,parent,population,fits,reuse=inputs.authenticate(parent_root)
    recipe=c.recipe('full');maps,_,_=inputs.row_maps(original,tc,recipe,reuse['content_hash'])
    proof=certificates.proof(prior_root,src,env,reuse,maps)
    root=locations(commit,'full',run)
    external={}
    for task in ('W100','W150'):
        job=certificates.pivot.JOBS[task]
        value=prior_job_state(task,job)
        external[task]=dict(job=job,state_at_registration=value,dependency=None if value in TERMINAL else job)
    spec=c.record('SPEC',dict(original=original['content_hash'],reuse=reuse['content_hash']),
        root=str(root),parent_root=parent_root,prior_root=str(prior_root),mode='full',run=run,
        source=src,environment=env,recipe=recipe,policy=c.policy(),reuse=reuse,role_maps=maps,
        qualification=proof,resources=budget(recipe,reuse),external=external,
        prior_recovery=retained['prior_recovery'],final_test_accessed=False,evaluation_scope='development_validation')
    write_immutable_json(root/'campaign_spec.json',spec)
    print('REGISTERED '+str(root)+' '+spec['content_hash'],flush=True)
    print('RESOURCE_BUDGET '+json.dumps(spec['resources'],sort_keys=True),flush=True);return spec


TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','PREEMPTED','NODE_FAIL'}


def prior_job_state(task,job):
    from ..run2_t02_refinement.control import state
    return state(task,job)


def validate(spec,*,full_check=True):
    c.validate_content_hash(spec,expected_contract=c.PREFIX+f'SPEC/v{c.VERSION}')
    root=locations(spec['source']['commit'],spec['mode'],spec['run'])
    if (spec['root']!=str(root) or root.resolve()!=root or spec['source']!=source(spec['source']['commit'])
            or spec['environment']!=oldsite.site.environment() or spec['recipe']!=c.recipe(spec['mode'])
            or spec['policy']!=c.policy() or spec['final_test_accessed'] is not False
            or spec['evaluation_scope']!='development_validation'):
        raise ValueError('Refinement source, recipe, runtime or policy changed')
    original,tc,bank,parent,population,fits,reuse=inputs.authenticate(spec['parent_root'],full_check=full_check,expected=spec['reuse'])
    maps,_,_=inputs.row_maps(original,tc,spec['recipe'],reuse['content_hash'])
    if (maps!=spec['role_maps'] or spec['resources']!=budget(spec['recipe'],reuse)
            or spec['parents']!=dict(original=original['content_hash'],reuse=reuse['content_hash'])):
        raise ValueError('Refinement role maps, resource budget or parents changed')
    if spec['qualification']!=certificates.proof(spec['prior_root'],spec['source'],spec['environment'],reuse,maps,full_check=full_check):
        raise ValueError('Fine qualification/source compatibility changed')
    if set(spec['external'])!={'W100','W150'}:raise ValueError('External job scope differs')
    for task,item in spec['external'].items():
        if item['job']!=certificates.pivot.JOBS[task] or item['dependency']!=(None if item['state_at_registration'] in TERMINAL else item['job']):
            raise ValueError('External dependency snapshot differs')
    return original,tc,bank,parent,population,fits,reuse


def dependencies(spec):
    tasks={};previous=None
    for task in c.FITS:
        tasks[task]=[] if previous is None else [previous];previous=task
    tasks['report']=[previous]
    return tasks


def commands(spec):
    out={}
    for task in dependencies(spec):
        gpu=task!='report'
        hours=spec['qualification']['fit_hours'][task] if gpu else 12
        cmd=['sbatch','--parsable','--no-requeue','--nodes=1','--ntasks=1','--export=NONE','--account=default',
             '--partition='+('gpu' if gpu else 'batch'),'--cpus-per-task='+('6' if gpu else '4'),
             '--mem='+('192000M' if gpu else '64000M'),'--time='+str(hours)+':00:00',
             '--job-name=r2t02n_'+task,'--chdir='+spec['source']['project'],
             '--output='+str(Path(spec['root'])/(task+'-%j.out'))]
        if gpu:cmd+=['--qos=norm-gpu','--gres=gpu:l40s:1','--exclude=gpu3003,gpu3105']
        external=spec['external'].get('W100' if task=='W25' else 'W150' if task=='report' else '')
        if external and external['dependency']:cmd+=['--dependency=afterany:'+external['dependency']]
        out[task]=cmd+[(Path(spec['source']['project'])/WORKER).as_posix(),spec['source']['project'],
                       spec['root'],str(oldsite.site.RUNTIME),task]
    return out


def command(template,deps,attempt):
    pos=next(i for i,x in enumerate(template) if x.endswith('/'+WORKER))
    before=template[:pos];conditions=[x.split('=',1)[1] for x in before if x.startswith('--dependency=')]
    before=[x for x in before if not x.startswith('--dependency=')]
    if deps:conditions+=['afterok:'+':'.join(deps)]
    extra=[] if not conditions else ['--dependency='+','.join(conditions),'--kill-on-invalid-dep=yes']
    return before+extra+template[pos:]+[str(attempt)]


def accepted(spec,task,attempt,job):
    folder=Path(spec['root'])/f'submit_{attempt}'
    plan=c.read(folder/'review.json','REVIEW',dict(spec=spec['content_hash']))
    row=c.read(folder/(task+'.json'),'JOB',dict(review=plan['content_hash']))
    request=c.read(folder/(task+'.request.json'),'REQUEST',dict(review=plan['content_hash']))
    deps=[c.read(folder/(t+'.json'),'JOB')['job'] for t in dependencies(spec)[task]]
    if (plan['commands']!=commands(spec) or plan['graph']!=dependencies(spec) or plan['attempt']!=attempt
            or row['task']!=task or row['job']!=job or row['attempt']!=attempt or row['dependencies']!=deps
            or request['command']!=command(commands(spec)[task],deps,attempt)):
        raise ValueError('Unbound refinement job/request')
    return row


def terminal(spec,task,job,*,success=False):
    out=oldsite.site._run(['sacct','-S','now-60days','-n','-X','-P','-j',job,
                          '-o','JobIDRaw,JobName%80,User,State%40,ExitCode'])
    f=out.split('|');states={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','PREEMPTED','NODE_FAIL'}
    if (len(out.splitlines())!=1 or len(f)<5 or f[:3]!=[job,'r2t02n_'+task,'rlyang']
            or f[3].split()[0] not in states or success and f[3:5]!=['COMPLETED','0:0']):
        raise ValueError('Refinement job not in required terminal state: '+out)


def review(spec,home_gib,scratch_gib,attempt=1,execute=None,authorization=None):
    oldsite._site();validate(spec)
    if type(attempt) is not int or not 1<=attempt<=20:raise ValueError('Invalid attempt')
    root=Path(spec['root']);folder=root/f'submit_{attempt}'
    for i in range(1,attempt):
        ledger=c.read(root/f'submit_{i}/ledger.json','LEDGER',dict(spec=spec['content_hash']))
        if set(ledger['jobs'])!=set(dependencies(spec)):raise ValueError('Partial submission requires reconciliation')
        for task,job in ledger['jobs'].items():accepted(spec,task,i,job);terminal(spec,task,job)
    for path,key,value in ((oldsite.site.BASE,'required_home_gib',home_gib),(oldsite.site.SCRATCH,'required_scratch_gib',scratch_gib)):
        if value<spec['resources'][key] or shutil.disk_usage(path).free<spec['resources'][key]*2**30:
            raise ValueError('Insufficient unreserved quota: '+key+' needs '+str(spec['resources'][key]))
    if (folder/'claimed').exists() or (root/f'submit_{attempt+1}').exists():raise FileExistsError('Attempt already submitted')
    plan=c.record('REVIEW',dict(spec=spec['content_hash']),attempt=attempt,commands=commands(spec),graph=dependencies(spec),resources=spec['resources'])
    if execute is None:
        for task,cmd in commands(spec).items():print(task+' '+oldsite.site._run([cmd[0],'--test-only',*cmd[1:],str(attempt)]),flush=True)
        write_immutable_json(folder/'review.json',plan)
        print('REVIEW '+plan['content_hash']+' | no jobs submitted',flush=True);return plan
    token=AUTH_FULL
    if execute!=plan['content_hash'] or c.read(folder/'review.json','REVIEW')!=plan or authorization!=token:
        raise PermissionError('Supply the exact review and phase authorization')
    (folder/'claimed').mkdir();jobs={}
    for task,template in commands(spec).items():
        deps=[jobs[t] for t in dependencies(spec)[task]];cmd=command(template,deps,attempt)
        c.publish(folder/(task+'.request.json'),'REQUEST',dict(review=execute),command=cmd)
        job=oldsite.site._run(cmd).split(';')[0]
        if not re.fullmatch(r'[1-9][0-9]*',job):raise RuntimeError('Ambiguous submission; inspect exact request')
        c.publish(folder/(task+'.json'),'JOB',dict(review=execute),task=task,attempt=attempt,job=job,dependencies=deps)
        jobs[task]=job;print('QUEUED '+task+' '+job,flush=True)
    return c.publish(folder/'ledger.json','LEDGER',dict(spec=spec['content_hash']),jobs=jobs,review=execute)


def worker(root,task,attempt):
    root=Path(root);spec=c.read(root/'campaign_spec.json','SPEC');oldsite._site()
    if (task not in dependencies(spec) or os.environ.get('SLURM_JOB_NAME')!='r2t02n_'+task
            or any(n in os.environ.get('SLURM_JOB_NODELIST','') for n in ('gpu3003','gpu3105'))):
        raise ValueError('Unexpected refinement task/node/job')
    job=dict(id=os.environ['SLURM_JOB_ID'],attempt=attempt)
    for _ in range(30):
        if (root/f'submit_{attempt}'/(task+'.json')).exists():break
        time.sleep(1)
    accepted(spec,task,attempt,job['id']);device=None
    if task!='report':
        import torch
        device=oldsite.site.gpu_device();torch.ones(1,device=device).add_(1);torch.cuda.synchronize(device)
    validate(spec,full_check=False)
    (root/f'submit_{attempt}'/(task+'.started')).mkdir()
    if task=='report':
        from . import reporting
        result=reporting.run(spec,job)
    else:result=training.fit(spec,task,device,job)
    c.publish(root/f'submit_{attempt}'/(task+'.complete.json'),'COMPLETION',dict(spec=spec['content_hash']),
        task=task,job=job,result=None if result is None else result['content_hash'],final_test_accessed=False)
