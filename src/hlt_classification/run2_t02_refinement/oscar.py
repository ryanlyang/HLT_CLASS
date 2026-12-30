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
from . import contracts as c, inputs, training, capacity

PROJECT=Path(__file__).resolve().parents[3]
WORKER='sbatch/run_run2_t02_refinement.sh'
AUTH_MINI='AUTHORIZE_RUN2_T02_REFINEMENT_MINI_V2'
AUTH_FULL='AUTHORIZE_RUN2_T02_REFINEMENT_FULL_V2'
REQUIRED=(WORKER,'scripts/run2_t02_refinement.py','scripts/queue_run2_t02_refinement.sh',
    'docs/plans/RUN2_T02_HIGH_WEIGHT_OSCAR_PLAN.md','docs/contracts/RUN2_T02_WEIGHT_REFINEMENT_V2.md',
    'docs/RUN2_T02_HIGH_WEIGHT_OSCAR_RUNBOOK.md','tests/test_run2_t02_refinement.py','tests/test_run2_t02_high_weights.py')


def source(commit):
    src=oldsite.site.source(commit)
    paths=set(REQUIRED)|{p.relative_to(PROJECT).as_posix() for p in Path(__file__).parent.glob('*.py')}
    tracked=set(oldsite.site._run(['git','-C',src['project'],'ls-files']).splitlines())
    if Path(src['project'])!=PROJECT or not paths.issubset(tracked):raise ValueError('Missing exact pushed refinement source')
    return dict(src,refinement_files={p:c.sha256_file(PROJECT/p) for p in sorted(paths)})


def locations(commit,mode,run):
    if mode not in ('mini','full') or not re.fullmatch(r'r[1-9][0-9]*',run):raise ValueError('Expected mini/full and rN')
    return oldsite.site.BASE/'checkpoints'/('run2_t02_high_weights_'+commit[:8]+'_'+run)/mode


def budget(recipe,reuse):
    n=sum(recipe['quotas']['validation'])
    size=reuse['resources']['epoch_checkpoint_bytes']
    home=math.ceil((1.4*size*recipe['epochs']*len(c.FITS)+n*6*4*2*len(c.FITS)+2*2**30)/2**30)
    return dict(required_home_gib=max(3,home),required_scratch_gib=1)


def register(commit,mode,run,parent_root,miniature=None,prior_recovery=None):
    src=source(commit);env=oldsite.site.environment()
    original,tc,bank,parent,population,fits,reuse=inputs.authenticate(parent_root)
    if original['environment']!=env:raise ValueError('Runtime differs from frozen teachers')
    recipe=c.recipe(mode);maps,_,_=inputs.row_maps(original,tc,recipe,reuse['content_hash'])
    proof=None
    if mode=='full':
        if miniature is None:raise ValueError('Full refinement requires a genuine new miniature')
        proof=qualification(miniature,src,env,reuse)
    root=locations(commit,mode,run)
    if prior_recovery is None:
        prior_recovery=str(oldsite.site.BASE/'checkpoints/run2_t02_ecc_recovery_04089993_r1')
    spec=c.record('SPEC',dict(original=original['content_hash'],reuse=reuse['content_hash']),
        root=str(root),parent_root=str(parent_root),mode=mode,run=run,source=src,environment=env,
        recipe=recipe,policy=c.policy(),reuse=reuse,role_maps=maps,qualification=proof,
        resources=budget(recipe,reuse),prior_recovery=str(prior_recovery),
        final_test_accessed=False,evaluation_scope='development_validation')
    write_immutable_json(root/'campaign_spec.json',spec)
    print('REGISTERED '+str(root)+' '+spec['content_hash'],flush=True)
    print('RESOURCE_BUDGET '+json.dumps(spec['resources'],sort_keys=True),flush=True)
    return spec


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
    if spec['mode']=='full':
        proof=spec['qualification']
        if proof is None or proof!=qualification(proof['miniature_root'],spec['source'],spec['environment'],reuse):
            raise ValueError('New refinement qualification changed')
    elif spec['qualification'] is not None:raise ValueError('Miniature cannot carry full qualification')
    return original,tc,bank,parent,population,fits,reuse


def dependencies(spec):
    tasks={};previous=None
    if spec['mode']=='mini':tasks['capacity']=[];tasks['W30_stop']=['capacity'];previous='W30_stop'
    for task in c.FITS:
        tasks[task]=[] if previous is None else [previous];previous=task
    tasks['report']=[previous]
    return tasks


def commands(spec):
    out={}
    for task in dependencies(spec):
        gpu=task!='report'
        hours=8 if spec['mode']=='mini' else (spec['qualification']['fit_hours'][task] if gpu else 12)
        cmd=['sbatch','--parsable','--no-requeue','--nodes=1','--ntasks=1','--export=NONE','--account=default',
             '--partition='+('gpu' if gpu else 'batch'),'--cpus-per-task='+('6' if gpu else '4'),
             '--mem='+('192000M' if gpu else '64000M'),'--time='+str(hours)+':00:00',
             '--job-name=r2t02h_'+task,'--chdir='+spec['source']['project'],
             '--output='+str(Path(spec['root'])/(task+'-%j.out'))]
        if gpu:cmd+=['--qos=norm-gpu','--gres=gpu:l40s:1','--exclude=gpu3003,gpu3105']
        out[task]=cmd+[(Path(spec['source']['project'])/WORKER).as_posix(),spec['source']['project'],
                       spec['root'],str(oldsite.site.RUNTIME),task]
    return out


def command(template,deps,attempt):
    pos=next(i for i,x in enumerate(template) if x.endswith('/'+WORKER))
    extra=[] if not deps else ['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
    return template[:pos]+extra+template[pos:]+[str(attempt)]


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
    if (len(out.splitlines())!=1 or len(f)<5 or f[:3]!=[job,'r2t02h_'+task,'rlyang']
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
    token=AUTH_MINI if spec['mode']=='mini' else AUTH_FULL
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


def successful(spec,task,job,result=None):
    count=0
    for path in Path(spec['root']).glob('submit_*/ledger.json'):
        ledger=c.read(path,'LEDGER',dict(spec=spec['content_hash']))
        if ledger['jobs'].get(task)==job:
            accepted(spec,task,int(path.parent.name.removeprefix('submit_')),job)
            terminal(spec,task,job,success=True)
            if result is not None:
                done=c.read(path.parent/(task+'.complete.json'),'COMPLETION',dict(spec=spec['content_hash']))
                if done['job']['id']!=job or done['task']!=task or done['result']!=result:
                    raise ValueError('Execution completion result differs')
            count+=1
    if count!=1:raise ValueError('Missing/ambiguous genuine execution proof')


def qualification(root,src,env,reuse):
    root=Path(root);mini=c.read(root/'campaign_spec.json','SPEC')
    if (mini['root']!=str(root) or mini['mode']!='mini' or mini['source']!=src or mini['environment']!=env
            or mini['reuse']!=reuse or mini['recipe']!=c.recipe('mini') or mini['policy']!=c.policy()
            or mini['final_test_accessed'] is not False):raise ValueError('Wrong source/runtime/teacher miniature')
    if (root!=locations(src['commit'],'mini',mini['run']) or mini['parent_root']!=reuse['root']
            or mini['parents']!=dict(original=reuse['parents']['original'],reuse=reuse['content_hash'])):
        raise ValueError('Miniature root/parent binding differs')
    original,tc,*_=inputs.authenticate(reuse['root'],full_check=False,expected=reuse)
    maps,_,_=inputs.row_maps(original,tc,mini['recipe'],reuse['content_hash'])
    if maps!=mini['role_maps']:raise ValueError('Miniature role maps differ')
    evidence=c.read(root/'miniature.json','MINIATURE',dict(spec=mini['content_hash']))
    cap=capacity.completed(mini)
    if evidence['capacity']!=cap['content_hash']:raise ValueError('Miniature capacity binding differs')
    successful(mini,'capacity',cap['job']['id'],cap['content_hash'])
    fits={task:training.completed(mini,task) for task in c.FITS}
    if evidence['fits']!={t:v['content_hash'] for t,v in fits.items()}:raise ValueError('Miniature FIT bindings differ')
    successful(mini,'report',evidence['job']['id'],evidence['content_hash'])
    for task,fit in fits.items():
        successful(mini,task,fit['job']['id'],fit['content_hash'])
        if fit['device']['type']!='cuda' or 'L40S' not in fit['device']['name'] or not 0<fit['gpu_reserved_bytes']<40*2**30:
            raise ValueError('Miniature lacks safe genuine L40S evidence')
    first=c.read(root/'W30/epoch_01.json','EPOCH')
    successful(mini,'W30_stop',first['job']['id'])
    if fits['W30']['restored_epoch']!=1 or fits['W30']['job']['id']==first['job']['id']:
        raise ValueError('Independent W30 restart not exercised')
    full=c.recipe('full');small=c.recipe('mini');tr=full['draws_per_epoch']/small['draws_per_epoch']
    vr=sum(full['quotas']['validation'])/sum(small['quotas']['validation']);hours={};estimates={};factor=full['epochs']/small['epochs']
    for task,fit in fits.items():
        seconds=1.3*((fit['train_seconds']*tr+fit['checkpoint_seconds'])*factor+
                     fit['validation_seconds']*vr*factor+fit['replay_seconds']*vr)+1800
        hours[task]=max(26,math.ceil(seconds/3600));estimates[task]=seconds
        if hours[task]>48:raise ValueError('Measured '+task+' projection exceeds 48h; resource review required')
    nt=sum(full['quotas']['train']);nm=sum(small['quotas']['train'])
    gpu=max(f['gpu_reserved_bytes'] for f in fits.values())+(nt-nm)*(3*134+128)*4+2*2**30
    gpu=max(gpu,cap['gpu_reserved_bytes']+max(0,nt-cap['synthetic_bank_rows'])*(3*134+128)*4+2*2**30)
    host=2.2*reuse['resources']['hlt_bytes']+20*2**30
    if gpu>43*2**30 or host>.9*192000*1024**2:raise ValueError('Full-bank GPU/host memory projection unsafe')
    return c.record('QUALIFICATION',dict(miniature=evidence['content_hash'],capacity=cap['content_hash'],original=reuse['original_qualification']),
        miniature_root=str(root),source=src,reuse=reuse['content_hash'],fit_hours=hours,projected_seconds=estimates,
            projected_gpu_bytes=gpu,projected_host_bytes=host,quality_gate=False,final_test_accessed=False)


def worker(root,task,attempt):
    root=Path(root);spec=c.read(root/'campaign_spec.json','SPEC');oldsite._site()
    if (task not in dependencies(spec) or os.environ.get('SLURM_JOB_NAME')!='r2t02h_'+task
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
    if task=='capacity':result=capacity.run(spec,device,job)
    elif task=='report':
        from . import reporting
        result=reporting.run(spec,job)
    else:result=training.fit(spec,task.removesuffix('_stop'),device,job,stop_after=1 if task.endswith('_stop') else None)
    c.publish(root/f'submit_{attempt}'/(task+'.complete.json'),'COMPLETION',dict(spec=spec['content_hash']),
        task=task,job=job,result=None if result is None else result['content_hash'],final_test_accessed=False)
