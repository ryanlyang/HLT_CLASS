"""Owned prepare/accept/release plus26 independent uninterrupted fit jobs."""
from pathlib import Path
import json,re,subprocess,sys,os,time
from hlt_classification.data.cache_contracts import load_json,write_immutable_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_new_fullstat_hydra.campaign import runtime,clean_env
from hlt_classification.luka_sixclass_tail_hydra.campaign import submission_lock,terminal
from . import contracts as c,source,setup,storage

ENVIRONMENT=c.BASE+'/environment_pair_hydra_v1/venv'
BOOT=('prepare','accept','release')
TASKS=(*BOOT,*c.FITS,*c.MIX_PREPARE_TASKS,*c.MIX_TASKS,'report')


def backend():
    import torch
    return dict(cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,benchmark=torch.backends.cudnn.benchmark,deterministic=torch.backends.cudnn.deterministic)


def request(task,spec=None):
    if task not in TASKS:raise ValueError('Unregistered follow-up task')
    gpu=task=='accept' or task in c.FITS or task in c.MIX_TASKS
    minutes=c.RESOURCES['minutes'] if task in c.FITS else c.MIX_RESOURCES['minutes'] if task in c.MIX_TASKS else 180 if task=='accept' else 120 if task=='prepare' or task in c.MIX_PREPARE_TASKS else 60
    if task in c.FITS and spec is not None and (Path(spec['root'])/'acceptance.json').is_file():
        import math
        proof=load_json(Path(spec['root'])/'acceptance.json');c.validate(proof,'ACCEPTANCE',dict(spec=spec['content_hash']))
        key=task.rsplit('_s',1)[0]+'_s10'
        minutes=max(60,60*math.ceil(proof['proofs'][key]['conservative_seconds']/3600)+60)
        if minutes>c.RESOURCES['minutes']:raise RuntimeError('Measured whole fit exceeds declared seven-day ceiling')
    return dict(gpu=gpu,cpus=12 if gpu else 4 if task=='prepare' else 2 if task in c.MIX_PREPARE_TASKS else 1,
        memory_mb=64000 if task in c.MIX_TASKS or task=='prepare' else 96000 if gpu else 16000 if task in c.MIX_PREPARE_TASKS else 4000,
        minutes=minutes)


def locations(spec):
    root,project=Path(spec['root']),Path(spec['project']);short=spec['commit'][:8]
    if (root.parent!=Path(c.BASE)/'runs' or not re.fullmatch('d20_followup600k_'+short+r'_r[1-9][0-9]*',root.name)
            or project!=Path(c.BASE)/('code_d20_followup600k_'+short) or spec['dataset']!=c.DATASET or spec['environment_dir']!=ENVIRONMENT):
        raise PermissionError('Separate canonical Hydra replay locations required')
    for path in (root,project,Path(c.PARENT),Path(ENVIRONMENT)):
        if any(p.is_symlink() for p in (path,*path.parents)):raise PermissionError('Replay path symlink')


def create(root,project,commit,available_gib):
    fields=dict(root=str(Path(root).absolute()),project=str(Path(project).absolute()),commit=commit,dataset=c.DATASET,environment_dir=ENVIRONMENT)
    locations(fields)
    if Path(root).exists():raise FileExistsError('Fresh replay execution required')
    if Path(sys.prefix).resolve()!=Path(ENVIRONMENT).resolve():raise ValueError('Intended Hydra Python required')
    from . import kernel
    kernel.configure(1,4);src=source.capture(project,commit)
    print('D20_FOLLOWUP authenticating original starts, curves, teachers and qualification',flush=True)
    old=setup.evidence(project)
    from . import parents
    replay=parents.specification()
    if runtime()!=old['environment'] or backend()!=setup.parent()['backend']:raise ValueError('Historical installed environment/backend differs')
    inventory=storage.estimate(old['maximum']);quota=storage.check(root,inventory,available_gib)
    value=c.artifact('SPEC',**fields,source=src,environment=runtime(),backend=backend(),population=old['population'],maximum=old['maximum'],
        parent_spec=old['parent_spec'],parent_qualification=old['qualification'],parent_measured=old['measured'],
        normalization=old['normalization'],parent_starts=old['starts'],historical=old['historical'],banks=old['banks'],
        replay_spec=file_ref(Path(c.REPLAY_PARENT)/'campaign_spec.json'),replay_content_hash=replay['content_hash'],
        recipe=c.recipe(),fits=list(c.FITS),resources=c.RESOURCES,storage=quota,inventory=inventory,
        isolation='own_jobs_locks_outputs_only_parent_read_only')
    Path(root).mkdir(exist_ok=False);write_immutable_json(Path(root)/'campaign_spec.json',value);return value


def check(spec,*,live=True):
    c.validate(spec,'SPEC');locations(spec);setup.parent(spec)
    if (spec['recipe']!=c.recipe() or spec['fits']!=list(c.FITS) or spec['resources']!=c.RESOURCES
            or spec['population']['content_hash']!=c.POPULATION_HASH or spec['normalization']['content_hash']!=c.NORMALIZATION_HASH
            or spec['isolation']!='own_jobs_locks_outputs_only_parent_read_only'):raise ValueError('Replay semantics differ')
    from . import parents
    if parents.specification(spec)['content_hash']!=spec['replay_content_hash']:raise ValueError('Replay source changed')
    if live:
        if source.capture(spec['project'],spec['commit'])!=spec['source']:raise ValueError('Replay source drift')
        if runtime()!=spec['environment'] or backend()!=spec['backend'] or Path(sys.prefix).resolve()!=Path(ENVIRONMENT).resolve():raise ValueError('Replay environment/backend drift')


def accepted_jobs(spec,*,unambiguous=True):
    out=[]
    for path in sorted((Path(spec['root'])/'submission').glob('attempt_*/*.intent.json')):
        a=load_json(path);c.validate(a,'SUBMISSION_INTENT',dict(spec=spec['content_hash']))
        receipt=path.with_name(path.name.replace('.intent.json','.submitted.json'))
        if not receipt.exists():
            if unambiguous:raise RuntimeError('Uncertain submission; preserve/reconcile the exact durable journal')
            continue
        b=load_json(receipt);c.validate(b,'SUBMITTED',dict(spec=spec['content_hash']))
        if any(b[k]!=a[k] for k in ('task','command','plan')) or b['task'] not in TASKS or not re.fullmatch('[1-9][0-9]*',b['job']):raise ValueError('Replay scheduler binding differs')
        out.append(b)
    if len({r['job'] for r in out})!=len(out):raise ValueError('Duplicate replay scheduler IDs')
    return out


def commands(spec,tasks):
    rows=[]
    for task in tasks:
        r=request(task,spec);args=['sbatch','--parsable','--no-requeue','--partition='+('gpus' if r['gpu'] else 'compute'),
            '--account=default','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task='+str(r['cpus']),
            '--mem='+str(r['memory_mb'])+'M','--time='+str(r['minutes']),'--job-name=lukaf600_'+task,
            '--output='+str(Path(spec['root'])/(task+'-%j.out')),'--chdir='+spec['project'],'--export=NONE',
            '--kill-on-invalid-dep=yes','--comment='+spec['content_hash']+':'+task]
        if r['gpu']:args+=['--gres=gpu:geforce_gtx_1080_ti:4']
        if task in ('accept','release'):
            before='prepare' if task=='accept' else 'accept'
            if before in tasks:args+=['--dependency=afterok:{'+before+'}']
        if task in c.MIX_PREPARE_TASKS:
            from .parents import active_dependencies
            upstream=active_dependencies(spec,c.mix_seed(task))
            if upstream:args+=['--dependency=afterany:'+':'.join(upstream)]
        if task in c.MIX_TASKS:
            predecessor='MIX_PREPARE_s'+str(c.mix_seed(task))
            if predecessor in tasks:args+=['--dependency=afterok:{'+predecessor+'}']
            else:
                from .mix_inputs import load_selection
                load_selection(spec,c.mix_seed(task))
        if task=='report':
            dependencies=[t for t in tasks if t in (*c.FITS,*c.MIX_TASKS)]
            if dependencies:args+=['--dependency=afterany:'+':'.join('{'+t+'}' for t in dependencies)]
        args += [str(Path(spec['project'])/'sbatch/run_luka_d20_followup_hydra.sh'),spec['project'],
            str(Path(spec['root'])/'campaign_spec.json'),task]
        rows.append(dict(task=task,command=args))
    return rows


def review(rows):
    from .worker import controller
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*hydra\s*$',controller(['show','config'])):raise PermissionError('Brown CS Hydra required')
    for row in rows:
        script=next(a for a in row['command'][1:] if not a.startswith('-'))
        if Path(script).name!='run_luka_d20_followup_hydra.sh' or not Path(script).is_absolute() or Path(script).read_bytes().splitlines(keepends=True)[0]!=b'#!/usr/bin/env bash\n':raise ValueError('Submit exact absolute Unix batch script directly')
        args=['sbatch','--test-only',*[a for a in row['command'][1:] if not a.startswith('--dependency=')]]
        p=subprocess.run(args,env=clean_env(),capture_output=True,text=True,timeout=30);print((p.stdout+p.stderr).strip(),flush=True)
        if p.returncode:raise RuntimeError('Actual replay-script dry run rejected; no jobs submitted')


def submit(spec,tasks,*,execute=False,authorization=None,retry=False):
    if execute and authorization!=c.AUTH:raise PermissionError('Exact26-fit replay authorization required')
    check(spec);rows=commands(spec,tasks)
    plan=c.artifact('PLAN',parents=dict(spec=spec['content_hash']),commands=rows,scientific_fits=len([t for t in tasks if t in c.FITS]),evaluation_jobs=len([t for t in tasks if t in c.MIX_TASKS]),scientific_segments=0)
    print(json.dumps(plan,indent=2),flush=True)
    # Bootstrap reviews the entire prospective campaign before any live job.
    review(commands(spec,(*BOOT,*c.queue_order(),*c.MIX_PREPARE_TASKS,*c.MIX_TASKS,'report')) if tuple(tasks) in (BOOT,BOOT[:2]) else rows)
    if not execute:return plan
    with submission_lock(spec['root']):
        prior=accepted_jobs(spec)
        repeated=[a for a in prior if a['task'] in tasks]
        if repeated and not retry:raise FileExistsError('Task already submitted; never launch twice')
        if retry:
            if len(tasks)!=1 or tasks[0] in BOOT:raise ValueError('Retry exactly one terminal owned scientific task')
            from . import artifacts
            if tasks[0] in c.FITS and (artifacts.fit_root(spec,tasks[0])/'result.json').exists():
                artifacts.completed(spec,tasks[0]);raise FileExistsError('Fit is already complete and must be preserved')
            if tasks[0] in c.MIX_TASKS and (Path(spec['root'])/'mixing'/tasks[0]/'result.json').exists():
                from .mixing import completed
                completed(spec,c.mix_seed(tasks[0]));raise FileExistsError('Mixing evaluation is already complete and must be preserved')
            for row in repeated:
                state=terminal(row['job'])
                if state[1] in ('PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED'):
                    raise PermissionError('Preserve active owned job; no retry submitted')
        attempts=sorted((Path(spec['root'])/'submission').glob('attempt_*'));folder=Path(spec['root'])/'submission'/f'attempt_{len(attempts)+1:03d}'
        folder.mkdir(exist_ok=False);write_immutable_json(folder/'plan.json',plan);jobs={}
        for row in rows:
            args=list(row['command'])
            for name,job in jobs.items():args=[a.replace('{'+name+'}',job) for a in args]
            if any('{' in a for a in args):raise ValueError('Unresolved scheduler predecessor')
            fields=dict(parents=dict(spec=spec['content_hash']),task=row['task'],command=args,plan=plan['content_hash'])
            write_immutable_json(folder/(row['task']+'.intent.json'),c.artifact('SUBMISSION_INTENT',**fields))
            p=subprocess.run(args,env=clean_env(),capture_output=True,text=True,timeout=30)
            write_immutable_json(folder/(row['task']+'.response.json'),c.artifact('SUBMISSION_RESPONSE',**fields,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
            job=p.stdout.strip().split(';')[0]
            if p.returncode or not re.fullmatch('[1-9][0-9]*',job):raise RuntimeError('Uncertain sbatch response; inspect exact journal before retry: '+p.stderr)
            write_immutable_json(folder/(row['task']+'.submitted.json'),c.artifact('SUBMITTED',**fields,job=job));jobs[row['task']]=job
            print('SUBMITTED',row['task']+':',job,flush=True)
        return jobs


def admitted(spec):
    receipt=load_json(Path(spec['root'])/'acceptance.json');c.validate(receipt,'ACCEPTANCE',dict(spec=spec['content_hash']))
    if receipt['passed'] is not True or receipt['world']!=4 or receipt['technical_updates_discarded'] is not True:
        raise ValueError('Actual four-GPU acceptance missing')
    accepted=accepted_jobs(spec);job=next(r['job'] for r in accepted if r['task']=='accept')
    if receipt['job']!=job:raise ValueError('Acceptance writer is not its accepted scheduler job')
    for attempt in range(6):
        try:state=terminal(job)
        except (ValueError,subprocess.CalledProcessError):state=None
        if state is not None and state[1:]==['COMPLETED','0:0']:break
        if attempt<5:time.sleep(5)
    else:raise ValueError('Acceptance accounting is not confirmed successful; no science submitted')
    from .admission import validate
    validate(spec,receipt)
    return receipt


def science_plan(spec):
    """Validate real acceptance and dry-run the measured graph, never submit science."""
    admitted(spec)
    return submit(spec,(*c.queue_order(),*c.MIX_PREPARE_TASKS,*c.MIX_TASKS,'report'),execute=False)


def release(spec):
    admitted(spec)
    return submit(spec,(*c.queue_order(),*c.MIX_PREPARE_TASKS,*c.MIX_TASKS,'report'),execute=True,authorization=c.AUTH)
