"""Independent three-fit submission; all old campaign paths remain read-only."""
from pathlib import Path
import os,re,subprocess,sys
from hlt_classification.data.cache_contracts import load_json,write_immutable_json,canonical_sha256
from hlt_classification.luka_new_fullstat_hydra.campaign import runtime,clean_env
from hlt_classification.luka_sixclass_tail_hydra.campaign import submission_lock,terminal
from . import contracts as c,source as owned_source,setup,storage,population,artifacts,inputs,launch,activation,normalization

def create(dataset,root,project,commit,environment,available_gib):
    from . import kernel
    dataset,root,project,environment=[Path(x).absolute() for x in (dataset,root,project,environment)]
    locations(dataset,root,project,environment)
    if root.parent!=Path(c.BASE)/'runs' or not root.name.startswith('d20_emb0_'):
        raise PermissionError('Use a separate d20_emb0_ result root')
    if root.exists():raise FileExistsError('Fresh follow-up root required')
    if Path(sys.prefix).resolve()!=environment.resolve():raise ValueError('Use intended Hydra runtime')
    kernel.configure(1,12)
    src=owned_source.capture(project,commit);env=runtime()
    evidence=setup.parent_evidence(c.PARENT)
    if env!=evidence['environment'] or backend()['cublas']!=':4096:8':raise ValueError('Parent runtime/backend differs')
    manifest=load_json(dataset/'transfer_manifest.json');complete=load_json(dataset/'transfer_complete.json')
    if (canonical_sha256(manifest)!=c.population_parent.TRANSFER_HASH
            or complete.get('manifest_sha256')!=c.population_parent.TRANSFER_HASH
            or complete.get('all_files_verified') is not True):raise ValueError('Dataset transfer differs')
    launch.validate(launch.command(project,root,c.FITS[0],'/dev/shm/rlyang_d20emb0_parser_probe'))
    quota=storage.check(dict(root=str(root)),declared_gib=available_gib)
    inventory=storage.estimate(evidence['maximum'])
    anchors=setup.anchors(c.PARENT)
    root.mkdir(parents=True,exist_ok=False)
    spec=c.artifact('SPEC',root=str(root),dataset=str(dataset),project=str(project),commit=commit,source=src,
        environment_dir=str(environment),environment=env,backend=backend(),population=evidence['population'],
        maximum=evidence['maximum'],recipe=c.recipe(),tasks=c.tasks(),
        resources=dict(c.RESOURCES,minutes=evidence['minutes']),execution_site=c.SITE,
        parent_spec=evidence['spec'],parent_qualification=evidence['qualification'],parent_measured=evidence['measured'],
        parent_starts=evidence['starts'],starting_components=evidence['components'],
        normalization_parent=evidence['normalization'],setup_files=evidence['files'],anchors=anchors,
        transfer_manifest_sha256=c.population_parent.TRANSFER_HASH,storage=quota,storage_policy=storage.policy(),
        input_execution_policy=inputs.policy(),worker_launch_policy=launch.policy(),output_inventory=inventory,
        activation_execution_policy=activation.policy(),normalization_policy=normalization.policy(),
        output_allowance_bytes=c.RESULT_BYTES,reserve_bytes=c.RESERVE_BYTES,
        isolation='own_spec_outputs_locks_jobs_only_parent_read_only')
    write_immutable_json(root/'campaign_spec.json',spec);return spec

def check(spec,*,live=True):
    c.validate(spec,'SPEC');c.population_parent.validate(spec['population'],'POPULATION')
    c.validate(spec['anchors'],'ANCHORS')
    fixed=dict(recipe=c.recipe(),tasks=c.tasks(),execution_site=c.SITE,storage_policy=storage.policy(),
        input_execution_policy=inputs.policy(),worker_launch_policy=launch.policy(),
        activation_execution_policy=activation.policy(),normalization_policy=normalization.policy(),
        output_allowance_bytes=c.RESULT_BYTES,reserve_bytes=c.RESERVE_BYTES,
        transfer_manifest_sha256=c.population_parent.TRANSFER_HASH,
        isolation='own_spec_outputs_locks_jobs_only_parent_read_only')
    if any(spec.get(k)!=v for k,v in fixed.items()):raise ValueError('Follow-up scientific/execution policy differs')
    if (spec['population']['content_hash']!=c.POPULATION_HASH
            or any(spec['population']['counts'].get(r)!=n for r,n in c.COUNTS.items())
            or spec['maximum']!=316 or Path(spec['parent_spec']['path'])!=Path(c.PARENT)/'campaign_spec.json'
            or set(spec['starting_components'])!={str(s) for s in c.SEEDS}
            or not 60<=spec['resources']['minutes']<=c.RESOURCES['minutes']
            or spec['resources']!=dict(c.RESOURCES,minutes=spec['resources']['minutes'])):
        raise ValueError('Full population, parent or resources differ')
    if live:
        locations(*(Path(spec[k]) for k in ('dataset','root','project','environment_dir')))
        if owned_source.capture(spec['project'],spec['commit'])!=spec['source']:raise ValueError('Source drift')
        if runtime()!=spec['environment'] or Path(sys.prefix).resolve()!=Path(spec['environment_dir']).resolve():raise ValueError('Runtime drift')
        if backend()!=spec['backend']:raise ValueError('FP32/backend drift')

def bootstrap(spec,*,execute=False,authorization=None):
    return submit(spec,list(c.tasks()),execute=execute,authorization=authorization)

def resume(spec,*,authorization,available_gib):
    """Explicit own-job retry; never cancel or modify a scheduler job."""
    if authorization!=c.AUTH:raise PermissionError('Exact follow-up authorization required')
    check(spec);storage.check(spec,declared_gib=available_gib)
    prior=accepted_jobs(spec)
    if not prior:raise ValueError('No prior submission')
    states={r['job']:terminal(r['job']) for r in prior}
    from . import worker
    complete={}
    for task in ('prepare',*c.FITS):
        try:receipt=worker.task_receipt(spec,task)
        except FileNotFoundError:continue
        if states[receipt['job']][1:]==['COMPLETED','0:0']:complete[task]=receipt['job']
    tasks=[t for t in ('prepare',*c.FITS) if t not in complete]
    if not tasks and (Path(spec['root'])/'results.json').exists():raise ValueError('All three fits complete; read results')
    return submit(spec,[*tasks,'report'],execute=True,authorization=authorization,existing=complete,resume=True)

def backend():
    import torch
    return dict(cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,benchmark=torch.backends.cudnn.benchmark,
        deterministic=torch.backends.cudnn.deterministic)


def locations(dataset,root,project,environment):
    base=Path(c.BASE)
    if (dataset!=Path(c.DATASET) or not root.is_relative_to(base/'runs') or not project.is_relative_to(base)
            or not environment.is_relative_to(base) or not (environment/'bin/python').is_file()):
        raise ValueError('Use registered Hydra data/source/runtime/results')
    paths=(dataset,root,project,environment)
    for i,a in enumerate(paths):
        if any(p.is_symlink() for p in (a,*a.parents)):raise PermissionError('Execution path symlink')
        for b in paths[i+1:]:
            if a.is_relative_to(b) or b.is_relative_to(a):raise ValueError('Execution roots overlap')


def accepted_jobs(spec,*,unambiguous=True):
    result=[]
    for path in sorted((Path(spec['root'])/'submission').glob('attempt_*/*.intent.json')):
        intent=load_json(path);c.validate(intent,'SUBMISSION_INTENT',dict(spec=spec['content_hash']))
        receipt=path.with_name(path.name.replace('.intent.json','.submitted.json'))
        if not receipt.exists():
            if unambiguous:raise ValueError('Ambiguous submission; reconcile exact scheduler ID before retry')
            continue
        r=load_json(receipt);c.validate(r,'SUBMITTED',dict(spec=spec['content_hash']))
        if (any(r[k]!=intent[k] for k in ('task','plan','command')) or r['task'] not in c.tasks()
                or not re.fullmatch('[1-9][0-9]*',r['job'])):raise ValueError('Submission binding differs')
        result.append(r)
    if len({r['job'] for r in result})!=len(result):raise ValueError('Duplicate scheduler IDs')
    return result


def commands(spec,tasks,existing=None):
    existing={} if existing is None else existing;rows=[]
    for task in tasks:
        gpu=task in c.GPU_TASKS
        args=['sbatch','--parsable','--no-requeue','--partition='+('gpus' if gpu else 'compute'),'--account=default','--qos=normal',
            '--nodes=1','--ntasks=1','--cpus-per-task='+str(12 if gpu else 4 if task=='prepare' else 1),
            '--mem='+str(96000 if gpu or task=='prepare' else 4000)+'M',
            '--time='+str(spec['resources']['minutes'] if gpu else 240 if task=='prepare' else 60),
            '--job-name=lukaemb0_'+task,'--output='+str(Path(spec['root'])/(task+'-%j.out')),
            '--chdir='+spec['project'],'--export=NONE','--kill-on-invalid-dep=yes',
            '--comment='+spec['content_hash']+':'+task]
        if gpu:args+=['--gres=gpu:geforce_gtx_1080_ti:4']
        deps=[]
        for predecessor in c.tasks()[task]:
            kind='afterany' if task=='report' else 'afterok'
            if predecessor in tasks:deps.append((kind,'{'+predecessor+'}'))
            elif predecessor not in existing:raise ValueError('Missing authenticated predecessor: '+predecessor)
        if deps:args+=['--dependency='+','.join(kind+':'+job for kind,job in deps)]
        args += [str(Path(spec['project'])/'sbatch/run_luka_d20_emb0_hydra.sh'),spec['project'],
                 str(Path(spec['root'])/'campaign_spec.json'),task]
        rows.append(dict(task=task,command=args))
    return rows


def script_index(args):
    index=next((i for i in range(1,len(args)) if not args[i].startswith('-')),None)
    if index is None:raise ValueError('Missing batch script')
    path=Path(args[index])
    if not path.is_absolute() or not path.is_file() or path.name!='run_luka_d20_emb0_hydra.sh':raise ValueError('Submit absolute owned script directly')
    if path.read_bytes().splitlines(keepends=True)[0]!=b'#!/usr/bin/env bash\n':raise ValueError('Unix Bash shebang required')
    return index


def site(rows):
    for row in rows:script_index(row['command'])
    config=subprocess.run(['scontrol','show','config'],env=clean_env(),check=True,capture_output=True,text=True,timeout=30).stdout
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*hydra\s*$',config):raise PermissionError('Brown CS Hydra required')
    for row in rows:
        args=['sbatch','--test-only',*[a for a in row['command'][1:] if not a.startswith('--dependency=')]]
        result=subprocess.run(args,env=clean_env(),capture_output=True,text=True,timeout=30)
        print((result.stdout+result.stderr).strip(),flush=True)
        if result.returncode:raise RuntimeError('Actual batch-script dry review failed; no live submission')


def submit(spec,tasks,*,execute,authorization=None,existing=None,resume=False):
    if execute and authorization!=c.AUTH:raise PermissionError('Exact three-fit authorization required')
    check(spec)
    from contextlib import nullcontext
    with submission_lock(spec['root']) if execute else nullcontext():
        prior=accepted_jobs(spec)
        already={r['task'] for r in prior}
        if any(t in already for t in tasks) and not resume:raise FileExistsError('Task already submitted; use explicit terminal resume')
        if resume:
            for row in prior:terminal(row['job'])
        rows=commands(spec,tasks,existing)
        plan=c.artifact('PLAN',parents=dict(spec=spec['content_hash']),commands=rows,
            scientific_fits=len([t for t in tasks if t in c.FITS]),
            scientific_segments=0,qualification='inside_each_full_fit_before_scientific_updates')
        print(__import__('json').dumps(plan,indent=2),flush=True);site(rows)
        if not execute:return plan
        attempts=sorted((Path(spec['root'])/'submission').glob('attempt_*'))
        folder=Path(spec['root'])/'submission'/f'attempt_{len(attempts)+1:03d}';folder.mkdir(exist_ok=False)
        write_immutable_json(folder/'plan.json',plan);jobs={}
        for row in rows:
            args=list(row['command'])
            for task,job in jobs.items():args=[a.replace('{'+task+'}',job) for a in args]
            if any('{' in a or '}' in a for a in args):raise ValueError('Unresolved dependency')
            fields=dict(parents=dict(spec=spec['content_hash']),task=row['task'],plan=plan['content_hash'],command=args)
            write_immutable_json(folder/(row['task']+'.intent.json'),c.artifact('SUBMISSION_INTENT',**fields))
            p=subprocess.run(args,env=clean_env(),capture_output=True,text=True,timeout=30);job=p.stdout.strip().split(';')[0]
            write_immutable_json(folder/(row['task']+'.response.json'),c.artifact('SUBMISSION_RESPONSE',**fields,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
            if p.returncode or not re.fullmatch('[1-9][0-9]*',job):raise RuntimeError('Uncertain sbatch result; preserve and reconcile journal: '+p.stdout+p.stderr)
            write_immutable_json(folder/(row['task']+'.submitted.json'),c.artifact('SUBMITTED',job=job,**fields))
            jobs[row['task']]=job;print('SUBMITTED',row['task']+':',job,flush=True)
        return jobs

