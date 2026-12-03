"""Own registration and two-job journal; parent science remains read-only."""
from pathlib import Path
import json
import re
import shutil
import subprocess
import sys
from hlt_classification.data.cache_contracts import load_json,write_immutable_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_new_fullstat_hydra.campaign import runtime,clean_env
from hlt_classification.luka_sixclass_tail_hydra.campaign import submission_lock
from hlt_classification.luka_d20_full_hydra import contracts as science
from hlt_classification.luka_d20_emb0_hydra.setup import checked_ref
from . import contracts as c,snapshot,source

TASKS=('prepare','probe')
ENVIRONMENT=c.BASE+'/environment_pair_hydra_v1/venv'


def parent(spec):
    value=load_json(checked_ref(spec['parent_spec'],c.PARENT));science.validate(value,'SPEC')
    if (value['root']!=c.PARENT or value['recipe']!=science.recipe()
            or value['population']['content_hash']!=science.POPULATION_HASH
            or any(value['population']['counts'].get(k)!=v for k,v in science.COUNTS.items()) or value['maximum']!=316):
        raise ValueError('Full-wide science parent differs')
    return value


def create(root,project,commit,*,tasks=c.DEFAULT_TASKS):
    root,project=Path(root).absolute(),Path(project).absolute()
    if (root.parent!=Path(c.BASE)/'runs' or not re.fullmatch('d20_encoder_updates_'+commit[:8]+r'_r[1-9][0-9]*',root.name)
            or project!=Path(c.BASE)/('code_d20_encoder_updates_'+commit[:8])):
        raise PermissionError('Use separate canonical diagnostic paths')
    for path in (root,project,Path(c.PARENT),Path(ENVIRONMENT)):
        if any(p.is_symlink() for p in (path,*path.parents)):raise PermissionError('Execution path symlink')
    if root.exists():raise FileExistsError('Fresh diagnostic root required; preserve earlier capture/journal')
    tasks=tuple(tasks)
    if not 1<=len(tasks)<=3 or len(set(tasks))!=len(tasks):raise ValueError('Choose one to three distinct registered D20 tasks')
    for task in tasks:c.task(task)
    if Path(sys.prefix).resolve()!=Path(ENVIRONMENT).resolve():raise ValueError('Use the intended Hydra environment')
    print('D20_ENCODER_UPDATES verifying pushed source and runtime',flush=True)
    src=source.capture(project,commit)
    evidence=file_ref(Path(c.PARENT)/'campaign_spec.json');science_spec=parent(dict(parent_spec=evidence))
    if runtime()!=science_spec['environment']:raise ValueError('Parent installed runtime differs')
    if shutil.disk_usage(root.parent).free<3*2**30:raise OSError('Need 3 GiB for isolated snapshots/probe; no jobs submitted')
    root.mkdir(exist_ok=False)
    copies={}
    for task in tasks:
        print('D20_ENCODER_UPDATES capturing full state task='+task,flush=True)
        copies[task]=snapshot.capture(science_spec,task,root/'snapshots')
        print(f'D20_ENCODER_UPDATES captured task={task} epoch={copies[task]["epoch"]}',flush=True)
    value=c.artifact('SPEC',root=str(root),project=str(project),commit=commit,source=src,
        environment_dir=ENVIRONMENT,environment=runtime(),parent_spec=evidence,snapshots=copies,
        recipe=c.recipe(),resources=c.RESOURCES,output_allowance_bytes=2*2**30,
        isolation='own_outputs_locks_jobs_only_parent_read_only')
    write_immutable_json(root/'campaign_spec.json',value);return value


def check(spec,*,live=True):
    c.validate(spec,'SPEC');p=parent(spec)
    for path in (Path(spec['root']),Path(spec['project']),Path(c.PARENT),Path(spec['environment_dir'])):
        if any(x.is_symlink() for x in (path,*path.parents)):raise PermissionError('Execution path symlink')
    if (spec['recipe']!=c.recipe() or spec['resources']!=c.RESOURCES or spec['environment_dir']!=ENVIRONMENT
            or spec['output_allowance_bytes']!=2*2**30
            or spec['isolation']!='own_outputs_locks_jobs_only_parent_read_only'
            or not 1<=len(spec['snapshots'])<=3):raise ValueError('Probe policy differs')
    if (Path(spec['root']).parent!=Path(c.BASE)/'runs'
            or not re.fullmatch('d20_encoder_updates_'+spec['commit'][:8]+r'_r[1-9][0-9]*',Path(spec['root']).name)
            or Path(spec['project'])!=Path(c.BASE)/('code_d20_encoder_updates_'+spec['commit'][:8])):
        raise PermissionError('Diagnostic roots differ')
    for task,record in spec['snapshots'].items():
        c.task(task);c.validate(record,'SNAPSHOT')
        if record['task']!=task or record['parents']['science']!=p['content_hash']:raise ValueError('Copied task binding differs')
    if live:
        if source.capture(spec['project'],spec['commit'])!=spec['source']:raise ValueError('Source drift')
        if runtime()!=spec['environment'] or Path(sys.prefix).resolve()!=Path(ENVIRONMENT).resolve():raise ValueError('Runtime drift')
    return p


def commands(spec):
    rows=[]
    for task in TASKS:
        gpu=task=='probe'
        args=['sbatch','--parsable','--no-requeue','--partition='+('gpus' if gpu else 'compute'),
            '--account=default','--qos=normal','--nodes=1','--ntasks=1',
            '--cpus-per-task='+str(12 if gpu else 4),'--mem='+str(96000 if gpu else 32768)+'M',
            '--time='+str(60 if gpu else 120),'--job-name=lukadgrad_'+task,
            '--output='+str(Path(spec['root'])/(task+'-%j.out')),'--chdir='+spec['project'],
            '--export=NONE','--kill-on-invalid-dep=yes','--comment='+spec['content_hash']+':'+task]
        if gpu:args+=['--gres=gpu:geforce_gtx_1080_ti:4','--dependency=afterok:{prepare}']
        args += [str(Path(spec['project'])/'sbatch/run_luka_d20_encoder_updates.sh'),spec['project'],
            str(Path(spec['root'])/'campaign_spec.json'),task]
        rows.append(dict(task=task,command=args))
    return rows


def accepted(spec,*,unambiguous=True):
    out=[]
    for path in sorted((Path(spec['root'])/'submission').glob('*.intent.json')):
        a=load_json(path);c.validate(a,'SUBMISSION_INTENT',dict(spec=spec['content_hash']))
        receipt=path.with_name(path.name.replace('.intent.json','.submitted.json'))
        if not receipt.exists():
            if unambiguous:raise RuntimeError('Uncertain submission; reconcile the saved response before any retry')
            continue
        b=load_json(receipt);c.validate(b,'SUBMITTED',dict(spec=spec['content_hash']))
        if any(a[k]!=b[k] for k in ('task','command','plan')) or b['task'] not in TASKS or not re.fullmatch('[1-9][0-9]*',b['job']):
            raise ValueError('Diagnostic job binding differs')
        out.append(b)
    return out


def review(rows):
    from .worker import controller
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*hydra\s*$',controller(['show','config'])):raise PermissionError('Hydra required')
    for row in rows:
        script=next(a for a in row['command'][1:] if not a.startswith('-'))
        if (not Path(script).is_absolute() or Path(script).name!='run_luka_d20_encoder_updates.sh'
                or Path(script).read_bytes().splitlines(keepends=True)[0]!=b'#!/usr/bin/env bash\n'):
            raise ValueError('Submit the absolute Unix batch script directly')
        args=['sbatch','--test-only',*[a for a in row['command'][1:] if not a.startswith('--dependency=')]]
        p=subprocess.run(args,env=clean_env(),capture_output=True,text=True,timeout=30)
        print((p.stdout+p.stderr).strip(),flush=True)
        if p.returncode:raise RuntimeError('Batch-script dry run failed; no jobs submitted')


def queue(spec,*,execute=False,authorization=None):
    if execute and authorization!=c.AUTH:raise PermissionError('Exact diagnostic authorization required')
    check(spec);rows=commands(spec)
    plan=c.artifact('PLAN',parents=dict(spec=spec['content_hash']),commands=rows,scientific_fits=0,
        scientific_segments=0,parent_jobs_modified=0,maximum_gpu_minutes=60)
    print(json.dumps(plan,indent=2),flush=True);review(rows)
    if not execute:return plan
    with submission_lock(spec['root']):
        if accepted(spec) or (Path(spec['root'])/'submission/plan.json').exists():raise FileExistsError('Diagnostic already attempted; inspect its journal')
        folder=Path(spec['root'])/'submission';folder.mkdir(exist_ok=True)
        write_immutable_json(folder/'plan.json',plan);jobs={}
        for row in rows:
            args=[a.replace('{prepare}',jobs.get('prepare','{prepare}')) for a in row['command']]
            if any('{' in a for a in args):raise ValueError('Unresolved diagnostic predecessor')
            fields=dict(parents=dict(spec=spec['content_hash']),task=row['task'],command=args,plan=plan['content_hash'])
            write_immutable_json(folder/(row['task']+'.intent.json'),c.artifact('SUBMISSION_INTENT',**fields))
            p=subprocess.run(args,env=clean_env(),capture_output=True,text=True,timeout=30)
            write_immutable_json(folder/(row['task']+'.response.json'),c.artifact('SUBMISSION_RESPONSE',
                **fields,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
            job=p.stdout.strip().split(';')[0]
            if p.returncode or not re.fullmatch('[1-9][0-9]*',job):raise RuntimeError('Uncertain submission; inspect durable journal: '+p.stderr)
            write_immutable_json(folder/(row['task']+'.submitted.json'),c.artifact('SUBMITTED',**fields,job=job))
            jobs[row['task']]=job;print('SUBMITTED',row['task']+':',job,flush=True)
        return jobs
