"""Exact Hydra allocations; allocation-local shared inputs; four actual GPU ranks."""
from datetime import timedelta
from decimal import Decimal
import faulthandler
from pathlib import Path
import os
import re
import shutil
import subprocess
import time
import traceback
import numpy as np
import torch
import torch.distributed as dist
from hlt_classification.data.cache_contracts import load_json,load_npz_arrays,write_immutable_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref,validate_file_ref
from hlt_classification.luka_fullstat_multiview.execution import allocation_minutes
from hlt_classification.luka_subclass_ddp_hydra.distributed import Context as BaseContext
from hlt_classification.operations.hydra_reconstruction_gpu_diagnostic import context
from . import contracts as c,campaign,population,inputs,artifacts,resources,training,kernel,launch,startup,transport,normalization as norms,setup,diagnostics as log



def controller(args):
    for attempt in range(3):
        p=subprocess.run(['scontrol',*args],check=False,capture_output=True,text=True,timeout=30)
        if p.returncode==0:return p.stdout
        if attempt<2:time.sleep(5*(attempt+1))
    raise RuntimeError('Read-only Slurm query failed: '+p.stderr)


def allocation(spec,task):
    job=os.environ.get('SLURM_JOB_ID','')
    if task not in c.tasks() or not re.fullmatch('[1-9][0-9]*',job):raise PermissionError('Registered Slurm task required')
    for _ in range(12):
        matches=[r for r in campaign.accepted_jobs(spec,unambiguous=False) if r['job']==job and r['task']==task]
        if len(matches)==1:break
        time.sleep(1)
    else:raise PermissionError('No accepted task/job binding')
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*hydra\s*$',controller(['show','config'])):raise PermissionError('Hydra required')
    fields=dict(x.split('=',1) for x in controller(['show','job','-o',job]).split() if '=' in x)
    gpu=task in c.GPU_TASKS;cpus=12 if gpu else 4 if task=='prepare' else 1
    memory=96000 if gpu or task=='prepare' else 4000
    expected=dict(JobId=job,JobState='RUNNING',Account='default',QOS='normal',Partition='gpus' if gpu else 'compute',
        JobName='lukaemb0_'+task,Comment=spec['content_hash']+':'+task,WorkDir=spec['project'],NumNodes='1')
    if any(fields.get(k)!=v for k,v in expected.items()):raise PermissionError('Scheduler identity differs')
    if fields.get('NumCPUs') not in (str(cpus),str(2*cpus)) or fields.get('CPUs/Task')!=str(cpus) or fields.get('NumTasks')!='1':
        raise PermissionError('CPU allocation/request differs')
    tres=dict(x.split('=',1) for x in fields.get('AllocTRES','').split(',') if '=' in x)
    mem=re.fullmatch(r'([0-9.]+)([KMGT]?)',tres.get('mem',''))
    if mem is None or Decimal(mem[1])*{'K':Decimal(1)/1024,'':1,'M':1,'G':1024,'T':1024**2}[mem[2]]!=memory:
        raise PermissionError('Allocation memory differs')
    minutes=spec['resources']['minutes'] if gpu else 240 if task=='prepare' else 60
    if allocation_minutes(fields.get('TimeLimit',''))!=minutes:raise PermissionError('Allocation walltime differs')
    if gpu:
        transport.check()
        if tres.get('gres/gpu')!='4' or any(k.startswith('gres/gpu:') and (k!='gres/gpu:geforce_gtx_1080_ti' or v!='4') for k,v in tres.items()):
            raise PermissionError('Four registered GTX1080Ti devices required')
        log.mark('BEGIN CUDA availability/device-count query')
        if not torch.cuda.is_available() or torch.cuda.device_count()!=4:raise PermissionError('Exactly four visible CUDA devices required')
        log.mark('END CUDA availability/device-count query')
        for i in range(4):
            log.mark(f'BEGIN CUDA properties device={i}')
            name=torch.cuda.get_device_name(i).removeprefix('NVIDIA ')
            if name!='GeForce GTX 1080 Ti' or torch.cuda.get_device_capability(i)!=(6,1):raise PermissionError('Wrong physical GPU family')
            log.mark(f'END CUDA properties device={i} name={name}')
    elif any(k.startswith('gres/gpu') for k in tres):raise PermissionError('CPU task unexpectedly allocated GPUs')
    if os.environ.get('PYTHONNOUSERSITE')!='1' or os.environ.get('LD_LIBRARY_PATH','').split(os.pathsep)[0]!=str(Path(spec['environment_dir'])/'lib'):
        raise ValueError('Use isolated worker environment')
    return job


def publish_task(spec,task,job,files):
    campaign.check(spec)
    receipt=c.artifact('TASK',parents=dict(spec=spec['content_hash']),task=task,job=job,files=files)
    destination=Path(spec['root'])/'reports'/(job+'.task.json') if task=='report' else Path(spec['root'])/'tasks'/(task+'.json')
    if destination.exists():
        old=load_json(destination);c.validate(old,'TASK',dict(spec=spec['content_hash']))
        destination=Path(spec['root'])/'tasks'/'recovery'/f'{task}-{job}.json'
    write_immutable_json(destination,receipt);return receipt


def scratch(job):
    root=Path('/dev/shm')/f'rlyang_d20emb0_{job}'
    if root.exists() or root.is_symlink() or not root.parent.is_dir():raise FileExistsError('Use a fresh allocation-local scratch root')
    root.mkdir(mode=0o700)
    return root


def cleanup(root,job):
    root=Path(root)
    if (root!=Path('/dev/shm')/f'rlyang_d20emb0_{job}' or root.is_symlink() or root.resolve()!=root
            or root.stat().st_uid!=os.getuid()):raise PermissionError('Unexpected allocation scratch cleanup target')
    shutil.rmtree(root)

def fit_files(spec,task):
    result=artifacts.completed(spec,task)
    return dict(result=file_ref(result['root']/'result.json'),epoch=file_ref(result['root']/'epochs/20.json'))

def task_receipt(spec,task):
    paths=[Path(spec['root'])/'tasks'/(task+'.json'),*sorted((Path(spec['root'])/'tasks/recovery').glob(task+'-*.json'))]
    accepted=campaign.accepted_jobs(spec,unambiguous=False);order={r['job']:i for i,r in enumerate(accepted)}
    candidates=[load_json(p) for p in paths if p.exists()]
    if not candidates:raise FileNotFoundError('Missing own task receipt: '+task)
    row=max(candidates,key=lambda r:order.get(r['job'],-1));c.validate(row,'TASK',dict(spec=spec['content_hash']))
    if row['task']!=task or not any(r['task']==task and r['job']==row['job'] for r in accepted):
        raise ValueError('Task/job binding differs')
    for ref in row['files'].values():setup.checked_ref(ref,spec['root'])
    if task in c.FITS and row['files']!=fit_files(spec,task):raise ValueError('Fit completion binding differs')
    return row

def run(spec,task):
    with log.stage('owned worker source/runtime verification'):
        kernel.configure(1,12);campaign.check(spec)
    job=allocation(spec,task);root=Path(spec['root'])
    if task=='prepare':
        inventory=setup.copy_setup(spec)
        loaded=population.load(spec['dataset'],root/'population')
        if loaded[0]!=spec['population']:raise ValueError('Copied population differs')
        starts=setup.compare_starts(spec,artifacts.prepare_starts(spec))
        path=root/'setup.json'
        if path.exists():
            if load_json(path)!=inventory:raise ValueError('Setup inventory differs')
        else:write_immutable_json(path,inventory)
        return publish_task(spec,task,job,dict(starts=file_ref(root/'starts/manifest.json'),setup=file_ref(path)))
    if task=='report':
        from .reporting import results
        value=results(spec);path=root/'reports'/(job+'.json');write_immutable_json(path,value)
        if not value['missing']:
            canonical=root/'results.json'
            if canonical.exists():
                if load_json(canonical)!=value:raise ValueError('Canonical results differ')
            else:write_immutable_json(canonical,value)
        return publish_task(spec,task,job,dict(results=file_ref(path)))
    c.cell(task);task_receipt(spec,'prepare')
    if (artifacts.fit_root(spec,task)/'result.json').exists():
        return publish_task(spec,task,job,fit_files(spec,task))
    import resource
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    node=scratch(job)
    try:
        needed=inputs.planned_peak(spec['population'],[('D000',True)])
        if shutil.disk_usage(node).free<needed:raise OSError(f'Need {needed/2**30:.1f} GiB allocation RAM scratch')
        command=launch.command(spec['project'],root,task,node)
        launch.validate(command);launch.validate(launch.command(spec['project'],root,task,node,startup_only=True))
        env=dict(os.environ,LUKABREC_INPUT_LAUNCHER_PID=str(os.getpid()),**transport.ENVIRONMENT)
        startup.folder(spec,job).mkdir(parents=True,exist_ok=False)
        with log.stage('early GPU acceptance before particle reads'):
            subprocess.run(launch.startup_command(spec['project'],root,task,node),check=True,env=env)
            startup.check(spec,task,job)
        with log.stage('canonical scalar population replay'):
            loaded=population.load(spec['dataset'],root/'population')
        with log.stage('input build coordinate=D000 targets=True'):
            inputs.prepare_node(spec,node/'D000','D000',targets=True,loaded=loaded,
                frozen_normalization=norms.qualified(spec),normalization_evidence=root/'normalization'/f'{task}-{job}.json')
        log.disable_stall_traces()
        with log.stage('four-rank EMB0 fit'):
            campaign.check(spec);subprocess.run(command,check=True,env=env)
    finally:
        cleanup(node,job)
    return publish_task(spec,task,job,fit_files(spec,task))

def rank(spec,task,node,*,startup_only=False):
    c.cell(task);rank=int(os.environ.get('RANK','-1'))
    if rank not in range(4) or os.environ.get('LOCAL_RANK')!=str(rank) or os.environ.get('WORLD_SIZE')!='4':
        raise PermissionError('Four local GPU ranks required')
    transport.check();torch.cuda.set_device(rank);kernel.configure(4,12);campaign.check(spec,live=False)
    job=allocation(spec,task)
    if Path(node)!=Path('/dev/shm')/f'rlyang_d20emb0_{job}':raise PermissionError('Scratch/job mismatch')
    trace=None
    if startup_only:
        log.disable_stall_traces();trace=(startup.folder(spec,job)/f'rank_{rank}.stack.log').open('x')
        faulthandler.cancel_dump_traceback_later();faulthandler.enable(file=trace)
        faulthandler.dump_traceback_later(40,repeat=True,file=trace)
    try:
        dist.init_process_group('nccl',timeout=timedelta(seconds=startup.COLLECTIVE_SECONDS if startup_only else 120))
        control=dist.new_group(backend='gloo',timeout=timedelta(seconds=startup.COLLECTIVE_SECONDS if startup_only else 1200))
        ctx=context(BaseContext,control,dist)(rank,4,torch.device('cuda',rank))
        if startup_only:return startup.run(spec,task,ctx,job)
        startup.check(spec,task,job)
        caches,targets,manifest=inputs.load_node(spec,Path(node)/'D000')
        if targets is None or targets.normalization['content_hash']!=norms.qualified(spec)['content_hash']:
            raise ValueError('Missing exact qualified TRAIN targets')
        arrays=population.rows(spec)
        for role,cache in caches.items():
            if not np.array_equal(cache.identities,arrays[role+'_identities']) or not np.array_equal(cache.labels,arrays[role+'_labels']):
                raise ValueError('Node canonical join differs')
        folder=artifacts.fit_root(spec,task)/'runs'/job
        ctx.main(lambda:folder.mkdir(parents=True,exist_ok=False))
        resources.accept(spec,task,caches,targets,arrays['train_pt'],ctx,folder,
            load_seconds=manifest['build_seconds'])
        log.mark('BEGIN scientific fit '+task);log.disable_stall_traces()
        return training.fit(spec,task,caches,targets,None,arrays['train_pt'],ctx,folder/'fit',job,
            validation_pt=arrays['validation_pt'])
    except Exception:
        if startup_only:
            error=c.artifact('EARLY_GPU_ERROR',parents=dict(spec=spec['content_hash'],policy=startup.policy()['content_hash']),
                task=task,job=job,rank=rank,traceback=traceback.format_exc(),synthetic_only=True)
            write_immutable_json(startup.folder(spec,job)/f'rank_{rank}.error.json',error)
        raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
        if trace is not None:
            faulthandler.cancel_dump_traceback_later();faulthandler.disable();trace.close()

