"""Isolated whole-fit replay jobs with bounded acceptance before input building."""
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
import os
import re
import subprocess
import sys
import time
import torch
import torch.distributed as dist
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.data.cache_contracts import load_json,write_immutable_json
from hlt_classification.luka_fullstat_multiview.execution import allocation_minutes
from hlt_classification.luka_subclass_ddp_hydra.distributed import Context as BaseContext
from hlt_classification.operations.hydra_reconstruction_gpu_diagnostic import context
from . import kernel
from . import contracts as c,campaign,inputs,setup,probe,admission,artifacts,training,resources,transport,diagnostics,parents,mix_inputs,mixing


def controller(args):
    for attempt in range(3):
        p=subprocess.run(['scontrol',*args],check=False,capture_output=True,text=True,timeout=30)
        if p.returncode==0:return p.stdout
        if attempt<2:time.sleep(5*(attempt+1))
    raise RuntimeError('Read-only Slurm query failed: '+p.stderr)


def allocation(spec,task):
    job=os.environ.get('SLURM_JOB_ID','')
    if task not in campaign.TASKS or not re.fullmatch('[1-9][0-9]*',job):raise PermissionError('Registered Slurm job required')
    for attempt in range(12):
        if len([r for r in campaign.accepted_jobs(spec,unambiguous=False) if r['task']==task and r['job']==job])==1:break
        time.sleep(1)
    else:raise PermissionError('No accepted diagnostic job binding')
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*hydra\s*$',controller(['show','config'])):raise PermissionError('Hydra required')
    fields=dict(x.split('=',1) for x in controller(['show','job','-o',job]).split() if '=' in x)
    request=campaign.request(task,spec);gpu=request['gpu'];cpus=request['cpus'];memory=request['memory_mb']
    expected=dict(JobId=job,JobState='RUNNING',Account='default',QOS='normal',Partition='gpus' if gpu else 'compute',
        JobName='lukaf600_'+task,Comment=spec['content_hash']+':'+task,WorkDir=spec['project'],NumNodes='1',NumTasks='1')
    if any(fields.get(k)!=v for k,v in expected.items()):raise PermissionError('Diagnostic scheduler identity differs')
    if fields.get('NumCPUs') not in (str(cpus),str(2*cpus)) or fields.get('CPUs/Task')!=str(cpus):raise PermissionError('CPU allocation differs')
    tres=dict(x.split('=',1) for x in fields.get('AllocTRES','').split(',') if '=' in x)
    memory_value=re.fullmatch(r'([0-9.]+)([KMGT]?)',tres.get('mem',''))
    if memory_value is None or Decimal(memory_value[1])*{'K':Decimal(1)/1024,'':1,'M':1,'G':1024,'T':1024**2}[memory_value[2]]!=memory:
        raise PermissionError('Memory allocation differs')
    if allocation_minutes(fields.get('TimeLimit',''))!=request['minutes']:raise PermissionError('Walltime differs')
    if gpu:
        transport.check()
        if (tres.get('gres/gpu')!='4' or any(k!='gres/gpu:geforce_gtx_1080_ti' or v!='4' for k,v in tres.items() if k.startswith('gres/gpu:'))
                or not torch.cuda.is_available() or torch.cuda.device_count()!=4):raise PermissionError('Four GTX1080Ti GPUs required')
        for i in range(4):
            if torch.cuda.get_device_name(i).removeprefix('NVIDIA ')!='GeForce GTX 1080 Ti' or torch.cuda.get_device_capability(i)!=(6,1):
                raise PermissionError('Wrong actual GPU family')
    elif any(k.startswith('gres/gpu') for k in tres):raise PermissionError('CPU preparation unexpectedly received GPUs')
    if (os.environ.get('PYTHONNOUSERSITE')!='1'
            or os.environ.get('LD_LIBRARY_PATH','').split(os.pathsep)[0]!=spec['environment_dir']+'/lib'):
        raise PermissionError('Use isolated absolute worker environment')
    return job


def command(spec,task,node=None,*,startup_only=False):
    args=[sys.executable,'-X','faulthandler','-u','-B','-s','-m','torch.distributed.run',
        '--standalone','--nnodes=1','--nproc-per-node=4','--max-restarts=0','--',
        str(Path(spec['project'])/'scripts/luka_d20_followup_hydra.py'),'rank','--spec',
        str(Path(spec['root'])/'campaign_spec.json'),'--task',task]
    if node is not None:args+=['--node',str(node)]
    if startup_only:args+=['--startup-only']
    return args


def validate_command(args):
    from torch.distributed.run import get_args_parser
    args=args[args.index('torch.distributed.run')+1:];boundary=args.index('--');parsed=get_args_parser().parse_args(args)
    if (parsed.training_script!=args[boundary+1] or parsed.training_script_args!=args[boundary+2:]
            or parsed.nproc_per_node!='4' or parsed.nnodes!='1' or not parsed.standalone or parsed.max_restarts!=0):
        raise ValueError('Installed torchrun changed replay arguments')


def prepared(spec):
    receipt=load_json(Path(spec['root'])/'tasks/prepare.json');c.validate(receipt,'TASK',dict(spec=spec['content_hash']))
    if not any(r['task']=='prepare' and r['job']==receipt['job'] for r in campaign.accepted_jobs(spec)):raise ValueError('Prepared job binding differs')
    for ref in receipt['files'].values():setup.checked_ref(ref,spec['root'])
    return receipt


def scratch(job):
    path=Path('/dev/shm')/('rlyang_d20followup_'+job)
    if path.exists() or path.is_symlink():raise FileExistsError('Fresh owned allocation scratch required')
    path.mkdir(mode=0o700);return path


def cleanup(node,job):
    import shutil
    if (Path(node)!=Path('/dev/shm')/('rlyang_d20followup_'+job) or node.resolve()!=node
            or node.is_symlink() or node.stat().st_uid!=os.getuid()):raise PermissionError('Scratch cleanup escaped owned allocation')
    shutil.rmtree(node)


def run(spec,task):
    from hlt_classification.data.cache_contracts import load_npz_arrays
    kernel.configure(1,campaign.request(task,spec)['cpus']);campaign.check(spec);job=allocation(spec,task);root=Path(spec['root'])
    if task=='prepare':
        loaded=setup.prepare(spec);record=probe.prepare(spec,loaded)
        value=c.artifact('TASK',parents=dict(spec=spec['content_hash']),task=task,job=job,
            files=dict(rows=file_ref(root/'rows.npz'),probe=file_ref(root/'probe/manifest.json'),starts=file_ref(root/'starts/manifest.json')))
        write_immutable_json(root/'tasks/prepare.json',value);return value
    if task=='release':return campaign.release(spec)
    if task=='report':
        from .reporting import results
        value=results(spec);write_immutable_json(root/'reports'/(job+'.json'),value)
        if not value['interim']:write_immutable_json(root/'results.json',value)
        return value
    prepared(spec)
    if task in c.MIX_PREPARE_TASKS:
        seed=c.mix_seed(task);source=parents.freeze(spec,seed,job)
        arrays=load_npz_arrays(setup.checked_ref(prepared(spec)['files']['rows'],spec['root']))
        selected=mix_inputs.selection(spec,seed,arrays)
        value=c.artifact('TASK',parents=dict(spec=spec['content_hash']),task=task,job=job,
            files=dict(sources=file_ref(root/'mix_sources'/f'seed_{seed}.json'),
                       selection=file_ref(root/'mix_sources'/f'selection_{seed}.json')))
        write_immutable_json(root/'tasks'/f'{task}-{job}.json',value);return value
    if task=='accept':
        args=command(spec,task);validate_command(args)
        diagnostics.disable_stall_traces()
        subprocess.run(args,check=True,env=dict(os.environ,LUKABREC_INPUT_LAUNCHER_PID=str(os.getpid())))
        return
    is_mix=task in c.MIX_TASKS
    if is_mix:
        parents.load_sources(spec,c.mix_seed(task));mix_inputs.load_selection(spec,c.mix_seed(task))
        if (root/'mixing'/task/'result.json').exists():raise FileExistsError('Mixing evaluation already complete')
    else:
        c.cell(task)
        if (artifacts.fit_root(spec,task)/'result.json').exists():raise FileExistsError('Follow-up fit already complete')
    node=scratch(job);env=dict(os.environ,LUKABREC_INPUT_LAUNCHER_PID=str(os.getpid()))
    try:
        early=command(spec,task,node,startup_only=True);validate_command(early)
        step=['srun','--exact','--nodes=1','--ntasks=1','--cpus-per-task=12','--mem='+str(campaign.request(task,spec)['memory_mb'])+'M',
            '--gres=gpu:geforce_gtx_1080_ti:4','--kill-on-bad-exit=1','--export=ALL','--time=00:05:00',*early]
        subprocess.run(step,check=True,env=env)
        receipt=load_json(root/'early_gpu'/(job+'.json'));c.validate(receipt,'EARLY_GPU',dict(spec=spec['content_hash']))
        if receipt['job']!=job or receipt['task']!=task or receipt['passed'] is not True:raise ValueError('Early replay GPU proof differs')
        if is_mix:mix_inputs.prepare(spec,c.mix_seed(task),node/'D000')
        else:
            loaded=setup.population.load(spec['dataset'],root/'population')
            if loaded[0]!=spec['population']:raise ValueError('Replayed source population differs')
            inputs.prepare_node(spec,node/'D000','D000',targets=True,loaded=loaded,frozen_normalization=spec['normalization'],
                normalization_evidence=root/'normalization'/f'{task}-{job}.json')
        args=command(spec,task,node);validate_command(args);diagnostics.disable_stall_traces();subprocess.run(args,check=True,env=env)
    finally:cleanup(node,job)


def rank(spec,task,node=None,*,startup_only=False):
    from hlt_classification.data.cache_contracts import load_npz_arrays
    from hlt_classification.operations.hydra_reconstruction_gpu_diagnostic import SyntheticCache
    from hlt_classification.luka_balanced_reconstruction_hydra.startup import target
    import numpy as np
    r=int(os.environ.get('RANK','-1'))
    if r not in range(4) or os.environ.get('LOCAL_RANK')!=str(r) or os.environ.get('WORLD_SIZE')!='4':raise PermissionError('Four local ranks required')
    transport.check();torch.cuda.set_device(r);kernel.configure(4,12);campaign.check(spec,live=False);job=allocation(spec,task)
    dist.init_process_group('nccl',timeout=timedelta(seconds=45 if startup_only else 180))
    control=dist.new_group(backend='gloo',timeout=timedelta(seconds=120 if startup_only else 1200))
    ctx=context(BaseContext,control,dist)(r,4,torch.device('cuda',r))
    try:
        import socket
        properties=torch.cuda.get_device_properties(ctx.device)
        devices=ctx.all(dict(rank=r,name=properties.name,total_memory=properties.total_memory,
            uuid=str(getattr(properties,'uuid','unavailable')),capability=list(torch.cuda.get_device_capability(ctx.device))))
        if not startup_only:
            execution=c.artifact('EXECUTION',parents=dict(spec=spec['content_hash']),task=task,job=job,
                node=socket.gethostname(),devices=devices,torch_version=torch.__version__,cuda_version=torch.version.cuda,
                cudnn_version=torch.backends.cudnn.version(),transport='NCCL_P2P_DISABLE=1_Gloo_control_NCCL_tensors')
            ctx.main(lambda:write_immutable_json(Path(spec['root'])/'execution'/f'{task}-{job}.json',execution))
        tensor=torch.full((8,),r+1.,device=ctx.device);dist.all_reduce(tensor);ctx.sync()
        if not bool(torch.all(tensor==10)):raise ValueError('Replay GPU transport SUM differs')
        tensor.fill_(42 if r==0 else 0);dist.broadcast(tensor,0);ctx.sync()
        if not bool(torch.all(tensor==42)) or sorted(ctx.all(r))!=list(range(4)):raise ValueError('Replay tensor/object transport differs')
        if task=='accept':
            caches,truth,banks,pt,_=probe.load(spec);return admission.run(spec,caches,truth,banks,pt,ctx)
        if Path(node)!=Path('/dev/shm')/('rlyang_d20followup_'+job):raise PermissionError('Scratch/job mismatch')
        if startup_only:
            cache=SyntheticCache()
            class Targets:
                def batch(self,ix):return [target(i,spec['maximum']) for i in ix]
            proof=resources.parity(spec,c.FITS[0] if task in c.MIX_TASKS else task,cache,Targets(),None,ctx,position=8.)
            value=c.artifact('EARLY_GPU',parents=dict(spec=spec['content_hash']),task=task,job=job,proof=proof,passed=True,technical_only=True)
            ctx.main(lambda:write_immutable_json(Path(spec['root'])/'early_gpu'/(job+'.json'),value));return value
        receipt=prepared(spec);arrays=load_npz_arrays(setup.checked_ref(receipt['files']['rows'],spec['root']))
        caches,truth,m=inputs.load_node(spec,Path(node)/'D000')
        if task in c.MIX_TASKS:
            if truth is not None or m['targets']:raise PermissionError('Mixing job received offline particle targets')
            return mixing.run(spec,c.mix_seed(task),caches,ctx,job)
        if m['normalization']!=spec['normalization']:raise ValueError('Applied historical normalization differs')
        bank=None if c.cell(task)['teacher'] is None else setup.bank(spec,c.cell(task)['seed'],caches['train'].identities,caches['train'].labels)
        mini=resources.miniature(spec,task,caches,truth,bank,arrays['train_pt'],ctx)
        folder=artifacts.fit_root(spec,task)/'runs'/job
        ctx.main(lambda:write_immutable_json(folder/'startup.json',c.artifact('STARTUP',parents=dict(spec=spec['content_hash']),task=task,job=job,miniature=mini,discarded=True)))
        diagnostics.disable_stall_traces()
        return training.fit(spec,task,caches,truth,bank,arrays['train_pt'],ctx,folder/'fit',job,validation_pt=arrays['validation_pt'])
    finally:
        dist.destroy_process_group()
