"""Short four-GPU observational job; every model update is discarded."""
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
from hlt_classification.luka_d20_emb0_hydra import transport
from hlt_classification.luka_d20_full_hydra import kernel
from . import contracts as c,campaign,inputs,snapshot,measure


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
        if len([r for r in campaign.accepted(spec,unambiguous=False) if r['task']==task and r['job']==job])==1:break
        time.sleep(1)
    else:raise PermissionError('No accepted diagnostic job binding')
    if not re.search(r'(?m)^\s*ClusterName\s*=\s*hydra\s*$',controller(['show','config'])):raise PermissionError('Hydra required')
    fields=dict(x.split('=',1) for x in controller(['show','job','-o',job]).split() if '=' in x)
    gpu=task=='probe';cpus=12 if gpu else 4;memory=96000 if gpu else 32768
    expected=dict(JobId=job,JobState='RUNNING',Account='default',QOS='normal',Partition='gpus' if gpu else 'compute',
        JobName='lukadgrad_'+task,Comment=spec['content_hash']+':'+task,WorkDir=spec['project'],NumNodes='1',NumTasks='1')
    if any(fields.get(k)!=v for k,v in expected.items()):raise PermissionError('Diagnostic scheduler identity differs')
    if fields.get('NumCPUs') not in (str(cpus),str(2*cpus)) or fields.get('CPUs/Task')!=str(cpus):raise PermissionError('CPU allocation differs')
    tres=dict(x.split('=',1) for x in fields.get('AllocTRES','').split(',') if '=' in x)
    memory_value=re.fullmatch(r'([0-9.]+)([KMGT]?)',tres.get('mem',''))
    if memory_value is None or Decimal(memory_value[1])*{'K':Decimal(1)/1024,'':1,'M':1,'G':1024,'T':1024**2}[memory_value[2]]!=memory:
        raise PermissionError('Memory allocation differs')
    if allocation_minutes(fields.get('TimeLimit',''))!=(60 if gpu else 120):raise PermissionError('Walltime differs')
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


def command(spec):
    return [sys.executable,'-X','faulthandler','-u','-B','-s','-m','torch.distributed.run',
        '--standalone','--nnodes=1','--nproc-per-node=4','--max-restarts=0','--',
        str(Path(spec['project'])/'scripts/luka_d20_encoder_updates.py'),'rank',
        '--spec',str(Path(spec['root'])/'campaign_spec.json')]


def validate_command(args):
    from torch.distributed.run import get_args_parser
    args=args[args.index('torch.distributed.run')+1:];boundary=args.index('--')
    parsed=get_args_parser().parse_args(args)
    if (parsed.training_script!=args[boundary+1] or parsed.training_script_args!=args[boundary+2:]
            or parsed.nproc_per_node!='4' or parsed.nnodes!='1' or not parsed.standalone or parsed.max_restarts!=0):
        raise ValueError('Installed torchrun parser changed diagnostic arguments')


def run(spec,task):
    kernel.configure(1,4 if task=='prepare' else 12);p=campaign.check(spec);job=allocation(spec,task);root=Path(spec['root'])
    if task=='prepare':
        value=inputs.prepare(spec,p);write_immutable_json(root/'prepare.json',c.artifact('TASK',
            parents=dict(spec=spec['content_hash']),job=job,task=task,inputs=value['content_hash']))
        return
    prepared=load_json(root/'prepare.json');c.validate(prepared,'TASK',dict(spec=spec['content_hash']))
    if not any(r['task']=='prepare' and r['job']==prepared['job'] for r in campaign.accepted(spec)):
        raise ValueError('Preparation scheduler binding differs')
    value=load_json(root/'inputs/manifest.json')
    if value['content_hash']!=prepared['inputs']:raise ValueError('Prepared input receipt differs')
    args=command(spec);validate_command(args)
    subprocess.run(args,check=True,env=dict(os.environ,**transport.ENVIRONMENT))


def rank(spec):
    r=int(os.environ.get('RANK','-1'))
    if r not in range(4) or os.environ.get('LOCAL_RANK')!=str(r) or os.environ.get('WORLD_SIZE')!='4':raise PermissionError('Four local ranks required')
    transport.check();torch.cuda.set_device(r);kernel.configure(4,12);p=campaign.check(spec,live=False)
    job=allocation(spec,'probe')
    dist.init_process_group('nccl',timeout=timedelta(seconds=120))
    control=dist.new_group(backend='gloo',timeout=timedelta(seconds=180))
    ctx=context(BaseContext,control,dist)(r,4,torch.device('cuda',r))
    try:
        tensor=torch.tensor([r+1.],device=ctx.device);dist.all_reduce(tensor);ctx.sync()
        if tensor.item()!=10:raise ValueError('GPU transport tensor sum differs')
        tensor.fill_(42 if r==0 else 0);dist.broadcast(tensor,0);ctx.sync()
        if tensor.item()!=42 or sorted(x['rank'] for x in ctx.all(dict(rank=r)))!=list(range(4)):
            raise ValueError('GPU tensor/object transport differs')
        rows={};input_hash=None
        for task,record in spec['snapshots'].items():
            # Load only captured state, never a live parent's changing restart file.
            state=snapshot.load(record,p,spec['root']);net,opt=kernel.build(task,p['maximum'],ctx)
            evidence,cache,targets,embedding,draws=inputs.load(spec,task)
            input_hash=evidence['content_hash'];measurements=[]
            for batch,ix in enumerate(draws,1):
                if r==0:print(f'D20_ENCODER_UPDATES BEGIN task={task} epoch={record["epoch"]} batch={batch}/{c.BATCHES}',flush=True)
                ctx.sync();torch.cuda.reset_peak_memory_stats(ctx.device);begun=time.monotonic()
                result=measure.measure(net,opt,state,cache.batch(ix),embedding[ix],targets.batch(ix),task,ctx,record['position'])
                result['batch']=batch;result['elapsed_seconds']=time.monotonic()-begun;measurements.append(result)
                import resource
                result['resources']=ctx.all(dict(rank=r,gpu=torch.cuda.get_device_name(ctx.device),
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(ctx.device),
                    cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(ctx.device),
                    host_maxrss_bytes=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                output=c.artifact('MEASUREMENT',parents=dict(spec=spec['content_hash'],inputs=input_hash,snapshot=record['content_hash']),
                    job=job,task=task,batch=batch,measurement=result)
                ctx.main(lambda:write_immutable_json(Path(spec['root'])/'measurements'/task/f'{batch:02d}.json',output))
                if r==0:print(f'D20_ENCODER_UPDATES END task={task} batch={batch} seconds={result["elapsed_seconds"]:.1f}',flush=True)
            rows[task]=measurements
            del net,opt,state,cache,targets,embedding;torch.cuda.empty_cache();ctx.barrier()
        result=c.artifact('RESULT',parents=dict(spec=spec['content_hash'],inputs=input_hash),job=job,
            snapshots={t:s['content_hash'] for t,s in spec['snapshots'].items()},measurements=rows,
            science_fits=0,source_parent_files_changed=False)
        ctx.main(lambda:write_immutable_json(Path(spec['root'])/'result.json',result))
    finally:
        dist.destroy_process_group()
