"""Measured four-card technical admission; scientific scores never gate release."""
from pathlib import Path
from types import SimpleNamespace
import math,time
import numpy as np
import torch
from hlt_classification.data.cache_contracts import write_immutable_json
from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
from hlt_classification.luka_sixclass_balanced_oscar.model import installed_parity
from . import contracts as c,kernel,artifacts,resources,mixing

POSITIONS=(2.,8.,10.,16.)


def tasks():
    return tuple(name+'_s10' for name in c.CELLS)


def early_control(spec,task,tr,truth,embeddings,ctx):
    from hlt_classification.luka_d20_replay_hydra import kernel as donor
    from .identity import tree_hash
    state,_=artifacts.start(spec,task);ix=np.arange(min(c.BATCH,len(tr)))
    raw=tr.batch(ix);emb=embeddings[10][ix];target=truth.batch(ix)
    outputs=[];rng=[]
    for implementation,name in ((donor,'B5_OFF_s10_r1'),(kernel,task)):
        net,opt=implementation.build(name,spec['maximum'],ctx,state)
        losses=implementation.update(net,opt,raw,emb,None,target,name,ctx,2.)
        outputs.append(resources.snapshot(net,opt,losses['total']))
        rng.append(tree_hash(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(ctx.device))))
        del net,opt
        torch.cuda.empty_cache();ctx.barrier()
    comparison=resources.compare(*outputs,resources.TOLERANCES)
    rows=ctx.all(dict(comparison=comparison,rng_equal=rng[0]==rng[1]))
    if any(not r['comparison']['passed'] or not r['rng_equal'] for r in rows):
        raise ValueError('Pre-injection update differs from pinned original encoder-OFF control')
    return rows


def envelope(parent,step,probe_seconds):
    values=(parent['input_build_seconds'],parent['validation_pass_seconds'],parent['bn_seconds'],step,probe_seconds)
    if any(not math.isfinite(v) or v<0 for v in values) or step<=0:raise ValueError('Invalid measured timing')
    # All six streams on every epoch is an intentional upper bound.
    return 1.5*(2*parent['input_build_seconds']+c.EPOCHS*(
        math.ceil(c.COUNTS['train']/c.BATCH)*step+6*parent['validation_pass_seconds']+5*parent['bn_seconds'])
        +len(c.PROBE_EPOCHS)*probe_seconds)+3600


def validate(spec,value):
    c.validate(value,'ACCEPTANCE',dict(spec=spec['content_hash']))
    if (value['world']!=4 or value['passed'] is not True or value['technical_updates_discarded'] is not True
            or set(value['proofs'])!=set(tasks()) or len(value['installed_weaver'])!=4
            or not value['mixing']['passed'] or value['mixing']['world']!=4
            or value['mixing']['optimizer_updates']!=0 or not value['mixing']['discarded']):
        raise ValueError('Incomplete actual four-GPU technical acceptance')
    for task,p in value['proofs'].items():
        if (not p['technical_only'] or tuple(x['position'] for x in p['parity'])!=POSITIONS
                or any(x['tolerances']!=resources.TOLERANCES or len(x['ranks'])!=4
                       or any(not r['passed'] for r in x['ranks']) for x in p['parity'])
                or len(p['early_control'])!=4
                or any(not r['comparison']['passed'] or not r['rng_equal'] for r in p['early_control'])):
            raise ValueError('Missing method parity or original-control evidence: '+task)
        m=p['miniature']
        if (not m['discarded'] or not m['native_reload'] or not m['gradient_counterfactual_checked']
                or m.get('optimizer_averages_unchanged_by_evaluation') is not True
                or m.get('sampler_order_unchanged') is not True
                or m['positions']!=[2.,8.,9.,10.] or m['partial_global_batch']!=64 or len(m['epochs'])!=4
                or any(set(row)!=c.expected_readouts(int(position)) for row,position in zip(m['epochs'],m['positions']))):
            raise ValueError('Incomplete production-worker miniature')
        if (not 0<p['conservative_seconds']<=c.RESOURCES['minutes']*60-3600
                or p['conservative_seconds']!=envelope(spec['parent_measured'],p['train_step_seconds'],p['probe_seconds'])
                or p['memory']['host_peak_bytes']>c.RESOURCES['memory_mb']*1024**2*.85
                or p['gpu_peak_bytes']>p['gpu_total_bytes']*.88):
            raise ValueError('Measured whole-fit time/memory allowance differs')
    return value


def run(spec,caches,truth,embeddings,pt,ctx):
    if ctx.world!=4 or ctx.device.type!='cuda':raise PermissionError('Acceptance requires four actual GPUs')
    installed=installed_parity(caches['train'],device=ctx.device)
    if installed.get('passed') is not True:raise ValueError('Installed-Weaver graph parity failed')
    proofs={};tr=caches['train'];parent=spec['parent_measured']
    for task in tasks():
        if ctx.rank==0:print('FOLLOWUP_ACCEPT BEGIN '+task,flush=True)
        bank=SimpleNamespace(targets=embeddings[10])
        early=early_control(spec,task,tr,truth,embeddings,ctx)
        parity=[resources.parity(spec,task,tr,truth,bank,ctx,position=p) for p in POSITIONS]
        torch.cuda.reset_peak_memory_stats(ctx.device)
        begun=time.monotonic()
        mini=resources.miniature(spec,task,caches,truth,bank,pt,ctx)
        miniature_seconds=max(ctx.all(time.monotonic()-begun))
        state,_=artifacts.start(spec,task);net,opt=kernel.build(task,spec['maximum'],ctx,state)
        sampler=BalancedSampler(tr.labels,pt,seed=c.seeds(task)['sampler'])
        order=sampler.draw(1,draws=20*c.BATCH)
        stress=[int(np.diff(truth.offsets).argmax()),
                int(np.concatenate([np.diff(b.offsets) for b in tr.blocks]).argmax())]
        for index in stress:
            ix=np.full(c.BATCH,index,np.int64)
            kernel.update(net,opt,tr.batch(ix),bank.targets[ix],None,truth.batch(ix),task,ctx,8.)
        timings=[]
        # Position eight exercises active reconstruction and both CATCH2 steps.
        for position in (8.,10.):
            begun=None
            for start in range(0,len(order),c.BATCH):
                if start==4*c.BATCH:ctx.sync();begun=time.monotonic()
                ix=order[start:start+c.BATCH]
                kernel.update(net,opt,tr.batch(ix),bank.targets[ix],None,truth.batch(ix),task,ctx,position)
            ctx.sync();timings.append(max(ctx.all((time.monotonic()-begun)/16)))
        step=max(timings)
        # Includes cloned actual AdamW diagnostics; using the entire miniature time is conservative.
        conservative=envelope(parent,step,miniature_seconds)
        measured=resources.memory(ctx);peak=max(ctx.all(torch.cuda.max_memory_allocated(ctx.device)))
        proofs[task]=dict(parity=parity,early_control=early,miniature=mini,train_step_seconds=step,
            phase_step_seconds=timings,probe_seconds=miniature_seconds,memory=measured,gpu_peak_bytes=peak,
            gpu_total_bytes=min(ctx.all(torch.cuda.get_device_properties(ctx.device).total_memory)),
            conservative_seconds=conservative,validation_time_source='authenticated_parent_full150k_measurement',
            technical_only=True)
        del net,opt,state;torch.cuda.empty_cache();ctx.barrier()
        if ctx.rank==0:print(f'FOLLOWUP_ACCEPT END {task} projected_hours={conservative/3600:.2f}',flush=True)
    mix=mixing.technical(spec,caches,pt,ctx)
    result=c.artifact('ACCEPTANCE',parents=dict(spec=spec['content_hash']),world=ctx.world,job=__import__('os').environ['SLURM_JOB_ID'],
        installed_weaver=ctx.all(installed['content_hash']),proofs=proofs,mixing=mix,
        passed=True,technical_updates_discarded=True,
        full_input_timing_source='authenticated_original600k_D20_measurement',probe_particle_inputs_only=True)
    validate(spec,result)
    ctx.main(lambda:write_immutable_json(Path(spec['root'])/'acceptance.json',result))
    return result
