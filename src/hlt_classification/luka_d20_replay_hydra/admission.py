"""Bounded real-input four-card acceptance before the26 whole fits release."""
from pathlib import Path
from types import SimpleNamespace
import math,time
import numpy as np
import torch
from hlt_classification.data.cache_contracts import write_immutable_json
from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
from hlt_classification.luka_sixclass_balanced_oscar.model import installed_parity
from . import contracts as c,kernel,model,artifacts,readouts,resources,training,targets as assignment


def representatives():
    return tuple(dict.fromkeys((c.cell(t)['block'],c.cell(t)['encoder_enabled']) for t in c.FITS))


def tasks():
    return tuple(next(t for t in c.FITS if (c.cell(t)['block'],c.cell(t)['encoder_enabled'])==key) for key in representatives())


def run(spec,caches,truth,embeddings,pt,ctx):
    if ctx.world!=4:raise PermissionError('Acceptance requires four actual GPUs')
    installed=installed_parity(caches['train'],device=ctx.device)
    if installed.get('passed') is not True:raise ValueError('Installed-Weaver graph parity failed')
    proofs={};tr=caches['train'];parent=spec['parent_measured'];delayed_pairs={}
    for block in ('B5','E0','E25','LR1'):
        outputs=[];rngs=[]
        for switch in ('ON','OFF'):
            task=f'{block}_{switch}_s10_r1';state,_=artifacts.start(spec,task)
            net,opt=kernel.build(task,spec['maximum'],ctx,state)
            ix=np.arange(c.BATCH)%len(tr);emb=None if c.cell(task)['teacher'] is None else embeddings[10][ix]
            value=kernel.update(net,opt,tr.batch(ix),emb,None,truth.batch(ix),task,ctx,2.)
            outputs.append(resources.snapshot(net,opt,value['total']))
            from .identity import tree_hash
            rngs.append(tree_hash(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(ctx.device))))
            del net,opt;torch.cuda.empty_cache();ctx.barrier()
        compared=resources.compare(outputs[0],outputs[1],resources.TOLERANCES)
        rows=ctx.all(dict(comparison=compared,rng_equal=rngs[0]==rngs[1]))
        if any(r['comparison']['passed'] is not True or not r['rng_equal'] for r in rows):raise ValueError('Delayed ON/OFF control changes the ordinary update or RNG')
        delayed_pairs[block]=rows
    for task in tasks():
        x=c.cell(task);bank=None if x['teacher'] is None else SimpleNamespace(targets=embeddings[x['seed']])
        tg=assignment.Shuffled(truth,tr,pt) if x['target_assignment']=='within_class_pt_derangement' else truth
        if ctx.rank==0:print('REPLAY_ACCEPT BEGIN '+task,flush=True)
        parity=[resources.parity(spec,task,tr,tg,bank,ctx,position=p) for p in (2.,8.)]
        mini=resources.miniature(spec,task,caches,tg,bank,pt,ctx)
        state,_=artifacts.start(spec,task);net,opt=kernel.build(task,spec['maximum'],ctx,state)
        sampler=BalancedSampler(tr.labels,pt,seed=c.seeds(task)['sampler']);order=sampler.draw(1,draws=20*c.BATCH)
        # Exercise the largest selected TRAIN HLT and OFFLINE supports at global128.
        stress=[int(np.diff(tg.source.offsets if hasattr(tg,'source') else tg.offsets).argmax()),
            int(np.concatenate([np.diff(b.offsets) for b in tr.blocks]).argmax())]
        if hasattr(tg,'mapping'):stress[0]=int(np.flatnonzero(tg.mapping==stress[0])[0])
        if ctx.device.type=='cuda':torch.cuda.reset_peak_memory_stats(ctx.device)
        for index in stress:
            ix=np.full(c.BATCH,index,np.int64);emb=None if bank is None else bank.targets[ix]
            kernel.update(net,opt,tr.batch(ix),emb,None,tg.batch(ix),task,ctx,10.)
        begun=None
        for start in range(0,len(order),c.BATCH):
            if start==4*c.BATCH:ctx.sync();begun=time.monotonic()
            ix=order[start:start+c.BATCH];emb=None if bank is None else bank.targets[ix]
            kernel.update(net,opt,tr.batch(ix),emb,None,tg.batch(ix),task,ctx,10.)
        ctx.sync();step=max(ctx.all((time.monotonic()-begun)/16))
        measured=resources.memory(ctx)
        conservative=1.5*(2*parent['input_build_seconds']+20*(math.ceil(c.COUNTS['train']/c.BATCH)*step
            +4*parent['validation_pass_seconds']+3*parent['bn_seconds']))+3600
        if conservative>c.RESOURCES['minutes']*60:raise RuntimeError('Measured whole-fit envelope exceeds48h; revise resources explicitly')
        if measured['host_peak_bytes']>c.RESOURCES['memory_mb']*1024**2*.85:raise MemoryError('Acceptance host memory exceeds allocation margin')
        if ctx.device.type=='cuda' and torch.cuda.max_memory_allocated(ctx.device)>torch.cuda.get_device_properties(ctx.device).total_memory*.88:
            raise MemoryError('Acceptance GPU memory exceeds allocation margin')
        proofs[task]=dict(parity=parity,miniature=mini,train_step_seconds=step,memory=measured,
            conservative_seconds=conservative,validation_time_source='authenticated_parent_full150k_measurement',technical_only=True)
        del net,opt,state;torch.cuda.empty_cache();ctx.barrier()
        if ctx.rank==0:print(f'REPLAY_ACCEPT END {task} projected_hours={conservative/3600:.2f}',flush=True)
    result=c.artifact('ACCEPTANCE',parents=dict(spec=spec['content_hash']),world=ctx.world,
        installed_weaver=ctx.all(installed['content_hash']),proofs=proofs,delayed_pairs=delayed_pairs,passed=True,technical_updates_discarded=True,
        full_input_timing_source='authenticated_original600k_D20_measurement',probe_particle_inputs_only=True)
    ctx.main(lambda:write_immutable_json(Path(spec['root'])/'acceptance.json',result));return result
