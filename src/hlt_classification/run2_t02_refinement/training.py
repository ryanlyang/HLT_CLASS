"""Adapted frozen-target student runner; old scientific modules stay immutable."""
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ..run2_campaign import training as native, sampling, ema
from ..run2_t02 import models, training as donor
from ..run3_pilot import objectives, reporting
from . import contracts as c, inputs


def bindings(spec):
    return dict(spec=spec['content_hash'],reuse=spec['reuse']['content_hash'],roles=spec['role_maps']['content_hash'])


def history(spec,task):
    folder=Path(spec['root'])/task;p=bindings(spec);previous=dict(p);rows=[]
    for number in range(1,spec['recipe']['epochs']+1):
        path=folder/f'epoch_{number:02d}.json'
        if not path.exists():break
        row=c.read(path,'EPOCH',previous)
        if (row['epoch']!=number or row['task']!=task or row['peak_weight']!=c.peak(task)
                or row['ema']['updates']!=number*c.steps(spec['recipe'])
                or row['last_graph_coefficient']!=c.coefficient(c.peak(task),number*c.steps(spec['recipe']),c.steps(spec['recipe']))):
            raise ValueError('Refinement epoch/weight/EMA clock differs')
        sampling.validate_evidence(row['sampling'],spec['recipe'],number)
        c.verified(folder,row['checkpoint'],f'epoch_{number:02d}.pt')
        rows.append(row);previous=dict(p,previous=row['content_hash'])
    if len(list(folder.glob('epoch_*.json')))!=len(rows):raise ValueError('Noncontiguous refinement epochs')
    return rows,previous


def checkpoint(folder,row):
    state=c.load_state(folder,row['checkpoint'],f"epoch_{row['epoch']:02d}.pt")
    if (state['parents']!=row['parents'] or state['epoch']!=row['epoch'] or state['task']!=row['task']
            or state['peak_weight']!=row['peak_weight']):raise ValueError('Refinement checkpoint binding differs')
    return state


def completed(spec,task):
    c.peak(task);folder=Path(spec['root'])/task
    fit=c.read(folder/'training_report.json','FIT',bindings(spec));rows,_=history(spec,task)
    if (len(rows)!=spec['recipe']['epochs'] or fit['epochs']!=len(rows)
            or fit['last_epoch']!=rows[-1]['content_hash'] or fit['task']!=task or fit['peak_weight']!=c.peak(task)):
        raise ValueError('Incomplete refinement fit')
    for mode in ('raw','ema'):
        chosen=donor.selected(rows,mode);value=fit[mode]
        if (value['epoch']!=chosen['epoch'] or value['selected']!=chosen['content_hash']
                or value['validation']!=chosen[mode]['validation'] or value['replay_exact'] is not True):
            raise ValueError('Refinement selection differs')
        suffix='_ema' if mode=='ema' else ''
        c.verified(folder,value['checkpoint'],'selected'+suffix+'.pt')
        c.verified(folder,value['predictions'],'validation'+suffix+'.npz')
    return fit


def epoch(net,optimizer,task,bundle,recipe,number,device,average,*,peak_weight):
    begin=monotonic();net.train();native._seed(recipe['seed']+number)
    train=bundle.train;order=sampling.order(train,recipe,number)
    rng=np.random.default_rng([recipe['seed'],number,1]);steps=c.steps(recipe);summed={};diagnostic=None
    for step,start in enumerate(range(0,len(order),recipe['batch']),1):
        ix=order[start:start+recipe['batch']];update=(number-1)*steps+step
        for group in optimizer.param_groups:group['lr']=native.lr(recipe,update,steps)
        optimizer.zero_grad(set_to_none=True);y=torch.as_tensor(train.labels[ix],device=device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            out=net(*train.batch(ix,device))
        total,terms=objectives.objective('DE000',out,y,bundle.base_banks,ix,recipe,update/steps,
                                       matching=bundle.matching,rng=rng)
        extra,raw=models.graph_term(net,out,bundle.target(ix,device),c.coefficient(peak_weight,update,steps))
        if step==1 and number in (1,10,20):diagnostic=donor.gradient_evidence(terms['ce'],extra,net)
        terms=dict(terms,graph=extra,graph_raw=raw);total=total+extra
        if not torch.isfinite(total):raise ValueError('Nonfinite refinement loss')
        total.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),math.inf,error_if_nonfinite=True)
        optimizer.step();average.update(net.native)
        for key,value in dict(terms,total=total).items():
            summed[key]=summed.get(key,0.)+len(ix)*value.detach().double()
        if step%256==0 or step==steps:
            print(f'T02REF {task} epoch={number} step={step}/{steps} elapsed={monotonic()-begin:.1f}s',flush=True)
    return {k:float(v/len(order)) for k,v in summed.items()},diagnostic


def fit(spec,task,device,job,*,stop_after=None):
    peak=c.peak(task);start=monotonic();folder=Path(spec['root'])/task;r=spec['recipe']
    if (folder/'training_report.json').exists():return completed(spec,task)
    if stop_after is not None and (spec['mode']!='mini' or task!='W30' or stop_after!=1):
        raise ValueError('Only the mini W30 epoch-one stop is registered')
    bundle,reference=inputs.load(spec,device);train,val=bundle.train,bundle.validation
    native._seed(r['seed']);net=models.student().to(device);average=ema.Average(net.native)
    optimizer=torch.optim.AdamW(net.parameters(),lr=r['peak_lr'],betas=tuple(r['betas']),eps=r['eps'],weight_decay=r['weight_decay'])
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    rows,previous=history(spec,task);restored=len(rows)
    for row in rows:
        if row['sampling']!=sampling.evidence(train,r,row['epoch']):raise ValueError('Sampling order changed')
    if rows:
        state=checkpoint(folder,rows[-1]);net.load_state_dict(state['net']);native._trim(net,state['trim'])
        optimizer.load_state_dict(state['optimizer']);average.restore(state['ema'],len(rows)*c.steps(r));del state
    if stop_after is not None and len(rows)>=stop_after:return None
    for number in range(len(rows)+1,r['epochs']+1):
        begin=monotonic();losses,gradient=epoch(net,optimizer,task,bundle,r,number,device,average,peak_weight=peak)
        trained=monotonic();metrics={}
        for mode,network in (('raw',net.native),('ema',average.model)):
            pred=native.predict(network,val,device,r['batch']);measured=reporting.metrics(val.labels,pred['logits'])
            metrics[mode]=dict(validation=measured,recovery_pct=donor._recovery(measured,reference,mode) if spec['mode']=='full' else {})
            print(f"{task} epoch={number} {mode} AUC={measured['macro_ovr_auc']:.8f} accuracy={measured['accuracy']:.6f}",flush=True)
        validated=monotonic();state=dict(net=net.state_dict(),optimizer=optimizer.state_dict(),trim=native._trim(net),
            ema=average.state(),parents=previous,task=task,epoch=number,peak_weight=peak)
        ck=c.save_state(folder/f'epoch_{number:02d}.pt',state);metrics['ema']['updates']=average.updates
        row=c.publish(folder/f'epoch_{number:02d}.json','EPOCH',previous,task=task,epoch=number,peak_weight=peak,job=job,
            last_graph_coefficient=c.coefficient(peak,number*c.steps(r),c.steps(r)),
            checkpoint=ck,losses=losses,gradient=gradient,sampling=sampling.evidence(train,r,number),
            train_seconds=trained-begin,validation_seconds=validated-trained,checkpoint_seconds=monotonic()-validated,**metrics)
        rows.append(row);previous=dict(bindings(spec),previous=row['content_hash'])
        if stop_after==number:return None
    del optimizer;exported={};replay_start=monotonic()
    for mode in ('raw','ema'):
        chosen=donor.selected(rows,mode);state=checkpoint(folder,chosen)
        if mode=='raw':net.load_state_dict(state['net']);native._trim(net,state['trim']);network=net.native
        else:average.restore(state['ema'],chosen['epoch']*c.steps(r));network=average.model
        del state;suffix='_ema' if mode=='ema' else ''
        ck=c.save_state(folder/('selected'+suffix+'.pt'),dict(state=network.state_dict(),trim=native._trim(network),
            epoch=chosen['epoch'],task=task,peak_weight=peak,readout=mode,parents=dict(epoch=chosen['content_hash'])))
        reference_pred=native.predict(network,val,device,r['batch'])
        stripped=models.student().native.to(device);payload=c.load_state(folder,ck,'selected'+suffix+'.pt')
        stripped.load_state_dict(payload['state']);native._trim(stripped,payload['trim'])
        pred=native.predict(stripped,val,device,r['batch'])
        if (not np.array_equal(reference_pred['logits'],pred['logits'])
                or reporting.metrics(val.labels,pred['logits'])!=chosen[mode]['validation']):
            raise ValueError('Refinement standalone native replay differs')
        exported[mode]=dict(epoch=chosen['epoch'],selected=chosen['content_hash'],validation=chosen[mode]['validation'],
            checkpoint=ck,predictions=c.save_arrays(folder/('validation'+suffix+'.npz'),pred),replay_exact=True)
        del stripped,pred,reference_pred,payload
    return c.publish(folder/'training_report.json','FIT',bindings(spec),task=task,peak_weight=peak,job=job,epochs=len(rows),
        last_epoch=rows[-1]['content_hash'],restored_epoch=restored,initialization=net.t02_initialization,
        train_seconds=sum(v['train_seconds'] for v in rows),validation_seconds=sum(v['validation_seconds'] for v in rows),
        checkpoint_seconds=sum(v['checkpoint_seconds'] for v in rows),replay_seconds=monotonic()-replay_start,
        epoch_checkpoint_bytes=max(v['checkpoint']['bytes'] for v in rows),
        gpu_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0,
        device=dict(type=device.type,name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'),
        seconds=monotonic()-start,**exported)
