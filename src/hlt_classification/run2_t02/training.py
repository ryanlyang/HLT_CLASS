"""Whole-fit epoch restarts, isolated graph supervision and native RAW/EMA exports."""
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from ..data.cache_contracts import load_npz_arrays
from ..run2_campaign import training as old, sampling, ema
from ..run3_pilot import reporting, objectives
from . import contracts as c, data, models, banks


def parents(spec,cache,task,graph_bank=None):
    p=dict(spec=spec['content_hash'],trees=cache['content_hash'],parents=spec['parent_evidence']['content_hash'])
    if task!='T02':
        if graph_bank is None: raise ValueError('Student requires a frozen graph bank')
        p['bank']=graph_bank['content_hash']
    return p


def history(folder,p,recipe,task):
    rows=[];previous=dict(p)
    for epoch in range(1,recipe['epochs']+1):
        path=folder/f'epoch_{epoch:02d}.json'
        if not path.exists(): break
        row=c.read(path,'EPOCH',previous)
        if row['epoch']!=epoch or row['task']!=task or row['ema']['updates']!=epoch*c.steps(recipe):
            raise ValueError('Invalid T02 epoch chain')
        sampling.validate_evidence(row['sampling'],recipe,epoch)
        c.verified(folder,row['checkpoint'],f'epoch_{epoch:02d}.pt')
        rows.append(row);previous=dict(p,previous=row['content_hash'])
    # A hole with later metadata is corruption, never a reason to restart at zero.
    if len(list(folder.glob('epoch_*.json')))!=len(rows):
        raise ValueError('Noncontiguous committed epoch history')
    return rows,previous


def checkpoint(folder,row):
    state=c.load_state(folder,row['checkpoint'],f"epoch_{row['epoch']:02d}.pt")
    if state['parents']!=row['parents'] or state['task']!=row['task'] or state['epoch']!=row['epoch']:
        raise ValueError('Checkpoint epoch/parent differs')
    return state


def selected(rows,readout):
    return max(rows,key=lambda r:reporting.selection(dict(epoch=r['epoch'],validation=r[readout]['validation'])))


def completed(spec,cache,task,graph_bank=None):
    folder=Path(spec['root'])/task;p=parents(spec,cache,task,graph_bank)
    fit=c.read(folder/'training_report.json','FIT',p)
    rows,_=history(folder,p,spec['recipe'],task)
    if len(rows)!=spec['recipe']['epochs'] or fit['last_epoch']!=rows[-1]['content_hash'] or fit['task']!=task:
        raise ValueError('Incomplete T02 fit')
    for readout in ('raw','ema'):
        row=selected(rows,readout);r=fit[readout]
        if r['epoch']!=row['epoch'] or r['selected']!=row['content_hash'] or r['validation']!=row[readout]['validation'] or r['replay_exact'] is not True:
            raise ValueError('T02 selected readout differs')
        c.verified(folder,r['checkpoint'],'selected'+('_ema' if readout=='ema' else '')+'.pt')
        c.verified(folder,r['predictions'],'validation'+('_ema' if readout=='ema' else '')+'.npz')
    if fit['checkpoint']!=fit['raw']['checkpoint']:
        raise ValueError('Graph RAW export checkpoint binding differs')
    return fit


@torch.no_grad()
def predict(net,dataset,device,batch,teacher=False):
    if dataset.role!='validation':
        raise PermissionError('Only development validation prediction is authorized')
    if not teacher:
        return old.predict(net,dataset,device,batch)
    net.eval();z=np.empty((len(dataset.ids),6),np.float32)
    for start in range(0,len(z),batch):
        ix=slice(start,start+batch);z[ix]=net(None,dataset.batch(ix,device))['logits'].cpu().numpy()
    if not np.isfinite(z).all():raise ValueError('Nonfinite graph validation logits')
    return dict(identities=dataset.ids,labels=dataset.labels,logits=z)


def gradient_evidence(ce,graph,net):
    params=[p for p in net.native.parameters() if p.requires_grad]
    a=torch.autograd.grad(ce,params,retain_graph=True,allow_unused=True)
    b=torch.autograd.grad(graph,params,retain_graph=True,allow_unused=True)
    pairs=[(x.float(),y.float()) for x,y in zip(a,b) if x is not None and y is not None]
    head=torch.autograd.grad(graph,list(net.graph_projection.parameters()),retain_graph=True,allow_unused=True)
    if not pairs or any(x is None or not torch.isfinite(x).all() for x in head):
        raise ValueError('Graph head/native gradient is disconnected or nonfinite')
    aa=sum(x.float().square().sum() for x in a if x is not None)
    bb=sum(y.float().square().sum() for y in b if y is not None)
    ab=sum((x*y).sum() for x,y in pairs)
    return dict(scope='first_training_batch_native_encoder_and_classifier',
        ce_norm=float(aa.sqrt()),graph_weighted_norm=float(bb.sqrt()),
        cosine=float(ab/(aa*bb).sqrt()) if aa>0 and bb>0 else None,
        projection_norm=float(sum(x.float().square().sum() for x in head).sqrt()))


def epoch(net,optimizer,task,train,base_banks,matching,graph_arrays,recipe,number,device,average):
    begin=monotonic();net.train();old._seed(recipe['seed']+number)
    order=sampling.order(train,recipe,number);rng=np.random.default_rng([recipe['seed'],number,1])
    b=recipe['batch'];steps=c.steps(recipe);summed={};diagnostic=None
    for step,start in enumerate(range(0,len(order),b),1):
        ix=order[start:start+b];update=(number-1)*steps+step
        for g in optimizer.param_groups:g['lr']=old.lr(recipe,update,steps)
        optimizer.zero_grad(set_to_none=True);y=torch.as_tensor(train.labels[ix],device=device)
        if task=='T02':
            out=net(None,train.batch(ix,device));total=F.cross_entropy(out['logits'],y)
            terms=dict(ce=total)
        else:
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                out=net(*train.batch(ix,device))
            total,terms=objectives.objective('DE000',out,y,base_banks,ix,recipe,update/steps,matching=matching,rng=rng)
            extra,raw=models.graph_term(net,out,banks.gather(graph_arrays,ix,device),c.coefficient(task,update,steps))
            if step==1 and number in (1,10,20):
                diagnostic=gradient_evidence(terms['ce'],extra,net)
            terms=dict(terms,graph=extra,graph_raw=raw);total=total+extra
        if not torch.isfinite(total):raise ValueError('Nonfinite training loss')
        total.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),math.inf,error_if_nonfinite=True)
        optimizer.step();average.update(net if task=='T02' else net.native)
        for k,v in dict(terms,total=total).items():
            summed[k]=summed.get(k,0.)+len(ix)*v.detach().double()
        if step%256==0 or step==steps:
            print(f'T02CAM {task} epoch={number} step={step}/{steps} elapsed={monotonic()-begin:.1f}s',flush=True)
    return {k:float(v/len(order)) for k,v in summed.items()},diagnostic


def _recovery(metrics,fits,readout):
    h=fits['M0HLT'] if readout=='raw' else fits['M0HLT']['ema']
    o=fits['OFFLINE'] if readout=='raw' else fits['OFFLINE']['ema']
    return {k:reporting.recovery(metrics[k],h['validation'][k],o['validation'][k])
            for k in ('accuracy','macro_ovr_auc')}


def fit(spec,cache,parent,population,fits,task,device,job,*,stop_after=None):
    if task not in c.FITS:raise ValueError('Unknown T02 fit')
    start=monotonic();folder=Path(spec['root'])/task;r=spec['recipe'];is_teacher=task=='T02'
    trees_train=data.load(spec,cache,'train');trees_val=data.load(spec,cache,'validation')
    graph_bank=graph_arrays=None
    if not is_teacher:
        teacher_fit=completed(spec,cache,'T02')
        graph_bank,graph_arrays=banks.read(spec,cache,teacher_fit,trees_train)
    p=parents(spec,cache,task,graph_bank)
    if (folder/'training_report.json').exists():return completed(spec,cache,task,graph_bank)
    train,val=(trees_train,trees_val) if is_teacher else (data.hlt(parent,population,'train',trees_train),data.hlt(parent,population,'validation',trees_val))
    if np.intersect1d(train.ids,val.ids).size:raise ValueError('Training/validation overlap')
    target_banks={} if is_teacher else banks.base_banks(parent,fits,train,device)
    matching=None if is_teacher else objectives.OfflineMatching(train,target_banks['OFFLINE'][0],r['contrastive'])
    old._seed(r['seed']);net=(models.teacher() if is_teacher else models.student()).to(device)
    average=ema.Average(net if is_teacher else net.native)
    options=dict(foreach=False,fused=False) if is_teacher else {}
    optimizer=torch.optim.AdamW(net.parameters(),lr=r['peak_lr'],betas=tuple(r['betas']),eps=r['eps'],weight_decay=r['weight_decay'],**options)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    rows,previous=history(folder,p,r,task)
    restored_epoch=len(rows)
    for row in rows:
        if row['sampling']!=sampling.evidence(train,r,row['epoch']):raise ValueError('Epoch draw order changed')
    if rows:
        state=checkpoint(folder,rows[-1]);net.load_state_dict(state['net']);old._trim(net,state['trim'])
        optimizer.load_state_dict(state['optimizer']);average.restore(state['ema'],len(rows)*c.steps(r));del state
    if stop_after is not None and (spec['mode']!='mini' or stop_after!=1):
        raise ValueError('Only miniature epoch-one stop is allowed')
    if stop_after is not None and len(rows)>=stop_after:return None
    for number in range(len(rows)+1,r['epochs']+1):
        begin=monotonic();losses,diagnostic=epoch(net,optimizer,task,train,target_banks,matching,graph_arrays,r,number,device,average)
        trained=monotonic();metrics={}
        for readout,network in (('raw',net if is_teacher else net.native),('ema',average.model)):
            pred=predict(network,val,device,r['batch'],is_teacher)
            m=reporting.metrics(val.labels,pred['logits']);metrics[readout]=dict(validation=m,recovery_pct=_recovery(m,fits,readout))
            print(f"{task} epoch={number} {readout} AUC={m['macro_ovr_auc']:.8f} accuracy={m['accuracy']:.6f}",flush=True)
        validated=monotonic()
        state=dict(net=net.state_dict(),optimizer=optimizer.state_dict(),trim=old._trim(net),ema=average.state(),
                   parents=previous,task=task,epoch=number)
        checkpoint_ref=c.save_state(folder/f'epoch_{number:02d}.pt',state)
        metrics['ema']['updates']=average.updates
        row=c.publish(folder/f'epoch_{number:02d}.json','EPOCH',previous,task=task,epoch=number,job=job,
            checkpoint=checkpoint_ref,losses=losses,gradient=diagnostic,sampling=sampling.evidence(train,r,number),
            train_seconds=trained-begin,validation_seconds=validated-trained,checkpoint_seconds=monotonic()-validated,
            **metrics)
        rows.append(row);previous=dict(p,previous=row['content_hash'])
        if stop_after==number:return None
    del optimizer
    exported={};replay_start=monotonic()
    for readout in ('raw','ema'):
        chosen=selected(rows,readout);state=checkpoint(folder,chosen)
        if readout=='raw':
            net.load_state_dict(state['net']);old._trim(net,state['trim']);network=net if is_teacher else net.native
        else:
            average.restore(state['ema'],chosen['epoch']*c.steps(r));network=average.model
        del state
        suffix='_ema' if readout=='ema' else ''
        payload=dict(state=network.state_dict(),trim=old._trim(network),epoch=chosen['epoch'],task=task,
                     readout=readout,parents=dict(epoch=chosen['content_hash']))
        ck=c.save_state(folder/('selected'+suffix+'.pt'),payload)
        reference=predict(network,val,device,r['batch'],is_teacher)
        # Reconstruct with ordinary parameter flags, then authenticate disk payload.
        native=(models.teacher() if is_teacher else models.student().native).to(device)
        state=c.load_state(folder,ck,'selected'+suffix+'.pt')
        native.load_state_dict(state['state']);old._trim(native,state['trim'])
        pred=predict(native,val,device,r['batch'],is_teacher)
        if not np.array_equal(reference['logits'],pred['logits']) or reporting.metrics(val.labels,pred['logits'])!=chosen[readout]['validation']:
            raise ValueError('Selected standalone readout replay differs')
        exported[readout]=dict(epoch=chosen['epoch'],selected=chosen['content_hash'],validation=chosen[readout]['validation'],
            checkpoint=ck,predictions=c.save_arrays(folder/('validation'+suffix+'.npz'),pred),replay_exact=True)
        del native,pred,reference
    result=c.publish(folder/'training_report.json','FIT',p,task=task,job=job,epochs=len(rows),
        checkpoint=exported['raw']['checkpoint'],last_epoch=rows[-1]['content_hash'],
        train_seconds=sum(x['train_seconds'] for x in rows),validation_seconds=sum(x['validation_seconds'] for x in rows),
        checkpoint_seconds=sum(x['checkpoint_seconds'] for x in rows),replay_seconds=monotonic()-replay_start,
        epoch_checkpoint_bytes=max(x['checkpoint']['bytes'] for x in rows),seconds=monotonic()-start,
        gpu_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0,
        device=dict(type=device.type,name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'),
        initialization=net.t02_initialization,restored_epoch=restored_epoch,**exported)
    return result


def export_bank(spec,cache,device,job=None):
    fit=completed(spec,cache,'T02');folder=Path(spec['root'])/'T02'
    net=models.teacher().to(device);state=c.load_state(folder,fit['checkpoint'],'selected.pt')
    if state['readout']!='raw' or state['epoch']!=fit['raw']['epoch']:
        raise ValueError('Teacher target readout differs')
    net.load_state_dict(state['state']);old._trim(net,state['trim'])
    return banks.publish(spec,cache,fit,net,data.load(spec,cache,'train'),device,job)
