"""Real four-card parity, discarded miniatures, complete support and measured release."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math
import os
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from hlt_classification.data.cache_contracts import load_json,write_immutable_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref,validate_file_ref
from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
from hlt_classification.luka_subclass_ddp_hydra import distributed as d
from hlt_classification.luka_reconstruction_stability_hydra.kernel import snapshot,compare
from hlt_classification.luka_reconstruction_stability_hydra.readouts import recalibrate,native_copy
from hlt_classification.luka_next_supervision_hydra import reconstruction_batched as assignment
from hlt_classification.luka_fullstat_readout.training import optimizer
from .contracts import learning_rate
from . import contracts as c,kernel,model,artifacts,readouts,training,diagnostics as log

TOLERANCES=dict(loss_abs=1e-3,gradient_relative_l2=5e-4,parameters_relative_l2=5e-4,
                adamw_moments_relative_l2=5e-4,buffer_abs=1e-4)


def host_snapshot(pid=None):
    """PSS counts the shared mmap pages once across the four worker processes."""
    pid=os.getpid() if pid is None else pid
    fields={}
    for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
        parts=line.split()
        if len(parts)==3 and parts[0] in ('Pss:','Rss:'):fields[parts[0][:-1]]=int(parts[1])*1024
    if set(fields)!={'Pss','Rss'}:raise RuntimeError('Linux shared-memory accounting unavailable')
    return fields


def memory(ctx):
    measured=d.memory(ctx)
    local=host_snapshot()
    local['transient_peak']=max(0,d.host_usage()-local['Rss'])
    rows=ctx.all(local)
    def launchers():
        data_pid=int(os.environ['LUKABREC_INPUT_LAUNCHER_PID'])
        return {str(pid):host_snapshot(pid) for pid in {os.getppid(),data_pid}}
    launcher=ctx.main(launchers)
    measured.update(host_accounting='sum_PSS_plus_private_transient_peak_and_launcher',host_processes=rows,
        launcher=launcher,host_peak_bytes=sum(r['Pss']+r['transient_peak'] for r in rows)+sum(r['Pss'] for r in launcher.values()))
    return measured


class Subset:
    def __init__(self,cache,indices):
        self.source=cache;self.indices=np.asarray(indices,np.int64);self.labels=cache.labels[self.indices]
        self.identities=cache.identities[self.indices];self.role=cache.role;self.coordinate_name=cache.coordinate_name
    def __len__(self):return len(self.indices)
    def batch(self,ix):return self.source.batch(self.indices[ix])


def target_values(task,indices,bank=None):
    x=c.cell(task);n=len(indices);rng=np.random.default_rng(2026111931)
    # Technical-only substitutes are never published as a scientific target bank.
    emb=(np.asarray(bank.targets[indices]) if bank is not None else rng.normal(size=(n,128)).astype(np.float32)) if x['embedding_weight'] else None
    q=(np.asarray(bank.probabilities[indices]) if bank is not None else np.full((n,6),1/6,np.float32)) if x['main_kd_weight'] else None
    return emb,q


def independent_step(net,opt,raw,emb,q,targets,task,device,position):
    """Independent full decoder graph: no chunked backward or native VJP helper."""
    from . import optimization as optim
    net.train();net.capture=True;opt.zero_grad(set_to_none=True)
    optim.set_lr(opt,task,position)
    logits=kernel.native(net,raw,device)
    ce=F.cross_entropy(logits,torch.as_tensor(raw['labels'],device=device).long())
    embedding=F.smooth_l1_loss(net.prediction,torch.as_tensor(emb,device=device))
    base=ce+5*embedding;x=c.cell(task);ew,dw=c.weights(task,position)
    if x['decoder_extra_steps'] and 3.<position<=9.:
        for step in range(x['decoder_extra_steps']):
            opt.zero_grad(set_to_none=True)
            with optim.isolated_rng(device,seed=c.seeds(task)['decoder_dropout']+1009*(step+1)):
                scores=net.aux(net.jet.detach(),net.particle_tokens.detach(),net.particle_mask)
                losses,_=assignment.rows(scores,targets,False)
                (dw*losses.mean()).backward()
            if any(p.grad is not None for n,p in net.named_parameters() if optim.owner(n)!='decoder'):
                raise ValueError('Independent decoder-only step touched native')
            opt.step()
        opt.zero_grad(set_to_none=True)
    adaptive=x['adaptive'] and position>3.
    h=net.jet if adaptive else net.jet.detach()+(ew/dw)*(net.jet-net.jet.detach())
    tokens=net.particle_tokens if adaptive else net.particle_tokens.detach()+(ew/dw)*(net.particle_tokens-net.particle_tokens.detach())
    with optim.isolated_rng(device,seed=c.seeds(task)['decoder_dropout']):
        scores=net.aux(h,tokens,net.particle_mask)
        losses,_=assignment.rows(scores,targets,False);aux=losses.mean()
    if adaptive:
        named=[(n,p) for n,p in net.named_parameters() if p.requires_grad and optim.owner(n)!='decoder']
        bg=torch.autograd.grad(base,[p for _,p in named],allow_unused=True,retain_graph=True)
        rg=torch.autograd.grad(aux,[p for _,p in named],allow_unused=True,retain_graph=True)
        enc=[i for i,(n,_) in enumerate(named) if optim.owner(n)=='encoder']
        b2=sum(float(bg[i].double().square().sum()) for i in enc if bg[i] is not None)
        r2=sum(float(rg[i].double().square().sum()) for i in enc if rg[i] is not None)
        product=sum(float((bg[i].double()*rg[i].double()).sum()) for i in enc if bg[i] is not None and rg[i] is not None)
        bn,rn=math.sqrt(b2),math.sqrt(r2)
        decay=2.**(-len(raw['labels'])/(.1*c.COUNTS['train']))
        state=opt.followup_state
        if not state:state.update(base_norm_ema=bn,reconstruction_norm_ema=rn,updates=0,examples=0)
        else:
            state['base_norm_ema']=decay*state['base_norm_ema']+(1-decay)*bn
            state['reconstruction_norm_ema']=decay*state['reconstruction_norm_ema']+(1-decay)*rn
        state['updates']+=1;state['examples']+=len(raw['labels'])
        f=.5*(1-math.cos(math.pi*max(0.,min(1.,(position-3.)/6.))))
        ew=0. if bn==0 or rn==0 else min(x['ratio']*f*state['base_norm_ema']/(state['reconstruction_norm_ema']+1e-12),
                                      f,x['ratio']*f*bn/(rn+1e-12))
        (base+dw*aux).backward()
        for i,(name,p) in enumerate(named):
            if bg[i] is None and rg[i] is None:p.grad=None;continue
            b=torch.zeros_like(rg[i]) if bg[i] is None else bg[i]
            r=torch.zeros_like(b) if rg[i] is None else rg[i]
            if i in enc and x['projection'] and b2>1e-20 and product<0:r=r-(product/b2)*b
            p.grad=b+ew*r
    else:
        (base+dw*aux).backward()
    opt.step()
    value=snapshot(net,opt,float((base+ew*aux).detach()))
    value['controller_state']=deepcopy(opt.followup_state)
    return value


def parity(spec,task,tr,targets,bank,ctx,position=8.):
    # A full16 reference fits on one card while the production path shards4x4.
    ix=np.arange(min(16,len(tr)));raw=tr.batch(ix);emb,q=target_values(task,ix,bank)
    truth=targets.batch(ix) if targets is not None else None
    state,_=artifacts.start(spec,task)
    local=SimpleNamespace(rank=0,world=1,device=ctx.device)
    reference,ro=kernel.build(task,spec['maximum'],local,state,parity=True)
    expected=independent_step(reference,ro,raw,emb,q,truth,task,ctx.device,position)
    del reference,ro;d.release_memory(ctx)
    actual,ao=kernel.build(task,spec['maximum'],ctx,state,parity=True)
    losses=kernel.update(actual,ao,raw,emb,q,truth,task,ctx,position)
    measured=snapshot(actual,ao,losses['total']);result=compare(expected,measured,TOLERANCES)
    from .identity import tree_hash
    result['controller_equal']=tree_hash(expected['controller_state'])==tree_hash(ao.followup_state)
    if not result['controller_equal']:
        # FP32 full-graph vs chunked gradients may change tiny norm estimates.
        a,b=expected['controller_state'],ao.followup_state
        result['controller_equal']=set(a)==set(b) and all(math.isclose(a[k],b[k],rel_tol=5e-4,abs_tol=1e-9) for k in a)
    result['passed']=result['passed'] and result['controller_equal']
    del actual,ao;d.release_memory(ctx)
    ranks=ctx.all(result)
    if any(r['passed'] is not True for r in ranks):raise ValueError('Independent full-graph/four-rank parity failed: '+str(ranks))
    return dict(position=position,ranks=ranks,tolerances=TOLERANCES)


def representative(cache):
    counts=np.concatenate([np.diff(b.offsets) for b in cache.blocks])
    selected=[int(np.flatnonzero(cache.labels==label)[0]) for label in range(6)]
    selected+=[int(counts.argmax()),*range(min(128,len(cache)))]
    return np.asarray(list(dict.fromkeys(selected)),np.int64),int(counts.argmax())


def miniature(spec,task,caches,targets,bank,pt,ctx):
    from .identity import tree_hash
    tr,val=caches['train'],caches['validation'];vi,_=representative(val);small=Subset(val,vi)
    sampler=BalancedSampler(tr.labels,pt,seed=c.seeds(task)['sampler'])
    order=sampler.draw(1,draws=2*c.BATCH);state,_=artifacts.start(spec,task)
    net,opt=kernel.build(task,spec['maximum'],ctx,state);averages=readouts.Averages()
    membership=readouts.membership(tr,pt,spec['population']['content_hash']);epochs=[]
    for epoch,position in enumerate((2.,8.,9.,10.),1):
        # One ordinary batch and the exact final64 scientific batch size.
        for batch_index,ix in enumerate((order[:c.BATCH],order[c.BATCH:c.BATCH+64])):
            emb,q=target_values(task,ix,bank)
            kernel.update(net,opt,tr.batch(ix),emb,q,targets.batch(ix) if targets else None,task,ctx,position,
                          observe=position==8. and batch_index==0)
            averages.update(net,position,len(ix))
        before=tree_hash(dict(optimizer=opt.state_dict(),controller=opt.followup_state,
                              averages=averages.values,membership=membership))
        measured=readouts.evaluate_all(net,averages,tr,small,membership,ctx,training.evaluate,kernel.native,model.NativeParticleTransformer)
        after=tree_hash(dict(optimizer=opt.state_dict(),controller=opt.followup_state,
                             averages=averages.values,membership=membership))
        if before!=after or not np.array_equal(sampler.draw(1,draws=2*c.BATCH),order):
            raise ValueError('Six-readout evaluation changed optimizer, averages, membership or draw trajectory')
        if set(measured)!=c.expected_readouts(int(position)):raise ValueError('Miniature missing EMA/native readouts')
        epochs.append({k:v[0] for k,v in measured.items()})
        for name,(metric,p,selected) in measured.items():
            native=training.readouts_native(selected,ctx)
            np.testing.assert_allclose(training.predict(native,small,ctx),p,rtol=1e-5,atol=1e-6)
            del native
    peak=max(ctx.all(torch.cuda.max_memory_allocated(ctx.device))) if ctx.device.type=='cuda' else 0
    del net,opt,averages;d.release_memory(ctx)
    return dict(discarded=True,epochs=epochs,positions=[2.,8.,9.,10.],partial_global_batch=64,native_reload=True,
                gradient_counterfactual_checked=True,optimizer_averages_unchanged_by_evaluation=True,
                sampler_order_unchanged=True,gpu_peak_bytes=peak)
