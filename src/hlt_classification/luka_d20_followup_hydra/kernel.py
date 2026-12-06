"""Four-rank global128 FP32 updates with independently controlled encoder VJPs."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from hlt_classification.luka_r24_curriculum_hydra.kernel import configure, reduce_gradients, disable_dropout
from hlt_classification.luka_next_supervision_hydra.reconstruction_training import decode_backward
from . import contracts as c, model, optimization as optim


def build(task, maximum, ctx, state=None, *, parity=False):
    net = model.fresh(task, maximum)
    if state is not None:
        net.load_state_dict({k:state[k] for k in net.state_dict()}, strict=True)
    if parity:
        disable_dropout(net)
    if ctx.world > 1:
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
    net = net.to(ctx.device)
    opt = optim.build(net, task)
    torch.manual_seed(c.seeds(task)['dropout']+ctx.rank)
    return net, opt


def native(net, raw, device):
    if set(raw)-{'features','vectors','mask','identities','labels'}:
        raise PermissionError('Undeclared native input')
    with torch.autocast(torch.device(device).type, enabled=False):
        logits = net(**{k:torch.as_tensor(raw[k],device=device) for k in ('features','vectors','mask')})
    if logits.shape != (len(raw['labels']),6) or not torch.isfinite(logits).all():
        raise ValueError('Invalid native outputs')
    return logits.float()


def update(net, opt, raw, embedding, probabilities, targets, task, ctx, position, *, observe=False):
    x = c.cell(task)
    n = len(raw['labels'])
    if not 0 < n <= c.BATCH or ctx.world > n:
        raise ValueError('Invalid global batch/shards')
    if probabilities is not None or embedding is None or targets is None or len(targets) != n:
        raise PermissionError('Require declared TRAIN embedding and complete reconstruction targets only')
    ix = np.array_split(np.arange(n),ctx.world)[ctx.rank]
    fraction = len(ix)/n
    local = {k:v[ix] for k,v in raw.items()}
    net.train()
    net.capture = True
    opt.zero_grad(set_to_none=True)
    optim.set_lr(opt, task, position)
    opt.last_probe = None
    logits = native(net,local,ctx.device)
    ce = F.cross_entropy(logits,torch.as_tensor(local['labels'],device=ctx.device).long())
    target = torch.as_tensor(embedding[ix],device=ctx.device).detach().float()
    if target.shape != net.prediction.shape or not torch.isfinite(target).all():
        raise ValueError('Invalid frozen U100 embedding targets')
    emb = F.smooth_l1_loss(net.prediction,target)
    base = ce+5*emb
    ew,dw = c.weights(task,position)
    extra = 0
    if x['decoder_extra_steps'] and 3. < position <= 9.:
        for step in range(x['decoder_extra_steps']):
            opt.zero_grad(set_to_none=True)
            # Each extra decoder pass has its own stream and leaves the native
            # stream intact. The ordinary decoder stream is unchanged.
            with optim.isolated_rng(ctx.device,seed=c.seeds(task)['decoder_dropout']+1009*(step+1)):
                decode_backward(net.aux,net.jet.detach(),net.particle_tokens.detach(),net.particle_mask,
                                [targets[i] for i in ix],dw*fraction,chunk=8,consistency=False)
            if any(p.grad is not None for name,p in net.named_parameters() if optim.owner(name)!='decoder'):
                raise ValueError('Decoder-only update touched native/predictor gradients')
            reduce_gradients(net,ctx.world)
            if any(not torch.isfinite(p.grad).all() for p in net.aux.parameters() if p.grad is not None):
                raise ValueError('Nonfinite decoder-only gradient')
            opt.step()
            extra += 1
        opt.zero_grad(set_to_none=True)
    with optim.isolated_rng(ctx.device,seed=c.seeds(task)['decoder_dropout']):
        aux,parts,gh,gt,_ = decode_backward(net.aux,net.jet,net.particle_tokens,net.particle_mask,
            [targets[i] for i in ix],dw*fraction,chunk=8,consistency=False)
    if not torch.isfinite(base) or not np.isfinite(aux):
        raise ValueError('Nonfinite objective')
    named = [(name,p) for name,p in net.named_parameters() if p.requires_grad and optim.owner(name)!='decoder']
    params = [p for _,p in named]
    adaptive = x['adaptive'] and position > 3.
    components = adaptive or observe
    bg = rg = cg = eg = None
    if components:
        if observe:
            cg = list(torch.autograd.grad(ce*fraction,params,allow_unused=True,retain_graph=True))
            eg = list(torch.autograd.grad(emb*fraction,params,allow_unused=True,retain_graph=True))
            optim.reduce(cg,ctx)
            optim.reduce(eg,ctx)
        bg = list(torch.autograd.grad(base*fraction,params,allow_unused=True,retain_graph=True))
        rg = list(torch.autograd.grad((net.jet,net.particle_tokens),params,
                    grad_outputs=(gh/dw,gt/dw),allow_unused=True,retain_graph=not adaptive))
        optim.reduce(bg,ctx)
        optim.reduce(rg,ctx)
    statistics = dict(effective_coefficient=ew, nominal_coefficient=ew, extra_decoder_steps=extra,
                      encoder_lr_multiplier=c.encoder_multiplier(task,position), projected=False)
    if adaptive:
        # Only decoder .grad fields exist so far. Native components have their
        # own global reduction; they must not be reduced twice.
        reduce_gradients(net,ctx.world)
        shared = [i for i,(name,_) in enumerate(named) if optim.owner(name)=='encoder']
        transformed, details = optim.transform([bg[i] for i in shared],[rg[i] for i in shared],
                                               task,position,opt.followup_state,n)
        ew = details['effective_coefficient']
        statistics.update(details)
        for (_,p),b,r in zip(named,bg,rg,strict=True):
            p.grad = None if b is None and r is None else (
                (torch.zeros_like(r) if b is None else b)+(torch.zeros_like(b) if r is None else r)*ew)
        for i,g in zip(shared,transformed,strict=True):
            named[i][1].grad = g
    else:
        outputs = [base*fraction,net.jet,net.particle_tokens]
        grads = [torch.ones_like(base),gh*(ew/dw),gt*(ew/dw)]
        torch.autograd.backward(outputs,grads)
        reduce_gradients(net,ctx.world)
    if any(not torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None):
        raise ValueError('Nonfinite production gradients')
    expected = None
    if observe:
        probe = optim.component_report(named,bg,rg,cg,eg)
        counterfactual,expected = optim.cloned_steps(net,opt,{name:g for (name,_),g in zip(named,bg,strict=True)})
        opt.last_probe = dict(components=probe,updates=counterfactual,statistics=statistics,
                              scope='TRAIN_global_component_gradients_and_same_moment_AdamW',
                              updates_discarded=True)
    opt.step()
    if expected is not None:
        error = max((float((dict(net.named_parameters())[name].detach()-value).abs().max())
                     for name,value in expected.items()),default=0.)
        opt.last_probe['production_counterfactual_max_abs_error'] = error
        if error > 1e-6:
            raise ValueError('Cloned actual AdamW step differs from production')
    opt.last_statistics = statistics
    values = torch.tensor([float(ce.detach()),0.,float(emb.detach()),aux,
                           float(base.detach())+ew*aux,ew*aux,dw*aux],
                          device=ctx.device,dtype=torch.float64)*fraction
    if ctx.world > 1:
        torch.distributed.all_reduce(values)
    net.clear()
    return dict(zip(('ce','main_kd','embedding','reconstruction','total',
                     'encoder_reconstruction','decoder_reconstruction'),values.cpu().tolist()))
