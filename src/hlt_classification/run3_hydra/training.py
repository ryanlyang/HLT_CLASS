"""Whole-fit clock. All parents released before step one. One optimizer per four cards."""
import copy
import time

import numpy as np
import torch

from ..run3_pilot import training as pilot, objectives, reporting, sampling
from . import contracts as c, native, restart, parallel, losses


def optimizer(net,cfg):
    return torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=cfg['peak_lr'],
                             betas=tuple(cfg['betas']),eps=cfg['eps'],weight_decay=cfg['weight_decay'],
                             fused=False,foreach=False)


def finite(values,where):
    # Reduce on device. A Python bool conversion per parameter serializes every kernel.
    tensors = tuple(values)
    c.require(tensors and all(t.numel() and t.dtype==torch.float32 for t in tensors),
              'Bad numeric state in '+where)
    # Batched infinity norms propagate NaN/Inf without overflow on large finite FP32 inputs.
    maxima = torch._foreach_norm(tensors,float('inf'))
    c.require(torch.isfinite(torch.stack(maxima)).all().item(), 'Nonfinite '+where)


def gradients(net):
    missing = [k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
    c.require(not missing, 'Missing gradients '+str(missing[:8]))
    finite((p.grad for p in net.parameters() if p.requires_grad),'gradients')


def check_optimizer(opt):
    finite((v for state in opt.state.values() for k,v in state.items()
            if k in ('exp_avg','exp_avg_sq')),'AdamW state')
    finite((v for group in opt.param_groups for v in group['params']),'parameters')


def compare_gradient(a,b):
    norm,ref = a.norm().item(), b.norm().item()
    c.require(torch.isfinite(a).all().item(),'Nonfinite diagnostic gradient')
    return dict(norm=norm, ratio=norm/ref if ref and norm else None,
                cosine=a.dot(b).item()/(norm*ref) if norm and ref else None)


def probe(net,closure,rng):
    """Replay the same inputs and global negatives without touching the persistent model."""
    snap = restart.capture()
    state = copy.deepcopy(rng.bit_generator.state)
    try:
        model = copy.deepcopy(net)
        total,terms,_ = closure(model)
        extra = [v for k,v in terms.items() if k.startswith('extra_')]
        if extra:
            terms['joint_extra'] = sum(extra)
        for prefix in ('MULTI.','Q07.','FROZEN.','CONTEXT.'):
            parts = [v for k,v in terms.items() if k.startswith('extra_'+prefix)]
            if len(parts)>1:
                terms['joint_'+prefix[:-1]] = sum(parts)
        terms['total'] = total
        groups = [(k,p) for k,p in model.selected.named_parameters() if not k.startswith('classifier.')]
        names,params = zip(*groups)
        masks = {'encoder':list(range(len(groups))),
                 'particle':[i for i,k in enumerate(names) if k.startswith('part.blocks.')],
                 'class':[i for i,k in enumerate(names) if k.startswith('part.cls_blocks.')]}
        refs,report = {},{}
        for k,term in terms.items():
            grad = torch.autograd.grad(term,params,retain_graph=True,allow_unused=True)
            report[k] = {}
            for name,ids in masks.items():
                v = torch.cat([(torch.zeros_like(params[i]) if grad[i] is None else grad[i]).reshape(-1)
                               for i in ids]).double()
                if k=='ce':
                    refs[name] = v
                report[k][name] = compare_gradient(v,refs[name])
        return report
    finally:
        restart.reset(snap)
        rng.bit_generator.state = state


def _diagnostics(out):
    for key,v in out.get('diagnostics',{}).items():
        yield key,v.detach().float().mean(0)
    if 'trim' in out:
        yield 'trim',out['trim'].float().mean(0)


def update(net,opt,store,ix,banks,matching,rng,cfg,step,steps,devices,*,diagnose=False,serial=False,
           offload=None):
    lr = pilot.lr(cfg,step,steps)
    for group in opt.param_groups:
        group['lr'] = lr
    opt.zero_grad(set_to_none=True)
    y = torch.as_tensor(store.labels[ix],device=devices[0])

    def objective(model):
        output = parallel.forward(model,store,ix,devices,serial=serial,offload=offload)
        total,terms = losses.objective(model.spec,output,y,ix,banks,matching,rng,cfg,step/steps)
        return total,terms,output

    diagnostics = probe(net,objective,rng) if diagnose and net.spec.student else {}
    total,terms,out = objective(net)
    total.backward()
    gradients(net)
    opt.step()
    check_optimizer(opt)
    result = dict(_diagnostics(out))
    for k,v in terms.items():
        result['weighted_'+k] = v.detach()
    result['total'] = total.detach()
    result['lr'] = total.new_tensor(lr)
    result['ramp'] = total.new_tensor(min(1.,step/(3*steps)))
    return result, diagnostics


@torch.no_grad()
def predict(net,store,devices,*,export=False):
    c.require(store.role==('train' if export else 'validation') and not store.targets,
              'Invalid inference request')
    net.eval()
    copies = parallel.inference_copies(net,devices)
    values = {}
    n = len(store.ids)
    for start in range(0,n,128):
        ix = np.arange(start,min(n,start+128),dtype=np.int64)
        out = parallel.forward(net,store,ix,devices,copies=copies)
        for key,t in out.items():
            if export and key.startswith('audit_'):
                continue
            if key not in values:
                c.require(start==0 and t.dtype==torch.float32,'Changed prediction layout')
                values[key] = np.empty((n,*t.shape[1:]),np.float32)
            values[key][ix] = t.cpu().numpy()
        c.require(values.keys()=={k for k in out if not(export and k.startswith('audit_'))},
                  'Missing prediction slot')
        if export and (start//128+1)%256==0:
            print('Export rows',start+len(ix),'of',n,flush=True)
    c.require(all(np.isfinite(v).all() for v in values.values()),'Nonfinite predictions')
    return values


def validation(net,store,devices):
    result = predict(net,store,devices)
    z = result['logits']
    metrics = reporting.metrics(store.labels,z)
    audit = {}
    for k,x in result.items():
        if k.startswith('audit_'):
            audit[k] = reporting.metrics(store.labels,x) if x.ndim==2 else dict(
                mean=float(x.mean(dtype=np.float64)),quantiles=np.quantile(x,[.1,.5,.9]).tolist())
        elif k!='logits':
            audit[k] = dict(variance=x.var(0,dtype=np.float64).tolist())
    if 'audit_z0' in result:
        audit['common_delta_auc'] = metrics['macro_ovr_auc']-audit['audit_z0']['macro_ovr_auc']
    if 'changed' in store.arrays:
        for flag in (False,True):
            mask = store.arrays['changed']==flag
            audit['support_'+str(flag)] = dict(rows=int(mask.sum()))
            if len(np.unique(store.labels[mask]))==6:
                audit['support_'+str(flag)].update(corrected=reporting.metrics(store.labels[mask],z[mask]),
                                                   common=reporting.metrics(store.labels[mask],result['audit_z0'][mask]))
    return metrics,z,audit


def readings(devices):
    if devices[0].type=='cpu':
        return {}
    from . import host_memory
    from pathlib import Path
    host = host_memory.read()
    host_memory.verified_bytes(host,host['job'])
    return dict(cgroup_peak=host.get('peak_bytes'),host_counter=host,
                cuda=[dict(allocated=torch.cuda.max_memory_allocated(d),
                reserved=torch.cuda.max_memory_reserved(d),free=torch.cuda.mem_get_info(d)[0]) for d in devices],
                process_io=Path('/proc/self/io').read_text().splitlines())


def train(net,train_set,val_set,banks,journal,devices,*,stop_after=None,before_commit=None):
    cfg = journal.cfg
    opt = optimizer(net,cfg)
    match = (objectives.OfflineMatching(train_set,banks['OFFLINE'][0],cfg['contrastive'])
             if net.spec.student else None)
    rng = np.random.default_rng()
    journal.scan(train_set)
    winner = journal.recover(net,opt,rng)
    for epoch in range(len(journal.chain)+1,cfg['epochs']+1):
        net.train()
        restart.seed(cfg['seed']+epoch)
        order = sampling.order(train_set,cfg,epoch)
        rng = np.random.default_rng([cfg['seed'],epoch,1])
        proof = sampling.evidence(train_set,cfg,epoch)
        begin = time.monotonic()
        sums = {}
        for j,start in enumerate(range(0,len(order),128),1):
            ix = order[start:start+128]
            step = (epoch-1)*journal.steps+j
            stats,diagnostics = update(net,opt,train_set,ix,banks,match,rng,cfg,step,journal.steps,devices,
                                       diagnose=j==1 and epoch in cfg['probes'])
            if j==1:
                probes = diagnostics
            for k,v in stats.items():
                sums[k] = sums.get(k,0.)+v.double()*len(ix)
            if j%256==0 or j==journal.steps:
                print(f'{net.spec.name} epoch={epoch} batch={j}/{journal.steps} '
                      f'loss={stats["total"].item():.6f} elapsed={time.monotonic()-begin:.1f}s',flush=True)
        elapsed = time.monotonic()-begin
        metrics,z,audit = validation(net,val_set,devices)
        if winner is None or reporting.selection(dict(validation=metrics,epoch=epoch))>reporting.selection(winner):
            winner = dict(epoch=epoch,validation=metrics,selected=native.snapshot(net.selected),
                          logits=torch.from_numpy(z))
        means = {k:(v/len(order)).cpu().tolist() for k,v in sums.items()}
        cosine = {k:means[k][0]/means[k][1] if means[k][1] else None
                  for k,_ in net.spec.terms if k in means and isinstance(means[k],list)}
        summary = dict(means=means,probes=probes,cosine_nonzero=cosine,memory=readings(devices),
                       loss_sums={k:v.item() for k,v in sums.items() if k.startswith('weighted_') or k=='total'},
                       audit=audit,train_seconds=elapsed,validation_seconds=time.monotonic()-begin-elapsed,
                       gradients_finite=True,draws=len(order))
        if before_commit:
            before_commit()
        journal.commit(net,opt,rng,winner,proof,metrics,summary)
        print(f"Committed {net.spec.name} epoch={epoch} AUC={metrics['macro_ovr_auc']:.9f} "
              f"best={winner['epoch']} validation={summary['validation_seconds']:.1f}s "
              f"draws={proof['identity_order_sha256']} memory={summary['memory']}",flush=True)
        if stop_after==epoch:
            break
    return winner
