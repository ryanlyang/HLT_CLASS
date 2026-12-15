"""Single optimizer, four independent local BN populations, deterministic host-staged reduction."""
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn

from .contracts import require

DEVICES = tuple(torch.device('cuda',i) for i in range(4))


def transfer(tensor,device):
    if tensor.is_cuda and device.type=='cuda' and tensor.device != device:
        return tensor.cpu().to(device)
    return tensor.to(device)


def pack(t):
    require(t.layout==torch.strided and not t.is_conj() and not t.is_neg(),'Unsupported saved layout')
    span = 1+sum((size-1)*stride for size,stride in zip(t.shape,t.stride())) if t.numel() else 0
    host = torch.empty(span,device='cpu',dtype=t.dtype,pin_memory=False)
    host.copy_(t.detach().as_strided((span,),(1,)))
    return host,t.device,t.shape,t.stride()


def unpack(saved):
    values,device,shape,stride = saved
    return values.to(device).as_strided(shape,stride)


def flattened_copies(devices,params):
    lengths = [v.numel() for v in params]
    flat = torch.cat([p.detach().reshape(-1) for p in params]).cpu()
    for device in devices:
        # Separate storage even for CPU mechanics tests.
        yield [x.view_as(p) for x,p in zip(flat.to(device,copy=True).split(lengths),params)]


class Broadcast(torch.autograd.Function):
    @staticmethod
    def forward(ctx,devices,*params):
        ctx.set_materialize_grads(False)
        ctx.devices = devices
        ctx.shapes = [p.shape for p in params]
        ctx.trainable = [p.requires_grad for p in params]
        require(all(p.dtype==torch.float32 for p in params),'FP32 parameters required')
        values = [p for group in flattened_copies(devices,params) for p in group]
        ctx.mark_non_differentiable(*(x for x,active in zip(values,ctx.trainable*len(devices)) if not active))
        return tuple(values)

    @staticmethod
    def backward(ctx,*grads):
        n = len(ctx.shapes)
        used = [j for j in range(n) if ctx.trainable[j] and any(g is not None for g in grads[j::n])]
        result = [None]*n
        if used:
            master = ctx.devices[0]
            for rank,device in enumerate(ctx.devices):
                local = grads[rank*n:(rank+1)*n]
                pieces = [local[j].reshape(-1) if local[j] is not None else
                          torch.zeros(ctx.shapes[j].numel(),device=device,dtype=torch.float32) for j in used]
                value = transfer(torch.cat(pieces),master)
                if rank==0:
                    total = value
                else:
                    total.add_(value)
            for j,g in zip(used,total.split([ctx.shapes[j].numel() for j in used])):
                result[j] = g.view(ctx.shapes[j])
        return (None,*result)


def replicas(net,devices):
    params = list(net.parameters())
    modules = list(net.modules())
    by_id = {id(p):i for i,p in enumerate(params)}
    copies = Broadcast.apply(devices,*params)
    buffers = list(net.buffers())
    # Avoid nn.parallel.replicate's extra, unguarded peer copy. Only master buffers persist.
    local_buf = [{id(b):b for b in buffers}] + [{} for _ in devices[1:]]
    for dtype in dict.fromkeys(b.dtype for b in buffers):
        group = [b for b in buffers if b.dtype==dtype]
        for rank,local in enumerate(flattened_copies(devices[1:],group),1):
            local_buf[rank].update({id(b):v for b,v in zip(group,local)})
    for rank in range(len(devices)):
        items = {m:m._replicate_for_data_parallel() for m in modules}
        for m,target in items.items():
            target._modules = {k:items.get(v) for k,v in m._modules.items()}
            target._parameters = {k:None if p is None else copies[rank*len(params)+by_id[id(p)]]
                                  for k,p in m._parameters.items()}
            target._buffers = {k:None if b is None else local_buf[rank][id(b)] for k,b in m._buffers.items()}
        yield items[net]


class Replica(nn.Module):
    def __init__(self,net,offload):
        super().__init__()
        self.net,self.offload = net,offload

    def forward(self,batch):
        hooks = torch.autograd.graph.saved_tensors_hooks(pack,unpack) if self.offload else nullcontext()
        with hooks:
            return self.net(**batch)


def gather(values,device):
    first = values[0]
    if isinstance(first,dict):
        require(all(tuple(v)==tuple(first) for v in values),'Replica output slots differ')
        return {k:gather([v[k] for v in values],device) for k in first}
    require(all(t.shape[1:]==first.shape[1:] and t.dtype==first.dtype for t in values),
            'Invalid replica reduction shape')
    return torch.cat([transfer(v,device) for v in values],dim=0)


def inference_copies(net,devices):
    """Reuse within one read-only scoring pass, never across updates or state restores."""
    require(not torch.is_grad_enabled() and not any(m.training for m in net.modules()),
            'Inference copies require eval and no_grad')
    for m in net.modules():
        if getattr(m,'enabled',False) and hasattr(m,'_counter') and m._counter.item()<m.warmup_steps:
            return None
    return [Replica(m,False) for m in replicas(net,devices)]


def forward(net,store,ix,devices=DEVICES,*,serial=False,offload=None,copies=None):
    require(len(devices)==4 and len(ix)%4==0 and len(ix)>0,'Expected four equal ordered shards')
    if offload is None:
        offload = net.training and getattr(net,'spec',None) is not None and net.spec.name=='CONCAT'
    inputs = [(store.batch(rows,d),) for rows,d in zip(np.split(ix,4),devices)]
    if copies is None:
        modules = [Replica(m,offload) for m in replicas(net,devices)]
    else:
        require(not net.training and not torch.is_grad_enabled() and not offload and len(copies)==4,
                'Stale replicas cannot be used in training')
        modules = copies
    if serial or devices[0].type=='cpu':
        outputs = [m(*args) for m,args in zip(modules,inputs)]
    else:
        outputs = nn.parallel.parallel_apply(modules,inputs,devices=devices)
    return gather(outputs,devices[0])


def transport_test(devices=DEVICES):
    require(len(devices)==4,'Need four devices')
    params = [torch.arange(1028,dtype=torch.float32,device=devices[0]).view(4,-1).T.requires_grad_(),
              torch.zeros(3,device=devices[0],requires_grad=True),
              torch.ones(13,device=devices[0],requires_grad=True),
              torch.ones(7,device=devices[0])]
    copies = Broadcast.apply(devices,*params)
    pieces = []
    for i,d in enumerate(devices):
        p,q,_,frozen = copies[i*4:i*4+4]
        require(torch.equal(p.cpu().contiguous().view(torch.uint8),
                            params[0].cpu().contiguous().view(torch.uint8)) and not frozen.requires_grad,
                'Broadcast failure')
        leaf = torch.arange(8193,dtype=torch.float32,device=d,requires_grad=True)
        result = transfer(leaf,devices[0])
        require(torch.equal(result.detach().cpu(),torch.arange(8193,dtype=torch.float32)), 'Host transfer failure')
        (result*(i+1)).sum().backward()
        require(torch.equal(leaf.grad,torch.full_like(leaf,i+1)),'Transport gradient failure')
        pieces.append(transfer(p.sum()*(i+1)+(q.sum() if i==2 else 0.),devices[0]))
    sum(pieces).backward()
    require(torch.equal(params[0].grad,torch.full_like(params[0],10))
            and torch.equal(params[1].grad,torch.ones_like(params[1])) and params[2].grad is None,
            'Ordered reduction failed')
    return {'devices':list(map(str,devices)),'reduction':'0+1+2+3','peer_copy':False}
