"""Four CUDA replicas, one host cache and one globally reduced objective.

Collate each replica by jet indices: generic tensor scattering would corrupt
flat tree edges, ragged graphs and paired FUSION views. Autograd broadcasts
parameters and sums their replica gradients into the single master optimizer.
"""
from copy import deepcopy
import numpy as np
import torch
from torch import nn

from . import contracts as c,registry as r,teacher_models,transport,activation_storage


def profile():
    return c.execution_profile()


def split(indices,world=4):
    indices=np.asarray(indices)
    if indices.ndim!=1 or indices.dtype.kind not in "iu" or not len(indices) or world!=4:
        raise ValueError("Four-replica forward requires a nonempty ordered integer batch")
    return [part for part in np.array_split(indices,min(world,len(indices))) if len(part)]


def seed_dropout(seed,*,device="cpu"):
    torch.manual_seed(seed)
    if torch.device(device).type=="cuda":
        for index in range(torch.cuda.device_count()):
            with torch.cuda.device(index): torch.cuda.manual_seed((seed+104729*index)%(2**63-1))


def ordered_sum(values,device):
    """FP32 rank0+rank1+rank2+rank3, independent of collective topology."""
    if not values or any(value.dtype!=torch.float32 or value.shape!=values[0].shape for value in values):
        raise ValueError("Ordered gradient reduction requires equal FP32 flat buffers")
    result=transport.to_device(values[0],device).clone()
    for value in values[1:]: result=result+transport.to_device(value,device)
    return result


class _Broadcast(torch.autograd.Function):
    @staticmethod
    def forward(ctx,devices,*parameters):
        from torch.nn.parallel.comm import broadcast_coalesced
        ctx.count=len(parameters); ctx.world=len(devices)
        ctx.shapes=[tuple(value.shape) for value in parameters]
        ctx.sizes=[value.numel() for value in parameters]
        ctx.trainable=[value.requires_grad for value in parameters]
        ctx.master=parameters[0].device
        ctx.set_materialize_grads(False)
        output=tuple(value for group in broadcast_coalesced(parameters,devices) for value in group)
        ctx.mark_non_differentiable(*(value for index,value in enumerate(output) if not ctx.trainable[index%ctx.count]))
        return output

    @staticmethod
    def backward(ctx,*gradients):
        active=[index for index,value in enumerate(ctx.trainable) if value]
        found=[any(gradients[rank*ctx.count+index] is not None for rank in range(ctx.world)) for index in active]
        flat=[]
        for rank in range(ctx.world):
            values=[]
            available=next((value for value in gradients[rank*ctx.count:(rank+1)*ctx.count] if value is not None),None)
            device=available.device if available is not None else ctx.master
            for index in active:
                value=gradients[rank*ctx.count+index]
                values.append(value.reshape(-1) if value is not None else torch.zeros(ctx.sizes[index],device=device,dtype=torch.float32))
            flat.append(torch.cat(values))
        summed=ordered_sum(flat,ctx.master)
        result=[None]*ctx.count; offset=0
        for index,present in zip(active,found):
            if present: result[index]=summed.narrow(0,offset,ctx.sizes[index]).view(ctx.shapes[index])
            offset+=ctx.sizes[index]
        return (None,*result)


def ordered_parameters(wrapper,replicas,devices):
    """Retain PyTorch's module/buffer replication, replace gradient collectives.

    Broadcast is a byte copy. Backward uses a fixed device order, so an exact
    restart cannot silently inherit a different NCCL reduction topology.
    """
    parameters=list(wrapper.parameters())
    copies=_Broadcast.apply(tuple(devices),*parameters)
    indices={id(value):index for index,value in enumerate(parameters)}
    for rank,replica in enumerate(replicas):
        for name,module in wrapper.named_modules():
            target=replica.get_submodule(name)
            for key,value in module._parameters.items():
                if value is None: continue
                copied=copies[rank*len(parameters)+indices[id(value)]]
                target._parameters.pop(key,None)
                setattr(target,key,copied)
                target._former_parameters[key]=copied


class _Forward(nn.Module):
    def __init__(self,net,task):
        super().__init__(); self.net,self.task=net,task

    def forward(self,**batch):
        with activation_storage.storing(enabled=activation_storage.applies(self.task) and self.net.training and torch.is_grad_enabled()):
            return self._forward(batch)

    def _forward(self,batch):
        if r.cell(self.task)["role"]=="student":
            logits=self.net(**batch)
            capture=bool(getattr(self.net,"capture",False))
            return dict(logits=logits,slots={},predictions=self.net.predictions if capture else {},
                query=self.net.query if capture else None)
        logits,slots=teacher_models.forward(self.net,self.task,batch)
        return dict(logits=logits,slots=slots,predictions={},query=None)


def isolate_runtime(replica):
    # PyTorch replicas shallow-copy hook dictionaries. Concurrent temporary
    # embedding taps must never install hooks into another replica's module.
    for module in replica.modules():
        for name in ("_forward_hooks","_forward_pre_hooks","_backward_hooks",
                     "_forward_hooks_with_kwargs","_forward_pre_hooks_with_kwargs","_forward_hooks_always_called"):
            if hasattr(module,name): setattr(module,name,getattr(module,name).copy())
    if hasattr(replica.net,"_pair_offload_stats"):
        replica.net._pair_offload_stats=deepcopy(replica.net._pair_offload_stats)
    return replica


def gather(outputs,device):
    first=outputs[0]
    if isinstance(first,torch.Tensor):
        if any(not isinstance(value,torch.Tensor) or value.shape[1:]!=first.shape[1:] for value in outputs):
            raise ValueError("Replica tensor output shapes differ")
        return torch.cat([transport.to_device(value,device) for value in outputs],dim=0)
    if isinstance(first,dict):
        if any(not isinstance(value,dict) or set(value)!=set(first) for value in outputs):
            raise ValueError("Replica semantic output inventories differ")
        return {name:gather([value[name] for value in outputs],device) for name in first}
    if first is None and all(value is None for value in outputs): return None
    raise TypeError("Undeclared replica output type")


def _run(net,task,inputs,indices,devices):
    from torch.nn.parallel import replicate,parallel_apply
    expected=torch.device(devices[0])
    wrong=[f"{name}={value.device}" for name,value in (*net.named_parameters(),*net.named_buffers()) if value.device!=expected]
    if wrong: raise ValueError("Master parameters/buffers must stay on "+str(expected)+": "+", ".join(wrong[:12]))
    if hasattr(net,"predictions"): net.predictions={}; net.query=None
    chunks=split(indices)
    active=devices[:len(chunks)]
    wrapper=_Forward(net,task)
    # Module/buffer layout comes from PyTorch; only our explicit backward may
    # reduce parameter gradients. Byte broadcasts themselves do no arithmetic.
    wrappers=replicate(wrapper,active,detach=True)
    if torch.is_grad_enabled(): ordered_parameters(wrapper,wrappers,active)
    wrappers=[isolate_runtime(value) for value in wrappers]
    batches=[inputs.batch(chunk,device=device) for chunk,device in zip(chunks,active)]
    outputs=parallel_apply(wrappers,[() for _ in chunks],batches,active)
    for output,chunk,device in zip(outputs,chunks,active):
        if output["logits"].shape!=(len(chunk),6) or output["logits"].device!=torch.device(device):
            raise ValueError("Replica logits/device/row ownership differs")
    result=gather(outputs,devices[0])
    net._td_parallel_layout=dict(profile=profile()["contract"],global_rows=len(indices),
        local_rows=[len(chunk) for chunk in chunks],devices=[str(value) for value in active])
    if hasattr(net,"predictions"): net.predictions=result["predictions"]; net.query=result["query"]
    return result["logits"],result["slots"]


def forward(net,task,inputs,indices,*,device):
    device=torch.device(device)
    if device.type=="cpu":
        # Explicit local test path; never eligible for scientific admission.
        batch=inputs.batch(indices,device=device)
        if r.cell(task)["role"]=="student": return net(**batch),{}
        return teacher_models.forward(net,task,batch)
    if device!=torch.device("cuda:0") or torch.cuda.device_count()!=4:
        raise PermissionError("TD600K CUDA execution requires four visible GPUs and master cuda:0")
    return _run(net,task,inputs,indices,[torch.device("cuda",index) for index in range(4)])
