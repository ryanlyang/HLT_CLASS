"""Blocking lossless saved-tensor storage; preserve physical span and strides.

No recomputation, changed BatchNorm population, AMP or batch/token reduction.
The context must be entered in each replica thread, where autograd hooks live.
"""
from contextlib import nullcontext

POLICY=dict(contract="TD600K_SAVED_ACTIVATIONS/v1",scope="CONCAT_teacher_replica_training_forward",
    device="cpu",pin_memory=False,d2h_non_blocking=False,h2d_non_blocking=False,
    layout="original_shape_and_strides_rebased_storage_span",recompute=False)


def pack(tensor,*,copy_cpu=False):
    import torch
    if tensor.device.type!="cuda" and not copy_cpu:
        return tensor.device,tensor.detach(),None,None
    if tensor.layout!=torch.strided or tensor.is_conj() or tensor.is_neg():
        raise ValueError("Unsupported saved activation layout")
    shape,strides=tuple(tensor.shape),tuple(tensor.stride())
    if any(value<0 for value in strides): raise ValueError("Negative saved activation stride")
    span=0 if tensor.numel()==0 else 1+sum((size-1)*stride for size,stride in zip(shape,strides))
    values=torch.empty(span,dtype=tensor.dtype,device="cpu",pin_memory=False)
    values.copy_(tensor.detach().as_strided((span,),(1,)),non_blocking=False)
    return tensor.device,values,shape,strides


def unpack(value):
    device,values,shape,strides=value
    return values if shape is None else values.to(device,non_blocking=False).as_strided(shape,strides)


def storing(*,enabled):
    import torch
    return torch.autograd.graph.saved_tensors_hooks(pack,unpack) if enabled else nullcontext()


def applies(task):
    # Fixed before execution, never a reactive OOM fallback. Other fits keep
    # their established storage; FUSION retains its existing inner pair hooks.
    return task=="teacher_CONCAT_s10"
