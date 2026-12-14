"""RNG-neutral probes and exact scientific state capture without global resets."""
from contextlib import contextmanager
from copy import deepcopy
import random
import numpy as np
import torch


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state().clone(),
        cuda=[x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else None)


def restore_rng(value):
    random.setstate(value["python"]); np.random.set_state(value["numpy"]); torch.set_rng_state(value["torch"])
    if value["cuda"] is not None:
        if len(value["cuda"]) != torch.cuda.device_count(): raise ValueError("CUDA RNG layout differs on resume")
        torch.cuda.set_rng_state_all(value["cuda"])


def trimmers(module):
    return {name:dict(enabled=child.enabled,counter=deepcopy(child._counter)) for name,child in module.named_modules()
            if hasattr(child,"enabled") and hasattr(child,"_counter")}


def restore_trimmers(module, values):
    current = trimmers(module)
    if set(current) != set(values): raise ValueError("Trimmer runtime inventory differs")
    modules = dict(module.named_modules())
    for name,value in values.items():
        modules[name].enabled = value["enabled"]
        current_counter=modules[name]._counter
        incoming=value["counter"]
        if isinstance(current_counter,torch.Tensor):
            if not isinstance(incoming,torch.Tensor) or incoming.shape!=current_counter.shape or incoming.dtype!=current_counter.dtype:
                raise ValueError("Trimmer counter shape/dtype differs on restore")
            # Weaver registers this nonpersistent buffer. Checkpoints are on
            # CPU; replacing the buffer would leave a CPU tensor in a CUDA net.
            with torch.no_grad(): current_counter.copy_(incoming.to(current_counter.device))
        else:
            modules[name]._counter = deepcopy(incoming)


@contextmanager
def preserve(module):
    rng = rng_state(); trim = trimmers(module)
    modes = {name:child.training for name,child in module.named_modules()}
    buffers = {name:value.detach().clone() for name,value in module.named_buffers()}
    try:
        yield
    finally:
        with torch.no_grad():
            for name,value in module.named_buffers(): value.copy_(buffers[name])
        for name,child in module.named_modules(): child.training = modes[name]
        restore_trimmers(module,trim); restore_rng(rng)
