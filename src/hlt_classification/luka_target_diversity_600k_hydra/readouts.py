"""Native-only draw-clock EMA and TRAIN-only BN recalibration on isolated copies."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn

from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
from . import contracts as c,native
from .initialization import isolated,seeds
from .runtime_state import preserve


def native_state(net):
    return net.native_state() if hasattr(net,"native_state") else {k:v.detach().cpu().clone() for k,v in net.state_dict().items() if k.startswith("mod.")}


class Averages:
    def __init__(self):
        self.values = {}
        self.started_draws = None

    @torch.no_grad()
    def update(self, net, completed_draws, examples):
        t = c.position(completed_draws)
        if type(examples) is not int or examples not in (64,128): raise ValueError("EMA requires actual registered step size")
        if t < 3: return
        parameters = {name:p.detach() for name,p in net.named_parameters() if name.startswith("mod.")}
        if not parameters: raise ValueError("Only native student/OFFLINE parameters enter EMA")
        if not self.values:
            self.values = {k:v.clone() for k,v in parameters.items()}; self.started_draws = completed_draws
            return
        if set(self.values) != set(parameters): raise ValueError("EMA native parameter inventory differs")
        decay = 2**(-examples/(.5*c.DRAWS))
        for name,value in parameters.items(): self.values[name].lerp_(value,1-decay)

    def state(self, net):
        if not self.values: return None
        value = native_state(net)
        if not set(self.values) <= set(value): raise ValueError("EMA/native state mismatch")
        value.update({name:x.detach().cpu().clone() for name,x in self.values.items()})
        return value

    def snapshot(self):
        return dict(started_draws=self.started_draws,values={k:v.detach().cpu().clone() for k,v in self.values.items()})

    def restore(self, value, device):
        self.started_draws = value["started_draws"]
        self.values = {k:v.to(device).clone() for k,v in value["values"].items()}
        if bool(self.values) != (self.started_draws is not None): raise ValueError("Incomplete EMA restart state")


def calibration_indices(train):
    if train.role != "train": raise PermissionError("BN calibration is TRAIN only")
    return BalancedSampler(train.labels,train.pt,seed=2026111927).draw(1,draws=c.BN_ROWS)


@torch.no_grad()
def calibrated(state, train, *, seed, device, indices=None):
    if train.role != "train": raise PermissionError("BN calibration is TRAIN only")
    indices = calibration_indices(train) if indices is None else np.asarray(indices)
    if (indices.shape != (c.BN_ROWS,) or indices.dtype != np.int64
            or np.any(indices < 0) or np.any(indices >= len(train))):
        raise ValueError("BN calibration membership differs")
    with isolated(seeds(seed)["native"]): model = native.Native().to(device)
    model.load_state_dict(state,strict=True); model.eval()
    # Preserve global scientific RNG even if the installed factory introduces
    # another generator consumer. Only isolated copy buffers are recalibrated.
    with preserve(model):
        for child in model.modules():
            if isinstance(child,nn.modules.batchnorm._BatchNorm):
                child.reset_running_stats(); child.momentum = None; child.train()
        # Cover all8192 declared rows on the isolated copy. Training BN sees
        # local32 per replica; calibration uses32 consecutively on the master.
        for start in range(0,len(indices),32): model(**train.batch(indices[start:start+32],device=device))
        result = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    return result
