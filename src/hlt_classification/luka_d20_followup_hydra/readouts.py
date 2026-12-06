"""Six independent native readouts; delayed EMA initialization is not a selected result."""
import numpy as np
import torch
from hlt_classification.luka_reconstruction_stability_hydra.readouts import native_copy,recalibrate
from hlt_classification.luka_reconstruction_stability_hydra.optimization import isolated_rng
from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
from . import contracts as c

HORIZONS = dict(EMA05=(.5,3.),EMA10=(1.,3.),EMA05_START9=(.5,9.),EMA10_START9=(1.,9.))


class Averages:
    def __init__(self):
        self.values = {}

    @torch.no_grad()
    def update(self,net,position,examples):
        if not np.isfinite(position) or not 0 < examples <= c.BATCH:
            raise ValueError('Invalid averaging draw clock')
        parameters = {n:p.detach() for n,p in net.named_parameters()
                      if n.startswith('mod.') and p.is_floating_point()}
        if not parameters:
            raise ValueError('Missing native EMA parameters')
        for name,(half,start) in HORIZONS.items():
            if position < start:
                continue
            if name not in self.values:
                self.values[name] = {n:p.clone() for n,p in parameters.items()}
            else:
                decay = 2.**(-examples/(half*c.COUNTS['train']))
                for n,p in parameters.items():
                    self.values[name][n].lerp_(p,1.-decay)

    def state(self,net,name):
        if name not in c.READOUTS:
            raise ValueError('Unknown readout')
        state = net.deployment_state()
        if name.startswith('EMA'):
            if name not in self.values:
                return None
            state.update({n:p.detach().cpu().clone() for n,p in self.values[name].items()})
        return state

    def restore(self,state,device):
        if set(state)-set(HORIZONS):
            raise ValueError('Unexpected EMA state')
        self.values = {name:{n:p.to(device).clone() for n,p in values.items()} for name,values in state.items()}


def membership(train,pt,population_hash):
    if train.role != 'train':
        raise PermissionError('TRAIN-only BN calibration required')
    sampler = BalancedSampler(train.labels,pt,seed=2026111927)
    ix = sampler.draw(1,draws=c.BN_ROWS)
    return c.artifact('BN_MEMBERSHIP',parents=dict(population=population_hash),role='train',
        sampling='fixed_balanced_TRAIN_draws_with_replacement',indices=ix.tolist(),
        identities=[bytes(train.identities[i]).hex() for i in ix],global_batch=128,dropout=False)


def evaluate_all(net,averages,train,val,manifest,ctx,evaluate,forward,factory):
    result = {}
    buffers = {n:v.clone() for n,v in net.named_buffers()}
    parameters = {n:v.detach().clone() for n,v in net.named_parameters()}
    rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(ctx.device).clone() if ctx.device.type=='cuda' else None
    with isolated_rng(ctx.device,seed=2026111504):
        metrics,probabilities = evaluate(net,val,ctx)
        result['RAW'] = (metrics,probabilities,net.deployment_state())
        for name in c.READOUTS[1:]:
            state = averages.state(net,name)
            if state is None:
                continue
            copied = native_copy(state,ctx,factory)
            recalibrate(copied,train,manifest,ctx,forward)
            metrics,probabilities = evaluate(copied,val,ctx)
            result[name] = (metrics,probabilities,{n:p.detach().cpu().clone() for n,p in copied.state_dict().items()})
            del copied
    if any(not torch.equal(v,buffers[n]) for n,v in net.named_buffers()):
        raise ValueError('Readout mutated live BN buffers')
    if any(not torch.equal(v.detach(),parameters[n]) for n,v in net.named_parameters()):
        raise ValueError('Readout mutated live training parameters')
    if not torch.equal(rng,torch.get_rng_state()) or (cuda_rng is not None and not torch.equal(cuda_rng,torch.cuda.get_rng_state(ctx.device))):
        raise ValueError('Readout mutated training RNG')
    return result
