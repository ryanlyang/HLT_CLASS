"""Global encoder controls, explicit ownership and discarded AdamW counterfactuals."""
from copy import deepcopy
import math
import torch
from hlt_classification.luka_fullstat_readout.training import optimizer as original_optimizer
from hlt_classification.luka_reconstruction_stability_hydra.optimization import isolated_rng
from . import contracts as c


def owner(name):
    if name.startswith('mod.fc.'):
        return 'classifier'
    for prefix, group in (('mod.', 'encoder'), ('predictor.', 'predictor'), ('aux.', 'decoder')):
        if name.startswith(prefix):
            return group
    raise ValueError('Undeclared parameter ownership: '+name)


def build(net, task):
    if not c.cell(task)['encoder_lr']:
        opt = original_optimizer(net, c.recipe()['optimizer'])
    else:
        config = c.recipe()['optimizer']
        excluded = net.no_weight_decay()
        groups, seen = [], set()
        for group in ('encoder', 'classifier', 'predictor', 'decoder'):
            for omit in (False, True):
                selected = [(n,p) for n,p in net.named_parameters()
                            if p.requires_grad and owner(n) == group and (n in excluded) == omit]
                if selected:
                    groups.append(dict(params=[p for _,p in selected], owner=group,
                                       weight_decay=0. if omit else config['weight_decay']))
                    for _, p in selected:
                        if id(p) in seen:
                            raise ValueError('Duplicate optimizer parameter')
                        seen.add(id(p))
        if seen != {id(p) for p in net.parameters() if p.requires_grad}:
            raise ValueError('Incomplete optimizer ownership')
        opt = torch.optim.AdamW(groups, lr=config['peak_lr'], betas=tuple(config['betas']), eps=config['eps'])
    opt.followup_state = {}
    opt.last_statistics = {}
    opt.last_probe = None
    return opt


def set_lr(opt, task, position):
    rate = c.learning_rate(task, position)
    for group in opt.param_groups:
        group['lr'] = rate*(c.encoder_multiplier(task, position) if group.get('owner') == 'encoder' else 1.)


def reduce(values, ctx):
    """Reduce sample-weighted component gradients exactly once, with bounded buckets."""
    from hlt_classification.luka_reconstruction_stability_hydra.optimization import reduce_values
    flags = tuple(v is not None for v in values)
    if any(row != flags for row in ctx.all(flags)):
        raise ValueError('Rank component-gradient inventories differ')
    return reduce_values(values, ctx.world)


def dot(a, b):
    pair = [(x,y) for x,y in zip(a,b,strict=True) if x is not None and y is not None]
    return sum(float((x.double()*y.double()).sum()) for x,y in pair)


def norm(a):
    return math.sqrt(max(0., dot(a,a)))


def cosine(a, b):
    denominator = norm(a)*norm(b)
    return None if denominator == 0 else max(-1., min(1., dot(a,b)/denominator))


def transform(base, reconstruction, task, position, state, examples):
    """Controller sees GLOBAL encoder gradients; classifier/decoder are not transformed."""
    x = c.cell(task)
    if not x['adaptive']:
        raise ValueError('Adaptive transform requires a registered BAL method')
    if len(base) != len(reconstruction) or not base:
        raise ValueError('Empty/mismatched encoder gradient inventory')
    bn, rn, product = norm(base), norm(reconstruction), dot(base,reconstruction)
    if not all(math.isfinite(v) for v in (bn,rn,product)):
        raise ValueError('Nonfinite global component norm')
    f = c.cosine((position-3.)/6.)
    alpha = 0.
    if f > 0:
        decay = 2.**(-examples/(.1*c.COUNTS['train']))
        if not state:
            state.update(base_norm_ema=bn, reconstruction_norm_ema=rn, updates=0, examples=0)
        else:
            state['base_norm_ema'] = decay*state['base_norm_ema']+(1-decay)*bn
            state['reconstruction_norm_ema'] = decay*state['reconstruction_norm_ema']+(1-decay)*rn
        state['updates'] += 1
        state['examples'] += int(examples)
        if bn > 0 and rn > 0:
            alpha = min(x['ratio']*f*state['base_norm_ema']/(state['reconstruction_norm_ema']+1e-12),
                        f, x['ratio']*f*bn/(rn+1e-12))
    projected, removed = False, 0.
    adjusted = reconstruction
    if x['projection'] and bn*bn > 1e-20 and product < 0:
        factor = product/(bn*bn)
        adjusted = [(torch.zeros_like(b) if r is None else r)-factor*b if b is not None else r
                    for b,r in zip(base,reconstruction,strict=True)]
        projected = True
        removed = abs(factor)*bn/(rn+1e-12)
    adjusted_norm=norm(adjusted) if projected else rn
    result = [None if b is None and r is None else
              (torch.zeros_like(r) if b is None else b) + alpha*(torch.zeros_like(b) if r is None else r)
              for b,r in zip(base,adjusted,strict=True)]
    return result, dict(effective_coefficient=alpha, nominal_coefficient=c.weights(task,position)[0],
        base_norm=bn, reconstruction_norm=rn, base_reconstruction_cosine=cosine(base,reconstruction),
        injected_to_base_norm=None if bn == 0 else alpha*adjusted_norm/bn,
        projected=projected, removed_fraction=removed, removed_norm=abs(product)/bn if projected else 0.,
        projected_reconstruction_norm=adjusted_norm,base_zero=bn==0,reconstruction_zero=rn==0,
        ramp=f, coefficient_ceiling=f,
        ceiling_hit=f>0 and alpha>0 and math.isclose(alpha,f,rel_tol=1e-9),
        instantaneous_guard_hit=bn>0 and rn>0 and alpha>0 and math.isclose(alpha,x['ratio']*f*bn/(rn+1e-12),rel_tol=1e-9),
        controller_state=deepcopy(state))


def groups(names):
    enc = [n for n in names if owner(n) == 'encoder']
    return dict(encoder=enc,
        input_embedding=[n for n in enc if not n.startswith(('mod.blocks.','mod.cls_blocks.'))],
        particle_blocks_1_4=[n for n in enc if n.startswith(tuple(f'mod.blocks.{i}.' for i in range(4)))],
        particle_blocks_5_8=[n for n in enc if n.startswith(tuple(f'mod.blocks.{i}.' for i in range(4,8)))],
        class_blocks=[n for n in enc if n.startswith('mod.cls_blocks.')])


def component_report(named, base, reco, ce=None, embedding=None):
    lookup = {n:i for i,(n,_) in enumerate(named)}
    result = {}
    for group, names in groups(lookup).items():
        take = lambda values: [values[lookup[n]] for n in names]
        b,r = take(base), take(reco)
        row = dict(parameters=len(names), base_norm=norm(b), reconstruction_norm=norm(r),
                   base_reconstruction_cosine=cosine(b,r),
                   reconstruction_to_base=None if norm(b)==0 else norm(r)/norm(b))
        if ce is not None:
            row.update(ce_norm=norm(take(ce)), embedding_unweighted_norm=norm(take(embedding)),
                       ce_embedding_cosine=cosine(take(ce),take(embedding)))
        result[group] = row
    return result


def cloned_steps(net, opt, base):
    """Two real AdamW steps, copied parameters AND current moments; never mutate opt."""
    named = dict(net.named_parameters())
    by_id = {id(p):n for n,p in named.items()}
    names = [n for n in named if owner(n)=='encoder']
    initial = {n:named[n].detach().clone() for n in names}
    outputs = {}
    for label in ('base','actual'):
        copies = {n:torch.nn.Parameter(v.clone()) for n,v in initial.items()}
        groups_out = []
        for group in opt.param_groups:
            selected = [p for p in group['params'] if by_id[id(p)] in copies]
            if selected:
                groups_out.append(dict({k:v for k,v in group.items() if k!='params'},
                                       params=[copies[by_id[id(p)]] for p in selected]))
        clone = torch.optim.AdamW(groups_out)
        for n,p in copies.items():
            original = named[n]
            if original in opt.state:
                clone.state[p] = deepcopy(opt.state[original])
            g = base.get(n) if label=='base' else original.grad
            p.grad = None if g is None else g.detach().clone()
        clone.step()
        outputs[label] = {n:p.detach().clone() for n,p in copies.items()}
        del clone,copies,groups_out
    b = [outputs['base'][n].double()-initial[n].double() for n in names]
    a = [outputs['actual'][n].double()-initial[n].double() for n in names]
    increment = [x-y for x,y in zip(a,b,strict=True)]
    measured = dict(base_update_norm=norm(b), actual_update_norm=norm(a),
                    reconstruction_increment_norm=norm(increment),
                    increment_to_base=None if norm(b)==0 else norm(increment)/norm(b),
                    base_actual_update_cosine=cosine(b,a),
                    base_increment_cosine=cosine(b,increment), updates_discarded=True)
    return measured, outputs['actual']
