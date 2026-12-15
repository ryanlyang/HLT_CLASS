"""Global reductions once per actual batch. The six native logits retain truth CE."""
import torch
from torch.nn import functional as fn
from ..run3_pilot import objectives
from .registry import LADDER, CORRECTIONS
from .contracts import require


def pair_bce(z,y):
    terms = []
    for i in range(1,6):
        active = (y==0)|(y==i)
        row = fn.binary_cross_entropy_with_logits(z[:,i]-z[:,0],(y==i).float(),reduction='none')
        terms.append(row.masked_fill(~active,0.).sum()/active.sum().clamp_min(1))
    return torch.stack(terms).mean()


def objective(spec,o,y,ix,banks,matching,rng,cfg,progress):
    z = o['logits']
    if spec.student or spec.name in LADDER:
        stage = 'DE000' if spec.student else spec.name
        outputs = z,o['E'],o['base'],o['kd'],o.get('query')
        total,terms = objectives.objective(stage,outputs,y,banks,ix,cfg,progress,matching=matching,rng=rng)
        ramp = min(1.,progress/cfg['increment_ramp_epochs'])
        extra = []
        for k,w in spec.terms:
            if k=='existing_embedding_increment':
                # B04 reuses the three existing heads and changes no KD terms.
                # Read unweighted per-head losses before applying the new budget.
                index = torch.as_tensor(ix,device=z.device)
                loss = sum(fn.smooth_l1_loss(o['base'][p],targets[index])
                           for p,(targets,_) in banks.items())/len(banks)
            else:
                loss = o['extras'][k].mean()
            terms['extra_'+k] = loss*float(w)*ramp
            extra.append(terms['extra_'+k])
        if extra:
            total = total+sum(extra)
    else:
        ce = fn.cross_entropy(z,y)
        terms = {'ce':ce}
        if spec.name in CORRECTIONS:
            t = cfg['kd_temperature']
            teacher = banks['OFFLINE'][1][torch.as_tensor(ix,device=z.device)]
            kd = t*t*fn.kl_div(fn.log_softmax(z/t,1),fn.softmax(teacher/t,1),reduction='batchmean')
            terms = {'ce':.75*ce,'kd':.25*kd}
        elif spec.name=='Q07':
            terms['pairs'] = pair_bce(z,y)
        total = sum(terms.values())
    require(torch.isfinite(total).item(),'Nonfinite training objective')
    return total,terms
