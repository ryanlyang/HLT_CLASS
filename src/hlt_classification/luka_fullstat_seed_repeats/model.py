"""Original graphs/losses, with every student random stream explicitly replaced."""
import torch
from torch import nn
from hlt_classification.luka_fullstat_six_teacher import model as six
from hlt_classification.luka_fullstat_multi3_contrastive import model as multi
from . import contracts as c


def new_model(kind, seed):
    if kind not in c.KINDS:
        raise ValueError('Unregistered student kind')
    streams = c.seed_streams(seed)
    torch.manual_seed(streams['native'])
    net = (six if kind == 'six' else multi).Student()
    # Donor auxiliary initialization is already isolated from native RNG.
    # Replace every auxiliary parameter using its registered new stream, still
    # isolated, leaving native initialization/dropout RNG exactly paired.
    net.predictors = nn.ModuleDict({name:six.isolated(streams['embedding/'+name], six.mlp)
                                    for name in net.predictors})
    net.matching = six.isolated(streams['matching'], six.mlp)
    if kind == 'six':
        net.logit_heads = nn.ModuleDict({name:six.isolated(streams['logits/'+name], lambda:nn.Linear(128, 11))
                                         for name in c.six.TEACHERS})
        net.subclass = six.isolated(streams['subclass'], lambda:nn.Linear(128, 60))
    return net


def objective(kind, net, raw, ids, banks, sampler, candidates, update, steps, device):
    if kind == 'six':
        return six.objective(net, raw, ids, banks, sampler, candidates, c.six.coefficient(update, steps), device,
            subclass_weight=c.six.subclass_coefficient(update, steps), ramp=c.six.auxiliary_ramp(update, steps))
    if kind == 'multi3':
        return multi.objective(net, raw, ids, banks, sampler, candidates, c.multi.coefficient(update, steps), device)
    raise ValueError('Unregistered objective')
