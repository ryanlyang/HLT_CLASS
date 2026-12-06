"""Only existing same-seed teacher targets; no export or teacher training."""
from . import contracts as c,setup


def Bank(spec,task,train):
    x=c.cell(task)
    if train.role!='train' or x['embedding_weight']==0:raise PermissionError('No teacher access for this capability')
    return setup.bank(spec,x['seed'],train.identities,train.labels)
