"""Fixed, label-free baselines over unique TRAIN. No repeated samples or validation fits."""
import numpy as np
import torch

from . import sets,targets,registry


def logit(p):
    p = np.clip(p,1.e-6,1-1.e-6)
    return np.log(p)-np.log1p(-p)


def avg(x,valid):
    return x[valid].mean(0,dtype=np.float64) if valid.any() else np.zeros(x.shape[-1])


def field_reference(key,data):
    x,m = data['values'],data['valid']
    pred = np.zeros(x.shape[-1])
    if key in registry.LOCAL:
        pred[:] = avg(x,m)
        pred[::3] = logit(pred[::3])
    else:
        i = 0
        for j,(kind,w) in enumerate(q for group in targets.GROUPS[key] for q in group):
            v = avg(x[:,i:i+w],m[:,j])
            pred[i:i+w] = logit(v) if kind=='bit' else np.log(np.maximum(1e-12,v)) if kind=='hist' else v
            i += w
    p = torch.tensor(pred,dtype=torch.float32)
    total = 0.
    for lo in range(0,len(x),2048):
        b = {k:torch.from_numpy(v[lo:lo+2048]) for k,v in data.items() if k in ('values','valid')}
        constant = p.expand_as(b['values'])
        if key in registry.LOCAL:
            ix = torch.arange(m.shape[1]).expand(len(constant),-1)
            value = targets.local_rows(constant,b,ix)
        else:
            value = targets.summary_rows(key,constant,b)
        total += value.sum(dtype=torch.float64).item()
    return dict(loss=total/len(x),logits=pred.tolist(),valid=int(m.sum()))


def object_reference(kind,x,mask,stats):
    # Equal field predictions on all slots make the highest presence logits optimal.
    width = list(sets.layout(kind))[-1][1].stop
    pred = np.zeros(width)
    logits = logit(mask.mean(0,dtype=np.float64))
    for j in range(5):
        pred[1+j] = avg(x[:,:,j:j+1],mask)[0]
    for k,ps,ts in sets.layout(kind):
        if k in sets.CATEGORIES:
            count = np.asarray(stats[k]['hist'])
            pred[ps] = np.log(np.maximum(1.e-12,count/max(1,count.sum())))
        else:
            v = avg(x[:,:,ts],mask)
            pred[ps] = logit(v) if k in sets.BITS else v
    p = torch.tensor(pred,dtype=torch.float32)
    total = np.zeros(3)
    for lo in range(0,len(x),1024):
        m = mask[lo:lo+1024]
        n = m.sum(1)
        s = mask.shape[1]
        positive = (np.logaddexp(0.,-logits)*m).sum(1)/n.clip(min=1)
        negative = (np.logaddexp(0.,logits)*~m).sum(1)/(s-n).clip(min=1)
        total[0] += ((positive+negative)/((n>0).astype(int)+(n<s))).sum()
        t = torch.from_numpy(x[lo:lo+1024][m])
        w = np.repeat(1/n.clip(min=1),n)
        for j,u in enumerate(sets.field_cost(kind,p.expand(len(t),-1),t,pair=False)):
            total[1+j] += (w*u.numpy()).sum()
    components = total/len(x)
    return dict(loss=float(components@[1,.5,.5]),presence_p4_fields=components.tolist(),
                logits=logits.tolist(),fields=pred[1:].tolist(),objects=int(mask.sum()),
                empty=int((~mask.any(1)).sum()),maximum=int(mask.sum(1).max()))


def reference(key,data,stats):
    if key in sets.SETS:
        rows = {k:object_reference(k,data[k],data[k+'_mask'],stats[k]) for k in sets.SETS[key]}
        return dict(loss=sum(v['loss'] for v in rows.values())/len(rows),sets=rows)
    return field_reference(key,data)
