"""Exact per-slot/class/family reductions and fixed rational budgets."""
from fractions import Fraction
import torch
from torch.nn import functional as F

from . import contracts as c, registry as r
from .contrastive import loss as matching_loss


def family(name, predictions, targets, labels):
    slots = r.slots(name)
    if set(predictions) != {s for s,_ in slots} or set(targets) != set(predictions):
        raise ValueError("Prediction/target semantic slot inventory differs")
    values = []
    for slot,width in slots:
        p,t = predictions[slot],targets[slot]
        if (p.shape != (len(labels),width) or t.shape != p.shape
                or not torch.isfinite(p).all() or not torch.isfinite(t).all()):
            raise ValueError("Invalid target prediction")
        values.append(F.smooth_l1_loss(p.float(),t.detach().float(),beta=1.,reduction="none").mean(-1))
    x = torch.stack(values,dim=1)
    if name == "Q05":
        return (.5*x[:,0]+.5*x[:,1:].mean(-1)).mean()
    if name == "Q09":
        active = F.one_hot(labels,6).bool()
        active[:,0] = True
        return ((x*active).sum(-1)/active.sum(-1)).mean()
    return x.mean()


def student(net, logits, labels, targets, *, position, keys=None):
    row = net.definition
    if logits.shape != (len(labels),6) or labels.dtype != torch.long:
        raise ValueError(f"Invalid six-class native logits/labels: logits={tuple(logits.shape)}, labels_dtype={labels.dtype}")
    if not torch.isfinite(logits).all():
        bad=(~torch.isfinite(logits)).any(-1).detach().cpu()
        raise ValueError(f"Nonfinite six-class native logits: bad_rows={int(bad.sum())}/{len(labels)}, first_rows={bad.nonzero().flatten()[:16].tolist()}")
    if set(targets) != set(net.predictors):
        raise ValueError("Undeclared student target inventory")
    values = {"ce":F.cross_entropy(logits.float(),labels)}
    total = values["ce"]
    base_targets = [] if row["base"] == "CE" else ["U"] if row["base"] == "W5" else ["U","C","F"]
    weight = 5. if row["base"] == "W5" else 10/3
    increment = float(Fraction(*row.get("existing_increment",[0,1])))*c.ramp(position)/3
    for name in base_targets:
        values[name] = family(name,net.predictions[name],targets[name],labels)
        values["weighted_"+name] = (weight+increment)*values[name]
        total = total+values["weighted_"+name]
    if (keys is not None) != (row["base"] == "MULTI3_C"):
        raise ValueError("Contrastive capability differs")
    if keys is not None:
        values["contrastive"] = matching_loss(net.query,keys)
        values["weighted_contrastive"] = .3*c.ramp(position)*values["contrastive"]
        total = total+values["weighted_contrastive"]
    for group in row["groups"]:
        name = group["target"]
        values[name] = family(name,net.predictions[name],targets[name],labels)
        values["weighted_"+name] = float(Fraction(*group["weight"]))*c.ramp(position)*values[name]
        total = total+values["weighted_"+name]
    values["total"] = total
    if not torch.isfinite(torch.stack(list(values.values()))).all():
        raise ValueError("Nonfinite objective")
    return total,values


def teacher(kind, logits, labels, *, offline_logits=None):
    return teacher_components(kind,logits,labels,offline_logits=offline_logits)[0]


def teacher_components(kind, logits, labels, *, offline_logits=None):
    if logits.shape != (len(labels),6) or not torch.isfinite(logits).all():
        raise ValueError("Invalid teacher logits")
    if kind == "Q06":
        value = F.binary_cross_entropy_with_logits(logits.float(),F.one_hot(labels,6).float())
        return value,dict(ovr_bce=value,weighted_ovr_bce=value,total=value)
    ce = F.cross_entropy(logits.float(),labels)
    if kind == "U":
        if offline_logits is None or offline_logits.shape != logits.shape or not torch.isfinite(offline_logits).all():
            raise ValueError("U100 requires authenticated RAW OFFLINE logits")
        q = F.log_softmax(offline_logits.detach().float()/2,dim=-1)
        kl = (q.exp()*(q-F.log_softmax(logits.float()/2,dim=-1))).sum(-1).mean()*4
        value = .25*ce+.75*kl
        return value,dict(ce=ce,main_kd=kl,weighted_ce=.25*ce,weighted_main_kd=.75*kl,total=value)
    if kind == "Q07":
        if torch.distributed.is_initialized():
            raise ValueError("Q07 distributed conditional-mean profile has not been qualified")
        pairs = []
        for cls in range(1,6):
            mask = (labels == 0)|(labels == cls)
            value = F.binary_cross_entropy_with_logits(logits[mask,cls]-logits[mask,0],(labels[mask] == cls).float()) if mask.any() else logits.sum()*0
            pairs.append(value)
        pair = torch.stack(pairs).mean(); value = ce+pair
        return value,dict(ce=ce,pair_bce=pair,weighted_ce=ce,weighted_pair_bce=pair,total=value)
    return ce,dict(ce=ce,weighted_ce=ce,total=ce)
