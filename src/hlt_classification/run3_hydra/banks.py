"""Canonical per-producer TRAIN exports. Cold builds must reproduce the selected bytes."""
import numpy as np
import torch

from ..run3_pilot import objectives
from .contracts import require, array_hash
from .registry import SLOTS, WIDTH, LADDER, CORE


def normalized(x,center=False):
    require(x.ndim==2 and np.isfinite(x).all() and len(x)>0,'Invalid embedding')
    if center:
        x = x.astype(np.float64)
        x -= x.mean(1,keepdims=True)
        mu,scale = np.zeros(1),np.array([max(.001,np.sqrt(np.square(x).mean()))])
    else:
        mu = x.mean(axis=0,dtype=np.float64)
        scale = np.maximum(.001,x.std(axis=0,dtype=np.float64))
    # Preserve the FP64 operation order with a bounded scratch array. One
    # Q07 export spans six 600k x 128 matrices, so avoid a second dense temporary.
    out = np.empty(x.shape,dtype=np.float32)
    for i in range(0,len(x),8192):
        block = slice(i,i+8192)
        out[block] = (x[block]-mu)/scale
    return out,mu,scale


def signature(arrays):
    return {k:array_hash(k,v,'jet,coordinate' if v.ndim==2 else 'vector') for k,v in arrays.items()}


def generate(name,train,values):
    require(train.role=='train' and set(values)==set(SLOTS[name])|{'logits'}, 'Unexpected TRAIN slots')
    for key,d in dict(SLOTS[name],logits=6).items():
        v = values[key]
        require(v.shape==(len(train.ids),d) and v.dtype==np.float32 and np.isfinite(v).all(),
                f'Invalid producer output {name}.{key}')
    arrays = dict(identities=train.ids, labels=train.labels, logits=values['logits'])
    audit = dict(raw=signature(values),slots={})
    for key,x in values.items():
        if key=='logits':
            continue
        if key=='z0':
            arrays['z0'] = x
            key = 'Z'
            x = values['logits'].astype(np.float64)-x
        v,mu,scale = normalized(x,key=='Z')
        prefix = '' if name in LADDER else key+'_'
        arrays[prefix+'targets'],arrays[prefix+'mean'],arrays[prefix+'scale'] = v,mu,scale
        audit['slots'][key] = dict(width=v.shape[1],floor_count=int((scale==.001).sum()),
                                   mean=mu.tolist(),scale=scale.tolist(),
                                   constant_fraction=float((np.ptp(x,axis=0)==0).mean()))
    audit['arrays'] = signature(arrays)
    return arrays,audit


def verify(train,arrays,proof):
    require(train.role=='train' and arrays['labels'].dtype==np.int64 and arrays['identities'].dtype=='S64'
            and np.array_equal(arrays['identities'],train.ids)
            and np.array_equal(arrays['labels'],train.labels)
            and signature(arrays)==proof['arrays'],'Teacher population, targets or moments changed')
    return arrays


def attach(spec,store,loaded,device):
    """Loaded maps producer to verified arrays. Keep only the needed slots alive."""
    require(store.role=='train','Supervision forbidden outside training')
    base = {}
    for name in spec.parents:
        if name in LADDER:
            base[name] = objectives.teacher_bank(store,loaded[name],device)
    for k,_ in spec.terms:
        if k not in WIDTH:
            continue
        if k=='OFFLINE.duplicate':
            x = loaded['OFFLINE']['targets']
        elif k=='OFFLINE_COMMON.Z':
            off,common = (loaded[p]['logits'].astype(np.float64) for p in ('OFFLINE','COMMON'))
            x,mu,scale = normalized(off-common,True)
            store.stats[k] = dict(scale=scale.tolist(),mean=mu.tolist())
        else:
            parent,slot = k.split('.')
            x = loaded[parent][slot+'_targets']
        require(x.shape==(len(store.ids),WIDTH[k]) and x.dtype==np.float32 and np.isfinite(x).all(),
                f'Invalid learned target {k}')
        x.flags.writeable = False
        store.targets[k] = x
    return base
