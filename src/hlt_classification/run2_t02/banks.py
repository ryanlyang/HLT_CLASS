"""One immutable standardized graph bank; checked joins and bounded gathers."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ..data.cache_contracts import load_npz_arrays
from ..run2_campaign import training as donor
from ..run3_pilot import objectives
from . import contracts as c, data


def base_banks(parent, fits, train, device):
    result={}
    for name in ('OFFLINE','CONCAT','DE050'):
        r=fits[name]['bank']
        a=load_npz_arrays(c.verified(Path(parent['cache'])/'targets'/name,r,'train_targets.npz'))
        if len(a['identities'])==len(train.ids):
            result[name]=objectives.teacher_bank(train,a,device)
        else:
            # Technical mini retains the actual frozen full-TRAIN target scale.
            # Re-standardizing the subset would change the teacher coordinates.
            ix=data.bank_indices(a['identities'],train.ids)
            if not np.array_equal(a['labels'][ix],train.labels):
                raise ValueError('Base teacher label join differs')
            pair=tuple(a[k][ix] for k in ('targets','logits'))
            if any(not np.isfinite(x).all() or x.dtype!=np.float32 for x in pair) or pair[0].shape!=(len(ix),128) or pair[1].shape!=(len(ix),6):
                raise ValueError('Invalid subset of frozen base targets')
            result[name]=tuple(torch.from_numpy(x).to(device) for x in pair)
        del a
    return result


def publish(spec, cache, fit, net, train, device, job=None):
    begin=monotonic()
    if train.role!='train':
        raise PermissionError('Graph targets are unique TRAIN only')
    root=Path(spec['cache'])/'graph_bank';path=root/'bank.json'
    parents=dict(spec=spec['content_hash'],trees=cache['content_hash'],fit=fit['content_hash'],
                 checkpoint=fit['checkpoint']['sha256'])
    if path.exists():
        return read(spec,cache,fit,train)[0]
    n=len(train.ids);b=spec['recipe']['batch'];stats=[]
    net.eval()
    with data.mapped_output(root/'embeddings.npy',(n,128),np.float32) as features, \
         data.mapped_output(root/'logits.npy',(n,6),np.float32) as logits:
        with torch.no_grad():
            for start in range(0,n,b):
                ix=slice(start,min(n,start+b));out=net(None,train.batch(ix,device))
                x=out['E'].cpu().numpy();z=out['logits'].cpu().numpy()
                if not np.isfinite(x).all() or not np.isfinite(z).all():
                    raise ValueError('Nonfinite selected teacher export')
                features[ix]=x;logits[ix]=z
        # Fixed 8192-row reduction boundaries, independent of inference batching.
        for start in range(0,n,8192):
            stats.append(data.moments(features[start:start+8192]))
    moments=data.merge(stats,128)
    features=np.load(root/'embeddings.npy',allow_pickle=False,mmap_mode='r')
    with data.mapped_output(root/'targets.npy',(n,128),np.float32) as target:
        for start in range(0,n,8192):
            target[start:start+8192]=data.standardize(features[start:start+8192],moments)
    del features
    refs={k:c.ref(root/(k+'.npy')) for k in ('embeddings','targets','logits')}
    for k,x in dict(identities=train.ids,labels=train.labels,mean=np.asarray(moments['mean']),scale=np.asarray(moments['scale'])).items():
        refs[k]=data.old.save_npy(root/(k+'.npy'),x)
    return c.publish(path,'BANK',parents,rows=n,files=refs,moments=moments,
                     role='train',readout='raw',unique_once=True,seconds=monotonic()-begin,job=job)


def read(spec,cache,fit,train):
    parents=dict(spec=spec['content_hash'],trees=cache['content_hash'],fit=fit['content_hash'],
                 checkpoint=fit['checkpoint']['sha256'])
    root=Path(spec['cache'])/'graph_bank'
    row=c.read(root/'bank.json','BANK',parents)
    a=c.file_set(root,row['files'],mmap=True);n=len(train.ids)
    if (train.role!='train' or row['role']!='train' or row['readout']!='raw' or row['unique_once'] is not True
            or row['rows']!=n or not np.array_equal(a['identities'],train.ids)
            or not np.array_equal(a['labels'],train.labels) or a['targets'].shape!=(n,128)
            or a['logits'].shape!=(n,6) or a['targets'].dtype!=np.float32 or a['logits'].dtype!=np.float32
            or a['mean'].shape!=(128,) or a['scale'].shape!=(128,)
            or not np.array_equal(a['mean'],row['moments']['mean'])
            or not np.array_equal(a['scale'],row['moments']['scale']) or np.any(a['scale']<.001)):
        raise ValueError('Graph bank identity, scale or dimensions differ')
    stats=[]
    for j in range(0,n,8192):
        x=a['embeddings'][j:j+8192]
        stats.append(data.moments(x))
        if not np.array_equal(data.standardize(x,row['moments']),a['targets'][j:j+8192]) or not np.isfinite(a['logits'][j:j+8192]).all():
            raise ValueError('Graph target standardization replay differs')
    if data.merge(stats,128)!=row['moments']:
        raise ValueError('Graph TRAIN moments replay differs')
    return row,a


def gather(arrays,ix,device):
    # torch.from_numpy on a read-only mmap would allow unsafe writes; copy B128.
    return torch.from_numpy(np.array(arrays['targets'][ix],copy=True)).to(device)
