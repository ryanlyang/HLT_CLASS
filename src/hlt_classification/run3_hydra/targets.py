"""Measured summaries and local fields. Field masks are explicit, including empty groups."""
import numpy as np
import torch
from torch.nn import functional as fn

from . import views, statistics
from .contracts import require
from .registry import LOCAL, SUMMARY

# One field = (loss, width). Nested vertex groups are shared between R01 and R02.
R, B, U = ('reg',1), ('bit',1), ('fraction',1)
SV = ((B, R, R, R, R, B), (R, R, R), (R, R, R))
GROUPS = {SUMMARY[0]: SV, SUMMARY[1]: SV + ((R, B, U), (R, R, R, R, ('hist',9)), (R,)*6+(U,)),
          SUMMARY[2]: ((R,R), (('hist',8),), (('hist',10),), (('hist',8),), (('hist',70),))}
SIG = [-20,-5,-2,0,2,5,10,20,50]


def width(key):
    if key in LOCAL:
        return 3 if key == 'disk' else 9
    return sum(w for group in GROUPS[key] for _,w in group)


def histogram(index, mask, size):
    b = len(mask)
    counts = np.bincount((index + size*np.arange(b)[:,None])[mask], minlength=b*size).reshape(b,size)
    return counts / np.maximum(1, counts.sum(1,keepdims=True))


def summaries(a, key):
    v, vi = views.raw(a,'V')
    vm = vi >= 0
    sig = v[:,:,views.V.index('d3dsig')]
    rows, masks = [], []

    def add(value, valid=None):
        x = np.asarray(value).reshape(len(v),-1)
        rows.append(x)
        masks.append(np.ones(len(v),bool) if valid is None else valid)

    nv = vm.sum(1)
    if key != 'histograms':
        add(nv > 0)
        add(np.log1p(nv))
        for t in (5,10,20):
            add(np.log1p(((sig > t) & vm).sum(1)))
        add(nv > 1)
        top = np.argsort(np.where(vm,-sig,np.inf), kind='stable')[:,:2]
        for j in range(2):
            x = v[np.arange(len(v)),top[:,j]]
            for name, transform in [('d3dsig',np.arcsinh),('mass',statistics.signed_log),('ntracks',np.log1p)]:
                add(transform(x[:,views.V.index(name)]),nv > j)
    if key != 'sv_summary':
        f, fi = views.raw(a,'F')
        fm = fi >= 0
        pt = views.geometry(f[:,:,-4:])[0]
        sip = f[:,:,views.F.index('btagSip3dSig')]
        layers = f[:,:,24:30]
        if key == 'extended_summary':
            ordinary = fm & (fi < np.asarray(a['n_cpfcands'])[:,None])
            appended = fm & ~ordinary
            exists = ordinary.any(1)
            total = (pt*fm).sum(1)
            add(np.log1p(appended.sum(1)))
            add(appended.any(1))
            add((pt*appended).sum(1)/np.maximum(total,1.e-30),total > 0)
            for t in (3,5,10):
                add(np.log1p(((sip > t) & ordinary).sum(1)))
            add(np.arcsinh(np.where(exists,np.where(ordinary,sip,-np.inf).max(1),0)),exists)
            cat = f[:,:,views.F.index('VTX_ass')]
            require(np.all(cat == np.rint(cat)), 'Noninteger VTX_ass')
            add(histogram(np.where((cat>=0)&(cat<8),cat,8).astype(int),ordinary,9),exists)
            for field in (*layers.transpose(2,0,1),layers[:,:,:2].sum(2)==0):
                add((field*ordinary).sum(1)/np.maximum(ordinary.sum(1),1),exists)
        else:
            add(np.log1p(fm.sum(1)))
            add(np.log1p(nv))
            bins = np.searchsorted(SIG,sip,side='right')
            for x, mask, size in [
                (np.searchsorted([0,2,5,10,20,50,100],sig,side='right'),vm,8),
                (bins,fm,10),
                (np.searchsorted([1,4,7,10,13,16,20],layers.sum(2),side='right'),fm,8),
                (10*np.searchsorted([1,2,5,10,20,50],pt,side='right')+bins,fm,70)]:
                add(histogram(x,mask,size),mask.any(1))
    return dict(values=np.concatenate(rows,axis=1).astype(np.float32), valid=np.stack(masks,axis=1))


def spatial(a, scouting, key):
    f, slots = views.raw(a,'F')
    v, vi = views.raw(a,'V')
    appended = slots >= np.asarray(a['n_cpfcands'])[:,None]
    displaced = (slots >= 0) & (f[:,:,views.F.index('btagSip3dSig')] > 5)
    _,eta,phi = views.geometry(scouting[0].vectors.transpose(0,2,1))

    def distance(x):
        pt, e, p = views.geometry(x[:,:,-4:])
        return pt,(eta[:,:,None]-e[:,None,:])**2+views.wrap(phi[:,:,None]-p[:,None,:])**2

    pt,df = distance(f)
    _,dv = distance(v)
    bounds = (0.,.1) if key=='disk' else (0.,.05,.1,.2)
    parts = []
    for lo,hi in zip(bounds,bounds[1:]):
        inside = (lo**2 <= df) & (df < hi**2)
        any_sv = ((lo**2 <= dv) & (dv < hi**2) & (vi[:,None,:]>=0)).any(-1)
        parts.extend([any_sv,np.log1p((inside & displaced[:,None,:]).sum(-1)),
                      np.log1p((inside * (pt*appended)[:,None,:]).sum(-1))])
    return dict(values=np.stack(parts,-1).astype(np.float32), valid=scouting[0].mask[:,0].copy())


def normalize(key, data):
    x, mask = data['values'],data['valid']
    require(x.shape[-1] == width(key) and np.isfinite(x).all(), 'Bad physical target')
    if key in LOCAL:
        return [statistics.coordinate(x[...,j],mask,j%3 != 0) for j in range(width(key))]
    stats = []
    start = 0
    for j,(kind,w) in enumerate(f for group in GROUPS[key] for f in group):
        stats.extend(statistics.coordinate(x[:,start+i],mask[:,j],kind=='reg') for i in range(w))
        start += w
    return stats


def masked_mean(x, valid):
    return x.masked_fill(~valid,0.).sum(-1)/valid.sum(-1).clamp_min(1)


def summary_rows(key, pred, t):
    losses, support = [], []
    j = start = 0
    for group in GROUPS[key]:
        fields = []
        for kind,w in group:
            p,y = pred[:,start:start+w],t['values'][:,start:start+w]
            if kind == 'bit':
                val = fn.binary_cross_entropy_with_logits(p,y,reduction='none').squeeze(-1)
            elif kind == 'hist':
                val = -(fn.log_softmax(p,dim=-1)*y).sum(-1)
            else:
                val = fn.smooth_l1_loss(p,y,reduction='none').mean(-1)
            fields.append(val)
            start += w
        mask = t['valid'][:,j:j+len(group)]
        losses.append(masked_mean(torch.stack(fields,1),mask))
        support.append(mask.any(1))
        j += len(group)
    if key == 'extended_summary':
        losses[:3] = [masked_mean(torch.stack(losses[:3],1),torch.stack(support[:3],1))]
        support[:3] = [support[0]]
    return masked_mean(torch.stack(losses,1),torch.stack(support,1))


def local_rows(pred,t,index):
    values = t['values'].gather(1,index.clamp_min(0).unsqueeze(-1).expand_as(pred))
    valid = (index >= 0) & t['valid'].gather(1,index.clamp_min(0))
    shape = (*pred.shape[:2], -1, 3)
    p,y = pred.reshape(shape),values.reshape(shape)
    b = fn.binary_cross_entropy_with_logits(p[...,0],y[...,0],reduction='none')
    r = fn.smooth_l1_loss(p[...,1:],y[...,1:],reduction='none').sum(-1)
    return masked_mean(((b+r)/3).mean(-1),valid)
