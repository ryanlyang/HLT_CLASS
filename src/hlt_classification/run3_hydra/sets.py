"""Full-cardinality object-set prediction. Hungarian assignment uses the exact training cost."""
from __future__ import annotations

from time import perf_counter
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as fn

from . import statistics, views
from .contracts import require

CATEGORIES = dict(lostInnerHits=(-1,0,1,2), quality=(0,1,5), VTX_ass=range(8), ntracks=range(36),
                  **{k:range(10) for k in views.F[-6:]})
BITS = {'isEl','isMu','isChargedHad','isLostTrack','isGamma','isNeutralHad','charge'}
SIGNED = {'dz','dzsig','dxy','dxysig','d3d','d3dsig','btagSip3dVal','btagSip3dSig','btagJetDistVal'}
SETS = {'S.sv':'V','S.displaced':'F','S.full':'FNV','S.full_detached':'FNV'}


def layout(kind):
    """One presence logit, five p4 regressions then one output slice per field."""
    pred, target = 6,5
    for k in views.FIELDS[kind]:
        n = 2 if k == 'phirel' else 1
        w = len(CATEGORIES[k])+1 if k in CATEGORIES else n
        yield k,slice(pred,pred+w),slice(target,target+n)
        pred += w
        target += n


def build(a, scouting, key):
    eta0,phi0 = views.axis(scouting)
    out = {}
    for kind in SETS[key]:
        x,ix = views.raw(a,kind)
        mask = ix >= 0
        if key == 'S.displaced':
            mask &= x[:,:,views.F.index('btagSip3dSig')] > 5
        # Primary keys are validity, p4 and then measured fields. No input order tie-break.
        x[x==0] = 0
        keys = np.roll(x,4,axis=2).transpose(2,0,1)
        order = np.lexsort((*keys[::-1],~mask),axis=1)
        x = np.take_along_axis(x,order[:,:,None],axis=1).astype(np.float64)
        mask = np.take_along_axis(mask,order,axis=1)
        pt,eta,phi = views.geometry(x[:,:,-4:])
        d = views.wrap(phi-phi0[:,None])
        values = [np.log(np.maximum(pt,1.e-6)), eta-eta0[:,None], np.sin(d), np.cos(d),
                  np.log(np.maximum(x[:,:,-1],1.e-6))]
        for j,k in enumerate(views.FIELDS[kind]):
            col = x[:,:,j]
            if k in BITS:
                if k == 'charge':
                    require(np.isin(col[mask],[-1,1]).all(), 'Invalid charge')
                    col = col > 0
                require(np.isin(col[mask],[0,1]).all(), 'Invalid binary field '+k)
            elif k in CATEGORIES:
                require(np.equal(np.rint(col),col).all(), 'Invalid integer field '+k)
                categories = np.array(CATEGORIES[k])
                hit = col[:,:,None] == categories
                col = np.where(hit.any(-1),hit.argmax(-1),len(categories))
            elif k == 'phirel':
                values.append(np.sin(col))
                col = np.cos(col)
            elif k in SIGNED:
                col = np.arcsinh(col)
            elif k in ('normchi2','mass'):
                col = statistics.signed_log(col)
            values.append(col)
        y = np.stack(values,-1).astype(np.float32)
        y[~mask] = 0.
        out[kind],out[kind+'_mask'] = y,mask
    return out


def normalize(key,data):
    stats = {}
    for kind in SETS[key]:
        x,mask = data[kind],data[kind+'_mask']
        require(np.isfinite(x).all(), 'Invalid set target')
        entries = {}
        for k,p,t in layout(kind):
            if k in CATEGORIES:
                v = x[:,:,t.start][mask].astype(int)
                entries[k] = dict(hist=np.bincount(v,minlength=p.stop-p.start).tolist())
            elif k in BITS:
                entries[k] = statistics.coordinate(x[:,:,t.start],mask,False)
            elif k != 'phirel':
                entries[k] = statistics.coordinate(x[:,:,t.start],mask)
        entries['p4'] = [statistics.coordinate(x[:,:,j],mask,j in (0,1,4)) for j in range(5)]
        stats[kind] = entries
    return stats


def field_cost(kind,p,y,*,pair):
    """Pair mode broadcasts detached [b,s,1,d] and [b,1,n,d]. Matched mode uses [objects,d]."""
    def smooth(a,b):
        d = (a-b).abs()
        return torch.where(d<1,.5*d.square(),d-.5).mean(-1)

    if pair:
        p,y = p.unsqueeze(2), y.unsqueeze(1)
    p4 = smooth(p[...,1:6],y[...,:5])
    fields = torch.zeros_like(p4)
    for k,ps,ts in layout(kind):
        pred, target = p[...,ps], y[...,ts]
        if k in BITS:
            val = (fn.softplus(pred) - pred*target).squeeze(-1)
        elif k in CATEGORIES:
            logs = fn.log_softmax(pred,dim=-1)
            if pair:
                # No materialization of [batch,slot,target,category].
                val = -logs.squeeze(2).gather(2,target.squeeze(-1).long().expand_as(p4))
            else:
                val = -logs.gather(-1,target.long()).squeeze(-1)
        else:
            val = smooth(pred,target)
        fields = fields+val
    return p4,fields/len(views.FIELDS[kind])


def cost_matrix(a, distance, n):
    size = a.shape[1]
    groups = ((n>0).float()+(n<size).float())[:,None]
    plus = fn.softplus(-a)/(groups*n[:,None].clamp_min(1))
    minus = fn.softplus(a)/(groups*(size-n[:,None]).clamp_min(1))
    minus = minus.masked_fill(n[:,None]==size,0)
    return distance/n[:,None,None].clamp_min(1)+(plus-minus).unsqueeze(-1)


@torch.no_grad()
def assignment(kind, pred, y, mask):
    n = mask.sum(1)
    lengths = n.cpu().tolist()
    width = max(lengths)
    matched = np.full(tuple(pred.shape[:2]),-1,np.int64)
    seconds = 0.
    if width:
        u,v = field_cost(kind,pred,y[:,:width].masked_fill(~mask[:,:width,None],0),pair=True)
        cost = cost_matrix(pred[:,:,0],(u+v)*.5,n).cpu().numpy().astype(np.float64,order='C')
        start = perf_counter()
        for i,count in enumerate(lengths):
            if count:
                m = cost[i,:,:count]
                require(np.isfinite(m).all(), 'Nonfinite assignment cost')
                r,c = linear_sum_assignment(m)
                require(len(set(r)) == count and sorted(c) == list(range(count)), 'Incomplete assignment')
                matched[i,r] = c
        seconds = perf_counter()-start
    return torch.as_tensor(matched,device=pred.device),seconds,width


def set_rows(kind,pred,y,mask):
    """One type, in chunks of <=8 jets. Recompute only selected pairs with autograd."""
    require(pred.shape[:2] == mask.shape == y.shape[:2] and mask.dtype == torch.bool,
            'Invalid padded target shape')
    require(not (mask[:,1:] & ~mask[:,:-1]).any(), 'Expected packed real objects before padding')
    losses,diag = [],[]
    for p,t,m in zip(pred.split(8),y.split(8),mask.split(8)):
        order,sec,width = assignment(kind,p,t,m)
        n = m.sum(1)
        present = order>=0
        a = p[:,:,0]
        s = a.shape[1]
        pos = fn.softplus(-a).masked_fill(~present,0.).sum(-1)/n.clamp_min(1)
        neg = fn.softplus(a).masked_fill(present,0.).sum(-1)/(s-n).clamp_min(1)
        presence = (pos+neg)/((n>0).float()+(n<s).float())
        # The connected zero also covers a completely empty shard.
        ij = present.nonzero()
        rows = ij[:,0]
        p4,fields = field_cost(kind,p[present],t[rows,order[present]],pair=False)
        def mean(v):
            return v.new_zeros(a.shape).masked_scatter(present,v).sum(1)/n.clamp_min(1)
        up,uf = mean(p4),mean(fields)
        losses.append(presence+.5*(up+uf))
        with torch.no_grad():
            diag.append(torch.stack((presence,up,uf,n.float(),a.sigmoid().sum(1),
                                     torch.full_like(pos,sec/len(p)),torch.full_like(pos,width)),1))
    return torch.cat(losses),torch.cat(diag)


class Decoder(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.kinds = SETS[key]
        self.detach = key == 'S.full_detached'
        self.types = nn.Parameter(torch.empty(3,128))
        self.queries = nn.Parameter(torch.empty(sum(views.CAP[k] for k in self.kinds),128))
        for x in [self.queries,self.types]:
            nn.init.trunc_normal_(x,std=.02)
        self.blocks = nn.ModuleList(nn.TransformerDecoderLayer(
            128,8,512,0.,'gelu',batch_first=True,norm_first=True) for _ in range(3))
        self.norm = nn.LayerNorm(128)
        self.heads = nn.ModuleDict({k:nn.Linear(128,list(layout(k))[-1][1].stop) for k in self.kinds})

    def forward(self,h,tokens,padding,ncharged):
        if self.detach:
            h,tokens = h.detach(),tokens.detach()
        memory = torch.cat((h[:,None]+self.types[0],tokens[:,:ncharged]+self.types[1],
                            tokens[:,ncharged:]+self.types[2]),1)
        z = self.queries.expand(len(h),-1,-1)
        for block in self.blocks:
            z = block(z,memory,memory_key_padding_mask=fn.pad(padding,(1,0),value=False))
        chunks = self.norm(z).split([views.CAP[k] for k in self.kinds],1)
        return {k:self.heads[k](x) for k,x in zip(self.kinds,chunks)}
