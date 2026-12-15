"""Paired, fixed-checkpoint inference using stratified integer bootstrap counts."""
from __future__ import annotations

import numpy as np
from scipy.special import log_softmax
from ..run3_pilot.data import NAMES
from .contracts import require


def compare(x,h,o,b):
    def diff(a,b):
        return None if a is None or b is None else a-b
    gap = diff(o,h)
    delta = diff(x,b)
    ok = gap is not None and gap>0
    return dict(value=x,hlt=h,offline=o,base=b,gap=gap,delta=delta,
                recovery=100*(x-h)/gap if ok and x is not None else None,
                delta_pp=100*delta/gap if ok and delta is not None else None,
                reason='censored' if None in (h,o,x) else None if ok else 'nonpositive_gap')


def measures(row):
    result = {k:row[k] for k in ('macro_ovr_auc','accuracy')}
    for k in ('ovr_auc','class_efficiency'):
        result.update({k+'/'+name:v for name,v in row[k].items()})
    for k in ('R50','R30'):
        result.update({k+'/'+name:v['rejection'] for name,v in row[k].items()})
    return result


def multiplicities(y,replicates):
    groups = [np.flatnonzero(y==k) for k in range(6)]
    require(all(map(len,groups)),'Missing class')
    weights = np.empty((len(replicates),len(y)),np.int32)
    for row,i in zip(weights,replicates):
        rng = np.random.Generator(np.random.PCG64([12345,i,91]))
        for g in groups:
            row[g] = np.bincount(rng.integers(0,len(g),len(g)),minlength=len(g))
    return weights


class Ranked:
    """Pre-sort once. Combine exactly tied scores before counting signal or background."""
    def __init__(self,ix,x,signal):
        order = np.argsort(x,kind='stable')
        self.ix = ix[order]
        values = x[order]
        self.starts = np.r_[0,np.flatnonzero(np.diff(values)!=0)+1]
        self.signal = signal[self.ix]

    def counts(self,w):
        rows = w[:,self.ix]
        a = np.add.reduceat(rows*self.signal,self.starts,axis=1,dtype=np.int32)
        b = np.add.reduceat(rows*~self.signal,self.starts,axis=1,dtype=np.int32)
        return a,b


class Scorer:
    def __init__(self,y,z):
        self.y = y
        p = np.exp(log_softmax(z.astype(np.float64),axis=1))
        self.correct = z.argmax(1)==y
        self.auc = [Ranked(np.arange(len(y)),p[:,i],y==i) for i in range(6)]
        self.odds = []
        for i in range(1,6):
            ix = np.flatnonzero((y==0)|(y==i))
            self.odds.append(Ranked(ix,z[ix,0].astype(np.float64)-z[ix,i],y==i))

    def score(self,w):
        result = {'accuracy':(w*self.correct).sum(1)/len(self.y)}
        aucs = []
        for i,r in enumerate(self.auc):
            a,b = r.counts(w)
            pairs = a*(b.cumsum(1,dtype=np.int32)-.5*b)
            auc = pairs.sum(1)/(a.sum(1)*b.sum(1))
            result['ovr_auc/'+NAMES[i]] = auc
            result['class_efficiency/'+NAMES[i]] = (w*(self.correct & (self.y==i))).sum(1)/a.sum(1)
            aucs.append(auc)
        result['macro_ovr_auc'] = np.mean(aucs,axis=0)
        for name,r in zip(NAMES[1:],self.odds):
            a,b = r.counts(w)
            sa,sb = a.cumsum(1,dtype=np.int32),b.cumsum(1,dtype=np.int32)
            for pct in (50,30):
                pos = (sa >= ((sa[:,-1:]*pct+99)//100)).argmax(1)
                passed = sb[np.arange(len(w)),pos]
                result[f'R{pct}/'+name] = np.divide(sb[:,-1],passed,out=np.full(len(w),np.nan),where=passed>0)
        return result


def bootstrap(y,logits,count):
    """Bound memory by one model, 16 replicas. Identical deterministic draws for each model."""
    require(count>0,'Empty bootstrap')
    for name,z in logits.items():
        scorer = Scorer(y,z)
        chunks = [scorer.score(multiplicities(y,range(i,min(count,i+16)))) for i in range(0,count,16)]
        yield name,{k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}


def interval(x):
    valid = np.isfinite(x)
    return dict(valid=int(valid.sum()),bounds=np.quantile(x[valid],[.16,.84],method='linear').tolist()
                if valid.any() else None)


def uncertainty(x,h,o,b,center):
    gap = o-h
    finite = np.isfinite(x)&np.isfinite(gap)
    ok = finite & (gap>0)
    recovery = np.divide(100*(x-h),gap,out=np.full_like(x,np.nan),where=ok)
    delta = np.divide(100*(x-b),gap,out=np.full_like(x,np.nan),where=ok)
    g = interval(gap)
    def ratio(v,point):
        result = interval(v)
        if point is None or result['valid']<.95*len(x) or g['bounds'] is None or g['bounds'][0]<=0:
            result.update(bounds=None,reason=center['reason'] or 'unstable_gap')
        return result
    return dict(raw=interval(x),gap=g,delta=interval(x-b),
                recovery=ratio(recovery,center['recovery']),delta_pp=ratio(delta,center['delta_pp']),
                censored_fraction=float((~finite).mean()),nonpositive_fraction=float((gap<=0).mean()))
