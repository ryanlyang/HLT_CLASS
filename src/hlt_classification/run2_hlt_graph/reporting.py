"""Fixed validation logit grid; all classes use the same mixture weight."""
import math
from pathlib import Path
from time import monotonic

import numpy as np

from ..data.cache_contracts import atomic_publish_bytes,load_npz_arrays
from ..run2_campaign.contracts import NAMES
from ..run2_t02 import reporting as comparison
from ..run3_pilot import reporting as metrics
from . import contracts as c,data,training


def r50(y,z):
    qcd=y==0;values={}
    for k,name in enumerate(NAMES[1:],1):
        score=z[:,k].astype(np.float64)-z[:,0];signal=score[y==k]
        cut=np.partition(signal,len(signal)-math.ceil(len(signal)*.5))[len(signal)-math.ceil(len(signal)*.5)]
        passed=int(np.sum(score[qcd]>=cut));background=int(qcd.sum())
        values[name]=dict(log_odds_cut=float(cut),signal_count=len(signal),signal_passing=int(np.sum(signal>=cut)),
            background_count=background,background_passing=passed,status='measured' if passed else 'censored',
            rejection=background/passed if passed else None)
    return values


def sweep(y,hlt,graph,offline):
    if (y.ndim!=1 or y.dtype.kind not in 'iu' or not np.array_equal(np.unique(y),np.arange(6))
            or any(z.shape!=(len(y),6) or not np.isfinite(z).all() for z in (hlt,graph,offline))):
        raise ValueError('Invalid ensemble predictions')
    hlt,graph,offline=(z.astype(np.float64) for z in (hlt,graph,offline))
    anchors={name:r50(y,z) for name,z in (('M0HLT',hlt),('OFFLINE',offline))};rows=[]
    for alpha in c.policy()['alpha_grid']:
        values=r50(y,(1-alpha)*hlt+alpha*graph)
        recovery={name:metrics.recovery(values[name]['rejection'],anchors['M0HLT'][name]['rejection'],
            anchors['OFFLINE'][name]['rejection']) for name in NAMES[1:]}
        unresolved=[name for name,v in recovery.items() if v is None]
        rows.append(dict(alpha=alpha,r50=values,recovery_pct=recovery,
            mean_recovery_pct=None if unresolved else float(np.mean(list(recovery.values()))),
            status='unranked' if unresolved else 'ranked',unresolved_classes=unresolved))
    ranked=[r for r in rows if r['status']=='ranked']
    best=min(ranked,key=lambda r:(-r['mean_recovery_pct'],r['alpha'])) if ranked else None
    selected={}
    hm,om=(metrics.metrics(y,z) for z in (hlt,offline))
    for alpha in sorted({0.,1.}|({best['alpha']} if best else set())):
        measured=metrics.metrics(y,(1-alpha)*hlt+alpha*graph)
        selected[str(alpha)]=dict(metrics=measured,recovery_pct=comparison.recovery(measured,hm,om))
    return dict(rows=rows,best_alpha=None if best is None else best['alpha'],anchors=anchors,selected=selected,
        alpha_shared_across_classes=True,selection='maximum_mean_R50_recovery_then_smallest_alpha')


def parent_prediction(parent,fit,name,mode,target,full):
    selected=fit if mode=='raw' else fit['ema'];suffix='_ema' if mode=='ema' else ''
    a=load_npz_arrays(c.verified(Path(parent['root'])/name,selected['predictions'],'validation'+suffix+'.npz'))
    ix=data.bank_indices(a['identities'],target.ids)
    if not np.array_equal(a['labels'][ix],target.labels):raise ValueError('Parent validation labels differ')
    if full and metrics.metrics(target.labels,a['logits'][ix])!=selected['validation']:
        raise ValueError('Parent selected metrics differ')
    return a['logits'][ix]


def run(spec,cache,parent,fits,job):
    start=monotonic();fit=training.completed(spec,cache,'T02');target=data.load(spec,cache,'validation')
    result={};text=['HLT-only T02 plus M0HLT | development validation | one seed',
        'Two inference networks. Fixed AUC-selected checkpoints; one shared alpha for all five flavors.',
        'RAW primary, EMA secondary. No test access or uncertainty/significance claim.']
    for mode in ('raw','ema'):
        h,o=(parent_prediction(parent,fits[name],name,mode,target,spec['mode']=='full') for name in ('M0HLT','OFFLINE'))
        src=fit[mode];suffix='_ema' if mode=='ema' else ''
        a=load_npz_arrays(c.verified(Path(spec['root'])/'T02',src['predictions'],'validation'+suffix+'.npz'))
        if not np.array_equal(a['identities'],target.ids) or not np.array_equal(a['labels'],target.labels):
            raise ValueError('HLT graph validation identity/label join differs')
        if metrics.metrics(target.labels,a['logits'])!=src['validation']:raise ValueError('Graph selected metrics differ')
        result[mode]=sweep(target.labels,h,a['logits'],o)
        de=parent_prediction(parent,fits['DE000'],'DE000',mode,target,spec['mode']=='full')
        dm,hm,om=(metrics.metrics(target.labels,z) for z in (de,h,o))
        result[mode]['original_DE000']=dict(metrics=dm,recovery_pct=comparison.recovery(dm,hm,om))
        text+=['',mode.upper()+' | best graph fraction '+str(result[mode]['best_alpha'])]
        for key,row in result[mode]['selected'].items():
            text+=['alpha='+key,'Class       M0HLT R50   OFFLINE R50    Mixture R50   Recovery %']
            for name in NAMES[1:]:
                def fmt(v):return 'unresolved' if v is None else f'{v:.2f}'
                vals=[result[mode]['anchors'][n][name]['rejection'] for n in ('M0HLT','OFFLINE')]
                vals += [row['metrics']['R50'][name]['rejection'],row['recovery_pct']['R50'][name]]
                text.append(f'{name:<10}'+''.join(f'{fmt(v):>14}' for v in vals))
        text+=['Original DE000 | R50 rejection (linear recovery %)']
        for name in NAMES[1:]:
            row=result[mode]['original_DE000'];value=row['metrics']['R50'][name]['rejection'];rec=row['recovery_pct']['R50'][name]
            text.append(name+' '+str(value)+' ('+str(rec)+'%)')
    report=c.publish(Path(spec['root'])/'results.json','SWEEP_RESULT',dict(spec=spec['content_hash'],trees=cache['content_hash'],fit=fit['content_hash']),
        readouts=result,job=job,fits={'T02':fit['content_hash']},seconds=monotonic()-start,
        validation_rows=len(target.ids),class_counts=np.bincount(target.labels,minlength=6).tolist(),
        inference_networks=2,inference_tree_required=True,final_test_accessed=False,intervals_computed=False,quality_gate=False)
    atomic_publish_bytes(Path(spec['root'])/'results.txt',('\n'.join(text)+'\n').encode());print('\n'.join(text),flush=True)
    return report
