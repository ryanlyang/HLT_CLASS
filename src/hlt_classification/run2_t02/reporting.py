"""Paired RAW/EMA validation, including the unchanged historical DE000."""
from pathlib import Path
import numpy as np

from ..data.cache_contracts import atomic_publish_bytes, load_npz_arrays
from ..run3_pilot import reporting as metrics
from ..run2_campaign import contracts as old
from . import contracts as c, data, banks, training


def recovery(m,h,o):
    result={k:metrics.recovery(m[k],h[k],o[k]) for k in ('accuracy','macro_ovr_auc')}
    for key in ('R50','R30'):
        result[key]={name:metrics.recovery(m[key][name]['rejection'],h[key][name]['rejection'],o[key][name]['rejection'])
                     for name in old.NAMES[1:]}
    return result


def run(spec,cache,parent,fits):
    tree=data.load(spec,cache,'train');tf=training.completed(spec,cache,'T02')
    bank,_=banks.read(spec,cache,tf,tree)
    current={task:training.completed(spec,cache,task,None if task=='T02' else bank) for task in c.FITS}
    rows={};text=['Run2 T02 graph teacher | development validation | one seed | final test sealed']
    target=data.load(spec,cache,'validation')
    for readout in ('raw','ema'):
        selected={};text+=['',readout.upper(),'Model     Epoch   Accuracy      Macro AUC   AUC recovery %']
        for name in ('M0HLT','OFFLINE','DE000')+c.FITS:
            if name in fits:
                src=fits[name] if readout=='raw' else fits[name]['ema']
                folder=Path(parent['root'])/name
                p=folder/('validation'+('_ema' if readout=='ema' else '')+'.npz')
                a=load_npz_arrays(c.verified(folder,src['predictions'],p.name))
                ix=data.bank_indices(a['identities'],target.ids)
                if not np.array_equal(a['labels'][ix],target.labels):raise ValueError('Comparison labels differ')
                measured=metrics.metrics(target.labels,a['logits'][ix])
                # Miniature anchors are evaluated on its subset, not full-val metrics.
                if spec['mode']=='full' and measured!=src['validation']:raise ValueError('Parent selected metrics differ')
                selected[name]=dict(epoch=src['epoch'],metrics=measured)
            else:
                src=current[name][readout];folder=Path(spec['root'])/name
                a=load_npz_arrays(c.verified(folder,src['predictions'],'validation'+('_ema' if readout=='ema' else '')+'.npz'))
                if not np.array_equal(a['identities'],target.ids) or not np.array_equal(a['labels'],target.labels):raise ValueError('New comparison rows differ')
                measured=metrics.metrics(target.labels,a['logits'])
                if measured!=src['validation']:raise ValueError('New selected metrics differ')
                selected[name]=dict(epoch=src['epoch'],metrics=measured)
        h=selected['M0HLT']['metrics'];o=selected['OFFLINE']['metrics']
        for name,row in selected.items():
            row['recovery_pct']=recovery(row['metrics'],h,o)
            v=row['recovery_pct']['macro_ovr_auc'];v='n/a' if v is None else f'{v:.2f}'
            text.append(f"{name:<9} {row['epoch']:>5} {row['metrics']['accuracy']:>10.6f} {row['metrics']['macro_ovr_auc']:>14.8f} {v:>16}")
        for key in ('R50','R30'):
            text+=['',key+' | rejection (linear recovery %) | fixed AUC-selected checkpoints',
                    'Class      '+' '.join(f'{n:>18}' for n in selected)]
            for name in old.NAMES[1:]:
                cells=[]
                for row in selected.values():
                    value=row['metrics'][key][name]['rejection'];rec=row['recovery_pct'][key][name]
                    value='censored' if value is None else f'{value:.2f}'
                    cells.append(f"{value} ({'n/a' if rec is None else f'{rec:.2f}'}%)")
                text.append(f'{name:<10} '+' '.join(f'{x:>18}' for x in cells))
        rows[readout]=selected
    result=c.publish(Path(spec['root'])/'results.json','RESULTS',dict(spec=spec['content_hash'],trees=cache['content_hash'],bank=bank['content_hash']),
        readouts=rows,fits={k:v['content_hash'] for k,v in current.items()},validation_rows=len(target.ids),
        final_test_accessed=False,intervals_computed=False,quality_gate=False)
    text+=['','Counts and thresholds are in results.json. Censored: zero QCD passing.',
           'Recovery n/a: missing or nonpositive anchor gap. No test inference.']
    atomic_publish_bytes(Path(spec['root'])/'results.txt',('\n'.join(text)+'\n').encode())
    print('\n'.join(text),flush=True)
    return result
