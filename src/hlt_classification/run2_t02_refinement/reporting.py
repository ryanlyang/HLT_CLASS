"""Paired frozen validation readouts; historical runs may still be pending."""
from pathlib import Path

import numpy as np

from ..data.cache_contracts import atomic_publish_bytes, load_npz_arrays
from ..run3_pilot import reporting as metrics
from ..run2_campaign.contracts import NAMES
from ..run2_t02 import contracts as old, training as donor, recovery, reporting as comparison
from . import contracts as c, inputs, training, capacity


def completion(spec,task,fit):
    """Authenticate the exact new execution receipt without querying other studies."""
    from . import oscar
    job=fit['job'];oscar.accepted(spec,task,job['attempt'],job['id'])
    done=c.read(Path(spec['root'])/f"submit_{job['attempt']}"/(task+'.complete.json'),
                'COMPLETION',dict(spec=spec['content_hash']))
    if done['task']!=task or done['job']!=job or done['result']!=fit['content_hash']:
        raise ValueError('Refinement completion binding differs')


def historical(spec,original,tc,bank):
    rows={};pending=[];root=Path(original['root'])
    for task in old.FITS[1:]:
        if not (root/task/'training_report.json').is_file():
            pending.append(task);continue
        fit=donor.completed(original,tc,task,bank);job=fit['job']
        journal=root if task=='W1' else Path(spec['prior_recovery'])
        if not (journal/f"submit_{job['attempt']}"/(task+'.complete.json')).is_file():
            pending.append(task);continue
        if task=='W1':
            from ..run2_t02 import oscar as site
            ledger=old.read(root/f"submit_{job['attempt']}/ledger.json",'LEDGER',dict(spec=original['content_hash']))
            site.accepted(original,task,job['attempt'],job['id'])
            done=old.read(root/f"submit_{job['attempt']}"/(task+'.complete.json'),'COMPLETION',dict(spec=original['content_hash']))
        else:
            rr=Path(spec['prior_recovery']);rs=recovery.read(rr/'recovery_spec.json','SPEC')
            recovery.policy(rs)
            if rs['parent_root']!=str(root) or rs['parents']['original']!=original['content_hash']:
                raise ValueError('Historical recovery belongs to a different campaign')
            ledger=recovery.read(rr/f"submit_{job['attempt']}/ledger.json",'LEDGER',dict(spec=rs['content_hash']))
            recovery.accepted(rs,task,job['attempt'],job['id'])
            done=recovery.read(rr/f"submit_{job['attempt']}"/(task+'.complete.json'),'COMPLETION',
                dict(spec=rs['content_hash'],original=original['content_hash']))
        if (ledger['jobs'].get(task)!=job['id'] or done['task']!=task or done['job']!=job
                or done['result']!=fit['content_hash']):raise ValueError('Historical fit job binding differs')
        rows[task]=fit
    return rows,pending


def measured(folder,selected,readout,target):
    filename='validation'+('_ema' if readout=='ema' else '')+'.npz'
    a=load_npz_arrays(c.verified(folder,selected['predictions'],filename))
    if not np.array_equal(a['identities'],target.ids) or not np.array_equal(a['labels'],target.labels):
        raise ValueError('Comparison validation identities/labels differ')
    result=metrics.metrics(target.labels,a['logits'])
    if result!=selected['validation']:raise ValueError('Selected validation metrics differ')
    return dict(epoch=selected['epoch'],metrics=result)


def display(readouts,pending):
    def fmt(v,d=2):return 'n/a' if v is None else f'{v:.{d}f}'
    text=['Run2 T02 weight refinement | exploratory development validation | one seed',
          'Original and new independent AUC-selected checkpoints; matching RAW/EMA anchors.',
          'No test inference or checkpoint reselection for rejection.']
    if pending:text+=['Historical results not published at reporting time: '+', '.join(pending)]
    for mode,rows in readouts.items():
        text+=['',mode.upper(),'Model       Epoch   Accuracy   Acc rec.%    Macro AUC   AUC rec.%']
        for name,row in rows.items():
            m=row['metrics'];r=row['recovery_pct']
            text.append(f"{name:<11} {row['epoch']:>5} {m['accuracy']:>10.6f} {fmt(r['accuracy']):>11}"
                        f" {m['macro_ovr_auc']:>12.8f} {fmt(r['macro_ovr_auc']):>11}")
        for key in ('R50','R30'):
            text+=['',key+' rejection',f"{'Model':<11}"+''.join(f'{name:>12}' for name in NAMES[1:])]
            for name,row in rows.items():
                values=[row['metrics'][key][cls]['rejection'] for cls in NAMES[1:]]
                text.append(f'{name:<11}'+''.join(f"{'censored' if v is None else fmt(v):>12}" for v in values))
            text+=['',key+' linear recovery (%)',f"{'Model':<11}"+''.join(f'{name:>12}' for name in NAMES[1:])]
            for name,row in rows.items():text.append(f'{name:<11}'+''.join(f"{fmt(row['recovery_pct'][key][cls]):>12}" for cls in NAMES[1:]))
    text+=['','Recovery = 100*(model-HLT)/(OFFLINE-HLT).',
           'Censored: zero QCD passing; n/a: unavailable/nonpositive anchor gap.',
           'Every registered new weight retained. No optimum/significance claim; no intervals computed.',
           'Counts, passing counts and thresholds saved in results.json. Final test remains sealed.']
    return '\n'.join(text)+'\n'


def run(spec,job):
    current={task:training.completed(spec,task) for task in c.FITS}
    for task,fit in current.items():completion(spec,task,fit)
    root=Path(spec['root'])
    if spec['mode']=='mini':
        cap=capacity.completed(spec);completion(spec,'capacity',cap)
        result=c.publish(root/'miniature.json','MINIATURE',dict(spec=spec['content_hash']),job=job,
            capacity=cap['content_hash'],fits={k:v['content_hash'] for k,v in current.items()},final_test_accessed=False,
            quality_gate=False,scope='technical_frozen_full_bank_subset')
        text='W200 full-cap check and all seven refinement weights completed three-epoch RAW/EMA export and replay. Technical miniature only.\n'
        atomic_publish_bytes(root/'results.txt',text.encode());print(text,flush=True);return result
    original,tc,bank,parent,population,base,reuse=inputs.authenticate(spec['parent_root'],full_check=False,expected=spec['reuse'])
    maps,roles,_=inputs.row_maps(original,tc,spec['recipe'],reuse['content_hash'])
    if maps!=spec['role_maps']:raise ValueError('Report role binding differs')
    previous,pending=historical(spec,original,tc,bank);readouts={}
    for mode in ('raw','ema'):
        rows={}
        for name in ('M0HLT','OFFLINE','DE000'):
            selected=base[name] if mode=='raw' else base[name]['ema']
            rows[name]=measured(Path(parent['root'])/name,selected,mode,roles['validation'])
        for name in sorted(set(previous)|set(current),key=lambda name:int(name[1:])):
            fit=(current if name in current else previous)[name]
            folder=root/name if name in current else Path(original['root'])/name
            rows[name]=measured(folder,fit[mode],mode,roles['validation'])
        h=rows['M0HLT']['metrics'];o=rows['OFFLINE']['metrics']
        for row in rows.values():row['recovery_pct']=comparison.recovery(row['metrics'],h,o)
        readouts[mode]=rows
    result=c.publish(root/'results.json','RESULTS',dict(spec=spec['content_hash'],reuse=reuse['content_hash'],roles=maps['content_hash']),
        job=job,readouts=readouts,fits={k:v['content_hash'] for k,v in current.items()},
        historical_fits={k:v['content_hash'] for k,v in previous.items()},historical_pending=pending,
        validation_rows=len(roles['validation'].ids),class_counts=np.bincount(roles['validation'].labels,minlength=6).tolist(),
        final_test_accessed=False,quality_gate=False,intervals_computed=False)
    text=display(readouts,pending);atomic_publish_bytes(root/'results.txt',text.encode());print(text,flush=True)
    return result
