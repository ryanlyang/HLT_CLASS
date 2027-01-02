"""Paired validation comparison including retained and operator-canceled runs."""
from pathlib import Path

import numpy as np

from ..data.cache_contracts import atomic_publish_bytes
from ..run2_t02 import reporting as comparison
from ..run2_t02_refinement import reporting as prior_report, training as prior_training
from . import contracts as c, inputs, training, qualification

RETAINED=('W30','W40','W75','W100','W150')


def completion(spec,task,fit):
    from . import oscar
    job=fit['job'];oscar.accepted(spec,task,job['attempt'],job['id'])
    done=c.read(Path(spec['root'])/f"submit_{job['attempt']}"/(task+'.complete.json'),
        'COMPLETION',dict(spec=spec['content_hash']))
    if done['task']!=task or done['job']!=job or done['result']!=fit['content_hash']:
        raise ValueError('Fine fit completion binding differs')


def retained(spec):
    old=qualification.original(spec['prior_root']);qualification.amendment(old)
    rows={};unavailable={}
    from .oscar import prior_job_state
    for task in RETAINED:
        state=prior_job_state(task,qualification.pivot.JOBS[task])
        if state!='COMPLETED':
            unavailable[task]=state;continue
        fit=prior_training.completed(old,task);prior_report.completion(old,task,fit)
        if fit['job']['id']!=qualification.pivot.JOBS[task]:raise ValueError('Retained fit job differs')
        rows[task]=fit
    return rows,unavailable


def run(spec,job):
    current={task:training.completed(spec,task) for task in c.FITS}
    for task,fit in current.items():completion(spec,task,fit)
    root=Path(spec['root'])
    original,tc,bank,parent,population,base,reuse=inputs.authenticate(spec['parent_root'],full_check=False,expected=spec['reuse'])
    maps,roles,_=inputs.row_maps(original,tc,spec['recipe'],reuse['content_hash'])
    if maps!=spec['role_maps']:raise ValueError('Fine report role binding differs')
    previous,pending=prior_report.historical(spec,original,tc,bank)
    kept,unavailable=retained(spec);readouts={}
    for mode in ('raw','ema'):
        rows={}
        for name in ('M0HLT','OFFLINE','DE000'):
            selected=base[name] if mode=='raw' else base[name]['ema']
            rows[name]=prior_report.measured(Path(parent['root'])/name,selected,mode,roles['validation'])
        for name in sorted(set(previous)|set(kept)|set(current),key=lambda n:int(n[1:])):
            if name in current:fit,folder=current[name],root/name
            elif name in kept:fit,folder=kept[name],Path(spec['prior_root'])/name
            else:fit,folder=previous[name],Path(original['root'])/name
            rows[name]=prior_report.measured(folder,fit[mode],mode,roles['validation'])
        h,o=(rows[name]['metrics'] for name in ('M0HLT','OFFLINE'))
        for row in rows.values():row['recovery_pct']=comparison.recovery(row['metrics'],h,o)
        readouts[mode]=rows
    result=c.publish(root/'results.json','RESULTS',dict(spec=spec['content_hash'],reuse=reuse['content_hash'],roles=maps['content_hash']),
        job=job,readouts=readouts,fits={k:v['content_hash'] for k,v in current.items()},
        historical_fits={k:v['content_hash'] for k,v in previous.items()},historical_pending=pending,
        retained_fits={k:v['content_hash'] for k,v in kept.items()},retained_unavailable=unavailable,
        operator_canceled=['W125','W200'],old_all_seven_report_held=True,
        validation_rows=len(roles['validation'].ids),class_counts=np.bincount(roles['validation'].labels,minlength=6).tolist(),
        final_test_accessed=False,quality_gate=False,intervals_computed=False)
    text=prior_report.display(readouts,pending)
    text+='Operator canceled W125 and W200; old all-seven report held.\n'
    if unavailable:text+='Retained fits unavailable: '+', '.join(k+'='+v for k,v in unavailable.items())+'\n'
    atomic_publish_bytes(root/'results.txt',text.encode());print(text,flush=True)
    return result
