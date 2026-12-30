"""Explicit operator cancellation by exact campaign-bound IDs, never metrics."""
from pathlib import Path

from . import contracts as c, oscar

TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','PREEMPTED','NODE_FAIL'}
LIVE={'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED','RESIZING','REQUEUED','REQUEUE_FED','REQUEUE_HOLD','SIGNALING','STAGE_OUT','STOPPED'}


def state(task,job):
    out=oscar.oldsite.site._run(['sacct','-S','now-60days','-n','-X','-P','-j',job,'-o','JobIDRaw,JobName%80,User,State%40'])
    fields=out.split('|')
    if len(out.splitlines())!=1 or len(fields)<4 or fields[:3]!=[job,'r2t02h_'+task,'rlyang']:
        raise ValueError('Stop job identity differs: '+out)
    status=fields[3].split()[0]
    if status not in TERMINAL|LIVE:raise ValueError('Unknown scheduler state: '+status)
    return status


def stop(spec,from_weight,attempt=1,*,apply=False):
    oscar.oldsite._site()
    if (spec['mode']!='full' or spec['policy']!=c.policy() or spec['recipe']!=c.recipe('full')
            or spec['source']!=oscar.source(spec['source']['commit'])
            or spec['environment']!=oscar.oldsite.site.environment()):raise ValueError('Wrong stop source/runtime/campaign')
    task='W'+str(from_weight);c.peak(task)
    if type(attempt) is not int or not 1<=attempt<=20:raise ValueError('Invalid stop attempt')
    root=Path(spec['root']);ledger=c.read(root/f'submit_{attempt}/ledger.json','LEDGER',dict(spec=spec['content_hash']))
    if set(ledger['jobs'])!=set(oscar.dependencies(spec)):raise ValueError('Partial submission needs reconciliation')
    selected=(*c.FITS[c.FITS.index(task):],'report');jobs={t:ledger['jobs'][t] for t in selected}
    states={}
    for name,job in jobs.items():
        oscar.accepted(spec,name,attempt,job);states[name]=state(name,job)
    print('Operator stop scope (earlier weights retained):',flush=True)
    for name,job in jobs.items():print(f'{name:>8} {job} {states[name]}',flush=True)
    parents=dict(spec=spec['content_hash'],ledger=ledger['content_hash'])
    fields=dict(from_weight=from_weight,attempt=attempt,jobs=jobs,source=spec['source'],reason='explicit_operator_request',automatic_metric_rule=False)
    if not apply:
        print('PREVIEW ONLY: no jobs changed. Use --apply to request this exact stop scope.',flush=True)
        return c.record('STOP_PREVIEW',parents,**fields)
    folder=root/'control'/f'stop_from_{from_weight}_attempt_{attempt}'
    if (folder/'complete.json').exists():
        request=c.read(folder/'request.json','STOP_REQUEST',parents)
        result=c.read(folder/'complete.json','STOP_COMPLETE',parents)
        if (any(request.get(k)!=v for k,v in fields.items()) or result['request']!=request['content_hash']
                or result['jobs']!=jobs or result['from_weight']!=from_weight):
            raise ValueError('Recorded operator stop scope differs')
        return result
    request=c.publish(folder/'request.json','STOP_REQUEST',parents,**fields)
    for name,job in jobs.items():
        status=state(name,job)
        if status in LIVE:
            print('Requesting scancel '+job+' ('+name+')',flush=True)
            try:oscar.oldsite.site._run(['scancel',job])
            except RuntimeError:
                if state(name,job) not in TERMINAL:raise
    result=c.publish(folder/'complete.json','STOP_COMPLETE',parents,request=request['content_hash'],jobs=jobs,
        from_weight=from_weight,cancellation_requested=True,termination_confirmed=False,final_test_accessed=False)
    print('Stop requests sent; inspect status for final scheduler states. Completed files are preserved.',flush=True)
    return result
