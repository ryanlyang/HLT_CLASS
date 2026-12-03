"""Saved RAW/EMA metadata, matched recovery and progress; no inference."""
from pathlib import Path
from collections import deque
import re
import statistics
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.jetclass2_delphes.runner import selection_key
from hlt_classification.luka_sixclass_balanced_oscar.reporting import recovery
from . import contracts as c,campaign,artifacts,setup

def recovered(metric,lo,hi):
    if lo is None or hi is None:return None
    a,b=lo['measurements'],hi['measurements']
    return dict(auc=recovery(metric['summary']['macro_ovr_auc'],a['summary']['macro_ovr_auc'],b['summary']['macro_ovr_auc']),
        accuracy=recovery(metric['summary']['accuracy'],a['summary']['accuracy'],b['summary']['accuracy']),
        **{eff:{label:recovery(metric[eff][label]['rejection'],a[eff][label]['rejection'],b[eff][label]['rejection'])
            for label in c.CLASS_NAMES[1:]} for eff in ('R50','R30')})

def results(spec,*,compare_current=False):
    campaign.check(spec,live=False);models={};anchors=spec['anchors']['models']
    for task in c.FITS:
        if not (artifacts.fit_root(spec,task)/'result.json').exists():continue
        fit=artifacts.completed(spec,task,payloads=False);models[task]={};seed=c.cell(task)['seed']
        for name in c.READOUTS:
            path=setup.checked_ref(fit['receipt']['files'][name+'_metrics'],spec['root']);m=load_json(path)
            c.validate(m,'METRICS',fit['receipt']['fit_parents'])
            if m['task']!=task or m['readout']!=name or m['selected']!=fit['report']['selected'][name]:raise ValueError('Metric selection binding differs')
            lo=anchors[f'M0HLT_s{seed}'].get(name);hi=anchors[f'OFFLINE_s{seed}'].get(name)
            row=dict(epoch=m['selected']['epoch'],metrics=m['measurements'],recovery=recovered(m['measurements'],lo,hi),
                anchor_status='matched_'+name if lo and hi else 'unavailable_missing_'+name+'_anchor',paired_auc_delta={})
            if compare_current:
                for arm in ('D20','U100_W5'):
                    control=setup.anchor_metrics(c.PARENT,f'{arm}_s{seed}',name)
                    if control is not None:row['paired_auc_delta'][arm]=m['measurements']['summary']['macro_ovr_auc']-control['measurements']['summary']['macro_ovr_auc']
            models[task][name]=row
    aggregate={}
    for name in c.READOUTS:
        rows=[m[name] for m in models.values()]
        auc=[r['metrics']['summary']['macro_ovr_auc'] for r in rows]
        aggregate[name]=dict(completed=len(rows),expected=3,auc_mean=statistics.mean(auc) if auc else None,
            auc_sample_sd=statistics.stdev(auc) if len(auc)>1 else None)
    return c.artifact('RESULTS',parents=dict(spec=spec['content_hash']),models=models,primary='RAW',aggregate=aggregate,
        missing=[t for t in c.FITS if t not in models],payload_verification='report_and_metrics_only')

def table(spec,*,rejections=False,compare_current=False):
    value=results(spec,compare_current=compare_current)
    print(f'Same {c.COUNTS["validation"]:,} natural 200–2600 GeV validation jets; RAW primary; independent EMA05.')
    print('Model                 Readout Epoch        AUC Matched AUC recovery%')
    for task,streams in value['models'].items():
        for name,r in streams.items():
            rec='unavailable' if r['recovery'] is None or r['recovery']['auc'] is None else f'{r["recovery"]["auc"]:.2f}'
            print(f'{task:22} {name:6} {r["epoch"]:5} {r["metrics"]["summary"]["macro_ovr_auc"]:.8f} {rec:>20}')
            if r['paired_auc_delta']:print('  Same-readout AUC deltas:',r['paired_auc_delta'])
            if rejections:
                for eff in ('R50','R30'):
                    print(eff+' at this readout’s AUC-selected checkpoint; no reselection')
                    for label,m in r['metrics'][eff].items():
                        rec=r['recovery'][eff][label] if r['recovery'] else None
                        print(label,'rejection=',m['rejection'],'QCD passing=',m['background_passing'],'recovery%=',rec)
    print('Missing:',', '.join(value['missing']) or 'none')
    print('Missing EMA anchors remain unavailable. Saved metadata only; no inference or changes.')
    return value

def progress(spec):
    campaign.check(spec,live=False)
    for task in c.FITS:
        paths=sorted((artifacts.fit_root(spec,task)/'epochs').glob('*.json'));rows=[]
        if paths:rows,_=artifacts.history(spec,task,load_json(paths[0])['parents'])
        print(f'\n{task}: committed {len(rows)}/20 epochs')
        for name in c.READOUTS:
            candidates=[r for r in rows if name in r['readouts']]
            if candidates:
                best=max(candidates,key=lambda r:selection_key(r['readouts'][name],r['update']))
                print(name,'best epoch',best['epoch'],'AUC',best['readouts'][name]['macro_ovr_auc'])
        logs=sorted(Path(spec['root']).glob(task+'-*.out'));marker=None
        # Scan bounded memory; identify the newest accepted job, not timestamps.
        jobs=[r['job'] for r in campaign.accepted_jobs(spec,unambiguous=False) if r['task']==task]
        if jobs:
            path=Path(spec['root'])/f'{task}-{jobs[-1]}.out'
            if path.exists():
                with path.open(errors='replace') as stream:
                    for line in stream:
                        if line.startswith('BALANCED_RECO '+task+' epoch='):marker=line.strip()
        match=re.search(r'epoch=(\d+)/20 batch=(\d+)/(\d+)',marker or '')
        if match and int(match[1])>len(rows):
            print(marker);print(f'Training progress to next validation: {100*int(match[2])/int(match[3]):.1f}% (validation still follows)')
        else:print('Next validation progress unavailable: preparing, validating, finished or no current batch marker.')
    print('Saved metadata/logs only; no inference or changes.')
