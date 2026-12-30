"""Read-only epoch metadata comparisons against completed original W50."""
from pathlib import Path

from ..run2_t02 import contracts as old, recovery, training as donor, reporting as compare
from ..run2_campaign import sampling
from . import contracts as c, training, oscar


def epochs(spec,task):
    c.peak(task);folder=Path(spec['root'])/task;previous=training.bindings(spec);rows=[];r=spec['recipe']
    for number in range(1,r['epochs']+1):
        path=folder/f'epoch_{number:02d}.json'
        if not path.exists():break
        row=c.read(path,'EPOCH',previous)
        if (row['epoch']!=number or row['task']!=task or row['peak_weight']!=c.peak(task)
                or row['ema']['updates']!=number*c.steps(r)
                or row['last_graph_coefficient']!=c.coefficient(c.peak(task),number*c.steps(r),c.steps(r))):
            raise ValueError('Live epoch/weight/clock binding differs')
        sampling.validate_evidence(row['sampling'],r,number)
        registered=task+'_stop' if spec['mode']=='mini' and task=='W30' and number==1 else task
        oscar.accepted(spec,registered,row['job']['attempt'],row['job']['id'])
        rows.append(row);previous=dict(training.bindings(spec),previous=row['content_hash'])
    if len(list(folder.glob('epoch_*.json')))!=len(rows):raise ValueError('Noncontiguous live epoch history')
    return rows


def reference(spec):
    root=Path(spec['parent_root']);original=old.read(root/'campaign_spec.json','SPEC')
    result=old.read(root/'results.json','RESULTS');fit=old.read(root/'W50/training_report.json','FIT')
    if (original['content_hash']!=recovery.ORIGINAL or result['parents']['spec']!=original['content_hash']
            or result['validation_rows']!=1_000_000 or result['fits']['W50']!=fit['content_hash']):
        raise ValueError('Completed W50 reference binding differs')
    for mode in ('raw','ema'):
        if (result['readouts'][mode]['W50']['epoch']!=fit[mode]['epoch']
                or result['readouts'][mode]['W50']['metrics']!=fit[mode]['validation']):
            raise ValueError('W50 selected metrics differ')
    return result


def display(spec,ref,histories,task=None,metric='R50'):
    def fmt(v,n=2):return 'n/a' if v is None else f'{v:.{n}f}'
    text=['Development validation only; new partial results are provisional.',
          'W50 is selected over 20 completed epochs; new rows are not matched-duration comparisons.',
          'Metadata/job/epoch hashes checked; checkpoint and prediction payloads not rehashed.']
    if task is None:
        for name,rows in histories.items():text.append(f'{name}: {len(rows)}/{spec["recipe"]["epochs"]} epochs saved')
    for mode in ('raw','ema'):
        selected={'W50 reference':ref['readouts'][mode]['W50']}
        if task:
            for row in histories[task]:selected[f'{task} e{row["epoch"]:02d}']=dict(epoch=row['epoch'],metrics=row[mode]['validation'])
        else:
            for name,rows in histories.items():
                if rows:
                    row=donor.selected(rows,mode);selected[name+' best']=dict(epoch=row['epoch'],metrics=row[mode]['validation'])
        h=ref['readouts'][mode]['M0HLT']['metrics'];o=ref['readouts'][mode]['OFFLINE']['metrics']
        text+=['',mode.upper(),f"{'Model/epoch':<15} {'Selected':>8} {'Accuracy':>10} {'Macro AUC':>12} {'AUC rec.%':>11}"]
        for name,row in selected.items():
            m=row['metrics'];r=compare.recovery(m,h,o)
            text.append(f"{name:<15} {row['epoch']:>8} {m['accuracy']:>10.6f} {m['macro_ovr_auc']:>12.8f} {fmt(r['macro_ovr_auc']):>11}")
        for recovered in (False,True):
            text+=['',metric+(' recovery (%)' if recovered else ' rejection'),f"{'Model/epoch':<15}"+''.join(f'{cls:>11}' for cls in old.base.NAMES[1:])]
            for name,row in selected.items():
                if recovered:values=compare.recovery(row['metrics'],h,o)[metric]
                else:values={cls:value['rejection'] for cls,value in row['metrics'][metric].items()}
                text.append(f'{name:<15}'+''.join(f'{fmt(values[cls]):>11}' for cls in old.base.NAMES[1:]))
    text+=['','Same AUC-selected epoch used for each best row; no per-class reselection.',
           'Recovery = 100*(model-HLT)/(OFFLINE-HLT); n/a includes censored/nonpositive gaps.',
           'No inference, test access, file changes, automatic stopping or job submission.']
    return '\n'.join(text)+'\n'


def run(spec,task=None,metric='R50'):
    if spec['mode']!='full' or spec['recipe']!=c.recipe('full') or spec['policy']!=c.policy():
        raise ValueError('Use a version-2 full high-weight campaign')
    if task is not None:c.peak(task)
    if metric not in ('R50','R30'):raise ValueError('Expected R50 or R30')
    names=c.FITS if task is None else (task,)
    text=display(spec,reference(spec),{name:epochs(spec,name) for name in names},task,metric)
    for path in sorted((Path(spec['root'])/'control').glob('stop_*/request.json')):
        request=c.read(path,'STOP_REQUEST')
        if request['parents']['spec']!=spec['content_hash']:raise ValueError('Stop notice belongs to a different campaign')
        text+='Operator stop requested for: '+', '.join(request['jobs'])+'. See status for actual scheduler states.\n'
    print(text,flush=True);return text
