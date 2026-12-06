"""Saved validation evidence; incomplete fits and unmatched anchors stay explicit."""
from pathlib import Path
import re,statistics,subprocess
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.jetclass2_delphes.runner import selection_key
from . import contracts as c,artifacts,setup,parents


def control(task):
    x=c.cell(task)
    if not x['encoder_enabled']:return None
    return task.replace('_ON_','_OFF_') if x['block']=='ELR33_ON' else parents.parent_task(x['seed'],'OFF')


def recovery(value,lo,hi):
    return None if value is None or lo is None or hi is None or hi<=lo else 100*(value-lo)/(hi-lo)


def rows(spec,task):
    out=[];lineage=None
    for epoch,path in enumerate(sorted((artifacts.fit_root(spec,task)/'epochs').glob('*.json')),1):
        r=load_json(path);c.validate(r,'EPOCH')
        if (r['task']!=task or r['epoch']!=epoch or path.name!=f'{epoch:02d}.json'
                or r['parents']['spec']!=spec['content_hash'] or r['parents']['population']!=c.POPULATION_HASH):
            raise ValueError('Follow-up epoch lineage differs')
        if lineage is None:lineage=r['parents']
        if r['parents']!=lineage:raise ValueError('Follow-up epoch parents changed')
        from .training import check_row
        check_row(r['row'],task,epoch,spec);out.append(r)
    return out


def select(history,name,*,common=False):
    candidates=[r for r in history if name in r['readouts'] and c.eligible(name,r['epoch'],common_window=common)]
    return max(candidates,key=lambda r:selection_key(r['readouts'][name],r['update'])) if candidates else None


def mix_results(spec):
    from .mixing import completed
    models={};missing=[]
    for task in c.MIX_TASKS:
        path=Path(spec['root'])/'mixing'/task/'result.json'
        if not path.is_file():missing.append(task)
        else:models[task]=completed(spec,c.mix_seed(task),payloads=False)
    return dict(models=models,missing=missing)


def reference_models(spec):
    """Read-only first-execution references; no new fits or dependency edges."""
    from .parents import replay
    models={}
    for task in c.reference_tasks():
        records=parents.history(spec,task);history=[r['row'] for r in records]
        root=Path(c.REPLAY_PARENT)/'fits'/task
        complete=len(history)==c.EPOCHS and (root/'result.json').is_file()
        receipt=load_json(root/'result.json') if complete else None
        if receipt:replay.validate(receipt,'RESULT')
        streams={}
        for name in c.BASE_READOUTS:
            best=select(history,name)
            if best is None:continue
            common=select(history,name,common=True)
            late=[r['readouts'][name]['macro_ovr_auc'] for r in history if r['epoch']>=16 and name in r['readouts']]
            row=dict(epoch=best['epoch'],metrics=best['readouts'][name],delta_to_encoder_off=None,
                common_window=None if common is None else dict(epoch=common['epoch'],metrics=common['readouts'][name]),
                late_mean_auc=statistics.mean(late) if late else None,complete_late_window=len(late)==5,
                final_measurements=None)
            if receipt:
                metric=load_json(setup.checked_ref(receipt['files'][name+'_metrics'],root))
                replay.validate(metric,'METRICS',receipt['fit_parents'])
                if metric['task']!=task or metric['readout']!=name or metric['selected']['epoch']!=row['epoch']:
                    raise ValueError('Reference selected metrics differ')
                row['final_measurements']=metric['measurements']
            streams[name]=row
        models[task]=dict(source='existing_replay_read_only',completed_epochs=len(history),
            scientific_complete=complete,readouts=streams,history=history,
            epoch_hashes=[r['content_hash'] for r in records])
    return models


def difference(value,baseline):
    return None if value is None or baseline is None else value-baseline


def rejection_effect(row,baseline):
    values=dict(R50={label:difference(p['rejection_at_50pct'],
        baseline['metrics']['per_class'][label]['rejection_at_50pct'])
        for label,p in row['metrics']['per_class'].items()})
    left,right=row['final_measurements'],baseline['final_measurements']
    values['R30']=None if left is None or right is None else {
        label:difference(p['rejection'],right['R30'][label]['rejection']) for label,p in left['R30'].items()}
    return values


def results(spec):
    c.validate(spec,'SPEC');models={};histories={};missing=[]
    references=reference_models(spec)
    old={task:row['history'] for task,row in references.items()}
    for task in c.FITS:
        records=rows(spec,task);history=[r['row'] for r in records];histories[task]=history
        complete=len(history)==c.EPOCHS and (artifacts.fit_root(spec,task)/'result.json').is_file()
        if not complete:missing.append(task)
        if not history:continue
        receipt=artifacts.completed(spec,task,payloads=False)['receipt'] if complete else None
        streams={}
        for name in c.READOUTS:
            best=select(history,name)
            if best is None:continue
            common=select(history,name,common=True)
            late=[r['readouts'][name]['macro_ovr_auc'] for r in history if r['epoch']>=16 and name in r['readouts']]
            row=dict(epoch=best['epoch'],metrics=best['readouts'][name],delta_to_encoder_off=None,
                comparison_status='waiting_for_both_complete',
                common_window=None if common is None else dict(epoch=common['epoch'],metrics=common['readouts'][name]),
                late_mean_auc=statistics.mean(late) if late else None,complete_late_window=len(late)==5,
                final_measurements=None,historical_anchor_comparison_percent=None,
                paired_rejection_differences=None,late_mean_auc_delta_to_off=None)
            if receipt:
                m=load_json(setup.checked_ref(receipt['files'][name+'_metrics'],spec['root']))
                c.validate(m,'METRICS',receipt['fit_parents'])
                if m['task']!=task or m['readout']!=name or m['selected']['epoch']!=best['epoch']:
                    raise ValueError('Final readout selection differs')
                row['final_measurements']=m['measurements']
            if name in c.BASE_READOUTS:
                seed=c.cell(task)['seed']
                lo=spec['historical'][f'M0HLT_s{seed}']['metrics'][name]['value']['measurements']
                hi=spec['historical'][f'OFFLINE_s{seed}']['metrics'][name]['value']['measurements']
                comparison=dict(AUC=recovery(row['metrics']['macro_ovr_auc'],lo['summary']['macro_ovr_auc'],hi['summary']['macro_ovr_auc']),
                    R50={cls:recovery(p['rejection_at_50pct'],lo['R50'][cls]['rejection'],hi['R50'][cls]['rejection'])
                         for cls,p in row['metrics']['per_class'].items()})
                if row['final_measurements'] is not None:
                    comparison['R30']={cls:recovery(p['rejection'],lo['R30'][cls]['rejection'],hi['R30'][cls]['rejection'])
                                       for cls,p in row['final_measurements']['R30'].items()}
                row['historical_anchor_comparison_percent']=comparison
            streams[name]=row
        models[task]=dict(completed_epochs=len(history),scientific_complete=complete,readouts=streams,
                          latest_encoder_statistics=history[-1]['encoder_statistics'])
    effects={}
    for task,model in models.items():
        partner=control(task);baseline=histories.get(partner,old.get(partner,[]))
        partner_model=models.get(partner,references.get(partner,{}))
        partner_complete=partner_model.get('scientific_complete',False)
        for name,row in model['readouts'].items():
            off=select(baseline,name)
            if off is None:row['comparison_status']='no_matching_control_readout';continue
            if model['scientific_complete'] and partner_complete:
                row['delta_to_encoder_off']=row['metrics']['macro_ovr_auc']-off['readouts'][name]['macro_ovr_auc']
                row['comparison_status']='both_complete'
                off_stream=partner_model['readouts'][name]
                row['paired_rejection_differences']=rejection_effect(row,off_stream)
                if row['complete_late_window'] and off_stream['complete_late_window']:
                    row['late_mean_auc_delta_to_off']=row['late_mean_auc']-off_stream['late_mean_auc']
                effects.setdefault(c.cell(task)['block'],{}).setdefault(name,{})[str(c.cell(task)['seed'])]=row['delta_to_encoder_off']
            n=min(len(histories[task]),len(baseline))
            shared=select(histories[task][:n],name);shared_off=select(baseline[:n],name)
            if shared is not None and shared_off is not None:
                row['shared_prefix_comparison']=dict(through_epoch=n,provisional=n<c.EPOCHS,
                    selected_epoch=shared['epoch'],control_epoch=shared_off['epoch'],
                    auc_delta=shared['readouts'][name]['macro_ovr_auc']-shared_off['readouts'][name]['macro_ovr_auc'])
                row['shared_prefix_comparison']['provisional']=(n<c.EPOCHS or not model['scientific_complete'] or not partner_complete)
            shared_common=select(histories[task][:n],name,common=True)
            common=select(baseline[:n],name,common=True)
            if shared_common is not None and common is not None:
                row['shared_common_window_comparison']=dict(through_epoch=n,
                    provisional=n<c.EPOCHS or not model['scientific_complete'] or not partner_complete,
                    selected_epoch=shared_common['epoch'],control_epoch=common['epoch'],
                    auc_delta=shared_common['readouts'][name]['macro_ovr_auc']-common['readouts'][name]['macro_ovr_auc'])
            if model['scientific_complete'] and partner_complete and row['common_window'] is not None and common is not None:
                row['common_window']['control_epoch']=common['epoch']
                row['common_window']['auc_delta']=row['common_window']['metrics']['macro_ovr_auc']-common['readouts'][name]['macro_ovr_auc']
    summaries={block:{name:dict(by_seed=v,mean=statistics.mean(v.values()),minimum=min(v.values()),
        sample_sd=statistics.stdev(v.values()) if len(v)>1 else None,independent_initializations=len(v))
        for name,v in streams.items()} for block,streams in effects.items()}
    mixtures=mix_results(spec)
    missing_references=[t for t,v in references.items() if not v['scientific_complete']]
    strengths={}
    for seed in c.SEEDS:
        entries=[]
        for weight,task in ((0.,f'B5_OFF_s{seed}_r1'),(.03,f'W003_s{seed}'),(.1,f'W010_s{seed}'),
                            (.3,f'B5_ON_s{seed}_r1'),(1.,f'STRONG_ON_s{seed}_r1')):
            value=models.get(task,references.get(task))
            entries.append(dict(weight=weight,task=task,source='new_fit' if task in c.FITS else 'existing_replay',
                completed_epochs=0 if value is None else value['completed_epochs'],
                scientific_complete=False if value is None else value['scientific_complete'],
                readouts={} if value is None else value['readouts']))
        strengths[str(seed)]=entries
    return c.artifact('RESULTS',parents=dict(spec=spec['content_hash']),models=models,missing=missing,
        all_epochs=histories,paired_effects=summaries,mixing=mixtures,scientific_fits=26,evaluation_jobs=2,
        reference_models=references,strength_sweep=strengths,
        missing_complete_references=missing_references,
        primary='RAW',comparison_window=list(range(10,21)),delayed_epoch9_eligible=False,
        scientific_quality_gates=False,interim=bool(missing or mixtures['missing'] or missing_references))


def table(spec,readout='RAW',*,rejections=False,common=False,references=False):
    if readout not in c.READOUTS:raise ValueError('Unknown readout')
    value=results(spec);text=lambda x,fmt:'-' if x is None else format(x,fmt)
    print(f'600k TRAIN /150k natural validation; 600-2600 GeV; readout={readout}; primary=RAW.')
    print('Independent AUC selection. Partial fits are provisional. Delayed epoch 9 is initialization only.')
    print('Model                    Done BestEp        AUC   OFF delta old-anchor%  late16-20')
    for task in c.FITS:
        model=value['models'].get(task);row=None if model is None else model['readouts'].get(readout)
        if row is None:continue
        shown=row['common_window'] if common else row
        if shown is None:continue
        delta=shown.get('auc_delta') if common else row['delta_to_encoder_off']
        comp=row['historical_anchor_comparison_percent'] if not common else None
        anchor=None if comp is None else comp['AUC']
        print(f'{task:24} {model["completed_epochs"]:2}/20 {shown["epoch"]:5} {shown["metrics"]["macro_ovr_auc"]:.8f}'
              f' {text(delta,"+.8f"):>11} {text(anchor,".2f"):>11} {text(row["late_mean_auc"],".8f"):>11}')
        if rejections:
            for label,p in shown['metrics']['per_class'].items():
                rec=None if comp is None else comp['R50'][label]
                effects=row['paired_rejection_differences'] if not common else None
                delta=None if effects is None else effects['R50'][label]
                print(f'  R50 {label:8} {text(p["rejection_at_50pct"],".2f"):>10} passing={p["background_passing"]}'
                      f' historical_recovery%={text(rec,".2f")} OFF_delta={text(delta,"+.2f")}')
            if not common and row['final_measurements'] is not None:
                for label,p in row['final_measurements']['R30'].items():
                    delta=None if row['paired_rejection_differences'] is None else row['paired_rejection_differences']['R30']
                    delta=None if delta is None else delta[label]
                    print(f'  R30 {label:8} {text(p["rejection"],".2f"):>10} passing={p["background_passing"]}'
                          f' OFF_delta={text(delta,"+.2f")}')
    if references:reference_table(value,readout,common=common)
    print('OFF deltas require both full fits. Historical delayed-EMA anchors are unavailable.')
    print('Missing complete fits:',', '.join(value['missing']) or 'none')
    print('Missing mixing evaluations:',', '.join(value['mixing']['missing']) or 'none')
    print('Missing complete existing references:',', '.join(value['missing_complete_references']) or 'none')
    print('Saved metadata only; no inference or changes.')
    return value


def reference_table(value,readout,*,common=False):
    print('\nExisting replay references (read-only; never new fits or additional independent seeds):')
    if readout not in c.BASE_READOUTS:
        print('No delayed-EMA reference stream exists in the original replay.')
        return
    print('Model                        Done BestEp        AUC  late16-20')
    for task,model in value['reference_models'].items():
        row=model['readouts'].get(readout)
        shown=None if row is None else row['common_window'] if common else row
        if shown is None:
            print(f'{task:28} {model["completed_epochs"]:2}/20  unavailable')
            continue
        late='-' if row['late_mean_auc'] is None else f'{row["late_mean_auc"]:.8f}'
        print(f'{task:28} {model["completed_epochs"]:2}/20 {shown["epoch"]:5} {shown["metrics"]["macro_ovr_auc"]:.8f} {late:>10}')
    print('\nStrength sweep: fixed seed/readout, same original schedule.')
    print('Seed Weight Model                        Done        AUC')
    for seed,entries in value['strength_sweep'].items():
        for entry in entries:
            row=entry['readouts'].get(readout);shown=None if row is None else row['common_window'] if common else row
            auc='-' if shown is None else f'{shown["metrics"]["macro_ovr_auc"]:.8f}'
            print(f'{seed:4} {entry["weight"]:6.2f} {entry["task"]:28} {entry["completed_epochs"]:2}/20 {auc:>10}')


def curves(spec,task,readout='RAW',*,rejections=False):
    if readout not in c.READOUTS:raise ValueError('Unknown readout')
    c.cell(task);partner=control(task)
    reference=rows(spec,partner) if partner in c.FITS else parents.history(spec,partner) if partner else []
    baseline={r['row']['epoch']:r['row'] for r in reference}
    original_on=parents.parent_task(c.cell(task)['seed'],'ON')
    on={r['row']['epoch']:r['row'] for r in parents.history(spec,original_on)}
    print(f'{task}; readout={readout}; control={partner}; same 150k validation jets.')
    print(f'Original ON reference={original_on}; same-epoch comparisons only.')
    print('Epoch       AUC       OFF AUC    delta_OFF       ON AUC     delta_ON     train_CE  weighted_emb  encoder_reco   alpha_mean')
    for r in rows(spec,task):
        row=r['row'];m=row['readouts'].get(readout)
        if m is None:continue
        off=baseline.get(row['epoch'],{}).get('readouts',{}).get(readout)
        v='-' if off is None else f'{off["macro_ovr_auc"]:.8f}'
        d='-' if off is None else f'{m["macro_ovr_auc"]-off["macro_ovr_auc"]:+.8f}'
        om=on.get(row['epoch'],{}).get('readouts',{}).get(readout)
        ov='-' if om is None else f'{om["macro_ovr_auc"]:.8f}'
        od='-' if om is None else f'{m["macro_ovr_auc"]-om["macro_ovr_auc"]:+.8f}'
        loss=row['losses'];coef=row['encoder_statistics']['effective_coefficient']['mean']
        print(f'{row["epoch"]:5} {m["macro_ovr_auc"]:.8f} {v:>12} {d:>12} {ov:>12} {od:>12} {loss["ce"]:12.6f}'
              f' {5*loss["embedding"]:13.6f} {loss["encoder_reconstruction"]:13.6f} {coef:12.6f}')
        if rejections:
            for label,p in m['per_class'].items():
                old=None if off is None else off['per_class'][label]['rejection_at_50pct']
                delta=difference(p['rejection_at_50pct'],old)
                number='censored' if p['rejection_at_50pct'] is None else f'{p["rejection_at_50pct"]:.2f}'
                change='-' if delta is None else f'{delta:+.2f}'
                print(f'  R50 {label:8} {number:>10} passing={p["background_passing"]} same_epoch_OFF_delta={change}')
    print('Delayed epoch 9 is unselected initialization. Loss magnitudes are not gradient norms.')


def mixing_table(spec):
    value=mix_results(spec)
    print('Mixtures: validation-only diagnostic. Parameter mixtures recalibrate BN on original TRAIN draws.')
    for task,result in value['models'].items():
        print(task)
        for name,p in result['points'].items():
            s=p['measurements']['summary']
            print(f'{name:36} AUC={s["macro_ovr_auc"]:.8f} accuracy={s["accuracy"]:.6f}')
    print('Missing:',', '.join(value['missing']) or 'none')
    return value


def progress(spec):
    from .campaign import accepted_jobs
    binding={r['job']:r['task'] for r in accepted_jobs(spec,unambiguous=False)}
    queue=subprocess.check_output(['squeue','--me','-h','-o','%i|%T|%R'],text=True)
    latest={}
    for line in queue.splitlines():
        job,state,node=map(str.strip,line.split('|',2));task=binding.get(job)
        if task in c.FITS:latest[task]=(job,state,node)
    print('Model                    Done Job      State       Next validation / queue status')
    for task in c.FITS:
        n=len(rows(spec,task));job,state,node=latest.get(task,('-','-','-'));message=node
        if n==c.EPOCHS:message='all validation epochs committed'
        elif state=='RUNNING':
            marker=None;log=Path(spec['root'])/f'{task}-{job}.out'
            if log.is_file():
                with log.open(errors='replace') as stream:
                    for line in stream:
                        match=re.match(r'BALANCED_RECO '+re.escape(task)+r' epoch=(\d+)/20 batch=(\d+)/(\d+)',line)
                        if match:marker=tuple(map(int,match.groups()))
            if marker:
                epoch,batch,total=marker
                message=(f'epoch {epoch}: {100*batch/total:.1f}% training ({batch}/{total}); validation/commit follows'
                         if epoch>n else 'previous validation committed; next update preparing')
            else:message='startup/input preparation; no batch marker'
        print(f'{task:24} {n:2}/20 {job:8} {state:12} {message}')
    print('Latest logged batches may lag live work. 100% training still requires validation/publication.')
