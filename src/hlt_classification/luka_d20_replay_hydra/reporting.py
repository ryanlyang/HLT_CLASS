"""Paired mechanisms and repeatability; saved metadata only, including partial fits."""
from pathlib import Path
import statistics
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.jetclass2_delphes.runner import selection_key
from . import contracts as c,artifacts,setup


def control(task):
    x=c.cell(task)
    if not x['encoder_enabled']:return None
    other=task.replace('_ON_','_OFF_')
    return other if other in c.FITS else f'B5_OFF_s{x["seed"]}_r1'


def recovery(value,lo,hi):
    return None if value is None or lo is None or hi is None or hi<=lo else 100*(value-lo)/(hi-lo)


def rows(spec,task):
    out=[];parents=None
    for epoch,path in enumerate(sorted((artifacts.fit_root(spec,task)/'epochs').glob('*.json')),1):
        r=load_json(path);c.validate(r,'EPOCH')
        if r['task']!=task or r['epoch']!=epoch or path.name!=f'{epoch:02d}.json' or r['parents']['spec']!=spec['content_hash'] or r['parents']['population']!=c.POPULATION_HASH:
            raise ValueError('Replay epoch lineage differs')
        if parents is None:parents=r['parents']
        if r['parents']!=parents:raise ValueError('Replay epoch parents changed')
        from .training import check_row
        check_row(r['row'],task,epoch,spec);out.append(r)
    return out


def results(spec):
    c.validate(spec,'SPEC');models={};histories={};missing=[];repeats={}
    for task in c.FITS:
        records=rows(spec,task);histories[task]=records
        if len(records)<c.EPOCHS or not (artifacts.fit_root(spec,task)/'result.json').exists():missing.append(task)
        if not records:continue
        streams={}
        for name in c.READOUTS:
            candidates=[r['row'] for r in records if name in r['row']['readouts']]
            if not candidates:continue
            best=max(candidates,key=lambda r:selection_key(r['readouts'][name],r['update']))
            metric=best['readouts'][name];late=[r['readouts'][name]['macro_ovr_auc'] for r in candidates if 16<=r['epoch']<=20]
            streams[name]=dict(epoch=best['epoch'],metrics=metric,delta_to_encoder_off=None,
                late_mean_auc=statistics.mean(late) if late else None,complete_late_window=len(late)==5,final_measurements=None)
        if task not in missing:
            completed=artifacts.completed(spec,task,payloads=False)
            for name,row in streams.items():
                m=load_json(setup.checked_ref(completed['receipt']['files'][name+'_metrics'],spec['root']))
                c.validate(m,'METRICS',completed['receipt']['fit_parents'])
                if m['task']!=task or m['readout']!=name or m['selected']['epoch']!=row['epoch']:raise ValueError('Replay final readout selection differs')
                row['final_measurements']=m['measurements']
        models[task]=dict(completed_epochs=len(records),readouts=streams,scientific_complete=task not in missing)
    for task,model in models.items():
        seed=c.cell(task)['seed']
        for name,row in model['readouts'].items():
            low=spec['historical'][f'M0HLT_s{seed}']['metrics'][name]['value']['measurements']
            high=spec['historical'][f'OFFLINE_s{seed}']['metrics'][name]['value']['measurements']
            comparison=dict(AUC=recovery(row['metrics']['macro_ovr_auc'],low['summary']['macro_ovr_auc'],high['summary']['macro_ovr_auc']),
                R50={cls:recovery(m['rejection_at_50pct'],low['R50'][cls]['rejection'],high['R50'][cls]['rejection']) for cls,m in row['metrics']['per_class'].items()})
            if row['final_measurements'] is not None:
                comparison['R30']={cls:recovery(m['rejection'],low['R30'][cls]['rejection'],high['R30'][cls]['rejection']) for cls,m in row['final_measurements']['R30'].items()}
            row['historical_anchor_comparison_percent']=comparison
        other=control(task)
        if other in models:
            for name,row in model['readouts'].items():
                baseline=models[other]['readouts'].get(name)
                if baseline is not None:row['delta_to_encoder_off']=row['metrics']['macro_ovr_auc']-baseline['metrics']['macro_ovr_auc']
        if c.cell(task)['repeat']==2:
            first=task[:-1]+'1';a=histories.get(first,[]);b=histories[task];n=min(len(a),len(b))
            divergence=next((i+1 for i in range(n) if a[i]['trajectory']!=b[i]['trajectory']),None)
            repeats[task]=dict(reference=first,epochs_compared=n,first_state_divergence_epoch=divergence,
                exact_through_shared_epochs=divergence is None,additional_independent_seed=False)
    effects={}
    for task,model in models.items():
        x=c.cell(task)
        if not x['encoder_enabled']:continue
        key=x['block']+'_r'+str(x['repeat'])
        for name,row in model['readouts'].items():
            if row['delta_to_encoder_off'] is not None:effects.setdefault(key,{}).setdefault(name,{})[str(x['seed'])]=row['delta_to_encoder_off']
    summaries={key:{name:dict(by_seed=values,mean=statistics.mean(values.values()),minimum=min(values.values()),
        sample_sd=statistics.stdev(values.values()) if len(values)>1 else None,independent_initializations=len(values))
        for name,values in streams.items()} for key,streams in effects.items()}
    return c.artifact('RESULTS',parents=dict(spec=spec['content_hash']),models=models,missing=missing,repeatability=repeats,paired_effects=summaries,
        all_epochs={t:[r['row'] for r in v] for t,v in histories.items() if v},primary='RAW',
        comparisons='paired_student_seed_same_bank_same_readout',initialization_seeds=2,scientific_fits=26,
        selection='independently_AUC_selected_same_validation_population',interim=bool(missing))


def table(spec,readout='RAW',*,rejections=False):
    value=results(spec)
    if readout not in c.READOUTS:raise ValueError('Unknown replay readout')
    print(f'600k TRAIN /150k validation;600–2600GeV; readout={readout}; primary=RAW.')
    print('Best saved AUC checkpoint per stream; partial fits are provisional. Off controls still train the decoder.')
    print('Model                        Done  Epoch          AUC      delta_OFF      old_D20      old_W5   old-anchor%')
    for task in c.FITS:
        model=value['models'].get(task)
        if model is None or readout not in model['readouts']:continue
        row=model['readouts'][readout];s=c.cell(task)['seed'];auc=row['metrics']['macro_ovr_auc']
        old=[]
        for arm in ('D20','U100_W5'):
            h=spec['historical'][f'{arm}_s{s}']['metrics'][readout]['value'];old.append(h['measurements']['summary']['macro_ovr_auc'])
        delta='-' if row['delta_to_encoder_off'] is None else f'{row["delta_to_encoder_off"]:+.8f}'
        comp=row['historical_anchor_comparison_percent']['AUC'];text='-' if comp is None else f'{comp:.2f}'
        print(f'{task:28} {model["completed_epochs"]:2}/20 {row["epoch"]:5} {auc:12.8f} {delta:>14} {old[0]:12.8f} {old[1]:12.8f} {text:>13}')
    if rejections:
        print('\nR50 at each stream AUC-selected checkpoint; zero-passing QCD is censored.')
        print('Model                        Class           R50     delta_OFF')
        for task,model in value['models'].items():
            row=model['readouts'].get(readout)
            if row is None:continue
            baseline=value['models'].get(control(task),{}).get('readouts',{}).get(readout)
            for cls,p in row['metrics']['per_class'].items():
                number=p['rejection_at_50pct'];off=None if baseline is None else baseline['metrics']['per_class'][cls]['rejection_at_50pct']
                delta='-' if number is None or off is None else f'{number-off:+.2f}'
                shown='censored' if number is None else f'{number:.2f}'
                print(f'{task:28} {cls:8} {shown:>12} {delta:>13}')
        print('\nCompleted fits: R30 at the same AUC-selected checkpoint; no R30 reselection.')
        for task,model in value['models'].items():
            row=model['readouts'].get(readout);m=None if row is None else row['final_measurements']
            if m is None:continue
            print(task,{label:p['rejection'] for label,p in m['R30'].items()})
    print('\nExact repeated-execution state comparison:')
    for task,row in value['repeatability'].items():print(task,row)
    print('Missing complete fits:',', '.join(value['missing']) or 'none')
    print('Old-anchor percentages compare with historical same-seed/readout M0HLT/OFFLINE; LR1 changes the training LR.')
    print('Paired OFF controls are the causal reference. Saved metadata only; repeats are not extra seeds; no inference or changes.')
    return value


def curves(spec,task,readout='RAW'):
    c.cell(task);partner=control(task)
    a=rows(spec,task);b={} if partner is None else {r['epoch']:r['row'] for r in rows(spec,partner)}
    print(f'{task}; readout={readout}; encoder-OFF control={partner}; same150k validation jets.')
    print('Epoch       AUC       OFF AUC    delta_OFF     train_CE  weighted_emb  encoder_reco')
    for record in a:
        row=record['row'];m=row['readouts'].get(readout)
        if m is None:continue
        off=b.get(row['epoch'],{}).get('readouts',{}).get(readout)
        v='-' if off is None else f'{off["macro_ovr_auc"]:.8f}'
        d='-' if off is None else f'{m["macro_ovr_auc"]-off["macro_ovr_auc"]:+.8f}'
        loss=row['losses'];print(f'{row["epoch"]:5} {m["macro_ovr_auc"]:.8f} {v:>12} {d:>12} {loss["ce"]:12.6f}'
            f' {c.cell(task)["embedding_weight"]*loss["embedding"]:13.6f} {loss["encoder_reconstruction"]:13.6f}')
    print('Loss values are not gradient norms. Saved metadata only; no inference or changes.')
