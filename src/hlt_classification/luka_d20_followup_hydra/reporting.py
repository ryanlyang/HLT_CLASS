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


def results(spec):
    c.validate(spec,'SPEC');models={};histories={};missing=[];old={}
    for seed in c.SEEDS:
        task=parents.parent_task(seed,'OFF')
        old[task]=[r['row'] for r in parents.history(spec,task)]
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
                final_measurements=None,historical_anchor_comparison_percent=None)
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
        partner_complete=len(baseline)==c.EPOCHS and (partner in old or models.get(partner,{}).get('scientific_complete',False))
        for name,row in model['readouts'].items():
            off=select(baseline,name)
            if off is None:row['comparison_status']='no_matching_control_readout';continue
            if model['scientific_complete'] and partner_complete:
                row['delta_to_encoder_off']=row['metrics']['macro_ovr_auc']-off['readouts'][name]['macro_ovr_auc']
                row['comparison_status']='both_complete'
                effects.setdefault(c.cell(task)['block'],{}).setdefault(name,{})[str(c.cell(task)['seed'])]=row['delta_to_encoder_off']
            n=min(len(histories[task]),len(baseline))
            shared=select(histories[task][:n],name);shared_off=select(baseline[:n],name)
            if shared is not None and shared_off is not None:
                row['shared_prefix_comparison']=dict(through_epoch=n,provisional=n<c.EPOCHS,
                    selected_epoch=shared['epoch'],control_epoch=shared_off['epoch'],
                    auc_delta=shared['readouts'][name]['macro_ovr_auc']-shared_off['readouts'][name]['macro_ovr_auc'])
            common=select(baseline,name,common=True)
            if row['common_window'] is not None and common is not None:
                row['common_window']['control_epoch']=common['epoch']
                row['common_window']['auc_delta']=row['common_window']['metrics']['macro_ovr_auc']-common['readouts'][name]['macro_ovr_auc']
    summaries={block:{name:dict(by_seed=v,mean=statistics.mean(v.values()),minimum=min(v.values()),
        sample_sd=statistics.stdev(v.values()) if len(v)>1 else None,independent_initializations=len(v))
        for name,v in streams.items()} for block,streams in effects.items()}
    mixtures=mix_results(spec)
    return c.artifact('RESULTS',parents=dict(spec=spec['content_hash']),models=models,missing=missing,
        all_epochs=histories,paired_effects=summaries,mixing=mixtures,scientific_fits=26,evaluation_jobs=2,
        primary='RAW',comparison_window=list(range(10,21)),delayed_epoch9_eligible=False,
        scientific_quality_gates=False,interim=bool(missing or mixtures['missing']))


def table(spec,readout='RAW',*,rejections=False,common=False):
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
                print(f'  R50 {label:8} {text(p["rejection_at_50pct"],".2f"):>10} passing={p["background_passing"]}'
                      f' historical_recovery%={text(rec,".2f")}')
            if not common and row['final_measurements'] is not None:
                print('  R30 at this AUC-selected checkpoint:',{k:v['rejection'] for k,v in row['final_measurements']['R30'].items()})
    print('OFF deltas require both full fits. Historical delayed-EMA anchors are unavailable.')
    print('Missing complete fits:',', '.join(value['missing']) or 'none')
    print('Missing mixing evaluations:',', '.join(value['mixing']['missing']) or 'none')
    print('Saved metadata only; no inference or changes.')
    return value


def curves(spec,task,readout='RAW'):
    if readout not in c.READOUTS:raise ValueError('Unknown readout')
    c.cell(task);partner=control(task)
    reference=rows(spec,partner) if partner in c.FITS else parents.history(spec,partner) if partner else []
    baseline={r['row']['epoch']:r['row'] for r in reference}
    print(f'{task}; readout={readout}; control={partner}; same 150k validation jets.')
    print('Epoch       AUC       OFF AUC    delta_OFF     train_CE  weighted_emb  encoder_reco   alpha_mean')
    for r in rows(spec,task):
        row=r['row'];m=row['readouts'].get(readout)
        if m is None:continue
        off=baseline.get(row['epoch'],{}).get('readouts',{}).get(readout)
        v='-' if off is None else f'{off["macro_ovr_auc"]:.8f}'
        d='-' if off is None else f'{m["macro_ovr_auc"]-off["macro_ovr_auc"]:+.8f}'
        loss=row['losses'];coef=row['encoder_statistics']['effective_coefficient']['mean']
        print(f'{row["epoch"]:5} {m["macro_ovr_auc"]:.8f} {v:>12} {d:>12} {loss["ce"]:12.6f}'
              f' {5*loss["embedding"]:13.6f} {loss["encoder_reconstruction"]:13.6f} {coef:12.6f}')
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
