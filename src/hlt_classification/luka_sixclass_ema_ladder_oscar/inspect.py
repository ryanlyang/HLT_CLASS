"""Read saved raw/EMA metrics and matched recoveries without inference or jobs."""
from pathlib import Path
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.cms_proxy_ladder.contracts import validate_file_ref
from . import contracts as c,campaign,artifacts,training,reporting


def completed_metadata(spec,stage,memo):
    if stage in memo:return memo[stage]
    receipt=load_json(Path(spec['root'])/('train_'+stage)/'result.json');c.validate(receipt,'RESULT')
    if (receipt['stage']!=stage or receipt['parents']['spec']!=spec['content_hash']
            or not any(j['job']==receipt['job_id'] and j['task']=='train_'+stage for j in campaign.accepted_jobs(spec))):
        raise ValueError('Result job/spec binding differs')
    deps={t:completed_metadata(spec,t,memo) for t in c.TEACHERS[stage]}
    parents=artifacts.fit_parents(spec,stage,deps)
    if receipt['fit_parents']!=parents:raise ValueError('Teacher lineage differs')
    report=load_json(validate_file_ref(receipt['files']['report']))
    training.validate_report(report,stage,parents,c.COUNTS['validation'])
    if (receipt['parents']['report']!=report['content_hash'] or receipt['selected_epoch']!=report['selected_epoch']
            or receipt['ema_selected_epoch']!=report['ema_selected_epoch']):raise ValueError('Selection binding differs')
    rows,_=artifacts.history(spec,stage,parents,states=False)
    if rows!=report['validation_history']:raise ValueError('Published history differs')
    metrics={}
    for readout,key,selected in [('normal','metrics','selected_pass'),('ema','ema_metrics','ema_selected_pass')]:
        m=load_json(validate_file_ref(receipt['files'][key]))
        c.validate(m,'METRICS',dict(report=report['content_hash']))
        row=rows[report[selected]-1]
        if readout=='ema':row=row['ema']
        if (m['readout']!=readout or m['populations']['in_range']['summary']!=row['validation']
                or m['populations']['full_validation']['summary']!=row['full_validation']):
            raise ValueError('Raw/EMA metric binding differs')
        metrics[readout]=m['populations']
    memo[stage]=dict(receipt=receipt,report=report,metrics=metrics)
    return memo[stage]


def results(spec):
    campaign.check(spec,live=False);memo={}
    rows={s:completed_metadata(spec,s,memo) for s in c.STAGES
          if (Path(spec['root'])/('train_'+s)/'result.json').exists()}
    if not rows:raise ValueError('No completed result; use progress')
    readouts={}
    for readout in ('normal','ema'):
        models={}
        for stage,row in rows.items():
            populations=row['metrics'][readout];rec={}
            for name,pop in populations.items():
                if not {'M0HLT','OFFLINE'}<=set(rows):rec[name]=None;continue
                low,high=(rows[s]['metrics'][readout][name] for s in ('M0HLT','OFFLINE'))
                rec[name]={k:reporting.recovery(pop['summary'].get(k),low['summary'].get(k),high['summary'].get(k))
                           for k in ('accuracy','macro_ovr_auc')}
                for efficiency in ('R50','R30'):
                    rec[name][efficiency]={cls:reporting.recovery(pop[efficiency][cls].get('rejection'),
                        low[efficiency][cls].get('rejection'),high[efficiency][cls].get('rejection'))
                        for cls in c.CLASS_NAMES[1:]}
            epoch=row['report']['selected_epoch' if readout=='normal' else 'ema_selected_epoch']
            models[stage]=dict(selected_epoch=epoch,metrics=populations,recovery_percent=rec)
        readouts[readout]=models
    return c.artifact('RESULTS',parents=dict(spec=spec['content_hash']),readouts=readouts,
        matched_ema_anchors=True,checkpoint_reselection=False,payloads_reverified=False,
        unpublished_stages=[s for s in c.STAGES if s not in rows])


def fmt(v,d=2):return 'n/a' if v is None else f'{v:,.{d}f}'


def print_results(result):
    for readout,models in result['readouts'].items():
        order=[s for s in ('M0HLT','OFFLINE','CONCAT','UE100','DE050','DE000') if s in models]
        print('\n'+('RAW' if readout=='normal' else 'EMA')+' - matched '+readout+' M0HLT/OFFLINE anchors')
        for pop,title in [('in_range','200 <= pT < 2600 GeV'),('full_validation','FULL VALIDATION'),('outside_range','OUTSIDE RANGE ONLY')]:
            count=models[order[0]]['metrics'][pop]['summary']['rows']
            print(f'\n{title}: {count:,} jets; same in-range-selected checkpoints.')
            print(f'{"Model":<9} {"Epoch":>5} {"Accuracy":>11} {"Acc rec.%":>10} {"Macro AUC":>12} {"AUC rec.%":>10}')
            for stage in order:
                r=models[stage];v=r['metrics'][pop]['summary'];rec=r['recovery_percent'][pop] or {}
                print(f'{stage:<9} {r["selected_epoch"]:5.1f} {v["accuracy"]:11.6f} {fmt(rec.get("accuracy")):>10} {v["macro_ovr_auc"]:12.8f} {fmt(rec.get("macro_ovr_auc")):>10}')
            for efficiency in ('R50','R30'):
                print('\nQCD '+efficiency)
                print(f'{"Class":<8} {"Model":<9} {"Rejection":>12} {"Recovery %":>12} {"QCD passing":>12} {"Total QCD":>12}')
                for cls in c.CLASS_NAMES[1:]:
                    for stage in order:
                        row=models[stage]['metrics'][pop][efficiency][cls]
                        rec=(models[stage]['recovery_percent'][pop] or {}).get(efficiency,{})
                        value='censored' if row['status']=='censored' else fmt(row.get('rejection'),1)
                        print(f'{cls:<8} {stage:<9} {value:>12} {fmt(rec.get(cls)):>12} {row.get("background_passing",0):12,d} {row["background_count"]:12,d}')
    print('\nRecovery = 100*(model-M0HLT)/(OFFLINE-M0HLT), with matching readout and population.')
    print('M0HLT and DE000 are HLT-only; OFFLINE, CONCAT, UE100 and DE050 use privileged inputs.')
    print('Censored = zero QCD passing; n/a also includes missing or nonpositive anchor gaps.')
    print('Metadata/report hashes and saved bindings checked; binaries/full lineage/scheduler not reverified.')
    print('No inference, final-test access, file changes or job submission.')


def progress(spec,stage):
    campaign.check(spec,live=False);c.main_policy(stage);memo={}
    deps={t:completed_metadata(spec,t,memo) for t in c.TEACHERS[stage]}
    parents=artifacts.fit_parents(spec,stage,deps)
    rows,_=artifacts.history(spec,stage,parents,states=False)
    anchors={s:completed_metadata(spec,s,memo) for s in ('M0HLT','OFFLINE')
             if (Path(spec['root'])/('train_'+s)/'result.json').exists()}
    for readout in ('normal','ema'):
        print('\n'+stage+' '+readout.upper()+' - same validation membership; matching readout anchors')
        print(f'{"Epoch":>5} {"In AUC":>12} {"Rec.%":>9} {"Full AUC":>12} {"Rec.%":>9} {"Full Hbb AUC":>13} {"Unique TRAIN":>13}')
        for epoch,raw in enumerate(rows,1):
            row=raw if readout=='normal' else raw['ema'];values=[]
            for name,key in [('in_range','validation'),('full_validation','full_validation')]:
                auc=row[key]['macro_ovr_auc'];rec=None
                if len(anchors)==2:
                    lo,hi=(anchors[s]['metrics'][readout][name]['summary']['macro_ovr_auc'] for s in ('M0HLT','OFFLINE'))
                    rec=reporting.recovery(auc,lo,hi)
                values.append(f'{auc:12.8f} {fmt(rec):>9}')
            print(f"{raw['cursor']['epoch_fraction']:5.1f} "+ ' '.join(values)+f' {row["full_hbb"]["auc"]:13.8f} {raw["sampling"]["unique_jets"]:13,d}')
    print(f'{len(rows)}/{c.CHECKS} validation checks committed ({len(rows)/2:g}/{c.EPOCHS} full epochs); running results remain provisional until publication.')
    records=[j for j in campaign.accepted_jobs(spec) if j['task']=='train_'+stage]
    for record in reversed(records):
        path=Path(spec['root'])/f'train_{stage}-{record["job"]}.out'
        if path.exists():
            markers=[line for line in path.read_text(errors='replace').splitlines() if line.startswith('EMA_LADDER progress ')]
            if markers:print('Latest saved marker:',markers[-1])
            break
    print('Metadata/epoch bindings checked; payloads and live scheduler not reverified. No inference or job changes.')
