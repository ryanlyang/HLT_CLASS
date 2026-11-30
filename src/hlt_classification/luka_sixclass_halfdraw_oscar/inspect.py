"""Metadata-only full/half-draw comparisons with unchanged recovery anchors."""
from pathlib import Path
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.cms_proxy_ladder.contracts import validate_file_ref
from . import contracts as c,campaign,reuse,artifacts,training,reporting


def references(spec):
    memo={}
    rows={name:reuse.result(spec,stage,memo) for name,stage in
            [('M0HLT','M0HLT'),('OFFLINE','OFFLINE'),('DE000 B256','DE000')]}
    rows['B128 full']=reuse.full_draw_result(spec)
    return rows


def new_metadata(spec):
    path=Path(spec['root'])/'train_DE000/result.json'
    if not path.exists():return None
    r=load_json(path);c.validate(r,'RESULT')
    deps={t:dict(receipt=dict(content_hash=spec['reuse']['models'][t]['receipt_sha256'])) for t in c.TEACHERS['DE000']}
    parents=artifacts.fit_parents(spec,'DE000',deps)
    if (r['stage']!='DE000' or r['parents'].get('spec')!=spec['content_hash'] or r['fit_parents']!=parents
            or not any(j['job']==r['job_id'] and j['task']=='train_DE000' for j in campaign.accepted_jobs(spec))):
        raise ValueError('New result teacher/job/spec binding differs')
    report=load_json(validate_file_ref(r['files']['report']))
    training.validate_report(report,'DE000',parents,c.COUNTS['validation'])
    rows,_=artifacts.history(spec,'DE000',parents,states=False)
    if (rows!=report['validation_history'] or r['selected_epoch']!=report['selected_pass']
            or r['parents']['report']!=report['content_hash']):
        raise ValueError('Selected report/history binding differs')
    metric=load_json(validate_file_ref(r['files']['metrics']))
    c.validate(metric,'METRICS',dict(report=report['content_hash']))
    selected=rows[report['selected_pass']-1]
    if (metric.get('readout')!='normal' or metric['populations']['in_range']['summary']!=selected['validation']
            or metric['populations']['full_validation']['summary']!=selected['full_validation']):
        raise ValueError('Selected population metrics differ')
    ema=load_json(validate_file_ref(r['files']['ema_metrics']))
    c.validate(ema,'METRICS',dict(report=report['content_hash']))
    selected_ema=rows[report['ema_selected_pass']-1]['ema']
    if (r['ema_selected_epoch']!=report['ema_selected_pass'] or ema.get('readout')!='ema'
            or ema['populations']['in_range']['summary']!=selected_ema['validation']
            or ema['populations']['full_validation']['summary']!=selected_ema['full_validation']):
        raise ValueError('Selected EMA population metrics differ')
    return dict(receipt=r,report=report,metrics=metric,ema_metrics=ema)


def fmt(value,digits=2):
    return '-' if value is None else f'{value:,.{digits}f}'


def progress(spec):
    campaign.check(spec,live=False);ref=references(spec)
    deps={t:dict(receipt=dict(content_hash=spec['reuse']['models'][t]['receipt_sha256'])) for t in c.TEACHERS['DE000']}
    parents=artifacts.fit_parents(spec,'DE000',deps)
    rows,_=artifacts.history(spec,'DE000',parents,states=False)
    old=ref['DE000 B256']['report']['validation_history']
    print('B256 full draws versus B256 half draws; same frozen M0HLT/OFFLINE anchors.')
    print(f'All {c.ELIGIBLE:,} eligible jets retained. Draws/epoch: {c.REFERENCE_DRAWS:,} full; {c.DRAWS:,} half.')
    print('Same numbered epochs below; different cumulative exposure. LR/ramp use shortened epochs.')
    for name,key,title in [('in_range','validation','IN RANGE: 200 <= pT < 2600 GeV'),
                           ('full_validation','full_validation','FULL VALIDATION: no pT cut')]:
        lo=ref['M0HLT']['metrics']['populations'][name]['summary']['macro_ovr_auc']
        hi=ref['OFFLINE']['metrics']['populations'][name]['summary']['macro_ovr_auc']
        print('\n'+title)
        print(f'{"Epoch":>5} {"Full AUC":>12} {"Rec.%":>9} {"Half AUC":>12} {"Rec.%":>9} {"Delta AUC":>12}')
        for i,a in enumerate(old):
            av=a[key]['macro_ovr_auc'];bv=rows[i][key]['macro_ovr_auc'] if i<len(rows) else None
            print(f'{i+1:5d} {av:12.8f} {fmt(reporting.recovery(av,lo,hi)):>9} '
                  f'{fmt(bv,8):>12} {fmt(reporting.recovery(bv,lo,hi)):>9} {fmt(None if bv is None else bv-av,8):>12}')
        print(f'\n{"Epoch":>5} {"Half normal":>12} {"Half EMA":>12} {"EMA rec.%*":>12}')
        for r in rows:
            normal=r[key]['macro_ovr_auc'];ema=r['ema'][key]['macro_ovr_auc']
            print(f'{r["pass_number"]:5d} {normal:12.8f} {ema:12.8f} {fmt(reporting.recovery(ema,lo,hi)):>12}')
    print('\nFULL VALIDATION: Hbb versus QCD, same selected anchors')
    def anchor(stage):
        report=ref[stage]['report'];return report['validation_history'][report['selected_pass']-1]['full_hbb']['auc']
    lo,hi=anchor('M0HLT'),anchor('OFFLINE')
    print(f'{"Epoch":>5} {"Full Hbb AUC":>13} {"Rec.%":>9} {"Half Hbb AUC":>13} {"Rec.%":>9}')
    for i,a in enumerate(old):
        av=a['full_hbb']['auc'];bv=rows[i]['full_hbb']['auc'] if i<len(rows) else None
        print(f'{i+1:5d} {av:13.8f} {fmt(reporting.recovery(av,lo,hi)):>9} '
              f'{fmt(bv,8):>13} {fmt(reporting.recovery(bv,lo,hi)):>9}')
    print(f'\n{"Epoch":>5} {"Half normal Hbb":>15} {"Half EMA Hbb":>15} {"EMA rec.%*":>12}')
    for r in rows:
        av=r['full_hbb']['auc'];bv=r['ema']['full_hbb']['auc']
        print(f'{r["pass_number"]:5d} {av:15.8f} {bv:15.8f} {fmt(reporting.recovery(bv,lo,hi)):>12}')
    print('\nMATCHED CUMULATIVE DRAWS -- diagnostic only; LR/ramp schedules differ')
    print(f'{"Full ep":>7} {"Half ep":>7} {"Draws":>12} {"Full in AUC":>12} {"Half in AUC":>12} {"Full all AUC":>12} {"Half all AUC":>12}')
    for j in range(1,min(c.EPOCHS,len(rows)//2)+1):
        a,b=old[j-1],rows[2*j-1]
        print(f'{j:7d} {2*j:7d} {j*c.REFERENCE_DRAWS:12,d} {a["validation"]["macro_ovr_auc"]:12.8f} '
              f'{b["validation"]["macro_ovr_auc"]:12.8f} {a["full_validation"]["macro_ovr_auc"]:12.8f} '
              f'{b["full_validation"]["macro_ovr_auc"]:12.8f}')
    print(f'\n{len(rows)}/20 new epochs committed; running values are provisional until publication.')
    jobs=campaign.accepted_jobs(spec)
    for j in reversed(jobs):
        log=Path(spec['root'])/f'train_DE000-{j["job"]}.out'
        if log.exists():
            lines=[x for x in log.read_text(errors='replace').splitlines() if x.startswith('BALANCED progress ')]
            if lines:print('Latest saved marker:',lines[-1]);break
    disclosure()


def results(spec):
    campaign.check(spec,live=False);rows=references(spec)
    new=new_metadata(spec)
    if new is not None:
        rows['B256 half']=new
        # Display record only; the original authenticated training report is never changed.
        rows['Half EMA']=dict(report=dict(selected_pass=new['report']['ema_selected_pass']),metrics=new['ema_metrics'])
    out={}
    for name,r in rows.items():
        recovered={}
        for pop,value in r['metrics']['populations'].items():
            lo=rows['M0HLT']['metrics']['populations'][pop];hi=rows['OFFLINE']['metrics']['populations'][pop]
            recovered[pop]={k:reporting.recovery(value['summary'].get(k),lo['summary'].get(k),hi['summary'].get(k))
                            for k in ('accuracy','macro_ovr_auc')}
            for eff in ('R50','R30'):
                recovered[pop][eff]={cls:reporting.recovery(value[eff][cls].get('rejection'),
                    lo[eff][cls].get('rejection'),hi[eff][cls].get('rejection')) for cls in c.CLASS_NAMES[1:]}
        out[name]=dict(epoch=r['report']['selected_pass'],metrics=r['metrics']['populations'],recovery=recovered)
    return c.artifact('RESULTS',parents=dict(spec=spec['content_hash'],reuse=spec['reuse']['content_hash']),
        models=out,checkpoint_reselection=False,payloads_reverified=False,anchors='frozen_wide_B256_M0HLT_OFFLINE',
        eligible_jets=c.ELIGIBLE,full_draws_per_epoch=c.REFERENCE_DRAWS,half_draws_per_epoch=c.DRAWS,
        schedule_units='shortened_epochs_not_matched_processed_jets',ema_policy=c.ema_policy(),matched_ema_anchors=False,
        training_batch_size=c.BATCH,primary_comparison='DE000 B256')


def print_results(value):
    rows=value['models']
    for pop,title in [('in_range','200 <= pT < 2600 GeV'),('full_validation','FULL VALIDATION'),('outside_range','OUTSIDE RANGE ONLY')]:
        count=rows['M0HLT']['metrics'][pop]['summary']['rows']
        print(f'\n{title}: {count:,} jets; same in-range-selected checkpoints.')
        print(f'{"Model":<12} {"Epoch":>5} {"Accuracy":>10} {"Acc rec.%":>10} {"Macro AUC":>12} {"AUC rec.%":>10}')
        for name,r in rows.items():
            v=r['metrics'][pop]['summary'];rec=r['recovery'][pop]
            print(f'{name:<12} {r["epoch"]:5d} {v["accuracy"]:10.6f} {fmt(rec["accuracy"]):>10} '
                  f'{v["macro_ovr_auc"]:12.8f} {fmt(rec["macro_ovr_auc"]):>10}')
        for eff in ('R50','R30'):
            print('\nQCD '+eff)
            print(f'{"Class":<8}'+''.join(f'{name:>13}' for name in rows)+f'{"B256 rec.%":>12} {"Half rec.%":>12} {"EMA rec.%*":>12}')
            for cls in c.CLASS_NAMES[1:]:
                cells=[]
                for r in rows.values():
                    v=r['metrics'][pop][eff][cls]
                    cells.append('censored' if v['status']=='censored' else fmt(v.get('rejection'),1))
                a=rows['DE000 B256']['recovery'][pop][eff][cls]
                b=rows['B256 half']['recovery'][pop][eff][cls] if 'B256 half' in rows else None
                e=rows['Half EMA']['recovery'][pop][eff][cls] if 'Half EMA' in rows else None
                print(f'{cls:<8}'+''.join(f'{v:>13}' for v in cells)+f'{fmt(a):>12} {fmt(b):>12} {fmt(e):>12}')
    if 'B256 half' not in rows:print('\nNew DE000 not published; use progress for committed epochs.')
    print(f'Full/half draws per epoch: {value["full_draws_per_epoch"]:,}/{value["half_draws_per_epoch"]:,}; both 20 epochs.')
    print('\nRecovery = 100*(model-M0HLT)/(OFFLINE-M0HLT), with the same frozen anchors.')
    print('Censored = zero QCD passing; a dash also covers unavailable/nonpositive anchor gaps.')
    disclosure()


def disclosure():
    print('* EMA recovery uses historical non-EMA anchors; EMA-matched anchor recovery is unavailable.')
    print('Normal and EMA independently select their best in-range macro-AUC epoch.')
    print('Metadata/report hashes and saved bindings checked; binaries/full lineage/scheduler not reverified.')
    print('No inference, final-test access, file changes or job submission.')
