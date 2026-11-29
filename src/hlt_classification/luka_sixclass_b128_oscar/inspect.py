"""Metadata-only comparisons against frozen B256 results and recovery anchors."""
from pathlib import Path
from hlt_classification.data.cache_contracts import load_json
from hlt_classification.cms_proxy_ladder.contracts import validate_file_ref
from . import contracts as c,campaign,reuse,artifacts,training,reporting


def references(spec):
    memo={}
    return {name:reuse.result(spec,stage,memo) for name,stage in
            [('M0HLT','M0HLT'),('OFFLINE','OFFLINE'),('DE000 B256','DE000')]}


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
    if (metric['populations']['in_range']['summary']!=selected['validation']
            or metric['populations']['full_validation']['summary']!=selected['full_validation']):
        raise ValueError('Selected population metrics differ')
    return dict(receipt=r,report=report,metrics=metric)


def fmt(value,digits=2):
    return '-' if value is None else f'{value:,.{digits}f}'


def progress(spec):
    campaign.check(spec,live=False);ref=references(spec)
    deps={t:dict(receipt=dict(content_hash=spec['reuse']['models'][t]['receipt_sha256'])) for t in c.TEACHERS['DE000']}
    parents=artifacts.fit_parents(spec,'DE000',deps)
    rows,_=artifacts.history(spec,'DE000',parents,states=False)
    old=ref['DE000 B256']['report']['validation_history']
    print('Same-epoch B256 versus B128 DE000; same frozen M0HLT/OFFLINE anchors.')
    for name,key,title in [('in_range','validation','IN RANGE: 200 <= pT < 2600 GeV'),
                           ('full_validation','full_validation','FULL VALIDATION: no pT cut')]:
        lo=ref['M0HLT']['metrics']['populations'][name]['summary']['macro_ovr_auc']
        hi=ref['OFFLINE']['metrics']['populations'][name]['summary']['macro_ovr_auc']
        print('\n'+title)
        print(f'{"Epoch":>5} {"B256 AUC":>12} {"Rec.%":>9} {"B128 AUC":>12} {"Rec.%":>9} {"Delta AUC":>12}')
        for i,a in enumerate(old):
            av=a[key]['macro_ovr_auc'];bv=rows[i][key]['macro_ovr_auc'] if i<len(rows) else None
            print(f'{i+1:5d} {av:12.8f} {fmt(reporting.recovery(av,lo,hi)):>9} '
                  f'{fmt(bv,8):>12} {fmt(reporting.recovery(bv,lo,hi)):>9} {fmt(None if bv is None else bv-av,8):>12}')
    print('\nFULL VALIDATION: Hbb versus QCD, same selected anchors')
    def anchor(stage):
        report=ref[stage]['report'];return report['validation_history'][report['selected_pass']-1]['full_hbb']['auc']
    lo,hi=anchor('M0HLT'),anchor('OFFLINE')
    print(f'{"Epoch":>5} {"B256 Hbb AUC":>13} {"Rec.%":>9} {"B128 Hbb AUC":>13} {"Rec.%":>9}')
    for i,a in enumerate(old):
        av=a['full_hbb']['auc'];bv=rows[i]['full_hbb']['auc'] if i<len(rows) else None
        print(f'{i+1:5d} {av:13.8f} {fmt(reporting.recovery(av,lo,hi)):>9} '
              f'{fmt(bv,8):>13} {fmt(reporting.recovery(bv,lo,hi)):>9}')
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
    if new is not None:rows['DE000 B128']=new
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
        models=out,checkpoint_reselection=False,payloads_reverified=False,anchors='frozen_wide_B256_M0HLT_OFFLINE')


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
            print(f'{"Class":<8}'+''.join(f'{name:>13}' for name in rows)+f'{"B256 rec.%":>12} {"B128 rec.%":>12}')
            for cls in c.CLASS_NAMES[1:]:
                cells=[]
                for r in rows.values():
                    v=r['metrics'][pop][eff][cls]
                    cells.append('censored' if v['status']=='censored' else fmt(v.get('rejection'),1))
                a=rows['DE000 B256']['recovery'][pop][eff][cls]
                b=rows['DE000 B128']['recovery'][pop][eff][cls] if 'DE000 B128' in rows else None
                print(f'{cls:<8}'+''.join(f'{v:>13}' for v in cells)+f'{fmt(a):>12} {fmt(b):>12}')
    if 'DE000 B128' not in rows:print('\nNew DE000 not published; use progress for committed epochs.')
    print('\nRecovery = 100*(model-M0HLT)/(OFFLINE-M0HLT), with the same frozen anchors.')
    print('Censored = zero QCD passing; a dash also covers unavailable/nonpositive anchor gaps.')
    disclosure()


def disclosure():
    print('Metadata/report hashes and saved bindings checked; binaries/full lineage/scheduler not reverified.')
    print('No inference, final-test access, file changes or job submission.')
