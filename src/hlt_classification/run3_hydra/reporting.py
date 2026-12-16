"""Post-fit validation audit, controls, scout shortlist and paired uncertainty."""
import csv
import io
import math
import numpy as np

from . import metrics, contracts as c, placement
from .registry import FITS

CONTROLS = {'C01','C02','C03'}
PAIRS = {'M01':('T02_W10','R14'),'M06':('T06_W10','R16'),'M13':('Q07_W10','R14')}
HIGH = {'M03':('M01','R06'),'M08':('M06','R04'),'M15':('M13','R06')}
H = 'M0HLT'
O = 'OFFLINE'
B = 'R00'
FILES = {'shortlist.json','results.json','results.md','fits.csv','rejection.csv','comparisons.csv',
         'epochs.csv','uncertainty.csv','gradients.csv','interactions.csv'}


def shortlist(rows):
    students = [k for k,s in FITS.items() if s.student]
    order = sorted(students,key=lambda k:(-rows[k]['macro_ovr_auc'],rows[k]['cross_entropy'],k))
    ranked = [k for k in order if k not in CONTROLS]
    primary = ranked[0]
    def heavy(k):
        score = 0.
        for name in ('X_bb','X_cc'):
            x,b = (rows[i]['R50'][name]['rejection'] for i in (k,B))
            if x is None or b is None:
                return None
            score += .5*math.log(x/b)
        return score
    eligible = [k for k in ranked[1:] if heavy(k) is not None]
    second = max(eligible,key=heavy) if eligible else None
    joint = {primary,B,order[0]}
    if second:
        joint.add(second)
    parents = dict(R14=['R12','R13','C02'],R17=['R16'],R19=['R18'],R02=['R01'],R03=['R01'],
                   R05=['R04'],R07=['R06'],R08=['R06','C03'],R11=['R12'],R15=['R14','R10'],
                   **PAIRS,**HIGH)
    while True:
        before = set(joint)
        for key in before:
            stem = key.split('_')[0]
            joint.update(parents.get(stem,()))
            if stem in ('R06','R07','R08'):
                joint.add(stem)
            if stem in ('T02','T06','Q07'):
                joint.add('B04')
            if stem.startswith('R') and 9<=int(stem[1:])<=19:
                joint.add('C01')
        if before==joint:
            break
    return ranked,dict(primary=primary,heavy_flavor=second,control_first=order[0] in CONTROLS,
                       confirmation=sorted(joint),future_seeds=[12346,12347],repeat_fits=2*len(joint))


def contrasts(values):
    """Valid for scalar and vector-valued dictionaries. Undefined contrasts are NaN internally."""
    out = {}
    for key,(a,b) in PAIRS.items():
        if key in values:
            out[key+'-'+a] = values[key]-values[a]
            out[key+'-'+b] = values[key]-values[b]
            out[key+'_interaction'] = values[key]-values[a]-values[b]+values[B]
        if a in values:
            out[a+'-B04'] = values[a]-values['B04']
    for key,(low,_) in HIGH.items():
        if key in values:
            out[key+'-'+low] = values[key]-values[low]
    return out


def interactions(all_metrics):
    result = {}
    for m in all_metrics[B]:
        if m!='macro_ovr_auc' and not m.startswith('R50/'):
            continue
        values = {k:np.nan if v[m] is None else np.log(v[m]) if m.startswith('R50/') else v[m]
                  for k,v in all_metrics.items()}
        for key,x in contrasts(values).items():
            result[key+'/'+('log_' if m.startswith('R50/') else '')+m] = x
    return result


def report(run,replicates=2000):
    c.require(run.scope=='technical' or replicates==2000,'Unexpected bootstrap budget')
    verified = {}
    fits,rows,observed = {},{},{}
    for key,spec in FITS.items():
        obj = run.verify(key,verified)
        d = obj['selected']['data']
        rows[key] = d['validation']
        observed[key] = metrics.measures(rows[key])
        fits[key] = dict(role=spec.role,gpu=placement.family(key),epoch=d['epoch'],
                         metrics=rows[key],receipt=obj['fit']['content_hash'])
    ranked,short = shortlist(rows)
    for k,v in observed.items():
        fits[k]['comparison'] = {m:metrics.compare(x,observed[H][m],observed[O][m],observed[B][m])
                                  for m,x in v.items()}
    keys = [H,O,*short['confirmation']]
    logits = {k:c.load(run.folder(k),verified[k]['selected']['data']['predictions'],'validation.npz')['logits']
              for k in keys}
    sample = dict(metrics.bootstrap(run.pop.indices['validation'].labels,logits,replicates))
    intervals = {}
    for k in short['confirmation']:
        intervals[k] = {m:metrics.uncertainty(x,sample[H][m],sample[O][m],sample[B][m],fits[k]['comparison'][m])
                        for m,x in sample[k].items()}
    pairs = {k:float(v) if np.isfinite(v) else None for k,v in interactions(observed).items()}
    return dict(fits=fits,ranked=ranked,shortlist=short,interactions=pairs,replicates=replicates,
                uncertainty=intervals,interaction_intervals={k:metrics.interval(v)
                    for k,v in interactions(sample).items()},quantiles=[.16,.84],stratified=True,
                caveat='One development seed. Conditional finite-sample intervals. Event independence unverified. '
                       'GPU families differ across some comparisons. Small differences may depend on hardware.')


def publish(run):
    data = report(run)
    parents = {k:r['receipt'] for k,r in data['fits'].items()}
    report_doc = c.record('REPORT',run.scope,run.source,parents,**data)
    folder = run.root/'report'/report_doc['content_hash']
    c.publish(folder/'shortlist.json',data['shortlist'])
    def table(name,items):
        stream = io.StringIO()
        writer = csv.DictWriter(stream,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
        c.write(folder/name,lambda f:f.write(stream.getvalue().encode()))
    flat,rejection,comp,unc = [],[],[],[]
    epochs,gradients = [],[]
    for k,row in data['fits'].items():
        binding = c.read(run.folder(k)/'parents.json','PARENTS',run.scope,run.source)
        chain = run.journal(k,dict(binding=binding['content_hash'])).scan(
            run.pop.indices['train'],getattr(run,'_samples',None))
        c.require(len(chain)==run.cfg['epochs'],'Incomplete history')
        for item in chain:
            d = item['data']
            v,diag = d['validation'],d['diagnostics']
            terms = diag['means']
            def contribution(prefix):
                return sum(x for name,x in terms.items() if name.startswith('weighted_'+prefix))
            epochs.append(dict(fit=k,epoch=d['epoch'],best=d['best'],selected=d['epoch']==row['epoch'],
                auc=v['macro_ovr_auc'],accuracy=v['accuracy'],ce=v['cross_entropy'],loss=terms['total'],
                truth=contribution('ce'),kd=contribution('kd'),embedding=contribution('embedding_'),
                contrastive=contribution('contrastive'),extra=contribution('extra_'),pairs=contribution('pairs'),
                draws=diag['draws'],train_seconds=diag['train_seconds'],validation_seconds=diag['validation_seconds']))
            for term,slices in diag['probes'].items():
                for part,stats in slices.items():
                    gradients.append(dict(fit=k,epoch=d['epoch'],term=term,part=part,**stats))
        m = row['metrics']
        flat.append(dict(fit=k,role=row['role'],gpu=row['gpu'],epoch=row['epoch'],auc=m['macro_ovr_auc'],
                         accuracy=m['accuracy'],ce=m['cross_entropy'],brier=m['brier'],ece=m['ece15']))
        for field,values in row['comparison'].items():
            comp.append(dict(fit=k,metric=field,**values))
            if field.startswith(('R50/','R30/')):
                level,signal = field.split('/')
                raw = m[level][signal]
                rejection.append(dict(fit=k,level=level,signal=signal,**raw,
                                      realized_efficiency=raw['signal_passing']/raw['signal_count'],
                                      recovery=values['recovery'],reason=values['reason']))
        for metric,info in data['uncertainty'].get(k,{}).items():
            for name,v in info.items():
                if isinstance(v,dict):
                    low,high = v['bounds'] or (None,None)
                    unc.append(dict(fit=k,metric=metric,quantity=name,low=low,high=high,valid=v['valid'],
                                    reason=v.get('reason'),censored=info['censored_fraction'],
                                    nonpositive_gap=info['nonpositive_fraction']))
    interactions_csv = []
    for term,value in data['interactions'].items():
        ci = data['interaction_intervals'].get(term)
        low,high = (ci['bounds'] if ci else None) or (None,None)
        interactions_csv.append(dict(term=term,value=value,low=low,high=high,valid=ci['valid'] if ci else None))
    for name,items in [('fits',flat),('epochs',epochs),('rejection',rejection),('comparisons',comp),
                       ('uncertainty',unc),('interactions',interactions_csv)]:
        table(name+'.csv',items)
    if gradients:
        table('gradients.csv',gradients)
    else:
        c.require(run.scope=='technical','Missing student gradient probes')
        c.write(folder/'gradients.csv',lambda f:f.write(b'fit,epoch,term,part,norm,ratio,cosine\n'))
    lines = ['# Scouting development validation','',data['caveat'],'',
             'Primary candidate '+data['shortlist']['primary'],
             'Heavy-flavor candidate '+str(data['shortlist']['heavy_flavor'] or 'unavailable')]
    if data['shortlist']['control_first']:
        lines.append('A control placed first overall. Interpret the proposed transfer with caution.')
    lines.extend(['','## Fixed-checkpoint flavor results','',
                  'Rejection is measured against QCD. Ratios use the fresh M0HLT and OFFLINE anchors.',
                  'Intervals show the paired 16th and 84th percentiles for recovery.',
                  'A dash indicates an unresolved interval. See uncertainty.csv for support and reasons.'])
    ids = dict.fromkeys([B,data['shortlist']['primary'],data['shortlist']['heavy_flavor']])
    def score(x):
        return 'censored' if x is None else f'{x:,.2f}'
    for k in filter(None,ids):
        lines.extend(['','### '+k,'','| Class | Cut | M0HLT | OFFLINE | Student | QCD passing | Recovery | 68% interval |',
                      '|---|---|---:|---:|---:|---:|---:|---:|'])
        row = data['fits'][k]
        for level in ('R50','R30'):
            for name,raw in row['metrics'][level].items():
                metric = level+'/'+name
                diff = row['comparison'][metric]
                bounds = data['uncertainty'][k][metric]['recovery']['bounds']
                ci = f'{bounds[0]:.1f}% to {bounds[1]:.1f}%' if bounds else '—'
                recovery = 'n/a' if diff['recovery'] is None else f"{diff['recovery']:.2f}%"
                lines.append(f"| {name} | {level} | {score(diff['hlt'])} | {score(diff['offline'])} | "
                             f"{score(diff['value'])} | {raw['background_passing']} | {recovery} | {ci} |")
    for role,title in [('producer','References and teachers'),('student','Scouting-only students')]:
        lines.extend(['','## '+title,'','| Fit | GPU | Epoch | Macro AUC | Recovery (%) | Gain vs R00 (pp) |',
                      '|---|---|---:|---:|---:|---:|'])
        for k,row in data['fits'].items():
            if row['role']==role:
                m = row['comparison']['macro_ovr_auc']
                rec,pp = [f'{x:.2f}' if x is not None else 'n/a' for x in (m['recovery'],m['delta_pp'])]
                lines.append(f"| {k} | {row['gpu']} | {row['epoch']} | {m['value']:.8f} | {rec} | {pp} |")
    c.write(folder/'results.md',lambda f:f.write(('\n'.join(lines)+'\n').encode()))
    c.publish(folder/'results.json',report_doc)
    c.require({p.name for p in folder.iterdir()}==FILES,'Unexpected report inventory')
    return folder
