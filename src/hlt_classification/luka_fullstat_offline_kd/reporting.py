"""Uncut validation/test point estimates with population-specific original anchors."""
import math
from pathlib import Path

import numpy as np
from hlt_classification.cms_proxy_ladder.contracts import validate_file_ref
from hlt_classification.data.cache_contracts import load_npz_arrays
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
from hlt_classification.jetclass2_delphes.schema import CLASS_NAMES
from hlt_classification.luka_fullstat_ensemble_test.statistics import recovery
from . import contracts as c


def metrics(labels, p, epoch):
    m = evaluate_probabilities(labels,p)
    out = dict(epoch=epoch, accuracy=m['accuracy'], macro_ovr_auc=m['macro_ovr_auc'],
               cross_entropy=m['cross_entropy'], R50={}, R30={})
    p = np.asarray(p,np.float64)
    for i,name in enumerate(CLASS_NAMES[1:],1):
        denom = p[:,i]+p[:,0]
        score = np.divide(p[:,i],denom,out=np.zeros(len(p)),where=denom>0)
        signal = np.sort(score[labels==i])[::-1]
        qcd = score[labels==0]
        for k,eff in (('R50',.5), ('R30',.3)):
            cut = float(signal[math.ceil(eff*len(signal))-1])
            passing = int(np.count_nonzero(qcd >= cut))
            out[k][name] = dict(rejection=len(qcd)/passing if passing else None,
                qcd_passing=passing, qcd_count=len(qcd), threshold=cut,
                signal_count=len(signal), achieved_efficiency=float(np.mean(signal>=cut)))
    return out


def compare(rows):
    low, high = (rows[k] for k in c.ANCHORS)
    for row in rows.values():
        for key in ('accuracy','macro_ovr_auc'):
            row[key+'_recovery_pct'] = recovery(row[key],low[key],high[key])
        for k in ('R50','R30'):
            for name,x in row[k].items():
                x['recovery_pct'] = recovery(x['rejection'],low[k][name]['rejection'],high[k][name]['rejection'])
    return rows


def validation(spec):
    from .worker import completed
    from .registration import reference as historical_reference
    rows = {}
    reference = None
    for name in c.MODELS:
        if name in c.HISTORICAL:
            item = historical_reference(spec,name)
            epoch = item['epoch']
            ref = item['refs']['predictions']
        else:
            if not (Path(spec['root'])/name/'task_receipt.json').exists():
                continue
            outputs = completed(spec,name)['outputs']
            epoch = c.read(outputs['training_report.json']['path'],'TRAINING_REPORT')['selected_pass']
            ref = outputs['validation_predictions.npz']
        a = load_npz_arrays(validate_file_ref(ref))
        if reference is None:
            reference = a
        elif any(not np.array_equal(a[k],reference[k]) for k in ('identities','labels')):
            raise ValueError('Validation row alignment differs')
        rows[name] = metrics(a['labels'],a['probabilities'],epoch)
    return compare(rows)


def render(rows, split):
    def fmt(x, digits=2, missing='n/a'):
        return missing if x is None else f'{x:,.{digits}f}'
    lines = [split+' | Original natural FullStat | fixed validation-selected epochs',
             f'{"Model":<13} {"Epoch":>6} {"Accuracy":>11} {"Acc rec.%":>11} {"Macro AUC":>12} {"AUC rec.%":>11} {"CE":>10}']
    for name in c.MODELS:
        if name in rows:
            m = rows[name]
            lines.append(f'{name:<13} {m["epoch"]:6} {m["accuracy"]:11.6f} {fmt(m["accuracy_recovery_pct"]):>11} '
                         f'{m["macro_ovr_auc"]:12.8f} {fmt(m["macro_ovr_auc_recovery_pct"]):>11} '
                         f'{m["cross_entropy"]:10.6f}')
    for k in ('R50','R30'):
        for field,label in (('rejection','QCD rejection'),('recovery_pct','recovery %')):
            names = [n for n in c.MODELS if n in rows and (field=='rejection' or n not in c.ANCHORS)]
            if not names:
                continue
            lines += ['',k+' '+label, f'{"Class":<14}'+''.join(f'{n:>13}' for n in names)]
            for name in CLASS_NAMES[1:]:
                values = [rows[n][k][name][field] for n in names]
                missing = 'censored' if field=='rejection' else 'n/a'
                lines.append(f'{name:<14}'+''.join(f'{fmt(v,2,missing):>13}' for v in values))
    lines.append('DIRECT_D000 used U000. The paired aux and main students use pure OFFLINE.')
    lines.append('Original anchors on this split. Zero QCD passing is censored. Nonpositive gaps give n/a.')
    return '\n'.join(lines)
