"""Read-only validation comparison; fixed equal-logit ensembles, no weight search."""
from pathlib import Path
import numpy as np
from hlt_classification.cms_proxy_ladder.contracts import validate_file_ref
from hlt_classification.data.cache_contracts import load_npz_arrays
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities, recovery
from hlt_classification.luka_fullstat_fine_tail.worker import rejection
from . import contracts as c, worker


def ensemble(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid ensemble inputs')
    if np.any(a <= 0) or np.any(b <= 0):
        # Zero stored probabilities do not identify finite original logits.
        # Preserve the fit result; mark this derived metric unresolved.
        return None
    logits = .5*np.log(a.astype(np.float64))+.5*np.log(b.astype(np.float64))
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p/p.sum(1, keepdims=True)


def results(spec):
    arrays, epochs = {}, {}
    for name, item in spec['references'].items():
        arrays[name] = load_npz_arrays(validate_file_ref(item['refs']['predictions']))
        report = c.read(validate_file_ref(item['refs']['report']))
        if evaluate_probabilities(arrays[name]['labels'],arrays[name]['probabilities']) != report['validation']:
            raise ValueError('Historical metrics changed')
        epochs[name] = item['epoch']
    pending = []
    for task in c.FITS:
        if not (Path(spec['root'])/task/'task_receipt.json').exists():
            pending.append(task)
            continue
        worker.completed(spec, task)
        report, arrays[task] = worker.validate_fit(spec, task)
        epochs[task] = report['selected_pass']
    reference = arrays['M0HLT']
    for a in arrays.values():
        if any(not np.array_equal(a[k],reference[k]) for k in ('identities','labels')):
            raise ValueError('Validation populations differ')
    unresolved = []
    for tag, a, b in [('original','SIX_TEACHER','MULTI3_C'),
                     *[(str(seed),f'six_{seed}',f'multi3_{seed}') for seed in c.SEEDS]]:
        if a not in arrays or b not in arrays:
            continue
        name = 'ensemble_'+tag
        p = ensemble(arrays[a]['probabilities'], arrays[b]['probabilities'])
        if p is None:
            unresolved.append(dict(model=name, reason='zero_stored_probability_prevents_exact_logit_reconstruction'))
            continue
        arrays[name] = dict(reference, probabilities=p)
        epochs[name] = [epochs[a],epochs[b]]
    rows = [dict(model=name, epoch=epochs[name], validation=evaluate_probabilities(a['labels'],a['probabilities']),
        rejection_50=rejection(a['labels'],a['probabilities'],.5),
        rejection_30=rejection(a['labels'],a['probabilities'],.3)) for name,a in arrays.items()]
    lookup = {r['model']:r for r in rows}; lo,hi = lookup['M0HLT'],lookup['OFFLINE']
    for row in rows:
        row['recovery'] = recovery(row['validation'],lo['validation'],hi['validation'])
        row['rejection_recovery'] = {key:{name:None if any(v is None for v in
            (value,lo[key][name],hi[key][name])) or hi[key][name] <= lo[key][name]
            else 100*(value-lo[key][name])/(hi[key][name]-lo[key][name])
            for name,value in row[key].items()} for key in ('rejection_50','rejection_30')}
    groups = {'six':['SIX_TEACHER', *[f'six_{s}' for s in c.SEEDS]],
              'multi3':['MULTI3_C', *[f'multi3_{s}' for s in c.SEEDS]],
              'ensemble':['ensemble_original', *[f'ensemble_{s}' for s in c.SEEDS]]}
    variation = {}
    for group,names in groups.items():
        if all(n in lookup for n in names):
            variation[group] = {key:dict(mean=float(np.mean([lookup[n]['validation'][key] for n in names])),
                sample_sd=float(np.std([lookup[n]['validation'][key] for n in names],ddof=1)))
                for key in ('accuracy','macro_ovr_auc')}
    return c.artifact('RESULTS', parents=dict(spec=spec['content_hash']), rows=rows, pending=pending,
        unresolved_ensembles=unresolved, conditional_seed_variation=variation,
        population='original_natural_500k_validation', fixed_logit_weights=[.5,.5],
        reconstruction='log_probabilities_up_to_stored_probability_precision',
        uncertainty_scope='student_seed_sample_SD_conditional_on_fixed_teachers_not_test_statistical_error')


def progress(spec):
    anchors = {n:c.read(validate_file_ref(spec['references'][n]['refs']['report']))['validation']['macro_ovr_auc']
               for n in ('M0HLT','OFFLINE')}
    gap = anchors['OFFLINE']-anchors['M0HLT']
    if gap <= 0:
        raise ValueError('Nonpositive original AUC gap')
    series = {}
    for task in c.FITS:
        series[task] = {r['row']['pass_number']:r['row']['validation']['macro_ovr_auc'] for r in training_rows(spec,task)}
    for name in ('SIX_TEACHER','MULTI3_C'):
        report = c.read(validate_file_ref(spec['references'][name]['refs']['report']))
        series[name] = {r['pass_number']:r['validation']['macro_ovr_auc'] for r in report['validation_history']}
    print('Original natural validation; AUC and recovery relative to original M0HLT/OFFLINE.')
    print('Epoch '+''.join(f'{n:>18}' for n in series))
    for epoch in range(1,21):
        print(f'{epoch:5d} '+''.join('                 -' if epoch not in values else
            f'{values[epoch]:.8f} {100*(values[epoch]-anchors["M0HLT"])/gap:6.2f}%' for values in series.values()))
    print('Saved epoch receipts/state hashes checked. No inference, test access or changes.')


def training_rows(spec,task):
    from .training import records
    return records(spec,task)
