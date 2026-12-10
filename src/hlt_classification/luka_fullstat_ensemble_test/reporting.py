"""CPU-only paired uncertainty from authenticated, completed test predictions."""
from concurrent.futures import ProcessPoolExecutor
import csv
from io import StringIO
import multiprocessing
from pathlib import Path

import numpy as np

from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, deterministic_npz_bytes, load_npz_arrays, write_immutable_json,
)
from . import contracts as c, registration, statistics as stats

_ARRAYS = None


def load_arrays(root):
    root = Path(root)
    lock, execution = c.locks(root)
    manifest = c.read(root/'prediction_manifest.json', 'PREDICTIONS')
    if (manifest['parents'] != dict(finalist=lock['content_hash'], execution=execution['content_hash'])
            or manifest['rows'] != lock['protocol']['expected_rows'] or manifest['final_test_accessed'] is not True):
        raise ValueError('Wrong/incomplete prediction manifest')
    chunks = []
    for ref in manifest['shards']:
        rec = c.read(validate_file_ref(ref, root=root), 'SHARD')
        if rec['parents'] != manifest['parents'] or rec['final_test_accessed'] is not True:
            raise ValueError('Wrong prediction shard parents/role')
        proof = c.read(validate_file_ref(rec['acceptance'], root=root), 'ACCEPTANCE')
        c.require_access(lock, execution, proof)
        chunks.append(load_npz_arrays(validate_file_ref(rec['payload'], root=root)))
    arrays = {k: np.concatenate([a[k] for a in chunks], axis=1 if k == 'probabilities' else 0)
              for k in ('identities', 'labels', 'offline_pt', 'probabilities')}
    if len(arrays['labels']) != manifest['rows']:
        raise ValueError('Prediction row total differs')
    stats.probabilities_valid(arrays['labels'], arrays['probabilities'])
    return arrays


def _init(root):
    global _ARRAYS
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    _ARRAYS = load_arrays(root)


def _population(args):
    root, name, bounds, seed = args
    root = Path(root)
    lock, execution = c.locks(root)
    manifest_ref = file_ref(root/'prediction_manifest.json')
    parents = dict(finalist=lock['content_hash'], predictions=manifest_ref['sha256'])
    folder = root/'statistics'/name
    if (folder/'report.json').exists():
        old = c.read(folder/'report.json', 'POPULATION')
        if old['parents'] != parents or old['bounds'] != bounds or old['seed'] != seed:
            raise ValueError('Existing statistical calculation differs')
        validate_file_ref(old['draws'], root=root)
        return name
    a = _ARRAYS
    mask = np.ones(len(a['labels']), bool) if bounds is None else (a['offline_pt'] >= bounds[0]) & (a['offline_pt'] < bounds[1])
    y, p = a['labels'][mask], a['probabilities'][:, mask]
    result, draws = stats.rejection_bootstrap(y, p, resamples=lock['protocol']['resamples'], seed=seed,
        progress=lambda n, total: print(f'UNCERTAINTY {name}: {n}/{total}', flush=True))
    atomic_publish_bytes(folder/'draws.npz', deterministic_npz_bytes(dict(rejection=draws)))
    report = c.artifact('POPULATION', parents=parents, name=name, bounds=bounds, seed=seed,
        rows=len(y), excluded_rows=len(a['labels'])-len(y), result=result,
        draws=file_ref(folder/'draws.npz', root=root), final_test_accessed=True)
    write_immutable_json(folder/'report.json', report)
    return name


def _fmt(x):
    return 'n/a' if x is None else f'{x:.2f}'


def _ci(value):
    return 'unresolved' if value is None else '['+', '.join(_fmt(v) for v in value)+']'


def population_names(report):
    edges = report['protocol']['edges']
    return ['global']+[f'{lo}_{hi}' for lo, hi in zip(edges, edges[1:])]


def tables(report):
    lines = ['Original FullStat final test: six-teacher + Multi3/contrastive, fixed 50/50 logits.',
             'Linear recovery; all four checkpoints fixed from validation.',
             'Finite jet-sample uncertainty; event independence is unverified; no seed-variation estimate.',
             'Intervals are pointwise, conditional on class/bin counts.\n',
             'GLOBAL METRICS (paired influence normal/delta intervals)']
    for metric in ('auc', 'accuracy'):
        lines.append(metric.upper())
        for model in c.ALL_MODELS:
            item = report['summary']['metrics'][metric]['models'][model]
            ci = item['recovery_uncertainty']
            lines.append(f'{model:<12} {item["value"]:.8f}  recovery {_fmt(item["recovery_percent"])}% '
                         f'95% {_ci(None if ci is None else ci["ci95"])}')
    for name in population_names(report):
        pop = report['populations'][name]
        lines.extend(['', name+' (paired bootstrap intervals)'])
        for metric in ('R50', 'R30'):
            lines.append(metric+': class | HLT | OFFLINE | Ensemble | recovery% [68%] [95%] | Nsig,Nqcd,passing')
            for cls in c.CLASS_NAMES[1:]:
                working_points = pop['result']['classes'][cls]
                m = working_points[metric]['models']
                e = m['ENSEMBLE']
                lines.append(f'{cls:<12} {_fmt(m["M0HLT"]["rejection"]):>9} {_fmt(m["OFFLINE"]["rejection"]):>9} '
                    f'{_fmt(e["rejection"]):>9} {_fmt(e["recovery_percent"]):>9} '
                    f'{_ci(e["recovery_uncertainty"]["ci68"])} {_ci(e["recovery_uncertainty"]["ci95"])} '
                    f'{e["signal_count"]},{e["qcd_count"]},{e["qcd_passing"]}')
    lines.extend(['', 'X_cc: recovery(1800--2200) minus recovery(neighbor), percentage points:'])
    for neighbor, rows in report['xcc_neighbor_differences'].items():
        for metric, item in rows.items():
            lines.append(f'{metric} vs {neighbor}: delta {_fmt(item["estimate"])}; 95% {_ci(item["ci95"])}')
    lines.extend(['', 'Censored = zero QCD passing. Unresolved intervals retain invalid-replicate counts in JSON/CSV.',
                  'The two ensemble components are different methods, not repeated training seeds.'])
    return '\n'.join(lines)+'\n'


def csv_bytes(report):
    buf = StringIO(newline='')
    writer = csv.writer(buf)
    writer.writerow(['population', 'class', 'metric', 'model', 'signal_count', 'qcd_count', 'qcd_passing',
        'threshold', 'achieved_signal_efficiency', 'rejection', 'rejection68_low', 'rejection68_high',
        'rejection95_low', 'rejection95_high', 'recovery_percent', 'recovery68_low', 'recovery68_high',
        'recovery95_low', 'recovery95_high', 'recovery_valid_fraction', 'censored', 'fixed_threshold_lower95'])
    for pop in population_names(report):
        record = report['populations'][pop]
        for cls in c.CLASS_NAMES[1:]:
            entries = record['result']['classes'][cls]
            for metric in ('R50', 'R30'):
                rows = entries[metric]
                for model in c.ALL_MODELS:
                    x = rows['models'][model]
                    writer.writerow([pop, cls, metric, model, x['signal_count'], x['qcd_count'], x['qcd_passing'],
                        x['threshold'], x['achieved_efficiency'], x['rejection'],
                        *(x['uncertainty']['ci68'] or [None]*2), *(x['uncertainty']['ci95'] or [None]*2),
                        x['recovery_percent'], *(x['recovery_uncertainty']['ci68'] or [None]*2),
                        *(x['recovery_uncertainty']['ci95'] or [None]*2), x['recovery_uncertainty']['valid_fraction'],
                        x['censored'], x.get('fixed_threshold_rejection_lower95')])
    return buf.getvalue().encode()


def run(root):
    root = Path(root).resolve(strict=True)
    lock, execution = c.locks(root)
    from .submission import worker_identity
    from .inference import exclusive, expected_shards, check_shard
    worker_identity(root, 'report')
    with exclusive(root, 'report'):
        foundation, members = registration.check_inputs(lock)
        from hlt_classification.jetclass2_delphes.model import installed_environment
        if installed_environment() != execution['environment']:
            raise PermissionError('Statistical worker runtime differs from execution lock')
        manifest = c.read(root/'prediction_manifest.json', 'PREDICTIONS')
        refs = []
        for key, fi, entries in expected_shards(foundation, members, lock['protocol']['shard_rows']):
            check_shard(root, key, lock, execution, foundation['files'][fi], members[fi], entries)
            refs.append(file_ref(root/'predictions'/key/'receipt.json', root=root))
        if manifest['shards'] != refs:
            raise ValueError('Test manifest omits, repeats or reorders a shard')
        arrays = load_arrays(root)
        summary_path = root/'summary.json'
        if summary_path.exists():
            summary = c.read(summary_path, 'SUMMARY')
            if summary['parents'] != dict(predictions=manifest['content_hash']):
                raise ValueError('Summary refers to other predictions')
        else:
            summary = c.artifact('SUMMARY', parents=dict(predictions=manifest['content_hash']),
                result=stats.influence_summary(arrays['labels'], arrays['probabilities']), final_test_accessed=True)
            write_immutable_json(summary_path, summary)
        del arrays
        edges, seed = lock['protocol']['edges'], lock['protocol']['bootstrap_seed']
        tasks = [(str(root), 'global', None, seed)]
        tasks += [(str(root), f'{lo}_{hi}', [lo, hi], seed+i+1) for i, (lo, hi) in enumerate(zip(edges, edges[1:]))]
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_init, initargs=(str(root),)) as pool:
            for name in pool.map(_population, tasks):
                print('Completed uncertainty population: '+name, flush=True)
        populations = {name: c.read(root/'statistics'/name/'report.json', 'POPULATION') for _, name, _, _ in tasks}
        draws = {name: load_npz_arrays(validate_file_ref(pop['draws'], root=root))['rejection']
                 for name, pop in populations.items() if name != 'global'}
        contrasts = stats.xcc_contrasts(draws)
        for neighbor, rows in contrasts.items():
            for metric, row in rows.items():
                estimates = [populations[n]['result']['classes']['X_cc'][metric]['models']['ENSEMBLE']['recovery_percent']
                             for n in ('1800_2200', neighbor)]
                row['estimate'] = None if None in estimates else estimates[0]-estimates[1]
        report = c.artifact('REPORT', parents=dict(finalist=lock['content_hash'], execution=execution['content_hash'],
                                                 predictions=manifest['content_hash']),
            protocol=lock['protocol'], selected_epochs={n: v['epoch'] for n, v in lock['models'].items()},
            summary=summary['result'], populations=populations, xcc_neighbor_differences=contrasts,
            final_test_accessed=True, event_independence_verified=False, old_trial_overlap_verified=False,
            training_seed_uncertainty_measured=False)
        atomic_publish_bytes(root/'results.csv', csv_bytes(report))
        atomic_publish_bytes(root/'results.txt', tables(report).encode())
        write_immutable_json(root/'report.json', report)
        print(tables(report))
        return report
