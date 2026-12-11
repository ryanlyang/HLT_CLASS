"""Five fixed HLT students; validation-only, class-balanced R50 weight search."""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib.metadata
from io import StringIO
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, load_json, load_npz_arrays, sha256_file,
    validate_content_hash, with_content_hash, write_immutable_json,
)
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
from hlt_classification.jetclass2_delphes.schema import CLASS_NAMES
from hlt_classification.luka_fullstat.contracts import COUNTS
from hlt_classification.scouting.hcwdl_recovery import validate_submission_ledger

PREFIX = 'LUKA_FULLSTAT_ENSEMBLE_SWEEP_'
STUDENTS = ('SIX_TEACHER', 'MULTI3_C', 'SUBCLASS', 'FINETUNED', 'SPLITHEAD')
OBJECTIVE_CLASSES = ('X_bb', 'X_cc', 'X_ss', 'X_qq', 'X_gg')
MODELS = {
    'M0HLT': ('luka_fullstat_recovery_9bc3cae0_r1/science/train_M0HLT', 14, .96552387),
    'OFFLINE': ('luka_fullstat_recovery_9bc3cae0_r1/science/train_OFFLINE', 14, .96980545),
    'SIX_TEACHER': ('luka_fullstat_six_teacher_memory_2fb09f38_r1/train_six', 17, .96701898),
    'MULTI3_C': ('luka_fullstat_multi3_contrastive_a7249f49_r1/train_multi3_mix', 17, .96700391),
    'SUBCLASS': ('luka_fullstat_subclass_16546c0e_r2/train_subclass', 17, .96701074),
    'FINETUNED': ('luka_fullstat_finetune_b9cf63b0_r1/finetune', 6, .96690863),
    'SPLITHEAD': ('luka_splithead_finalize_retry_5e704ef4_r1/train_DE000', 16, .96689090),
}
SOURCE_FILES = (
    'src/hlt_classification/operations/fullstat_ensemble_sweep.py',
    'scripts/evaluate_luka_fullstat_ensemble_sweep.py',
    'sbatch/run_luka_fullstat_ensemble_sweep.sh',
    'src/hlt_classification/data/cache_contracts.py',
    'src/hlt_classification/cms_proxy_ladder/contracts.py',
    'src/hlt_classification/jetclass2_delphes/reporting.py',
    'src/hlt_classification/jetclass2_delphes/schema.py',
    'src/hlt_classification/luka_fullstat/contracts.py',
    'src/hlt_classification/scouting/hcwdl_recovery.py',
)


def artifact(kind, *, parents=None, **fields):
    return with_content_hash(dict(contract=PREFIX+kind+'/v1', schema_version=1,
        parents=dict(parents or {}), evaluation_scope='development_validation',
        final_test_accessed=False, prior_final_test_results_observed=True,
        event_independence_verified=False, old_trial_overlap_verified=False, **fields))


def read(path, kind=None):
    obj = load_json(path)
    validate_content_hash(obj, expected_contract=obj['contract'] if kind is None else PREFIX+kind+'/v1')
    if obj.get('final_test_accessed', False) is not False:
        raise PermissionError('Final-test records cannot enter this validation sweep')
    return obj


def recipe():
    return artifact('RECIPE', students=list(STUDENTS), classes=list(CLASS_NAMES),
        objective_classes=list(OBJECTIVE_CLASSES), units=10, candidates=1001,
        weights='nonnegative_integer_units_sum10_shared_across_classes',
        pooling='FP64_log_probabilities_weighted_then_softmax_no_clipping',
        primary='mean_linear_R50_recovery_equal_weight_five_hadronic_classes',
        tie_break=['minimum_class_recovery', 'lexicographic_integer_weights'],
        threshold='descending_ceil_efficiency_times_Nsignal_rank_inclusive_ties',
        detail_top=10, include_best_minimum=True, include_singletons=True,
        include_equal_five=True, include_original_pair=True, inference=False)


def weights_grid():
    # Weak compositions, including zero-weight members and all five vertices.
    def visit(left, n):
        if n == 1:
            yield (left,)
        else:
            for i in range(left+1):
                for tail in visit(left-i, n-1):
                    yield (i, *tail)
    return list(visit(10, len(STUDENTS)))


def validate_weights(weights):
    w = tuple(weights)
    if len(w) != 5 or any(type(x) is not int or x < 0 for x in w) or sum(w) != 10:
        raise ValueError('Expected five nonnegative integer weights summing to10')
    return w


def selection(row):
    v = row['validation']
    log_r = v['macro_mean_log_qcd_rejection_at_50pct_signal']
    return v['macro_ovr_auc'], -v['cross_entropy'], -math.inf if log_r is None else log_r, -row['update']


def authenticate_model(checkpoints, name):
    relative, epoch, auc = MODELS[name]
    folder = Path(checkpoints)/relative
    # Fixed paths and basenames, no discovery or automatic substitution of test files.
    report = read(folder/'training_report.json')
    # Original FullStat worker publishes receipt.json with result.report_sha256;
    # later student workers publish task_receipt.json with report_hash. The
    # split-head folder can also contain a lower-level receipt.json: never use
    # it as a fallback for the campaign-bound task publication.
    legacy_anchor = name in ('M0HLT', 'OFFLINE')
    receipt_path = folder/('receipt.json' if legacy_anchor else 'task_receipt.json')
    receipt = read(receipt_path)
    owners = [p/'campaign_spec.json' for p in (folder.parent, folder.parent.parent)
              if (p/'campaign_spec.json').is_file()]
    if not owners:
        raise ValueError('Missing historical campaign owner: '+name)
    owner_path = owners[0]
    owner = read(owner_path)
    if (Path(owner['root']).resolve() != owner_path.parent.resolve() or owner['counts'] != COUNTS
            or receipt['parents']['spec'] != owner['content_hash']
            or receipt['source_commit'] != owner['source_commit'] or receipt['task_id'] != folder.name
            or report.get('selected_weights_restored') is not True
            or report['node']['coordinate'] != ('OFFLINE' if name == 'OFFLINE' else 'D000')):
        raise ValueError('Historical owner, role or selected-model binding differs: '+name)
    ledger_path = owner_path.parent/'submission/submission_ledger.json'
    ledger = load_json(ledger_path)
    validate_submission_ledger(ledger)
    if (ledger.get('dry_run') is not False or ledger['campaign_spec_sha256'] != owner['content_hash']
            or ledger['jobs'].get(receipt['task_id']) != receipt['job_id']):
        raise ValueError('Saved submission binding differs: '+name)
    refs = {}
    for key, filename in (('report', 'training_report.json'), ('checkpoint', 'selected.pt'),
                          ('predictions', 'validation_predictions.npz')):
        path = (folder/filename).resolve()
        bound = [r for r in receipt['outputs'] if (owner_path.parent/r['path']).resolve() == path]
        if len(bound) != 1:
            raise ValueError('Output missing/duplicated in receipt: '+name+'/'+filename)
        checked = validate_file_ref(bound[0], root=owner_path.parent)
        refs[key] = dict(bound[0], path=str(checked.resolve()))
    bound_report = (receipt.get('result', {}).get('report_sha256') if legacy_anchor
                    else receipt.get('report_hash'))
    if bound_report != report['content_hash']:
        raise ValueError('Selected report hash differs')
    prepared = report.get('foundation_sha256', report.get('parents', {}).get('prepared'))
    if not isinstance(prepared, str) or len(prepared) != 64:
        raise ValueError('Missing original prepared-population identity')
    history = report['validation_history']
    count = 10 if name == 'FINETUNED' else 20
    if [r['pass_number'] for r in history] != list(range(1, count+1)):
        raise ValueError('Incomplete original validation history')
    choices = history + ([dict(pass_number=0, update=0, validation=report['baseline'])]
                         if name == 'FINETUNED' else [])
    best = max(choices, key=selection)
    if (report['selected_pass'] != epoch or best['pass_number'] != epoch
            or report['validation'] != best['validation']
            or abs(report['validation']['macro_ovr_auc']-auc) > 5.1e-9):
        raise ValueError('Wrong saved AUC-selected checkpoint: '+name)
    a = load_npz_arrays(refs['predictions']['path'])
    if (set(a) != {'identities', 'labels', 'probabilities'}
            or a['identities'].shape != (COUNTS['validation'], 32) or a['identities'].dtype != np.uint8
            or len(np.unique(a['identities'].view('V32'))) != COUNTS['validation']
            or evaluate_probabilities(a['labels'], a['probabilities']) != report['validation']):
        raise ValueError('Saved validation predictions/metrics/identities differ: '+name)
    return dict(report=report, arrays=a, prepared=prepared,
        provenance=dict(refs=refs, owner=file_ref(owner_path), receipt=file_ref(receipt_path),
                        ledger=file_ref(ledger_path), selected_epoch=epoch))


def authenticate(checkpoints):
    models = {}
    for name in MODELS:
        print('Checking saved validation outputs: '+name, flush=True)
        models[name] = authenticate_model(checkpoints, name)
    ref = models['M0HLT']
    for name, item in models.items():
        if item['prepared'] != ref['prepared'] or any(not np.array_equal(item['arrays'][key], ref['arrays'][key])
                                                    for key in ('identities', 'labels')):
            raise ValueError('Different validation population/order: '+name)
    return models


def rejection(labels, probabilities, efficiency=.5, classes=CLASS_NAMES[1:]):
    y, p = np.asarray(labels), np.asarray(probabilities, np.float64)
    bg = y == 0
    nb = int(bg.sum())
    result = {}
    for cls in classes:
        ci = CLASS_NAMES.index(cls)
        den = p[:, ci]+p[:, 0]
        score = np.divide(p[:, ci], den, out=np.zeros(len(y)), where=den > 0)
        signal = score[y == ci]
        ns = len(signal)
        if not ns or not nb:
            raise ValueError('Missing registered signal/background population')
        index = ns-math.ceil(efficiency*ns)
        threshold = float(np.partition(signal, index)[index])
        passing = int(np.count_nonzero(score[bg] >= threshold))
        result[cls] = dict(rejection=nb/passing if passing else None, threshold=threshold,
            signal_count=ns, qcd_count=nb, qcd_passing=passing,
            achieved_signal_efficiency=float(np.mean(signal >= threshold)), censored=passing == 0)
    return result


def recovery(value, low, high):
    return None if any(x is None for x in (value, low, high)) or high <= low else 100*(value-low)/(high-low)


def pool(logs, weights, zero_models):
    weights = validate_weights(weights)
    active = [i for i, w in enumerate(weights) if w]
    if any(zero_models[i] for i in active):
        return None
    z = np.zeros_like(logs[0])
    for i in active:
        z += (weights[i]/10)*logs[i]
    z -= z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=1, keepdims=True)
    return z


def candidate(labels, logs, weights, zero_models, anchors):
    weights = validate_weights(weights)
    p = pool(logs, weights, zero_models)
    if p is None:
        return dict(weights=list(weights), status='unresolved', reason='zero_stored_probability',
                    r50=None, mean_recovery=None, minimum_recovery=None)
    rows = rejection(labels, p, classes=OBJECTIVE_CLASSES)
    for cls, row in rows.items():
        row['recovery_percent'] = recovery(row['rejection'], *anchors[cls])
    values = [rows[cls]['recovery_percent'] for cls in OBJECTIVE_CLASSES]
    good = all(v is not None for v in values)
    return dict(weights=list(weights), status='ranked' if good else 'unresolved',
        reason=None if good else 'censored_objective_rejection', r50=rows,
        mean_recovery=float(np.mean(values)) if good else None,
        minimum_recovery=min(values) if good else None)


def rank(rows):
    return sorted((r for r in rows if r['status'] == 'ranked'),
                  key=lambda r: (-r['mean_recovery'], -r['minimum_recovery'], tuple(r['weights'])))


def finalist_weights(rows):
    ranked = rank(rows)
    fixed = [tuple(10 if i == j else 0 for i in range(5)) for j in range(5)]
    keep = {tuple(w) for w in fixed} | {(2, 2, 2, 2, 2), (5, 5, 0, 0, 0)}
    keep.update(tuple(r['weights']) for r in ranked[:10])
    if ranked:
        best_min = min(ranked, key=lambda r: (-r['minimum_recovery'], -r['mean_recovery'], tuple(r['weights'])))
        keep.add(tuple(best_min['weights']))
    return sorted(keep)


def snapshot():
    project = Path(__file__).resolve().parents[3]
    def git(*args):
        return subprocess.run(['git', '-C', str(project), *args], check=True, capture_output=True,
                              text=True).stdout.strip()
    if git('status', '--porcelain', '--untracked-files=all', '--', *SOURCE_FILES):
        raise ValueError('Commit the sweep and its metric dependencies before running')
    return dict(commit=git('rev-parse', 'HEAD'), files={p: sha256_file(project/p) for p in SOURCE_FILES})


_STATE = None


def _initialize(labels, logs, zero_models, anchors):
    global _STATE
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    _STATE = labels, logs, zero_models, anchors


def _one(weights):
    y, logs, zeros, anchors = _STATE
    return candidate(y, logs, weights, zeros, anchors)


def candidate_path(output, weights):
    return Path(output)/'candidates'/('_'.join(f'{v:02d}' for v in weights)+'.json')


def sweep(output, manifest, labels, logs, zero_models, anchors, *, workers=4):
    rows, todo = [], []
    parents = dict(manifest=manifest['content_hash'])
    for w in weights_grid():
        path = candidate_path(output, w)
        if path.exists():
            rec = read(path, 'CANDIDATE')
            if rec['parents'] != parents or rec['row']['weights'] != list(w):
                raise ValueError('Existing candidate belongs to another sweep')
            rows.append(rec['row'])
        else:
            todo.append(w)
    def accept(row):
        write_immutable_json(candidate_path(output, row['weights']), artifact('CANDIDATE', parents=parents, row=row))
        rows.append(row)
        if len(rows) % 25 == 0 or len(rows) == 1001:
            print(f'SWEEP {len(rows)}/1001 candidates complete', flush=True)
    if workers == 1:
        for w in todo:
            accept(candidate(labels, logs, w, zero_models, anchors))
    elif todo:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                initializer=_initialize, initargs=(labels, logs, zero_models, anchors)) as pool_:
            for row in pool_.map(_one, todo, chunksize=4):
                accept(row)
    return sorted(rows, key=lambda r: tuple(r['weights']))


def describe(labels, p, low, high):
    metrics = evaluate_probabilities(labels, p)
    out = dict(metrics=metrics, recovery={k: recovery(metrics[k], low['metrics'][k], high['metrics'][k])
                                        for k in ('accuracy', 'macro_ovr_auc')})
    for key, efficiency in (('R50', .5), ('R30', .3)):
        out[key] = rejection(labels, p, efficiency)
        for cls, row in out[key].items():
            row['recovery_percent'] = recovery(row['rejection'], low[key][cls]['rejection'], high[key][cls]['rejection'])
    return out


def _fmt(x, digits=2):
    return 'n/a' if x is None else f'{x:.{digits}f}'


def tables(report):
    rows = rank(report['rows'])
    lines = ['EXPLORATORY VALIDATION WEIGHT SWEEP -- original natural 500,000 jets',
        'Prior final-test results have been observed; this search uses validation only.',
        'Weights: '+', '.join(STUDENTS),
        'Objective: equal-class mean linear R50 recovery (bb,cc,ss,qq,gg).',
        'Grid: 1001 combinations in 10% steps; checkpoints stay fixed.',
        'HLT and OFFLINE are anchors, never ensemble members.', '',
        'TOP 10: weights (%) | mean recovery | worst-class recovery | bb cc ss qq gg recovery']
    for row in rows[:10]:
        lines.append(' '.join(f'{10*w:3d}' for w in row['weights'])+
            f" | {row['mean_recovery']:7.2f}% | {row['minimum_recovery']:7.2f}% | "+
            ' '.join(f"{row['r50'][c]['recovery_percent']:7.2f}" for c in OBJECTIVE_CLASSES))
    lines += ['', 'Best average weights (%): '+str(None if report['best_mean_weights'] is None else
                 [10*w for w in report['best_mean_weights']]),
              'Best worst-class weights (%): '+str(None if report['best_minimum_weights'] is None else
                 [10*w for w in report['best_minimum_weights']]),
              'Ranked candidates: '+str(len(rows))+'; unresolved: '+str(len(report['rows'])-len(rows)), '',
              'DETAILED CANDIDATE SUMMARY: weights (%) | mean R50 rec.% | worst R50 rec.% | active networks']
    for detail in report['details'].values():
        result = detail['result']
        values = [] if result is None else [result['R50'][c]['recovery_percent'] for c in OBJECTIVE_CLASSES]
        good = bool(values) and all(x is not None for x in values)
        lines.append(' '.join(f'{10*w:3d}' for w in detail['weights'])+' | '+
            _fmt(float(np.mean(values)) if good else None)+' | '+_fmt(min(values) if good else None)+
            ' | '+str(sum(w > 0 for w in detail['weights'])))
    low, high = report['anchors']['M0HLT'], report['anchors']['OFFLINE']
    original = report['details'].get('05_05_00_00_00')
    for key, detail in report['details'].items():
        lines += ['', 'WEIGHTS (%) '+ ' '.join(str(10*w) for w in detail['weights'])]
        if detail['result'] is None:
            lines.append('Unresolved pooling: zero stored probability.'); continue
        result = detail['result']
        lines.append(f"AUC {result['metrics']['macro_ovr_auc']:.8f}, recovery {_fmt(result['recovery']['macro_ovr_auc'])}%; "
                     f"accuracy {result['metrics']['accuracy']:.6f}, recovery {_fmt(result['recovery']['accuracy'])}%")
        for metric in ('R50', 'R30'):
            lines += [metric+' -- class  HLT  OFFLINE  ensemble  recovery%  delta-vs-old-pair(pp)  signal/QCD/passing']
            for cls in CLASS_NAMES[1:]:
                r = result[metric][cls]
                old = None if not original or not original['result'] else original['result'][metric][cls]['recovery_percent']
                delta = None if old is None or r['recovery_percent'] is None else r['recovery_percent']-old
                lines.append(f"{cls:<12} {_fmt(low[metric][cls]['rejection']):>9} {_fmt(high[metric][cls]['rejection']):>9} "
                    f"{_fmt(r['rejection']):>9} {_fmt(r['recovery_percent']):>8} {_fmt(delta):>9} "
                    f"{r['signal_count']}/{r['qcd_count']}/{r['qcd_passing']}")
    lines += ['', 'n/a rejection = zero QCD passing; n/a recovery also covers nonpositive/unavailable anchor gaps.',
        'Validation-selected weights: no new independent-test or selection-adjusted uncertainty claim.',
        'No inference, training, test access or changes to original research artifacts.']
    return '\n'.join(lines)+'\n'


def grid_csv(rows):
    buf = StringIO(newline=''); writer = csv.writer(buf)
    writer.writerow([*STUDENTS, 'status', 'reason', 'mean_R50_recovery', 'minimum_R50_recovery',
                     *[c+'_'+k for c in OBJECTIVE_CLASSES for k in ('R50', 'recovery', 'passing')]])
    for row in rows:
        cells = []
        for cls in OBJECTIVE_CLASSES:
            r = (row['r50'] or {}).get(cls, {})
            cells.extend(r.get(k) for k in ('rejection', 'recovery_percent', 'qcd_passing'))
        writer.writerow([*[w/10 for w in row['weights']], row['status'], row['reason'],
                          row['mean_recovery'], row['minimum_recovery'], *cells])
    return buf.getvalue().encode()


def run(checkpoints, output, *, workers=4, resume=False):
    if type(workers) is not int or workers not in (1, 2, 3, 4):
        raise ValueError('Use one to four CPU workers')
    output = Path(output).resolve()
    if os.path.lexists(output) and not resume:
        raise FileExistsError('Use a new output directory or explicit --resume')
    if resume and not (output/'manifest.json').is_file():
        raise ValueError('No registered sweep to resume')
    source = snapshot()
    models = authenticate(checkpoints)
    labels = models['M0HLT']['arrays']['labels']
    provenance = {n: x['provenance'] for n, x in models.items()}
    manifest = artifact('MANIFEST', parents=dict(recipe=recipe()['content_hash']), recipe=recipe(),
        source=source, inputs=provenance, prepared=models['M0HLT']['prepared'],
        ordered_identity_sha256=hashlib.sha256(models['M0HLT']['arrays']['identities'].tobytes()).hexdigest(),
        counts=COUNTS, runtime=dict(python=sys.version, packages={n: importlib.metadata.version(n)
            for n in ('numpy', 'scikit-learn', 'scipy', 'threadpoolctl')}),
        lineage_scope='selected_output_hashes_receipts_job_bindings_population_and_selection_not_full_training_replay')
    if resume:
        if read(output/'manifest.json', 'MANIFEST') != manifest:
            raise ValueError('Inputs/source/runtime changed since the original sweep')
        if (output/'report.json').is_file():
            report = read(output/'report.json', 'REPORT')
            if report['parents'] != dict(manifest=manifest['content_hash']):
                raise ValueError('Published report belongs to another sweep')
            for ref in report['candidate_receipts']:
                validate_file_ref(ref, root=output)
            for ref in report['outputs'].values():
                validate_file_ref(ref, root=output)
            print(tables(report)); return report
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_immutable_json(output/'manifest.json', manifest)
    # Excludes concurrent writers and ambiguous interrupted execution.
    claim = output/'running.claim'
    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        anchors = {n: dict(metrics=models[n]['report']['validation'],
            **{k: rejection(labels, models[n]['arrays']['probabilities'], eff)
               for k, eff in (('R50', .5), ('R30', .3))}) for n in ('M0HLT', 'OFFLINE')}
        gaps = {cls: tuple(anchors[n]['R50'][cls]['rejection'] for n in ('M0HLT', 'OFFLINE'))
                for cls in OBJECTIVE_CLASSES}
        if any(lo is None or hi is None or hi <= lo for lo, hi in gaps.values()):
            raise ValueError('Objective requires finite positive original hadronic R50 anchor gaps')
        zeros = [bool(np.any(models[n]['arrays']['probabilities'] <= 0)) for n in STUDENTS]
        with np.errstate(divide='ignore'):
            logs = np.stack([np.log(models[n]['arrays']['probabilities'].astype(np.float64)) for n in STUDENTS])
        started = time.monotonic()
        rows = sweep(output, manifest, labels, logs, zeros, gaps, workers=workers)
        details = {}
        for w in finalist_weights(rows):
            print('Detailed all-class metrics: '+str(w), flush=True)
            # Singletons use saved predictions exactly, even if they contain zeros.
            p = models[STUDENTS[w.index(10)]]['arrays']['probabilities'] if 10 in w else pool(logs, w, zeros)
            details['_'.join(f'{x:02d}' for x in w)] = dict(weights=list(w),
                result=None if p is None else describe(labels, p, anchors['M0HLT'], anchors['OFFLINE']))
        ranked = rank(rows)
        report = artifact('REPORT', parents=dict(manifest=manifest['content_hash']), rows=rows, anchors=anchors,
            candidate_receipts=[file_ref(candidate_path(output, r['weights']), root=output) for r in rows],
            best_mean_weights=ranked[0]['weights'] if ranked else None,
            best_minimum_weights=min(ranked, key=lambda r: (-r['minimum_recovery'], -r['mean_recovery'], tuple(r['weights'])))['weights'] if ranked else None,
            details=details, zero_probability_models=[n for n, z in zip(STUDENTS, zeros) if z])
        atomic_publish_bytes(output/'grid.csv', grid_csv(rows))
        atomic_publish_bytes(output/'results.txt', tables(report).encode())
        report = with_content_hash(dict(report, outputs={name: file_ref(output/name, root=output)
                                   for name in ('grid.csv', 'results.txt')}))
        write_immutable_json(output/'report.json', report)
        print(tables(report))
        print(f'Sweep and detailed reporting took {time.monotonic()-started:.1f}s. Saved: {output}', flush=True)
        return report
    finally:
        claim.unlink()
