"""Saved validation admission, exact pooling/thresholds, grid and restart checks."""
import json
from pathlib import Path

import numpy as np
import pytest

from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, deterministic_npz_bytes, with_content_hash, write_immutable_json,
)
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
from hlt_classification.operations import fullstat_ensemble_sweep as s
from hlt_classification.scouting.hcwdl_recovery import build_submission_ledger


def softmax(z):
    x = np.exp(z-z.max(axis=1, keepdims=True))
    return x/x.sum(axis=1, keepdims=True)


def inputs(n=2200):
    y = np.arange(n) % 11
    z = np.random.default_rng(17).normal(size=(n, 11))
    p = []
    for boost in (.3, .9, .45, .47, .49, .51, .53):
        logits = z.copy(); logits[np.arange(n), y] += boost
        p.append(softmax(logits).astype(np.float32))
    return y, p


def test_grid_covers_simplex_vertices_equal_and_original_pair():
    grid = s.weights_grid()
    assert len(grid) == len(set(grid)) == 1001
    assert all(sum(w) == 10 and min(w) >= 0 and len(w) == 5 for w in grid)
    assert (2, 2, 2, 2, 2) in grid and (5, 5, 0, 0, 0) in grid
    finalists = s.finalist_weights([])
    assert len(finalists) == 7
    for j in range(5):
        assert tuple(10 if i == j else 0 for i in range(5)) in finalists


def test_log_probability_pool_equals_native_logit_pool_and_ignores_unused_zero_model():
    z = np.random.default_rng(6).normal(size=(5, 110, 11))
    p = np.stack([softmax(a) for a in z]); w = (1, 2, 3, 4, 0)
    actual = s.pool(np.log(p), w, [False]*5)
    expected = softmax(np.einsum('m,mnc->nc', np.array(w)/10, z))
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=1e-16)
    logs = np.log(p); logs[4, 0, 0] = -np.inf
    np.testing.assert_array_equal(s.pool(logs, w, [False]*4+[True]), actual)
    assert s.pool(logs, (2, 2, 2, 2, 2), [False]*4+[True]) is None
    for bad in ((1, 2), (2, 2, 2, 2, 1), (-1, 1, 2, 3, 5), (2., 2, 2, 2, 2)):
        with pytest.raises(ValueError): s.pool(logs, bad, [False]*5)


@pytest.mark.parametrize('efficiency', [.3, .5])
def test_partition_threshold_matches_literal_sorted_rank_with_ties(efficiency):
    y, ps = inputs(220)
    p = np.round(ps[0], 2); p /= p.sum(axis=1, keepdims=True)
    got = s.rejection(y, p, efficiency)
    for cls, row in got.items():
        ci = s.CLASS_NAMES.index(cls); q = p.astype(np.float64)
        den = q[:, ci]+q[:, 0]
        score = np.divide(q[:, ci], den, out=np.zeros(len(y)), where=den > 0)
        sig = np.sort(score[y == ci])[::-1]
        threshold = sig[int(np.ceil(efficiency*len(sig)))-1]
        assert row['threshold'] == threshold
        assert row['qcd_passing'] == int(np.count_nonzero(score[y == 0] >= threshold))
        assert row['achieved_signal_efficiency'] == float(np.mean(sig >= threshold))
    if efficiency == .5:
        reference = evaluate_probabilities(y, p)['per_class']
        for cls, row in got.items():
            assert row['rejection'] == reference[cls]['rejection_at_50pct']
            assert row['threshold'] == reference[cls]['threshold']


def test_recovery_ranking_balances_all_five_classes_and_censoring_is_not_a_win():
    y, ps = inputs()
    low, high = (s.rejection(y, p) for p in ps[:2])
    anchors = {cls: (low[cls]['rejection'], high[cls]['rejection']) for cls in s.OBJECTIVE_CLASSES}
    assert all(hi > lo for lo, hi in anchors.values())
    logs = np.log(np.stack(ps[2:]).astype(np.float64))
    row = s.candidate(y, logs, (2, 2, 2, 2, 2), [False]*5, anchors)
    values = [r['recovery_percent'] for r in row['r50'].values()]
    assert row['mean_recovery'] == np.mean(values)
    assert row['minimum_recovery'] == min(values)
    bad = dict(row, status='unresolved', mean_recovery=None)
    worse = dict(row, mean_recovery=row['mean_recovery']-1, weights=[10, 0, 0, 0, 0])
    assert s.rank([bad, worse, row]) == [row, worse]
    perfect = np.full((len(y), 11), .001); perfect[np.arange(len(y)), y] = .99
    perfect /= perfect.sum(axis=1, keepdims=True)
    censored = s.candidate(y, np.log(np.stack([perfect]*5)), (2, 2, 2, 2, 2), [False]*5, anchors)
    assert censored['status'] == 'unresolved' and censored['mean_recovery'] is None
    assert s.recovery(1, 2, 2) is None and s.recovery(1, 2, 1) is None
    assert s.recovery(1, 2, 4) == -50


@pytest.fixture
def saved(tmp_path, monkeypatch):
    checkpoints = tmp_path/'checkpoints'
    y, ps = inputs()
    counts = dict(s.COUNTS, validation=len(y))
    monkeypatch.setattr(s, 'COUNTS', counts)
    ids = np.zeros((len(y), 32), np.uint8)
    ids[:, :8] = np.arange(len(y), dtype=np.int64).view(np.uint8).reshape(-1, 8)
    definitions, owners = {}, {}
    for index, (name, (rel, epoch, _)) in enumerate(s.MODELS.items()):
        legacy = name in ('M0HLT', 'OFFLINE')
        folder = checkpoints/rel; folder.mkdir(parents=True, exist_ok=True)
        root = folder.parent
        owner = with_content_hash(dict(contract='LUKA_FULLSTAT_RECOVERY_SPEC/v1' if legacy else 'LUKA_FULLSTAT_FIXTURE_SPEC/v1', schema_version=1,
            root=str(root), counts=counts, source_commit='f'*40, final_test_accessed=False))
        write_immutable_json(root/'campaign_spec.json', owner)
        owners.setdefault(root, dict(owner=owner, jobs={}, commands={}))
        owners[root]['jobs'][folder.name] = str(100+index)
        owners[root]['commands'][folder.name] = ['sbatch', 'worker.sh']
        p = ps[index]; metrics = evaluate_probabilities(y, p)
        definitions[name] = rel, epoch, metrics['macro_ovr_auc']
        count = 10 if name == 'FINETUNED' else 20
        history = [dict(pass_number=i, update=i*100, validation=dict(metrics,
                    macro_ovr_auc=metrics['macro_ovr_auc']-(0 if i == epoch else .01))) for i in range(1, count+1)]
        report = with_content_hash(dict(contract='LUKA_FULLSTAT_FIXTURE_REPORT/v1', schema_version=1,
            parents=dict(prepared='a'*64), node=dict(coordinate='OFFLINE' if name == 'OFFLINE' else 'D000'),
            selected_pass=epoch, validation_history=history, validation=metrics, selected_weights_restored=True,
            baseline=dict(metrics, macro_ovr_auc=metrics['macro_ovr_auc']-.02), final_test_accessed=False))
        if legacy:
            report = with_content_hash(dict(report, foundation_sha256='a'*64, parents={}))
        write_immutable_json(folder/'training_report.json', report)
        (folder/'selected.pt').write_bytes(b'checkpoint fixture; never deserialized')
        atomic_publish_bytes(folder/'validation_predictions.npz', deterministic_npz_bytes(dict(
            identities=ids, labels=y, probabilities=p)))
        receipt = with_content_hash(dict(contract='LUKA_FULLSTAT_TASK/v1' if legacy else 'LUKA_FULLSTAT_FIXTURE_TASK/v1', schema_version=1,
            parents=dict(spec=owner['content_hash']), task_id=folder.name, source_commit='f'*40,
            job_id=str(100+index), report_hash=report['content_hash'], final_test_accessed=False,
            outputs=[file_ref(folder/f, root=root) for f in ('selected.pt', 'training_report.json', 'validation_predictions.npz')]))
        if legacy:
            receipt.pop('report_hash')
            receipt = with_content_hash(dict(receipt, dependencies={}, result=dict(report_sha256=report['content_hash'])))
        write_immutable_json(folder/('receipt.json' if legacy else 'task_receipt.json'), receipt)
    for root, item in owners.items():
        write_immutable_json(root/'submission/submission_ledger.json', build_submission_ledger(
            campaign_spec_sha256=item['owner']['content_hash'], jobs=item['jobs'], commands=item['commands'], dry_run=False))
    monkeypatch.setattr(s, 'MODELS', definitions)
    monkeypatch.setattr(s, 'snapshot', lambda: dict(commit='e'*40, files={}))
    return checkpoints


def replace_json(path, changes):
    value = json.loads(path.read_bytes()); value.update(changes)
    path.write_text(json.dumps(with_content_hash(value)), encoding='utf-8')


def test_authentication_and_no_test_or_raw_payload_reads(saved, monkeypatch):
    original = s.load_npz_arrays; opened = []
    def limited(path):
        assert Path(path).name == 'validation_predictions.npz'
        opened.append(path)
        return original(path)
    monkeypatch.setattr(s, 'load_npz_arrays', limited)
    models = s.authenticate(saved)
    assert len(opened) == len(models) == 7
    assert models['FINETUNED']['provenance']['selected_epoch'] == 6
    for name, model in models.items():
        expected = 'receipt.json' if name in ('M0HLT', 'OFFLINE') else 'task_receipt.json'
        assert Path(model['provenance']['receipt']['path']).name == expected
    assert not (saved/s.MODELS['M0HLT'][0]/'task_receipt.json').exists()


@pytest.mark.parametrize('name', ['M0HLT', 'OFFLINE', 'SIX_TEACHER', 'MULTI3_C', 'SUBCLASS', 'FINETUNED', 'SPLITHEAD'])
@pytest.mark.parametrize('mode', ['missing', 'wrong'])
def test_report_receipt_binding_is_required_for_each_producer(saved, name, mode):
    legacy = name in ('M0HLT', 'OFFLINE')
    path = saved/s.MODELS[name][0]/('receipt.json' if legacy else 'task_receipt.json')
    receipt = json.loads(path.read_bytes())
    if mode == 'missing':
        if legacy:
            receipt['result'].pop('report_sha256')
        else:
            receipt.pop('report_hash')
    elif legacy:
        receipt['result']['report_sha256'] = 'b'*64
    else:
        receipt['report_hash'] = 'b'*64
    path.write_text(json.dumps(with_content_hash(receipt)), encoding='utf-8')
    with pytest.raises(ValueError, match='report hash'):
        s.authenticate_model(saved, name)


@pytest.mark.parametrize('name', ['M0HLT', 'SPLITHEAD'])
def test_receipt_layout_is_explicit_not_an_existence_fallback(saved, name):
    folder = saved/s.MODELS[name][0]
    old, other = ('receipt.json', 'task_receipt.json') if name == 'M0HLT' else ('task_receipt.json', 'receipt.json')
    (folder/old).rename(folder/other)
    with pytest.raises(FileNotFoundError):
        s.authenticate_model(saved, name)


@pytest.mark.parametrize('failure', ['payload', 'ledger', 'role', 'selection', 'coordinate', 'duplicate', 'order'])
def test_bad_publications_fail_closed(saved, monkeypatch, failure):
    name = 'SUBCLASS'; folder = saved/s.MODELS[name][0]
    if failure == 'payload':
        with (folder/'validation_predictions.npz').open('ab') as f: f.write(b'corrupt')
    elif failure == 'ledger':
        replace_json(folder.parent/'submission/submission_ledger.json', dict(dry_run=True))
    elif failure == 'role':
        replace_json(folder/'training_report.json', dict(final_test_accessed=True))
    elif failure in ('selection', 'coordinate'):
        path = folder/'training_report.json'
        replace_json(path, dict(selected_pass=16) if failure == 'selection' else dict(node=dict(coordinate='OFFLINE')))
        receipt = json.loads((folder/'task_receipt.json').read_bytes())
        receipt['outputs'] = [file_ref(folder/f, root=folder.parent) for f in ('selected.pt', 'training_report.json', 'validation_predictions.npz')]
        receipt['report_hash'] = json.loads(path.read_bytes())['content_hash']
        replace_json(folder/'task_receipt.json', receipt)
    else:
        path = folder/'validation_predictions.npz'
        a = s.load_npz_arrays(path)
        if failure == 'duplicate': a['identities'][1] = a['identities'][0]
        else: a = {k: v[::-1].copy() for k, v in a.items()}
        path.write_bytes(deterministic_npz_bytes(a))
        rec = json.loads((folder/'task_receipt.json').read_bytes())
        rec['outputs'] = [file_ref(folder/f, root=folder.parent) for f in ('selected.pt', 'training_report.json', 'validation_predictions.npz')]
        replace_json(folder/'task_receipt.json', rec)
    with pytest.raises((ValueError, PermissionError)):
        s.authenticate(saved)


def test_full_grid_report_restart_and_changed_input_rejected(saved, tmp_path, monkeypatch):
    # Exercise publication end-to-end on a bounded grid; full-grid coverage is tested above.
    grid = [(10, 0, 0, 0, 0), (5, 5, 0, 0, 0), (2, 2, 2, 2, 2)]
    monkeypatch.setattr(s, 'weights_grid', lambda: grid)
    output = tmp_path/'analysis'
    report = s.run(saved, output, workers=1)
    assert report['prior_final_test_results_observed'] and report['final_test_accessed'] is False
    assert len(report['rows']) == 3 and len(report['details']) >= 7
    assert (output/'grid.csv').is_file() and (output/'results.txt').is_file()
    assert not (output/'running.claim').exists()
    assert s.run(saved, output, workers=1, resume=True) == report
    with pytest.raises(FileExistsError): s.run(saved, output, workers=1)
    table = output/'results.txt'; original = table.read_bytes()
    table.write_bytes(original+b'changed')
    with pytest.raises(ValueError): s.run(saved, output, workers=1, resume=True)
    table.write_bytes(original)
    candidate = s.candidate_path(output, grid[0])
    with candidate.open('ab') as f: f.write(b' ')
    with pytest.raises(ValueError): s.run(saved, output, workers=1, resume=True)


def test_interrupted_candidates_resume_and_parallel_matches_serial(tmp_path):
    y, ps = inputs(220)
    logs = np.log(np.stack(ps[2:]).astype(np.float64))
    # Deliberately fixed finite anchors isolate pooling/resume from noisy toy references.
    anchors = {cls: (1., 10.) for cls in s.OBJECTIVE_CLASSES}
    manifest = s.artifact('MANIFEST', fixture=True)
    w = (5, 5, 0, 0, 0)
    row = s.candidate(y, logs, w, [False]*5, anchors)
    first = tmp_path/'serial'
    write_immutable_json(s.candidate_path(first, w), s.artifact('CANDIDATE', parents=dict(manifest=manifest['content_hash']), row=row))
    rows = s.sweep(first, manifest, y, logs, [False]*5, anchors, workers=1)
    parallel = s.sweep(tmp_path/'parallel', manifest, y, logs, [False]*5, anchors, workers=2)
    assert len(rows) == 1001 and rows == parallel
    assert s.sweep(first, manifest, y, logs, [False]*5, anchors, workers=1) == rows
    with pytest.raises(ValueError, match='another sweep'):
        s.sweep(first, s.artifact('MANIFEST', fixture=False), y, logs, [False]*5, anchors, workers=1)
