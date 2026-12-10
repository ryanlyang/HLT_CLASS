"""Selection locks, real ROOT endpoints, paired statistics and submission failures."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, deterministic_npz_bytes, with_content_hash, write_immutable_json,
)
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.scouting.hcwdl_recovery import build_submission_ledger
from hlt_classification.luka_fullstat_ensemble_test import contracts as c, statistics as s
from hlt_classification.luka_fullstat_ensemble_test import inference as inf, registration as reg, submission as sub
from test_luka_fullstat import fullstat  # real tiny ROOT files and registered memberships


def lock_fixture(root):
    lock = c.artifact('FINALIST', parents={}, root=str(root.resolve()), source={}, protocol=c.protocol(),
        models={k: dict(epoch=e, validation_auc=a) for k, (e, a) in c.EXPECTED.items()}, final_test_accessed=False)
    execution = c.artifact('EXECUTION', parents=dict(finalist=lock['content_hash']),
        root=lock['root'], source={}, authorization=c.AUTHORIZE)
    proof = c.artifact('ACCEPTANCE', parents=dict(finalist=lock['content_hash'], execution=execution['content_hash']),
                        passed=True, final_test_accessed=False)
    return lock, execution, proof


def predictions(n=110, seed=4):
    y = np.arange(n, dtype=np.int64) % 11
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(11), size=(5, n))
    return y, p


@pytest.fixture
def restored_raw(fullstat, tmp_path):
    import shutil
    original, froot, foundation = fullstat
    restored = tmp_path/'restored scratch container'
    shutil.copytree(original/'raw', restored/'raw')
    return original, restored, froot, foundation


def test_restored_raw_binding_uses_original_bytes_without_particle_access(restored_raw, monkeypatch):
    from hlt_classification.luka_fullstat_ensemble_test import raw_source
    import uproot
    original, restored, _, foundation = restored_raw
    monkeypatch.setattr(uproot, 'open', lambda *a, **k: pytest.fail('must only hash raw bytes'))
    proof = raw_source.bind(restored, original_container=original, foundation=foundation)
    raw_source.verify(proof, container=restored, original_container=original, foundation=foundation)
    assert not (restored/'source.txt').exists() and not (restored/'source.sha256').exists()
    assert proof['files'] == raw_source.inventory(foundation)
    assert proof['parents']['foundation'] == foundation['content_hash']
    assert proof['container'] == str(restored.resolve())
    assert proof['original_container'] == str(original)


@pytest.mark.parametrize('damage', ['missing', 'changed_same_size', 'changed_size'])
def test_restore_rejects_bad_bytes_before_any_decoding(restored_raw, damage, monkeypatch):
    from hlt_classification.luka_fullstat_ensemble_test import raw_source
    import uproot
    original, restored, _, foundation = restored_raw
    path = restored/'raw'/foundation['files'][0]['path']
    if damage == 'missing':
        path.unlink()
    elif damage == 'changed_size':
        path.write_bytes(path.read_bytes()+b'!')
    else:
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0] ^ 1])+raw[1:])
    monkeypatch.setattr(uproot, 'open', lambda *a, **k: pytest.fail('must reject before ROOT decoding'))
    with pytest.raises((ValueError, FileNotFoundError)):
        raw_source.bind(restored, original_container=original, foundation=foundation)


@pytest.mark.parametrize('change', ['container', 'original_container', 'foundation', 'files', 'decoded'])
def test_restore_rejects_rehashed_location_or_identity_substitution(restored_raw, change):
    from hlt_classification.luka_fullstat_ensemble_test import raw_source
    original, restored, _, foundation = restored_raw
    proof = raw_source.bind(restored, original_container=original, foundation=foundation)
    if change in ('container', 'original_container'):
        proof[change] = str(restored.parent/'other')
    elif change == 'foundation':
        proof['parents']['foundation'] = 'f'*64
    elif change == 'decoded':
        proof['particle_decoding_performed'] = True
    else:
        proof['files'][0]['sha256'] = 'f'*64
    with pytest.raises(ValueError, match='binding differs'):
        raw_source.verify(with_content_hash(proof), container=restored,
                          original_container=original, foundation=foundation)


def test_restored_raw_decodes_identical_validation_endpoints(restored_raw):
    from hlt_classification.luka_fullstat import data, cache
    from hlt_classification.luka_fullstat_ensemble_test import raw_source
    original, restored, froot, foundation = restored_raw
    raw_source.bind(restored, original_container=original, foundation=foundation)
    _, members = data.load(froot)
    for record, member in zip(foundation['files'], members):
        entries = np.flatnonzero(member['roles'] == 1)[:2]
        views = [list(inf.decode_entries(data.authenticate_source(folder, record), record, member,
                      entries, cache.conventions(foundation['content_hash']), role=1))
                 for folder in (original, restored)]
        assert len(views[0]) == len(views[1]) == len(entries)
        for left, right in zip(*views):
            for name in ('hlt', 'offline'):
                for field in ('features', 'vectors'):
                    np.testing.assert_array_equal(getattr(left[name], field), getattr(right[name], field))
            for field in ('label', 'identity'):
                np.testing.assert_array_equal(left[field], right[field])


@pytest.mark.parametrize('change', ['weight', 'epoch', 'authorization', 'parent', 'acceptance', 'protocol'])
def test_changed_lock_cannot_decode_test(tmp_path, change, monkeypatch):
    lock, execution, proof = lock_fixture(tmp_path)
    if change == 'weight':
        lock['protocol']['ensemble']['SIX_TEACHER'] = .6
        lock = with_content_hash(lock)
    elif change == 'epoch':
        lock['models']['SIX_TEACHER']['epoch'] = 18
        lock = with_content_hash(lock)
    elif change == 'authorization':
        execution['authorization'] = 'training_only'
        execution = with_content_hash(execution)
    elif change == 'parent':
        execution['parents']['finalist'] = 'e'*64
        execution = with_content_hash(execution)
    elif change == 'protocol':
        lock['protocol']['edges'] = [200, 4000]
        lock = with_content_hash(lock)
    else:
        proof['passed'] = False
        proof = with_content_hash(proof)
    import uproot
    monkeypatch.setattr(uproot, 'open', lambda *a, **k: pytest.fail('must reject before opening ROOT'))
    with pytest.raises((PermissionError, ValueError)):
        list(inf.decode_entries('absent', {}, {'roles': np.array([2])}, [0], {}, role=2,
                                permission=(lock, execution, proof)))


@pytest.mark.parametrize('role', [0, 2, 3])
def test_missing_permission_does_not_read_any_particles(role, monkeypatch):
    import uproot
    monkeypatch.setattr(uproot, 'open', lambda *a, **k: pytest.fail('unauthorized read'))
    with pytest.raises(PermissionError):
        list(inf.decode_entries('missing', {}, {}, [0], {}, role=role))


def test_real_root_only_authorized_test_spans(fullstat, tmp_path, monkeypatch):
    from hlt_classification.luka_fullstat import data, cache
    container, foundation_root, foundation = fullstat
    _, members = data.load(foundation_root)
    permission = lock_fixture(tmp_path)
    import uproot
    original = uproot.behaviors.TBranch.HasBranches.arrays
    requested = []
    for record, member in zip(foundation['files'], members):
        entries = np.flatnonzero(member['roles'] == 2)
        if not len(entries):
            continue
        def checked(tree, *args, **kwargs):
            lo, hi = kwargs['entry_start'], kwargs['entry_stop']
            assert np.all(member['roles'][lo:hi] == 2)
            requested.extend(range(lo, hi))
            return original(tree, *args, **kwargs)
        with monkeypatch.context() as m:
            m.setattr(uproot.behaviors.TBranch.HasBranches, 'arrays', checked)
            rows = list(inf.decode_entries(data.authenticate_source(container, record), record, member, entries,
                cache.conventions(foundation['content_hash']), role=2, permission=permission))
        assert len(rows) == len(entries)
        assert [r['label'] for r in rows] == member['labels'][entries].tolist()
        assert all(r['hlt'].features.shape == (2, 17) and r['offline'].features.shape == (3, 17) for r in rows)
    assert len(requested) == foundation['counts']['final_test']


def test_role_mix_rejected_before_io(fullstat, tmp_path, monkeypatch):
    from hlt_classification.luka_fullstat import data
    _, foundation_root, _ = fullstat
    foundation, members = data.load(foundation_root)
    m = members[0]
    wrong = np.flatnonzero(m['roles'] != 2)[:1]
    with pytest.raises(PermissionError):
        list(inf.decode_entries('missing', foundation['files'][0], m, wrong, {}, role=2, permission=lock_fixture(tmp_path)))


@pytest.mark.parametrize('efficiency', [.3, .5])
def test_bootstrap_multiplicities_equal_literal_resampling_with_ties(efficiency):
    y = np.array([0]*7+[1]*5)
    p = np.zeros((12, 11))
    p[:, 1] = [.1, .2, .2, .4, .5, .7, .9, .2, .4, .4, .7, .9]
    p[:, 0] = 1-p[:, 1]
    sw = np.array([0, 2, 1, 0, 2])
    bw = np.array([1, 0, 2, 1, 0, 0, 3])
    got = s.weighted_rejection(s.score_orders(y, p, 1), sw, bw, efficiency)
    sig = np.repeat(p[y == 1, 1], sw)
    bg = np.repeat(p[y == 0, 1], bw)
    threshold = np.sort(sig)[::-1][math.ceil(len(sig)*efficiency)-1]
    passing = int(np.count_nonzero(bg >= threshold))
    assert got['threshold'] == threshold
    assert got['qcd_passing'] == passing
    assert got['rejection'] == len(bg)/passing
    assert got['achieved_efficiency'] == np.mean(sig >= threshold)


def test_censored_and_missing_class_are_not_infinity_or_zero_error():
    y = np.array([0, 0, 1, 1])
    p = np.zeros((4, 11)); p[:, 0] = [.9, .8, .1, .1]; p[:, 1] = 1-p[:, 0]
    point = s.weighted_rejection(s.score_orders(y, p, 1), np.ones(2, int), np.ones(2, int), .5)
    assert point['censored'] and point['rejection'] is None
    assert point['fixed_threshold_rejection_lower95'] == pytest.approx(1/(1-.05**.5))
    result, _ = s.rejection_bootstrap(y, np.stack([p]*5), resamples=20)
    row = result['classes']['X_cc']['R50']['models']['ENSEMBLE']
    assert row['signal_count'] == 0 and row['recovery_uncertainty']['ci95'] is None
    assert s.interval([1, 2, np.nan])['ci95'] is None


def test_empty_bin_and_nonpositive_anchor_gap_are_preserved():
    result, _ = s.rejection_bootstrap(np.array([], np.int64), np.empty((5, 0, 11)), resamples=20)
    assert result['counts'] == [0]*11
    assert result['classes']['X_bb']['R50']['models']['ENSEMBLE']['rejection'] is None
    draws = np.array([[10., 9., 11., 12., 13.], [10., 10., 11., 12., 13.]])
    assert np.isnan(s.recovery_samples(draws)).all()


def test_paired_identical_models_have_exact_zero_difference_uncertainty():
    y, p = predictions()
    p[:] = p[0]
    result, draws = s.rejection_bootstrap(y, p, resamples=30)
    np.testing.assert_equal(draws[:, 0], draws[:, 4])
    summary = s.influence_summary(y, p)
    for metric in ('auc', 'accuracy'):
        cov = np.asarray(summary['metrics'][metric]['covariance'])
        assert cov[0, 0]+cov[4, 4]-2*cov[0, 4] == pytest.approx(0, abs=1e-17)
        assert summary['metrics'][metric]['models']['ENSEMBLE']['recovery_uncertainty'] is None


def test_auc_matches_sklearn_and_influence_finite_difference_including_ties():
    y, p = predictions(n=220)
    p = np.round(p[0], 2); p /= p.sum(1, keepdims=True)
    auc, influence = s.auc_influence(y, p)
    assert auc == pytest.approx(roc_auc_score(y, p, multi_class='ovr', average='macro'), abs=1e-14)
    eps = 1e-4
    weights = np.ones(len(y)); weights[0] += eps; weights[11] -= eps
    changed = roc_auc_score(y, p, multi_class='ovr', average='macro', sample_weight=weights)
    assert (changed-auc)/eps == pytest.approx(influence[0]-influence[11], abs=1e-9)


def test_accuracy_stratified_covariance_matches_analytic_binomial():
    y, p = predictions(220)
    result = s.influence_summary(y, p)
    correct = p[0].argmax(1) == y
    expected = sum(np.var(correct[y == i])*np.count_nonzero(y == i) for i in range(11))/len(y)**2
    got = result['metrics']['accuracy']['covariance'][0][0]
    assert got == pytest.approx(expected)


def test_logit_pooling_is_geometric_not_arithmetic_probability_average():
    logits = np.array([[[3., 1., -2.]], [[-1., 2., 0.]]])
    component = np.exp(logits-logits.max(2, keepdims=True)); component /= component.sum(2, keepdims=True)
    geometric = np.sqrt(component[0]*component[1]); geometric /= geometric.sum(1, keepdims=True)
    np.testing.assert_allclose(s.ensemble(logits), geometric, rtol=1e-14)
    assert not np.allclose(s.ensemble(logits), component.mean(0))


def test_native_input_parity_and_no_offline_leakage(fullstat, tmp_path):
    import torch
    from hlt_classification.jetclass2_delphes.model import DelphesParticleTransformer
    from hlt_classification.jetclass2_delphes.cache import RamCache
    from hlt_classification.jetclass2_delphes.runner import predict
    from hlt_classification.luka_fullstat import data, cache
    from hlt_classification.luka_fullsim.preflight_cache import _block
    torch.set_num_threads(1)
    container, froot, foundation = fullstat
    _, members = data.load(froot)
    fi = next(i for i, m in enumerate(members) if np.any(m['roles'] == 1))
    record, member = foundation['files'][fi], members[fi]
    entries = np.flatnonzero(member['roles'] == 1)[:4]
    rows = list(inf.decode_entries(data.authenticate_source(container, record), record, member, entries,
                                  cache.conventions(foundation['content_hash']), role=1))
    net = DelphesParticleTransformer().eval()
    models = {n: net for n in c.MODELS}
    got = inf.predict_rows(models, rows, {n:128 for n in c.MODELS}, device='cpu')
    for index, side in ((0, 'hlt'), (1, 'offline')):
        oldrows = [(SimpleNamespace(identity=r['identity'].tobytes().hex(), label=r['label']), r[side]) for r in rows]
        oldcache = RamCache([_block(0, oldrows)], role='validation', coordinate_name='D000', foundation_sha256='a'*64)
        np.testing.assert_array_equal(got['probabilities'][index], predict(net, oldcache, device='cpu', batch_size=128))
    changed = deepcopy(rows)
    for r in changed:
        r['offline'].features[:] *= 2
        r['label'], r['pt'] = (r['label']+1) % 11, r['pt']+100
    other = inf.predict_rows(models, changed, {n:128 for n in c.MODELS}, device='cpu')
    np.testing.assert_array_equal(got['probabilities'][[0, 2, 3, 4]], other['probabilities'][[0, 2, 3, 4]])


def test_shard_tamper_and_role_identity_rejected(fullstat, tmp_path):
    from hlt_classification.luka_fullstat import data
    from hlt_classification.luka_fullstat.contracts import identity
    _, froot, foundation = fullstat
    _, members = data.load(froot)
    lock, execution, proof = lock_fixture(tmp_path)
    proof_path = tmp_path/'acceptance.json'; write_immutable_json(proof_path, proof)
    key, fi, entries = next(inf.expected_shards(foundation, members))
    record, member = foundation['files'][fi], members[fi]
    arrays = dict(identities=np.array([np.frombuffer(bytes.fromhex(identity(record, int(e))), np.uint8) for e in entries]),
        labels=member['labels'][entries].astype(np.int64), offline_pt=member['jet_pt'][entries].astype(float),
        probabilities=np.full((5, len(entries), 11), 1/11))
    folder = tmp_path/'predictions'/key
    payload = folder/'predictions.npz'; atomic_publish_bytes(payload, deterministic_npz_bytes(arrays))
    receipt = c.artifact('SHARD', parents=dict(finalist=lock['content_hash'], execution=execution['content_hash']),
        key=key, rows=len(entries), payload=file_ref(payload, root=tmp_path),
        acceptance=file_ref(proof_path, root=tmp_path), final_test_accessed=True)
    write_immutable_json(folder/'receipt.json', receipt)
    assert inf.check_shard(tmp_path, key, lock, execution, record, member, entries) == receipt
    with pytest.raises(ValueError):
        inf.check_shard(tmp_path, key, lock, execution, record, member, entries[::-1])
    payload.write_bytes(payload.read_bytes()+b'corrupt')
    with pytest.raises(ValueError):
        inf.check_shard(tmp_path, key, lock, execution, record, member, entries)


def test_submission_uses_no_gpu_for_report_and_exact_dependency(tmp_path, monkeypatch):
    root = tmp_path/'evaluation'; root.mkdir()
    lock, execution, _ = lock_fixture(root)
    lock['source'] = dict(project=str(tmp_path), commit='f'*40, runtime_files={})
    lock = with_content_hash(lock)
    execution.update(parents=dict(finalist=lock['content_hash']), source=lock['source'], runtime=str(tmp_path/'env'),
                     commands=sub.command_templates(root, tmp_path, tmp_path/'env'))
    execution = with_content_hash(execution)
    write_immutable_json(root/'finalist_lock.json', lock); write_immutable_json(root/'execution_lock.json', execution)
    monkeypatch.setattr(reg, 'check_inputs', lambda *a: None)
    calls = []
    def runner(args, **kw):
        calls.append(args)
        if args[0] == 'scontrol':
            return SimpleNamespace(stdout='ClusterName = slurmctld\n', stderr='', returncode=0)
        if '--test-only' in args:
            return SimpleNamespace(stdout='estimated', stderr='', returncode=0)
        n = 101 if any('job-name=lukafset_infer' in a for a in args) else 102
        return SimpleNamespace(stdout=str(n)+'\n', stderr='', returncode=0)
    monkeypatch.setattr(sub.subprocess, 'run', runner)
    ledger = sub.submit(root, authorization=c.AUTHORIZE)
    assert ledger['jobs'] == dict(infer='101', report='102')
    assert '--dependency=afterok:101' in calls[-1]
    assert not any(a.startswith('--gres=') for a in calls[-1])
    with pytest.raises(FileExistsError):
        sub.submit(root, authorization=c.AUTHORIZE)


@pytest.mark.parametrize('change', [None, 'hash', 'contract', 'schema', 'commands', 'job', 'parent', 'superseded'])
def test_historical_ledger_uses_its_registered_validator(tmp_path, change):
    ledger = build_submission_ledger(campaign_spec_sha256='a'*64,
        jobs=dict(train='100'), commands=dict(train=['sbatch', 'worker.sh']), dry_run=False)
    original = deepcopy(ledger)
    if change == 'hash':
        ledger['jobs']['train'] = '101'
    elif change == 'contract':
        ledger['contract'] = 'UNREGISTERED_LEDGER/v2'
    elif change == 'schema':
        ledger['schema_version'] = 1
    elif change == 'commands':
        ledger['commands'] = {}
    elif change == 'job':
        ledger['jobs']['train'] = 'not-a-job-id'
    elif change == 'parent':
        ledger['parent_ledger_sha256'] = 'b'*64
    elif change == 'superseded':
        ledger['superseded_jobs'] = {'unknown_task': '99'}
    if change != 'hash':
        ledger = with_content_hash(ledger)
    path = tmp_path/'ledger.json'
    write_immutable_json(path, ledger)
    if change is not None:
        with pytest.raises(ValueError):
            c.read_historical_ledger(path)
        return
    assert c.read_historical_ledger(path) == original
    assert original['contract'] == 'HCWDL_SUBMISSION_LEDGER/v2'
    assert original['schema_version'] == 2
    # This repair must not relax the schema of the new evaluator's own records.
    with pytest.raises(ValueError, match='schema version'):
        c.read(path)
    new = c.artifact('SUBMISSION', parents={}, jobs=dict(infer='101'))
    write_immutable_json(tmp_path/'new.json', new)
    assert c.read(tmp_path/'new.json', 'SUBMISSION') == new
    with pytest.raises(ValueError):
        c.read_historical_ledger(tmp_path/'new.json')


@pytest.mark.parametrize('name', list(c.MODELS))
def test_authenticate_historical_selection_and_reject_stale_payload(tmp_path, monkeypatch, name):
    from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
    y, p = predictions(110)
    folder = tmp_path/'train_model'; folder.mkdir()
    arrays = dict(identities=np.arange(110*32, dtype=np.uint8).reshape(110, 32),
                  labels=y, probabilities=p[0].astype(np.float32))
    atomic_publish_bytes(folder/'validation_predictions.npz', deterministic_npz_bytes(arrays))
    (folder/'selected.pt').write_bytes(b'fixture checkpoint; no model deserialization')
    metrics = evaluate_probabilities(y, arrays['probabilities'])
    epoch = c.EXPECTED[name][0]
    monkeypatch.setattr(c, 'EXPECTED', dict(c.EXPECTED, **{name: (epoch, metrics['macro_ovr_auc'])}))
    counts = dict(train=3000000, validation=110, final_test=1500000, unused=105325)
    monkeypatch.setattr(reg, 'COUNTS', counts)
    owner = with_content_hash(dict(contract='HISTORICAL_SPEC/v1', schema_version=1, root=str(tmp_path),
                                  counts=counts, source_commit='f'*40, training_recipe=dict(inference_batch_size=256)))
    write_immutable_json(tmp_path/'campaign_spec.json', owner)
    history = []
    for i in range(1, 21):
        v = dict(metrics)
        if i != epoch:
            v['macro_ovr_auc'] -= .01
        history.append(dict(pass_number=i, update=i*100, validation=v))
    report = with_content_hash(dict(contract='HISTORICAL_REPORT/v1', schema_version=1,
        parents=dict(prepared='a'*64), selected_pass=epoch, validation_history=history,
        validation=metrics, selected_weights_restored=True))
    write_immutable_json(folder/'training_report.json', report)
    receipt = with_content_hash(dict(contract='HISTORICAL_TASK/v1', schema_version=1,
        parents=dict(spec=owner['content_hash']), source_commit=owner['source_commit'], task_id=folder.name,
        job_id='100', outputs=[file_ref(folder/f, root=tmp_path) for f in
                              ('selected.pt', 'training_report.json', 'validation_predictions.npz')]))
    write_immutable_json(folder/'receipt.json', receipt)
    ledger_path = tmp_path/'submission/submission_ledger.json'
    ledger = build_submission_ledger(campaign_spec_sha256=owner['content_hash'],
        jobs={folder.name: '100'}, commands={folder.name: ['sbatch', 'worker.sh']}, dry_run=False)
    write_immutable_json(ledger_path, ledger)
    refs = {key: file_ref(folder/file) for key, file in (
        ('checkpoint', 'selected.pt'), ('report', 'training_report.json'),
        ('predictions', 'validation_predictions.npz'), ('receipt', 'receipt.json'))}
    item, actual = reg.authenticate_model(name, refs, 'a'*64)
    assert item['epoch'] == epoch and item['batch_size'] == 256
    np.testing.assert_array_equal(actual['labels'], y)
    # Valid v2 ledgers still have to bind this campaign and this accepted fit.
    for fields in (dict(dry_run=True), dict(jobs={folder.name: '101'}),
                   dict(campaign_spec_sha256='b'*64)):
        ledger_path.write_text(json.dumps(with_content_hash(dict(ledger, **fields))), encoding='utf-8')
        with pytest.raises(ValueError, match='scheduler binding'):
            reg.authenticate_model(name, refs, 'a'*64)
    ledger_path.write_text(json.dumps(ledger), encoding='utf-8')
    with pytest.raises(ValueError, match='population'):
        reg.authenticate_model(name, refs, 'b'*64)
    (folder/'selected.pt').write_bytes(b'changed')
    with pytest.raises(ValueError):
        reg.authenticate_model(name, refs, 'a'*64)


def test_completed_shards_to_immutable_report_and_restart(fullstat, tmp_path, monkeypatch):
    from contextlib import nullcontext
    from hlt_classification.luka_fullstat import data
    from hlt_classification.luka_fullstat.contracts import identity
    from hlt_classification.jetclass2_delphes.model import installed_environment
    from hlt_classification.luka_fullstat_ensemble_test import reporting as rep
    _, froot, foundation = fullstat
    _, members = data.load(froot)
    root = tmp_path/'evaluation'; root.mkdir()
    protocol = c.protocol()
    protocol.update(expected_rows=foundation['counts']['final_test'], resamples=20)
    monkeypatch.setattr(c, 'protocol', lambda: deepcopy(protocol))
    lock, execution, proof = lock_fixture(root)
    execution['environment'] = installed_environment()
    execution = with_content_hash(execution)
    proof['parents']['execution'] = execution['content_hash']; proof = with_content_hash(proof)
    for filename, obj in (('finalist_lock.json', lock), ('execution_lock.json', execution), ('acceptance.json', proof)):
        write_immutable_json(root/filename, obj)
    rng = np.random.default_rng(9)
    refs = []
    for key, fi, entries in inf.expected_shards(foundation, members):
        record, member = foundation['files'][fi], members[fi]
        arrays = dict(identities=np.array([np.frombuffer(bytes.fromhex(identity(record, int(e))), np.uint8) for e in entries]),
            labels=member['labels'][entries].astype(np.int64), offline_pt=member['jet_pt'][entries].astype(float),
            probabilities=rng.dirichlet(np.ones(11), size=(5, len(entries))))
        folder = root/'predictions'/key
        atomic_publish_bytes(folder/'predictions.npz', deterministic_npz_bytes(arrays))
        receipt = c.artifact('SHARD', parents=dict(finalist=lock['content_hash'], execution=execution['content_hash']),
            key=key, rows=len(entries), payload=file_ref(folder/'predictions.npz', root=root),
            acceptance=file_ref(root/'acceptance.json', root=root), final_test_accessed=True)
        write_immutable_json(folder/'receipt.json', receipt)
        refs.append(file_ref(folder/'receipt.json', root=root))
    manifest = c.artifact('PREDICTIONS', parents=dict(finalist=lock['content_hash'], execution=execution['content_hash']),
                          rows=protocol['expected_rows'], shards=refs, final_test_accessed=True)
    write_immutable_json(root/'prediction_manifest.json', manifest)
    monkeypatch.setattr(sub, 'worker_identity', lambda *a: '100')
    monkeypatch.setattr(inf, 'exclusive', lambda *a: nullcontext())
    monkeypatch.setattr(reg, 'check_inputs', lambda *a: (foundation, members))
    class LocalPool:
        def __init__(self, *, initializer, initargs, **kw): initializer(*initargs)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def map(self, fn, args): return map(fn, args)
    monkeypatch.setattr(rep, 'ProcessPoolExecutor', LocalPool)
    report = rep.run(root)
    before = (root/'results.csv').read_bytes()
    assert report['final_test_accessed'] is True
    assert not report['event_independence_verified'] and not report['training_seed_uncertainty_measured']
    assert len(report['populations']) == 8
    assert report['selected_epochs']['SIX_TEACHER'] == 17
    # A finished statistical population is authenticated and reused on restart.
    monkeypatch.setattr(s, 'rejection_bootstrap', lambda *a, **k: pytest.fail('should reuse completed statistics'))
    assert rep.run(root) == report
    assert (root/'results.csv').read_bytes() == before
    # Even a hash-valid manifest cannot omit or repeat a chunk.
    manifest['shards'] = refs+refs[:1]
    (root/'prediction_manifest.json').unlink()
    write_immutable_json(root/'prediction_manifest.json', with_content_hash(manifest))
    with pytest.raises(ValueError, match='omits, repeats or reorders'):
        rep.run(root)


@pytest.fixture
def preserved_admission(fullstat, tmp_path, monkeypatch):
    """Real scalar foundation plus the persisted historical admission graph."""
    from hlt_classification.luka_fullstat.contracts import artifact
    from hlt_classification.luka_fullstat.cache import conventions
    from hlt_classification.luka_fullstat.recipe import recipe
    from hlt_classification.luka_fullstat_embedding_sweep.contracts import artifact as anchor_artifact
    from hlt_classification.luka_fullstat_ensemble_test import preparation as prep
    container, old_root, old = fullstat
    monkeypatch.setattr(prep, 'COUNTS', old['counts'])
    original_root, recovered = tmp_path/'original', tmp_path/'recovery'
    cache_path = tmp_path/'purged_scratch/cache_manifest.json'
    original = artifact('GATE', root=str(original_root), counts=old['counts'], transfer=old['transfer'],
        expected_raw_rows=old['raw_entries'], source_records=[{k: r[k] for k in ('path', 'sha256', 'category')}
        for r in old['files']], cache_root=str(cache_path.parent), container=str(container))
    original_path = original_root/'gate_spec.json'
    write_immutable_json(original_path, original)
    foundation = with_content_hash(dict(old, parents=dict(gate=original['content_hash'])))
    froot = original_root/'foundation'
    for record in foundation['files']:
        relative = record['membership']['path']
        atomic_publish_bytes(froot/relative, (old_root/relative).read_bytes())
    write_immutable_json(froot/'foundation.json', foundation)
    cache = artifact('CACHE', parents=dict(gate=original['content_hash'], foundation=foundation['content_hash']),
        conventions=conventions(foundation['content_hash']), final_test_accessed=False)
    gate = artifact('RECOVERY_GATE', parents=dict(original_gate=original['content_hash'], foundation=foundation['content_hash']),
        root=str(recovered), counts=old['counts'], source_commit='f'*40, source_snapshot=dict(content_hash='b'*64),
        cache_root=str(cache_path.parent), container=str(container), original_gate=file_ref(original_path),
        foundation=file_ref(froot/'foundation.json'))
    gate_path = recovered/'gate_spec.json'; write_immutable_json(gate_path, gate)
    preflight = artifact('PREFLIGHT', parents=dict(gate=gate['content_hash'], cache=cache['content_hash']),
        counts=old['counts'], source_snapshot=gate['source_snapshot'], recipe=recipe(128), job_id='100',
        technical_checks_passed=True, checkpoint_probability_roundtrip=True, resource_envelope_ok=True,
        fits_registered_walltime=True, scientific_fit=False, final_test_accessed=False)
    preflight_path = recovered/'preflight/preflight.json'; write_immutable_json(preflight_path, preflight)
    ledger_path = recovered/'gate_submission/submission_ledger.json'
    ledger = build_submission_ledger(campaign_spec_sha256=gate['content_hash'],
        jobs=dict(preflight='100'), commands=dict(preflight=['sbatch', 'worker.sh']), dry_run=False)
    write_immutable_json(ledger_path, ledger)
    science = artifact('RECOVERY_SPEC', parents=dict(gate=gate['content_hash'], cache=cache['content_hash'],
        preflight=preflight['content_hash']), root=str(recovered/'science'), counts=old['counts'],
        prepared_sha256=cache['content_hash'], foundation_root=str(froot), cache_root=str(cache_path.parent),
        gate=file_ref(gate_path), preflight=file_ref(preflight_path), gate_ledger=file_ref(ledger_path),
        training_recipe=recipe(128), source_commit=gate['source_commit'], source_snapshot=gate['source_snapshot'])
    science_path = recovered/'science/campaign_spec.json'; write_immutable_json(science_path, science)
    anchor = anchor_artifact('ANCHOR', parents=dict(parent=science['content_hash']), spec=file_ref(science_path),
        evidence=dict(prepared=cache['content_hash'], foundation_root=str(froot),
            cache_root=str(cache_path.parent), foundation_gate=original['content_hash'], raw_container=str(container)))
    return SimpleNamespace(anchor=anchor, foundation=foundation, cache=cache, cache_path=cache_path,
                           preflight_path=preflight_path, ledger_path=ledger_path, froot=froot)


def test_missing_scratch_manifest_uses_bound_home_records(preserved_admission, monkeypatch):
    from hlt_classification.luka_fullstat_ensemble_test import preparation as prep
    import uproot
    monkeypatch.setattr(uproot, 'open', lambda *a, **k: pytest.fail('metadata-only binding must not open ROOT'))
    a = preserved_admission
    assert not a.cache_path.parent.exists()
    proof = prep.binding(a.anchor, a.foundation)
    assert proof['mode'] == 'preserved_admission_only'
    assert proof['prepared_hash'] == a.cache['content_hash']
    assert proof['historical_cache_payloads_reverified'] is False
    assert proof['final_test_accessed'] is False
    assert set(proof['references']) == {'science', 'gate', 'original_gate', 'foundation', 'preflight', 'gate_ledger'}
    prep.verify(proof, a.anchor, a.foundation)
    assert not a.cache_path.parent.exists(), 'must not fabricate a replacement cache'
    # The chosen route is frozen, even if a manifest is later restored.
    write_immutable_json(a.cache_path, a.cache)
    prep.verify(proof, a.anchor, a.foundation)


def test_existing_cache_is_checked_and_not_silently_bypassed(preserved_admission):
    from hlt_classification.luka_fullstat_ensemble_test import preparation as prep
    a = preserved_admission
    write_immutable_json(a.cache_path, a.cache)
    proof = prep.binding(a.anchor, a.foundation)
    assert proof['mode'] == 'admission_and_cache_metadata'
    a.cache_path.write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        prep.binding(a.anchor, a.foundation)
    with pytest.raises(ValueError):
        prep.verify(proof, a.anchor, a.foundation)
    a.cache_path.unlink()
    with pytest.raises(FileNotFoundError):
        prep.verify(proof, a.anchor, a.foundation)


def test_unreadable_cache_parent_is_not_treated_as_absence(preserved_admission, monkeypatch):
    from hlt_classification.luka_fullstat_ensemble_test import preparation as prep
    a = preserved_admission
    original = Path.lstat
    def stat(path, *args, **kwargs):
        if path == a.cache_path:
            raise PermissionError('unreadable parent')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'lstat', stat)
    with pytest.raises(PermissionError, match='unreadable'):
        prep.binding(a.anchor, a.foundation)


@pytest.mark.parametrize('change', ['prepared', 'foundation_gate', 'raw_container', 'preflight_missing', 'ledger_corrupt'])
def test_preserved_admission_rejects_wrong_or_missing_evidence(preserved_admission, change):
    from hlt_classification.luka_fullstat_ensemble_test import preparation as prep
    a = preserved_admission
    anchor = deepcopy(a.anchor)
    if change in ('prepared', 'foundation_gate', 'raw_container'):
        anchor['evidence'][change] = 'wrong'
        anchor = with_content_hash(anchor)
    elif change == 'preflight_missing':
        a.preflight_path.unlink()
    else:
        a.ledger_path.write_bytes(b'bad')
    with pytest.raises((ValueError, FileNotFoundError)):
        prep.binding(anchor, a.foundation)


@pytest.mark.parametrize('relocated', [False, True])
def test_worker_rechecks_frozen_admission_without_cache(preserved_admission, tmp_path, monkeypatch, relocated):
    from hlt_classification.luka_fullstat import data
    from hlt_classification.luka_fullstat_ensemble_test import preparation as prep
    a = preserved_admission
    proof = prep.binding(a.anchor, a.foundation)
    six = c.artifact('FIXTURE', parents={}, anchor=a.anchor)
    six_path = tmp_path/'six.json'; write_immutable_json(six_path, six)
    lock = dict(source={}, six_spec=file_ref(six_path), models={}, foundation=dict(
        foundation=file_ref(a.froot/'foundation.json'), prepared_binding=proof,
        memberships=[file_ref(a.froot/r['membership']['path']) for r in a.foundation['files']]))
    if relocated:
        import shutil
        from hlt_classification.luka_fullstat_ensemble_test import raw_source
        original = a.anchor['evidence']['raw_container']
        restored = tmp_path/'scratch restore'
        shutil.copytree(Path(original)/'raw', restored/'raw')
        lock.update(raw_container=str(restored), raw_source_binding=raw_source.bind(
            restored, original_container=original, foundation=a.foundation))
    monkeypatch.setattr(reg, 'check_source', lambda *a: None)
    result, members = reg.check_inputs(lock)
    assert result == a.foundation
    assert sum(np.count_nonzero(m['roles'] == 2) for m in members) == a.foundation['counts']['final_test']
    if relocated:
        changed = deepcopy(lock)
        changed.pop('raw_source_binding')
        with pytest.raises(ValueError, match='without a binding'):
            reg.check_inputs(changed)
        # Worker rejects a raw file removed since registration before acceptance.
        raw = restored/'raw'/a.foundation['files'][0]['path']
        saved = raw.read_bytes()
        raw.unlink()
        with pytest.raises(FileNotFoundError):
            reg.check_inputs(lock)
        raw.write_bytes(saved)
    a.preflight_path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        reg.check_inputs(lock)
