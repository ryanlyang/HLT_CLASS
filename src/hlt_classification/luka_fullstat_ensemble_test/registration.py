"""Authenticate frozen outputs without requiring discarded TRAIN target banks."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import (
    load_npz_arrays, sha256_file, write_immutable_json,
)
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
from hlt_classification.jetclass2_delphes.runner import selection_key
from hlt_classification.luka_fullstat import data
from hlt_classification.luka_fullstat.contracts import COUNTS, identity
from . import contracts as c


def git(project, *args):
    return subprocess.run(['git', '-C', str(project), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def source(project, commit):
    project = Path(project).resolve(strict=True)
    if (git(project, 'rev-parse', 'HEAD') != commit or len(commit) != 40
            or git(project, 'status', '--porcelain', '--untracked-files=all')):
        raise ValueError('Use a clean, exact committed worktree')
    git(project, 'merge-base', '--is-ancestor', commit, 'origin/main')
    names = git(project, 'ls-files', 'src', 'scripts', 'sbatch').splitlines()
    hashes = {n: sha256_file(project/n) for n in names if n.endswith(('.py', '.sh'))}
    if not any(n.startswith('src/hlt_classification/luka_fullstat_ensemble_test/') for n in hashes):
        raise ValueError('Evaluator must be committed')
    return dict(project=str(project), commit=commit, runtime_files=hashes)


def check_source(snapshot):
    if source(snapshot['project'], snapshot['commit']) != snapshot:
        raise ValueError('Execution source changed')


def owner_of(report_path):
    # Scientific roots can be root/science rather than root itself.
    for directory in (report_path.parent.parent, report_path.parent.parent.parent):
        candidate = directory/'campaign_spec.json'
        if candidate.is_file():
            owner = c.read(candidate)
            if Path(owner['root']).resolve() != directory.resolve():
                raise ValueError('Historical campaign root differs')
            return candidate, owner
    raise ValueError('Missing checkpoint-owner campaign specification')


def authenticate_model(name, refs, prepared):
    refs = {key: file_ref(validate_file_ref(refs[key])) for key in ('checkpoint', 'report', 'predictions', 'receipt')}
    report_path = Path(refs['report']['path'])
    report, receipt = c.read(report_path), c.read(refs['receipt']['path'])
    owner_path, owner = owner_of(report_path)
    if (owner['counts'] != COUNTS or receipt['parents']['spec'] != owner['content_hash']
            or receipt['source_commit'] != owner['source_commit']
            or receipt['task_id'] != report_path.parent.name
            or not report.get('selected_weights_restored', False)):
        raise ValueError('Historical receipt/owner binding differs: '+name)
    for key in ('checkpoint', 'report', 'predictions'):
        target = refs[key]
        matches = [r for r in receipt['outputs']
                   if (Path(owner['root'])/r['path']).resolve() == Path(target['path'])]
        if len(matches) != 1 or any(matches[0][k] != target[k] for k in ('sha256', 'bytes')):
            raise ValueError('Output not bound to receipt: '+name+'/'+key)
    ledger_path = Path(owner['root'])/'submission/submission_ledger.json'
    ledger = c.read_historical_ledger(ledger_path)
    if (ledger.get('dry_run') is not False or ledger['jobs'].get(receipt['task_id']) != receipt['job_id']
            or ledger.get('campaign_spec_sha256') != owner['content_hash']):
        raise ValueError('Historical scheduler binding differs')
    if report.get('foundation_sha256', report.get('parents', {}).get('prepared')) != prepared:
        raise ValueError('Model population differs: '+name)
    epoch, auc = c.EXPECTED[name]
    history = report['validation_history']
    chosen = max(history, key=lambda r: selection_key(r['validation'], r['update']))
    if (len(history) != 20 or [r['pass_number'] for r in history] != list(range(1, 21))
            or report['selected_pass'] != epoch or chosen['pass_number'] != epoch
            or chosen['validation'] != report['validation']
            or abs(report['validation']['macro_ovr_auc']-auc) > 5.1e-9):
        raise ValueError('Wrong validation-selected checkpoint: '+name)
    arrays = load_npz_arrays(refs['predictions']['path'])
    if (set(arrays) != {'identities', 'labels', 'probabilities'}
            or arrays['identities'].shape != (COUNTS['validation'], 32) or arrays['identities'].dtype != np.uint8
            or evaluate_probabilities(arrays['labels'], arrays['probabilities']) != report['validation']):
        raise ValueError('Saved validation population or metrics differ')
    batch = owner.get('training_recipe', {}).get('inference_batch_size', 128)
    if batch not in (128, 256):
        raise ValueError('Unregistered historical inference batch')
    return dict(refs=refs, owner=file_ref(owner_path), ledger=file_ref(ledger_path),
                epoch=epoch, validation_auc=report['validation']['macro_ovr_auc'],
                batch_size=batch, coordinate='OFFLINE' if name == 'OFFLINE' else 'D000'), arrays


def create(root, six_spec, project, commit, *, runtime, quota_gib, authorization, raw_container=None):
    if authorization != c.AUTHORIZE:
        raise PermissionError('Explicit fixed-ensemble test authorization required')
    root = Path(root).absolute()
    if os.path.lexists(root) or not root.name.startswith('luka_fullstat_ensemble_test_'):
        raise FileExistsError('Use a fresh dedicated evaluation root')
    if type(quota_gib) is not int or quota_gib < 8:
        raise ValueError('Declare at least 8 GiB available result quota')
    snapshot = source(project, commit)
    six_spec = Path(six_spec).resolve(strict=True)
    s = c.read(six_spec)
    if (s['contract'] != 'LUKA_FULLSTAT_SIX_TEACHER_SPEC/v1' or s['counts'] != COUNTS
            or six_spec.parent.name != c.ROOT_NAME):
        raise ValueError('Expected completed six-teacher subclass-on campaign')
    # Refuse overlapping old data/source/output directories.
    evidence = s['anchor']['evidence']
    actual_raw = evidence['raw_container'] if raw_container is None else raw_container
    for protected in (six_spec.parent, Path(project), Path(evidence['raw_container']),
                      Path(actual_raw), Path(evidence['foundation_root'])):
        if root.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(root):
            raise ValueError('New evaluation root overlaps protected input')
    foundation, members = data.load(evidence['foundation_root'], expected_gate=evidence['foundation_gate'])
    if foundation['counts'] != COUNTS:
        raise ValueError('Wrong original FullStat split')
    from .preparation import binding
    prepared = binding(s['anchor'], foundation)
    print('Preparation authentication: '+prepared['mode'], flush=True)
    from .raw_source import bind
    raw_binding = bind(actual_raw, original_container=evidence['raw_container'], foundation=foundation)
    frefs = dict(foundation=file_ref(Path(evidence['foundation_root'])/'foundation.json'),
                prepared_binding=prepared,
                memberships=[file_ref(validate_file_ref(r['membership'], root=Path(evidence['foundation_root'])))
                             for r in foundation['files']])
    models, reference = {}, None
    for name, alias in zip(c.MODELS[:3], ('M0HLT', 'OFFLINE', 'MULTI3_MIX')):
        print('Authenticating selected model: '+name, flush=True)
        models[name], arrays = authenticate_model(name, s['references'][alias], evidence['prepared'])
        if reference is None:
            reference = arrays
        elif not all(np.array_equal(arrays[k], reference[k]) for k in ('identities', 'labels')):
            raise ValueError('Historical validation ordering differs')
    folder = six_spec.parent/'train_six'
    refs = {k: file_ref(folder/f) for k, f in (('checkpoint', 'selected.pt'), ('report', 'training_report.json'),
            ('predictions', 'validation_predictions.npz'), ('receipt', 'task_receipt.json'))}
    models['SIX_TEACHER'], arrays = authenticate_model('SIX_TEACHER', refs, evidence['prepared'])
    if not all(np.array_equal(arrays[k], reference[k]) for k in ('identities', 'labels')):
        raise ValueError('Six-teacher validation ordering differs')
    ids, labels = [], []
    for record, member in zip(foundation['files'], members):
        entries = np.flatnonzero(member['roles'] == 1)
        ids.extend(bytes.fromhex(identity(record, int(i))) for i in entries)
        labels.extend(member['labels'][entries].tolist())
    ordered = np.frombuffer(b''.join(ids), np.uint8).reshape(-1, 32)
    if not np.array_equal(ordered, reference['identities']) or not np.array_equal(labels, reference['labels']):
        raise ValueError('Validation rows differ from original foundation')
    from hlt_classification.jetclass2_delphes.model import installed_environment
    environment = installed_environment()
    if (Path(sys.prefix).resolve() != Path(runtime).resolve(strict=True)
            or environment['weaver_python_sources'] != s['reuse']['u100']['environment']['weaver_python_sources']):
        raise ValueError('Runtime prefix or installed Weaver sources differ')
    lock = c.artifact('FINALIST', parents=dict(six_spec=s['content_hash'], foundation=foundation['content_hash']),
        root=str(root), source=snapshot, protocol=c.protocol(), models=models, foundation=frefs,
        raw_container=raw_binding['container'], raw_source_binding=raw_binding,
        prepared_hash=evidence['prepared'], six_spec=file_ref(six_spec),
        cudnn_v8_disabled=evidence['cudnn_v8_disabled'], final_test_accessed=False,
        historical_lineage_scope='selected_outputs_receipts_owner_specs_ledgers_membership_and_validation_replay')
    c.check_finalist(lock)
    from .submission import command_templates
    execution = c.artifact('EXECUTION', parents=dict(finalist=lock['content_hash']), root=str(root),
        source=snapshot, runtime=str(Path(runtime).resolve()), environment=environment,
        commands=command_templates(root, project, runtime), authorization=authorization,
        quota_gib=quota_gib, final_test_accessed=False)
    c.check_execution(lock, execution)
    root.mkdir(parents=True, exist_ok=False)
    write_immutable_json(root/'finalist_lock.json', lock)
    write_immutable_json(root/'execution_lock.json', execution)
    return lock


def check_inputs(lock):
    check_source(lock['source'])
    six = c.read(validate_file_ref(lock['six_spec']))
    validate_file_ref(lock['foundation']['foundation'])
    foundation, members = data.load(Path(lock['foundation']['foundation']['path']).parent,
                                   expected_gate=six['anchor']['evidence']['foundation_gate'])
    if 'raw_source_binding' in lock:
        from .raw_source import verify as verify_raw
        verify_raw(lock['raw_source_binding'], container=lock['raw_container'],
                   original_container=six['anchor']['evidence']['raw_container'], foundation=foundation)
    elif 'raw_container' in lock and lock['raw_container'] != six['anchor']['evidence']['raw_container']:
        raise ValueError('Historical lock raw container moved without a binding')
    if 'prepared_binding' in lock['foundation']:
        from .preparation import verify
        verify(lock['foundation']['prepared_binding'], six['anchor'], foundation)
    else:
        # Previously frozen manifest-backed locks keep their original requirement.
        validate_file_ref(lock['foundation']['prepared_metadata'])
    for ref in lock['foundation']['memberships']:
        validate_file_ref(ref)
    for item in lock['models'].values():
        for ref in (*item['refs'].values(), item['owner'], item['ledger']):
            validate_file_ref(ref)
    return foundation, members
