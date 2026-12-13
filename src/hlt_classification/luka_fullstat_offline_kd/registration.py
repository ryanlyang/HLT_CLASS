"""Bind the original direct endpoint, completed HLT cache and pure OFFLINE bank."""
import os
import sys
from pathlib import Path

import numpy as np

from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import load_npz_arrays, write_immutable_json
from hlt_classification.jetclass2_delphes.model import installed_environment
from hlt_classification.jetclass2_delphes.reporting import evaluate_probabilities
from hlt_classification.jetclass2_delphes.runner import selection_key
from hlt_classification.luka_fullstat import data, contracts as historical
from hlt_classification.luka_fullstat.contracts import identity
from hlt_classification.luka_fullstat.worker import validate_training
from hlt_classification.luka_fullstat_ensemble_test.contracts import read_historical_ledger
from hlt_classification.luka_fullstat_ensemble_test import preparation, raw_source, registration as original
from hlt_classification.luka_fullstat_fine_tail import kd_banks
from hlt_classification.luka_fullstat_seed_repeats import contracts as repeats, submission as prior_jobs

from . import contracts as c


def direct_reference(parent, ids, labels):
    """Authenticate the historical fit without reconstructing its TRAIN bank."""
    anchor = parent['references']['M0HLT']
    owner_path = validate_file_ref(anchor['owner'])
    owner = repeats.read(owner_path)
    historical.validate(owner,'RECOVERY_SPEC')
    batch = anchor['batch_size']
    root = Path(parent['root']).parent/'luka_fullstat_recovery_9bc3cae0_r1'/'science'
    task = 'train_'+c.DIRECT
    if (owner_path != root/'campaign_spec.json' or owner['root'] != str(root)
            or owner['counts'] != c.COUNTS or owner['prepared_sha256'] != parent['prepared_hash']
            or owner['source_commit'] != '9bc3cae082915259ad569a46eefa348ddce74ea3'
            or Path(anchor['ledger']['path']) != root/'submission/submission_ledger.json'
            or owner['training_recipe'] != c.kernel_recipe(batch)):
        raise ValueError('Historical direct owner or population differs')
    refs = {name:file_ref(root/task/filename) for name,filename in (
        ('checkpoint','selected.pt'), ('report','training_report.json'),
        ('predictions','validation_predictions.npz'), ('receipt','receipt.json'))}
    receipt = repeats.read(refs['receipt']['path'])
    historical.validate(receipt,'TASK',dict(spec=owner['content_hash']))
    ledger = read_historical_ledger(validate_file_ref(anchor['ledger']))
    report = repeats.read(refs['report']['path'])
    if (receipt['task_id'] != task or receipt['source_commit'] != owner['source_commit']
            or receipt['final_test_accessed'] is not False
            or set(receipt['dependencies']) != {'reduce_U000'}
            or receipt['result'] != dict(report_sha256=report['content_hash'])
            or ledger['dry_run'] is not False or ledger['campaign_spec_sha256'] != owner['content_hash']
            or ledger['jobs'][task] != receipt['job_id']):
        raise ValueError('Historical direct job or receipt differs')
    for key in ('checkpoint','report','predictions'):
        ref = refs[key]
        path = Path(ref['path']).relative_to(root).as_posix()
        if [r for r in receipt['outputs'] if r['path']==path] != [dict(ref,path=path)]:
            raise ValueError('Historical direct payload differs: '+key)
    node, = [n for n in owner['nodes'] if n['node_id']==c.DIRECT]
    if (node['coordinate'] != 'D000' or node['teacher'] != 'U000' or node['branch'] != 'DIRECT'
            or node['context_coordinate'] is not None or node['deployable'] is not True):
        raise ValueError('Expected HLT-only DIRECT_D000 from U000')
    validate_training(owner,node,report)
    best = max(report['validation_history'],key=lambda r:selection_key(r['validation'],r['update']))
    auc = report['validation']['macro_ovr_auc']
    if (best['pass_number'] != 20 or report['selected_pass'] != 20
            or best['validation'] != report['validation'] or not abs(auc-c.DIRECT_AUC) <= 5.1e-9):
        raise ValueError('Historical direct selection differs')
    a = load_npz_arrays(refs['predictions']['path'])
    if (set(a) != {'identities','labels','probabilities'} or a['identities'].dtype != np.uint8
            or not np.array_equal(a['identities'],ids) or not np.array_equal(a['labels'],labels)
            or evaluate_probabilities(labels,a['probabilities']) != report['validation']):
        raise ValueError('Historical direct validation differs from controls')
    return dict(refs=refs, owner=anchor['owner'], ledger=anchor['ledger'], job_id=receipt['job_id'],
                epoch=20, teacher='U000', validation_auc=auc, batch_size=batch, coordinate='D000')


def reference(spec, name):
    if name == c.DIRECT:
        return spec['direct']
    if name not in c.ANCHORS:
        raise ValueError('Unknown historical reference')
    return spec['parent']['references'][name]


def input_refs(parent, foundation):
    work = Path(parent['work_root'])
    hlt = work/'hlt_cache/manifest.json'
    bank = work/'banks/kd/OFFLINE/manifest.json'
    receipt = repeats.read(Path(parent['root'])/'prepare/task_receipt.json', 'TASK')
    if receipt['parents'] != dict(spec=parent['content_hash']) or receipt['task_id'] != 'prepare':
        raise ValueError('Wrong repeat cache owner')
    prior_jobs.accepted(parent, 'prepare', receipt['job_id'])
    m = repeats.read(hlt, 'HLT_CACHE')
    if m['parents'] != dict(spec=parent['content_hash'], foundation=foundation['content_hash'],
                             original_prepared=parent['prepared_hash']):
        raise ValueError('Wrong original development cache')
    item = parent['banks']['kd/OFFLINE']
    teacher = parent['references']['OFFLINE']
    for key in ('checkpoint', 'report'):
        if item['refs'][key] != teacher['refs'][key]:
            raise ValueError('TRAIN teacher differs from original OFFLINE')
    manifest = repeats.read(validate_file_ref(dict(item['manifest'], path=str(bank))))
    kd_banks.inherited_kd.validate(manifest, 'KD_BANK', kd_banks.inherited_kd.parents(
        parent['prepared_hash'], item['refs'], 'OFFLINE'))
    if (manifest['content_hash'] != item['manifest_hash'] or manifest['teacher'] != 'OFFLINE'
            or manifest['coordinate'] != 'OFFLINE' or manifest['role'] != 'train'
            or manifest['rows'] != c.COUNTS['train'] or manifest['temperature'] != 2
            or manifest['payload']['path'] != 'probabilities.npz'):
        raise ValueError('Only pure OFFLINE temperature-two TRAIN targets are eligible')
    payload = validate_file_ref(manifest['payload'], root=bank.parent)
    refs = dict(cache=file_ref(hlt), manifest=file_ref(bank), targets=file_ref(payload))
    if not all(ref in receipt['outputs'] for ref in refs.values()):
        raise ValueError('Unpublished repeat inputs')
    return refs


def population(parent):
    anchor = parent['parents_data']['six']['anchor']
    evidence = anchor['evidence']
    foundation, members = data.load(validate_file_ref(parent['foundation']).parent,
                                    expected_gate=evidence['foundation_gate'])
    if foundation['counts'] != c.COUNTS or parent['prepared_hash'] != evidence['prepared']:
        raise ValueError('Population changed')
    preparation.verify(parent['preparation_binding'], anchor, foundation)
    raw_source.verify(parent['raw_source_binding'], container=parent['raw_container'],
                      original_container=evidence['raw_container'], foundation=foundation)
    return foundation, members


def check_inputs(spec, *, training=True):
    c.check_spec(spec)
    original.check_source(spec['source'])
    parent = spec['parent']
    if (Path(spec['parent_ref']['path']) != Path(parent['root'])/'campaign_spec.json'
            or repeats.read(validate_file_ref(spec['parent_ref']), 'SPEC') != parent):
        raise ValueError('Original repeat spec changed')
    foundation, members = population(parent)
    if training and input_refs(parent, foundation) != spec['inputs']:
        raise ValueError('TRAIN input binding changed')
    for name in c.HISTORICAL:
        item = reference(spec,name)
        for ref in (*item['refs'].values(), item['owner'], item['ledger']):
            validate_file_ref(ref)
    return foundation, members


def targets(spec, train):
    if train.role != 'train' or train.coordinate_name != 'D000':
        raise PermissionError('Only the registered HLT TRAIN rows can receive KD')
    item = spec['parent']['banks']['kd/OFFLINE']
    manifest, arrays = kd_banks.arrays(spec['inputs']['manifest'], train,
                                      refs=item['refs'], teacher_id='OFFLINE')
    if manifest['content_hash'] != item['manifest_hash']:
        raise ValueError('OFFLINE bank changed')
    return arrays


def create(root, parent_root, project, commit, *, runtime, home_gib, authorization):
    if authorization != c.AUTHORIZE:
        raise PermissionError('Explicit direct test, four fits and student test authorization required')
    root = Path(root).resolve()
    parent = repeats.load(parent_root)
    if Path(parent['root']).name != c.PARENT_NAME or type(home_gib) is not int or home_gib < 4:
        raise ValueError('Expected the completed seed campaign and at least 4 unreserved HOME GiB')
    if (root.parent != Path(parent['root']).parent or os.path.lexists(root)
            or not root.name.startswith('luka_fullstat_offline_kd_'+commit[:8]+'_')):
        raise FileExistsError('Use a fresh sibling KD output root for this commit')
    snapshot = original.source(project, commit)
    if (Path(__file__).resolve() != Path(snapshot['project'])/'src/hlt_classification/luka_fullstat_offline_kd/registration.py'
            or 'sbatch/run_luka_fullstat_offline_kd.sh' not in snapshot['runtime_files']):
        raise ValueError('The active KD implementation must be committed')
    if (installed_environment() != parent['environment']
            or Path(sys.prefix).resolve() != Path(runtime).resolve(strict=True)
            or str(Path(runtime).resolve()) != parent['runtime']):
        raise ValueError('Use the identical repetition runtime')
    foundation, members = population(parent)
    inputs = input_refs(parent, foundation)
    labels = ids = None
    for name in c.ANCHORS:
        ref = parent['references'][name]
        bound, a = original.authenticate_model(name, ref['refs'], parent['prepared_hash'])
        report = repeats.read(ref['refs']['report']['path'])
        if (ref != bound or report['node']['node_id'] != name or report['node']['teacher'] is not None
                or report['node']['coordinate'] != bound['coordinate']):
            raise ValueError('Expected original CE control '+name)
        if ids is not None and (not np.array_equal(ids,a['identities']) or not np.array_equal(labels,a['labels'])):
            raise ValueError('Validation anchors differ')
        ids, labels = a['identities'], a['labels']
    direct = direct_reference(parent,ids,labels)
    offset = 0
    for record, member in zip(foundation['files'], members, strict=True):
        rows = np.flatnonzero(member['roles'] == 1)
        block = slice(offset, offset + len(rows))
        expected = b''.join(bytes.fromhex(identity(record, int(i))) for i in rows)
        if ids[block].tobytes() != expected or not np.array_equal(labels[block], member['labels'][rows]):
            raise ValueError('Validation anchors do not match registered membership')
        offset += len(rows)
        data.authenticate_source(parent['raw_container'], record)
    if offset != c.COUNTS['validation'] or len(ids) != offset:
        raise ValueError('Validation coverage differs')
    spec = c.artifact('SPEC', parents=dict(repeats=parent['content_hash']), root=str(root),
        parent=parent, parent_ref=file_ref(Path(parent['root'])/'campaign_spec.json'), inputs=inputs,direct=direct,
        source=snapshot, source_commit=commit, home_gib=home_gib, authorization=authorization,
        nodes={task:c.node(task) for task in c.FITS}, recipe=c.recipe(), counts=c.COUNTS,
        **{k:parent[k] for k in ('prepared_hash','environment','runtime','cudnn_v8_disabled')})
    c.check_spec(spec)
    root.mkdir(exist_ok=False)
    write_immutable_json(root/'campaign_spec.json', spec)
    return spec
