"""Freeze the completed repeat cache and only its native OFFLINE TRAIN bank."""
import os
import sys
from pathlib import Path

import numpy as np

from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import write_immutable_json
from hlt_classification.jetclass2_delphes.model import installed_environment
from hlt_classification.luka_fullstat import data
from hlt_classification.luka_fullstat.contracts import identity
from hlt_classification.luka_fullstat_ensemble_test import preparation, raw_source, registration as original
from hlt_classification.luka_fullstat_fine_tail import kd_banks
from hlt_classification.luka_fullstat_seed_repeats import contracts as repeats, submission as prior_jobs

from . import contracts as c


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
    for name in c.ANCHORS:
        item = parent['references'][name]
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
        raise PermissionError('Explicit four-fit and locked-test authorization required')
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
        parent=parent, parent_ref=file_ref(Path(parent['root'])/'campaign_spec.json'), inputs=inputs,
        source=snapshot, source_commit=commit, home_gib=home_gib, authorization=authorization,
        nodes={task:c.node(task) for task in c.FITS}, recipe=c.recipe(), counts=c.COUNTS,
        **{k:parent[k] for k in ('prepared_hash','environment','runtime','cudnn_v8_disabled')})
    c.check_spec(spec)
    root.mkdir(exist_ok=False)
    write_immutable_json(root/'campaign_spec.json', spec)
    return spec
