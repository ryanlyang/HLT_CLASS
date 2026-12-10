"""Authenticate all original frozen targets before registering the four fits."""
import os
import sys
from pathlib import Path
import numpy as np
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import write_immutable_json
from hlt_classification.luka_fullstat import data
from hlt_classification.luka_fullstat_ensemble_test import registration as original, preparation, raw_source
from . import contracts as c, banks, cache


SIX_ROOT = 'luka_fullstat_six_teacher_memory_2fb09f38_r1'
MULTI_ROOT = 'luka_fullstat_multi3_contrastive_a7249f49_r1'


def create(root, work_root, six_spec, multi_spec, project, commit, *, runtime,
           raw_container, archive, home_gib, scratch_gib, authorization):
    if authorization != c.AUTHORIZE:
        raise PermissionError('Explicit four-student authorization required')
    root, work = Path(root).absolute(), Path(work_root).absolute()
    if (not root.name.startswith('luka_fullstat_seed_repeats_')
            or not work.name.startswith('luka_fullstat_seed_repeats_')
            or os.path.lexists(root) or os.path.lexists(work)):
        raise FileExistsError('Use two fresh, dedicated repeat roots')
    if type(home_gib) is not int or home_gib < 4 or type(scratch_gib) is not int or scratch_gib <= 0:
        raise ValueError('Declare >=4 GiB unreserved HOME and available scratch quota')
    snapshot = original.source(project, commit)
    if not any(p.startswith('src/hlt_classification/luka_fullstat_seed_repeats/') for p in snapshot['runtime_files']):
        raise ValueError('Repeat implementation must be committed')
    paths = dict(six=Path(six_spec).resolve(strict=True), multi3=Path(multi_spec).resolve(strict=True))
    parents = {k:c.read(p) for k,p in paths.items()}
    for kind, module, name in (('six', c.six, SIX_ROOT), ('multi3', c.multi, MULTI_ROOT)):
        p = parents[kind]
        module.validate(p, 'SPEC')
        if (p['root'] != str(paths[kind].parent) or paths[kind].parent.name != name
                or p['counts'] != c.COUNTS or p['recipe'] != module.recipe()):
            raise ValueError('Wrong original method: '+kind)
    six, multi = parents['six'], parents['multi3']
    evidence = six['anchor']['evidence']
    for key in ('prepared', 'foundation_root', 'foundation_gate', 'cudnn_v8_disabled'):
        if multi['anchor']['evidence'][key] != evidence[key]:
            raise ValueError('Original populations/backend differ')
    protected = [Path(project), Path(raw_container), Path(archive), Path(evidence['foundation_root']), *[p.parent for p in paths.values()]]
    for destination in (root, work):
        for path in [*protected, work if destination == root else root]:
            if destination.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Repeat root overlaps protected inputs or outputs')
    foundation, members = data.load(evidence['foundation_root'], expected_gate=evidence['foundation_gate'])
    needed = cache.bound(foundation)
    if foundation['counts'] != c.COUNTS or scratch_gib*2**30 < needed:
        raise ValueError(f'Original split required; scratch allowance must cover {needed/2**30:.1f} GiB')
    admission = preparation.binding(six['anchor'], foundation)
    raw = raw_source.bind(raw_container, original_container=evidence['raw_container'], foundation=foundation)
    models, reference = {}, None
    for name, refs in [('M0HLT', six['references']['M0HLT']), ('OFFLINE', six['references']['OFFLINE']),
                       ('MULTI3_C', six['references']['MULTI3_MIX'])]:
        models[name], arrays = original.authenticate_model(name, refs, evidence['prepared'])
        if reference is None:
            reference = arrays
        elif any(not np.array_equal(arrays[k], reference[k]) for k in ('identities', 'labels')):
            raise ValueError('Historical validation population differs')
    folder = paths['six'].parent/'train_six'
    refs = {k:file_ref(folder/f) for k,f in (('checkpoint','selected.pt'),('report','training_report.json'),
                                           ('predictions','validation_predictions.npz'),('receipt','task_receipt.json'))}
    models['SIX_TEACHER'], arrays = original.authenticate_model('SIX_TEACHER', refs, evidence['prepared'])
    if any(not np.array_equal(arrays[k], reference[k]) for k in ('identities', 'labels')):
        raise ValueError('Six-teacher validation population differs')
    from hlt_classification.luka_fullstat.contracts import identity
    ids, labels = [], []
    for record, member in zip(foundation['files'], members):
        entries = np.flatnonzero(member['roles'] == 1)
        ids.extend(bytes.fromhex(identity(record, int(i))) for i in entries)
        labels.extend(member['labels'][entries].tolist())
    if (not np.array_equal(np.frombuffer(b''.join(ids), np.uint8).reshape(-1, 32), reference['identities'])
            or not np.array_equal(labels, reference['labels'])):
        raise ValueError('Historical validation differs from foundation')
    if Path(models['MULTI3_C']['owner']['path']) != paths['multi3']:
        raise ValueError('Wrong Multi3+C owner')
    frozen = banks.inventory(six, multi, checkpoints=paths['six'].parent.parent, archive=archive)
    from hlt_classification.jetclass2_delphes.model import installed_environment
    env = installed_environment()
    old_env = six['reuse']['u100']['environment']
    for key in ('weaver_python_sources', 'versions', 'torch_cuda', 'cudnn', 'architecture'):
        if env[key] != old_env[key] or env[key] != multi['reuse']['u100']['environment'][key]:
            raise ValueError('Original numerical runtime differs: '+key)
    if Path(sys.prefix).resolve() != Path(runtime).resolve(strict=True):
        raise ValueError('Wrong runtime prefix')
    nodes = {task:c.node(parents[fit['kind']], **fit) for task, fit in c.FITS.items()}
    for kind, old in parents.items():
        original_node = old['nodes'][c.six.TASK if kind == 'six' else c.multi.TASK]
        if any(n['initialization_seed'] == original_node['initialization_seed']
               or n['sampler_seed'] == original_node['sampler_seed'] for n in nodes.values()):
            raise ValueError('Repeat stream collides with original student')
    spec = c.artifact('SPEC', parents={k:p['content_hash'] for k,p in parents.items()},
        root=str(root), work_root=str(work), source=snapshot, source_commit=commit,
        runtime=str(Path(runtime).resolve()), environment=env, counts=c.COUNTS, recipe=c.recipe(), nodes=nodes,
        parent_refs={k:file_ref(p) for k,p in paths.items()}, parents_data=parents, banks=frozen,
        references=models, raw_container=raw['container'], raw_source_binding=raw,
        prepared_hash=evidence['prepared'], preparation_binding=admission,
        foundation=file_ref(Path(evidence['foundation_root'])/'foundation.json'),
        cudnn_v8_disabled=evidence['cudnn_v8_disabled'], home_quota_bytes=home_gib*2**30,
        scratch_quota_bytes=scratch_gib*2**30, scratch_bound_bytes=needed,
        lineage_scope='original_selected_outputs_receipts_ledgers_admission_and_bank_payloads',
        authorization=authorization)
    c.check_spec(spec)
    root.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=False)
    write_immutable_json(root/'campaign_spec.json', spec)
    return spec


def check_inputs(spec, *, payloads=False):
    c.check_spec(spec)
    original.check_source(spec['source'])
    for kind, ref in spec['parent_refs'].items():
        if c.read(validate_file_ref(ref)) != spec['parents_data'][kind]:
            raise ValueError('Parent specification changed')
    validate_file_ref(spec['foundation'])
    six = spec['parents_data']['six']
    foundation, members = data.load(Path(spec['foundation']['path']).parent,
                                   expected_gate=six['anchor']['evidence']['foundation_gate'])
    preparation.verify(spec['preparation_binding'], six['anchor'], foundation)
    raw_source.verify(spec['raw_source_binding'], container=spec['raw_container'],
                      original_container=six['anchor']['evidence']['raw_container'], foundation=foundation)
    for model in spec['references'].values():
        for ref in (*model['refs'].values(), model['owner'], model['ledger']):
            validate_file_ref(ref)
    for item in spec['banks'].values():
        m = c.read(validate_file_ref(item['manifest']))
        if m['content_hash'] != item['manifest_hash']:
            raise ValueError('Bank manifest changed')
        if item['owner'] is not None:
            c.read_multiview_owner(validate_file_ref(item['owner']))
        if payloads:
            for ref in item['payloads'].values():
                validate_file_ref(ref)
    return foundation, members
