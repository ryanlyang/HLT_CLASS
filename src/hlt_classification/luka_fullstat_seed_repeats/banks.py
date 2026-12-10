"""Byte-identical relocation and unchanged donor validation of frozen banks."""
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import load_npz_arrays
from . import contracts as c


def locate(ref, folder, checkpoints, archive):
    original = Path(ref['path'])
    if not original.is_absolute():
        original = Path(folder)/original
    candidate = original
    # An existing corrupt original fails. Only absence permits archive lookup.
    if not os.path.lexists(original):
        candidate = Path(archive)/original.relative_to(checkpoints)
    expected = dict(ref, path=str(candidate))
    print('Authenticating payload: '+str(candidate), flush=True)
    validate_file_ref(expected)
    return expected


def inventory(six, multi, *, checkpoints, archive):
    result = {}
    def add(key, ref, *, refs=None, owner=None):
        path = validate_file_ref(ref)
        m = c.read(path)
        for selected in (refs or {}).values():
            # Frozen teacher refs include checkpoints and reports, sometimes
            # predictions/receipts. Every registered reference is authenticated.
            if isinstance(selected, dict) and 'path' in selected:
                validate_file_ref(selected)
        if owner is not None:
            spec = c.read_multiview_owner(validate_file_ref(owner))
            from hlt_classification.luka_fullstat_multiview import targets
            name = key.removeprefix('embedding/')
            if key not in ('embedding/CONCAT', 'embedding/FUSION'):
                raise ValueError('Unexpected multiview owner binding')
            targets.validate(m, 'BANK', targets.parents(spec, name, refs))
        payloads = {k: locate(m[k], path.parent, checkpoints, archive)
                    for k in ('payload', 'targets', 'prototypes') if k in m}
        if not payloads:
            raise ValueError('Missing bank payload inventory')
        result[key] = dict(manifest=file_ref(path), manifest_hash=m['content_hash'],
                           payloads=payloads, refs=refs, owner=owner)
    for name in ('OFFLINE', 'U100', 'CONCAT', 'FUSION'):
        item = multi['reuse']['banks'][name]
        if name in six['reuse']['banks']:
            other = six['reuse']['banks'][name]
            if other['manifest_hash'] != item['manifest_hash'] or other['refs'] != item['refs']:
                raise ValueError('Teacher changed between the original methods')
        add('embedding/'+name, item['manifest'], refs=item['refs'], owner=item.get('owner'))
        if result['embedding/'+name]['manifest_hash'] != item['manifest_hash']:
            raise ValueError('Original bank identity differs')
    ladder = six['reuse']['ladder']
    for name in ('UE100', 'DE066', 'DE033'):
        add('embedding/'+name, ladder['banks'][name]['embedding'], refs=ladder['refs'][name])
    for name in ('OFFLINE', 'UE100', 'DE066', 'DE033'):
        add('kd/'+name, ladder['banks'][name]['kd'], refs=ladder['refs'][name])
    from hlt_classification.luka_fullstat_six_teacher import kd_banks
    for name in kd_banks.NAMES:
        # Replays the original exporter/recovery parent chain and payload hash.
        kd_banks.manifest(six, name)
        add('kd/'+name, file_ref(kd_banks.folder(six, name)/'manifest.json'))
    from hlt_classification.luka_fullstat_six_teacher import targets
    targets.check_reuse(six['reuse'])
    targets.check_manifest(six)
    add('subclass', file_ref(Path(six['root'])/'subclasses/manifest.json'))
    return result


def copy_verified(ref, destination):
    source = validate_file_ref(ref)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = dict(ref, path=str(destination))
    if os.path.lexists(destination):
        return file_ref(validate_file_ref(expected))
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        shutil.copyfile(source, temporary)
        validate_file_ref(dict(ref, path=str(temporary)))
        # No overwrite of an existing publication, including a concurrent writer.
        os.link(temporary, destination)
    finally:
        temporary.unlink()
    return file_ref(validate_file_ref(expected))


def stage(spec):
    dest = Path(spec['work_root'])/'banks'
    for key, item in spec['banks'].items():
        folder = dest/key
        m = c.read(validate_file_ref(item['manifest']))
        for field, ref in item['payloads'].items():
            name = m[field]['path']
            if name not in ('targets.npz', 'probabilities.npz', 'prototypes.npz'):
                raise ValueError('Unexpected bank payload name')
            copy_verified(ref, folder/name)
        copy_verified(item['manifest'], folder/'manifest.json')


def load(spec, train, *, kind, seed, device):
    from hlt_classification.luka_fullstat_embedding_sweep.banks import Bank as Offline
    from hlt_classification.luka_fullstat_u100_embedding.banks import Bank as U100
    from hlt_classification.luka_fullstat_multiview.targets import Bank as Multi
    from hlt_classification.luka_fullstat_fine_tail import banks as ladder, kd_banks
    from hlt_classification.luka_fullstat_six_teacher.sampling import Sampler
    if kind not in c.KINDS or train.role != 'train' or train.coordinate_name != 'D000':
        raise PermissionError('Supervision requires registered HLT TRAIN')
    dest = Path(spec['work_root'])/'banks'
    names = c.six.TEACHERS if kind == 'six' else ('U100', 'CONCAT', 'FUSION', 'OFFLINE')
    out = {}
    for name in names:
        key = 'embedding/'+name
        item, folder = spec['banks'][key], dest/key
        validate_file_ref(dict(item['manifest'], path=str(folder/'manifest.json')))
        if name in ('OFFLINE', 'U100'):
            bank = (Offline if name == 'OFFLINE' else U100)(folder, train, refs=item['refs'])
        elif name in ('CONCAT', 'FUSION'):
            bank = Multi(folder, train, name, item['refs'], c.read_multiview_owner(validate_file_ref(item['owner'])))
        else:
            m, a = ladder.arrays(file_ref(folder/'manifest.json'), train, refs=item['refs'], teacher_id=name)
            bank = SimpleNamespace(manifest=m, **{k:a[k] for k in ('targets', 'identities', 'labels')})
        out[name] = bank
    keys = np.empty_like(out['OFFLINE'].targets)
    for start in range(0, len(train), 65536):
        x = out['OFFLINE'].targets[start:start+65536]
        keys[start:start+len(x)] = x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sampler = Sampler(keys, train.identities, train.labels,
                      root_seed=c.seed_streams(seed)['candidates'], device=device)
    if kind == 'multi3':
        del out['OFFLINE']
        return out, sampler
    for name in names:
        item = spec['banks']['kd/'+name]
        folder = dest/'kd'/name
        validate_file_ref(dict(item['manifest'], path=str(folder/'manifest.json')))
        if name in ('CONCAT', 'FUSION'):
            from hlt_classification.luka_fullstat_six_teacher import kd_banks as original
            m = original.manifest(spec['parents_data']['six'], name, verify_payload=False)
            a = load_npz_arrays(validate_file_ref(m['payload'], root=folder))
            if (set(a) != {'identities', 'labels', 'probabilities'}
                    or a['identities'].dtype != np.uint8 or a['labels'].dtype != np.int64
                    or not np.array_equal(a['identities'], train.identities)
                    or not np.array_equal(a['labels'], train.labels)):
                raise ValueError('KD TRAIN join differs')
            kd_banks.validate_probabilities(a['probabilities'], len(train))
        else:
            m, a = kd_banks.arrays(file_ref(folder/'manifest.json'), train,
                                  refs=item['refs'], teacher_id=name)
        out[name].probabilities = a['probabilities']
        out[name].kd_manifest = m
    # Original subclass files remain in HOME and are byte-bound to this spec;
    # validate with their original spec, never pretend to refit prototypes.
    from hlt_classification.luka_fullstat_subclass.targets import Bank as Subclass
    for ref in spec['parents_data']['six']['reuse']['subclasses']['files']:
        validate_file_ref(ref)
    sampler.subclass_bank = Subclass(spec['parents_data']['six'], train)
    return out, sampler
