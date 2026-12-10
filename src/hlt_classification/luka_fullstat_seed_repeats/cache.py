"""Rebuild only original HLT development rows; final-test particles stay sealed."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, deterministic_npz_bytes, load_npz_arrays, write_immutable_json)
from hlt_classification.jetclass2_delphes.cache import RamBlock, RamCache, _limit_worker_threads
from hlt_classification.luka_fullstat import data
from hlt_classification.luka_fullstat.cache import conventions
from hlt_classification.luka_fullstat.contracts import identity, BLOCK_ROWS
from hlt_classification.luka_fullsim.particles import FIELDS, _matrix, _ranges, physical
from hlt_classification.luka_fullsim.preflight_cache import _block
from hlt_classification.literature_context.transform import build_inputs
from . import contracts as c


def bound(foundation):
    particles = sum(r['role_particles'][role]['hlt'] for r in foundation['files']
                    for role in ('train', 'validation'))
    rows = foundation['counts']['train']+foundation['counts']['validation']
    return int(1.1*(particles*84+rows*100))+48*2**30


def decode(path, record, member, start, stop, config):
    import uproot
    if not 0 <= start < stop <= record['entries']:
        raise ValueError('Invalid raw interval')
    roles = member['roles']
    permitted = np.flatnonzero(np.isin(roles[start:stop], (0, 1, 255)))+start
    branches = ['hlt_jet_nparticles', *('hlt_part_'+f for f in FIELDS)]
    with uproot.open(path, array_cache=None) as handle:
        for lo, hi in _ranges(permitted.tolist(), BLOCK_ROWS):
            if not np.isin(roles[lo:hi], (0, 1)).any():
                continue
            arrays = handle[record['tree_key']].arrays(
                branches, entry_start=lo, entry_stop=hi, library='ak', how=dict)
            for offset, entry in enumerate(range(lo, hi)):
                role = int(roles[entry])
                if role == 255:
                    continue
                if role not in (0, 1):
                    raise PermissionError('Sealed particle row requested')
                n = int(arrays['hlt_jet_nparticles'][offset])
                if n != member['hlt_jet_nparticles'][entry]:
                    raise ValueError('HLT cardinality changed')
                value = build_inputs(physical(_matrix(arrays, 'hlt_part_', offset, n), config, 'hlt'), capacity=512)
                light = SimpleNamespace(identity=identity(record, entry), label=int(member['labels'][entry]))
                yield ('train', 'validation')[role], light, value


def expected_blocks(foundation, members):
    for fi, (record, member) in enumerate(zip(foundation['files'], members)):
        for bi, start in enumerate(range(0, record['entries'], BLOCK_ROWS)):
            if np.isin(member['roles'][start:start+BLOCK_ROWS], (0, 1)).any():
                yield fi, bi


def read_block(root, rec, *, foundation, member, prepared):
    c.validate(rec, 'BLOCK')
    fi, bi, role = rec['file_index'], rec['block_index'], rec['role']
    if (role not in ('train', 'validation') or rec['parents'] !=
            dict(foundation=foundation['content_hash'], original_prepared=prepared)):
        raise PermissionError('Cache population or role differs')
    record = foundation['files'][fi]
    start = bi*BLOCK_ROWS
    entries = np.flatnonzero(member['roles'][start:start+BLOCK_ROWS] == (0 if role == 'train' else 1))+start
    a = load_npz_arrays(validate_file_ref(rec['payload'], root=root))
    ids = np.array([np.frombuffer(bytes.fromhex(identity(record, int(i))), np.uint8) for i in entries])
    if (set(a) != {'offsets', 'features', 'vectors', 'identities', 'labels'} or not len(entries)
            or a['identities'].dtype != np.uint8 or not np.array_equal(a['identities'], ids)
            or a['labels'].dtype != np.int64 or not np.array_equal(a['labels'], member['labels'][entries])
            or a['offsets'].dtype != np.int64 or a['offsets'].shape != (len(entries)+1,)
            or a['offsets'][0] != 0 or not np.array_equal(np.diff(a['offsets']), member['hlt_jet_nparticles'][entries])
            or a['features'].dtype != np.float32 or a['features'].shape != (a['offsets'][-1], 17)
            or a['vectors'].dtype != np.float32 or a['vectors'].shape != (a['offsets'][-1], 4)
            or np.any(np.diff(a['offsets']) <= 0) or np.any(np.diff(a['offsets']) > 512)
            or not np.isfinite(a['features']).all() or not np.isfinite(a['vectors']).all()):
        raise ValueError('Rebuilt HLT block differs from original membership')
    return RamBlock(fi, **a)


_WORK = None


def _init(path, record, member, config, output, fi, prepared, foundation):
    global _WORK
    _limit_worker_threads()
    _WORK = path, record, member, config, Path(output), fi, prepared, foundation


def _work(bi):
    path, record, member, config, output, fi, prepared, foundation = _WORK
    receipt = output/f'f{fi:02d}_b{bi:06d}.json'
    if receipt.exists():
        value = c.read(receipt, 'CHUNK')
        if value['parents'] != dict(foundation=foundation['content_hash'], original_prepared=prepared):
            raise ValueError('Chunk parent mismatch')
        for row in value['blocks']:
            read_block(output, row, foundation=foundation, member=member, prepared=prepared)
        return file_ref(receipt)
    rows = dict(train=[], validation=[])
    for role, light, value in decode(path, record, member, bi*BLOCK_ROWS,
                                     min((bi+1)*BLOCK_ROWS, record['entries']), config):
        rows[role].append((light, value))
    blocks = []
    for role in ('train', 'validation'):
        if not rows[role]:
            continue
        block = _block(fi, rows[role])
        name = f'f{fi:02d}_b{bi:06d}_{role}.npz'
        atomic_publish_bytes(output/name, deterministic_npz_bytes(
            {k:v for k,v in vars(block).items() if k != 'file_index'}))
        rec = c.artifact('BLOCK', parents=dict(foundation=foundation['content_hash'], original_prepared=prepared),
            file_index=fi, block_index=bi, role=role, payload=file_ref(output/name, root=output))
        read_block(output, rec, foundation=foundation, member=member, prepared=prepared)
        blocks.append(rec)
    write_immutable_json(receipt, c.artifact('CHUNK',
        parents=dict(foundation=foundation['content_hash'], original_prepared=prepared), blocks=blocks))
    return file_ref(receipt)


def prepare(spec, foundation, members, *, workers=4):
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError('Use 1..4 bounded cache workers')
    output = Path(spec['work_root'])/'hlt_cache'
    output.mkdir(parents=True, exist_ok=True)
    refs = []
    for fi, (record, member) in enumerate(zip(foundation['files'], members)):
        raw = data.authenticate_source(spec['raw_container'], record)
        indices = [bi for j, bi in expected_blocks(foundation, members) if j == fi]
        args = (str(raw), record, member, conventions(foundation['content_hash']), str(output),
                fi, spec['prepared_hash'], foundation)
        if workers == 1:
            _init(*args)
            refs.extend(_work(bi) for bi in indices)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                     initializer=_init, initargs=args) as pool:
                # At most four outstanding results, avoiding an unbounded RAM queue.
                it = iter(indices)
                pending = [pool.submit(_work, bi) for bi in [next(it, None) for _ in range(workers)] if bi is not None]
                while pending:
                    refs.append(pending.pop(0).result())
                    bi = next(it, None)
                    if bi is not None:
                        pending.append(pool.submit(_work, bi))
        data.authenticate_source(spec['raw_container'], record)
        print(f'HLT cache file {fi+1}/{len(members)} complete', flush=True)
    manifest = c.artifact('HLT_CACHE', parents=dict(spec=spec['content_hash'], foundation=foundation['content_hash'],
        original_prepared=spec['prepared_hash']), conventions=conventions(foundation['content_hash']), chunks=refs)
    write_immutable_json(output/'manifest.json', manifest)
    return manifest


def load(spec, foundation, members):
    root = Path(spec['work_root'])/'hlt_cache'
    m = c.read(root/'manifest.json', 'HLT_CACHE')
    if (m['parents'] != dict(spec=spec['content_hash'], foundation=foundation['content_hash'], original_prepared=spec['prepared_hash'])
            or m['conventions'] != conventions(foundation['content_hash'])):
        raise ValueError('Cache binding differs')
    expected = list(expected_blocks(foundation, members))
    if len(m['chunks']) != len(expected):
        raise ValueError('Incomplete HLT cache')
    blocks = dict(train=[], validation=[])
    for ref, (fi, bi) in zip(m['chunks'], expected):
        if Path(ref['path']) != root/f'f{fi:02d}_b{bi:06d}.json':
            raise ValueError('Cache chunk ordering differs')
        chunk = c.read(validate_file_ref(ref), 'CHUNK')
        if chunk['parents'] != dict(foundation=foundation['content_hash'], original_prepared=spec['prepared_hash']):
            raise ValueError('Chunk population changed')
        start = bi*BLOCK_ROWS
        expected_roles = [r for code, r in enumerate(('train', 'validation'))
                          if np.any(members[fi]['roles'][start:start+BLOCK_ROWS] == code)]
        if [r['role'] for r in chunk['blocks']] != expected_roles:
            raise ValueError('Cache role coverage differs')
        for rec in chunk['blocks']:
            if (rec['file_index'], rec['block_index']) != (fi, bi):
                raise ValueError('Cache block ordering differs')
            blocks[rec['role']].append(read_block(root, rec, foundation=foundation, member=members[fi], prepared=spec['prepared_hash']))
    caches = [RamCache(blocks[role], role=role, coordinate_name='D000',
                       foundation_sha256=spec['prepared_hash']) for role in ('train', 'validation')]
    if any(len(value) != spec['counts'][value.role] for value in caches):
        raise ValueError('Rebuilt population count differs')
    return (*caches, m)
