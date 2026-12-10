"""Bounded endpoint-only inference, gated before final-test particle decoding."""
from contextlib import contextmanager
from pathlib import Path
import os
import time

import numpy as np

from hlt_classification.cms_proxy_ladder.contracts import file_ref, validate_file_ref
from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, deterministic_npz_bytes, load_npz_arrays, write_immutable_json,
)
from hlt_classification.luka_fullstat import data
from hlt_classification.luka_fullstat.cache import conventions
from hlt_classification.luka_fullstat.contracts import identity
from hlt_classification.luka_fullsim.particles import FIELDS, _matrix, _ranges, physical
from hlt_classification.literature_context.transform import build_inputs
from . import contracts as c, registration, statistics


@contextmanager
def exclusive(root, name):
    """OS releases the advisory lock after a crash; never delete a live claim."""
    import fcntl
    path = Path(root)/(name+'.process_lock')
    with path.open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another '+name+' process is active') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def decode_entries(path, record, member, entries, convention, *, role, permission=None):
    # All permission and entry checks precede uproot.open or tree.arrays.
    if role == 2:
        if permission is None:
            raise PermissionError('Final-test decoder needs both locks and acceptance')
        c.require_access(*permission)
    elif role != 1:
        raise PermissionError('Only validation acceptance or locked final test is supported')
    entries = np.asarray(entries, dtype=np.int64)
    if (not len(entries) or np.any(entries < 0) or np.any(entries >= len(member['roles']))
            or np.any(np.diff(entries) <= 0) or np.any(member['roles'][entries] != role)):
        raise PermissionError('Requested entries differ from the authorized role')
    import uproot
    branches = ['hlt_jet_nparticles', 'jet_nparticles']
    branches += [prefix+field for prefix in ('hlt_part_', 'part_') for field in FIELDS]
    with uproot.open(path, array_cache=None) as handle:
        tree = handle[record['tree_key']]
        for lo, hi in _ranges(entries.tolist(), 2048):
            arrays = tree.arrays(branches, entry_start=lo, entry_stop=hi, library='ak', how=dict)
            for offset, entry in enumerate(range(lo, hi)):
                values = {}
                for side, prefix, count_key in (('hlt', 'hlt_part_', 'hlt_jet_nparticles'),
                                                ('offline', 'part_', 'jet_nparticles')):
                    n = int(arrays[count_key][offset])
                    if n != int(member[count_key][entry]):
                        raise ValueError('Scalar/particle cardinality changed')
                    values[side] = build_inputs(physical(_matrix(arrays, prefix, offset, n), convention, side), capacity=512)
                yield dict(values, identity=np.frombuffer(bytes.fromhex(identity(record, entry)), np.uint8),
                           label=int(member['labels'][entry]), pt=float(member['jet_pt'][entry]))


def collate(rows, side):
    length = max(16, max(len(row[side].features) for row in rows))
    f = np.zeros((len(rows), 17, length), np.float32)
    v = np.zeros((len(rows), 4, length), np.float32)
    mask = np.zeros((len(rows), 1, length), bool)
    for i, row in enumerate(rows):
        n = len(row[side].features)
        f[i, :, :n], v[i, :, :n], mask[i, :, :n] = row[side].features.T, row[side].vectors.T, True
    # No identities, class labels, pT or opposite-view features enter a model.
    return dict(features=f, vectors=v, mask=mask)


def predict_rows(models, rows, batches, *, device):
    import torch
    native = {name: [] for name in c.MODELS}
    # Reuse identical collated HLT arrays among the three HLT classifiers.
    collated = {}
    with torch.inference_mode():
        for name in c.MODELS:
            side = 'offline' if name == 'OFFLINE' else 'hlt'
            for start in range(0, len(rows), batches[name]):
                key = (side, start, batches[name])
                if key not in collated:
                    collated[key] = collate(rows[start:start+batches[name]], side)
                raw = collated[key]
                tensors = {k: torch.from_numpy(v).to(device) for k, v in raw.items()}
                with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                                    enabled=torch.device(device).type == 'cuda'):
                    logits = models[name](**tensors)
                if logits.shape != (len(tensors['features']), 11) or not torch.isfinite(logits).all():
                    raise ValueError('Invalid native classifier output')
                native[name].append(logits.float().cpu())
    logits = {k: torch.cat(v) for k, v in native.items()}
    probabilities = [logits[n].softmax(1).numpy().astype(np.float64) for n in c.MODELS]
    probabilities.append(statistics.ensemble(np.stack([logits[n].numpy() for n in ('MULTI3_C', 'SIX_TEACHER')])))
    y = np.array([r['label'] for r in rows], np.int64)
    p = np.stack(probabilities)
    statistics.probabilities_valid(y, p)
    return dict(identities=np.array([r['identity'] for r in rows], np.uint8), labels=y,
                offline_pt=np.array([r['pt'] for r in rows], np.float64), probabilities=p)


def probe_groups(foundation, members):
    """Canonical 256-aligned batches: first 1024 and longest endpoints."""
    sources = np.concatenate([np.full(np.count_nonzero(m['roles'] == 1), i, np.int64)
                              for i, m in enumerate(members)])
    entries = np.concatenate([np.flatnonzero(m['roles'] == 1) for m in members])
    starts = set(range(0, min(1024, len(entries)), 256))
    for key in ('hlt_jet_nparticles', 'jet_nparticles'):
        lengths = np.concatenate([m[key][m['roles'] == 1] for m in members])
        starts.add(int(np.argmax(lengths))//256*256)
    return [(np.arange(start, min(start+256, len(entries))),
             sources[start:start+256], entries[start:start+256]) for start in sorted(starts)]


def accept(lock, execution, foundation, members, paths, models, device):
    begun = time.monotonic()
    reference = {n: load_npz_arrays(lock['models'][n]['refs']['predictions']['path']) for n in c.MODELS}
    maximum = {n: 0. for n in c.MODELS}
    tested = 0
    for indices, files, entries in probe_groups(foundation, members):
        rows = []
        for fi in np.unique(files):
            rows.extend(decode_entries(paths[fi], foundation['files'][fi], members[fi], entries[files == fi],
                conventions(foundation['content_hash']), role=1))
        pred = predict_rows(models, rows, {n: lock['models'][n]['batch_size'] for n in c.MODELS}, device=device)
        for mi, name in enumerate(c.MODELS):
            ref = reference[name]
            if not all(np.array_equal(pred[k], ref[k][indices]) for k in ('identities', 'labels')):
                raise ValueError('Probe row alignment differs')
            actual, saved = pred['probabilities'][mi], ref['probabilities'][indices]
            maximum[name] = max(maximum[name], float(np.max(np.abs(actual-saved))))
            if not np.allclose(actual, saved, atol=lock['protocol']['probe_absolute_tolerance'],
                               rtol=lock['protocol']['probe_relative_tolerance']):
                raise ValueError(f'Validation-only parity failed for {name}: {maximum[name]:.8g}; test remains sealed')
        tested += len(rows)
    seconds = time.monotonic()-begun
    projected = 2*seconds/tested*lock['protocol']['expected_rows']+3600
    if projected > 46*3600:
        raise RuntimeError('Conservative inference projection exceeds allocation; test remains sealed')
    import resource
    import torch
    peak_host = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    peak_gpu = int(torch.cuda.max_memory_allocated())
    if peak_host > .8*64000*2**20 or peak_gpu > .9*torch.cuda.get_device_properties(0).total_memory:
        raise RuntimeError('Insufficient measured memory margin; test remains sealed')
    return c.artifact('ACCEPTANCE', parents=dict(finalist=lock['content_hash'], execution=execution['content_hash']),
        passed=True, final_test_accessed=False, validation_rows=tested, maximum_probability_error=maximum,
        seconds=seconds, projected_seconds=projected, gpu=torch.cuda.get_device_name(0),
        peak_host_bytes=peak_host, peak_gpu_bytes=peak_gpu, job_id=os.environ['SLURM_JOB_ID'])


def expected_shards(foundation, members, size=4096):
    for fi, (record, member) in enumerate(zip(foundation['files'], members)):
        entries = np.flatnonzero(member['roles'] == 2)
        for start in range(0, len(entries), size):
            chosen = entries[start:start+size]
            yield f'f{fi:02d}_{start:08d}', fi, chosen


def check_shard(root, key, lock, execution, record, member, entries):
    receipt = c.read(root/'predictions'/key/'receipt.json', 'SHARD')
    if receipt['parents'] != dict(finalist=lock['content_hash'], execution=execution['content_hash']):
        raise ValueError('Prediction shard belongs to another locked evaluation')
    c.require_access(lock, execution, c.read(validate_file_ref(receipt['acceptance'], root=root), 'ACCEPTANCE'))
    a = load_npz_arrays(validate_file_ref(receipt['payload'], root=root))
    expected_ids = np.array([np.frombuffer(bytes.fromhex(identity(record, int(e))), np.uint8) for e in entries])
    if (set(a) != {'identities', 'labels', 'offline_pt', 'probabilities'}
            or not np.array_equal(a['identities'], expected_ids)
            or not np.array_equal(a['labels'], member['labels'][entries])
            or not np.array_equal(a['offline_pt'], member['jet_pt'][entries])
            or receipt['rows'] != len(entries) or receipt['key'] != key
            or receipt['final_test_accessed'] is not True):
        raise ValueError('Prediction shard coverage/role/ordering differs')
    statistics.probabilities_valid(a['labels'], a['probabilities'])
    return receipt


def run(root):
    root = Path(root).resolve(strict=True)
    lock, execution = c.locks(root)
    from .submission import worker_identity
    worker_identity(root, 'infer')
    with exclusive(root, 'inference'):
        foundation, members = registration.check_inputs(lock)
        import torch
        from hlt_classification.jetclass2_delphes.model import DelphesParticleTransformer, installed_environment
        if (installed_environment() != execution['environment'] or not torch.cuda.is_available()
                or torch.cuda.device_count() != 1 or 'L40S' not in torch.cuda.get_device_name(0)
                or not torch.cuda.is_bf16_supported()):
            raise PermissionError('Unregistered runtime or GPU')
        if os.environ.get('TORCH_CUDNN_V8_API_DISABLED', 'unset') != lock['cudnn_v8_disabled']:
            raise PermissionError('Historical cuDNN backend differs')
        models = {}
        for name in c.MODELS:
            net = DelphesParticleTransformer()
            net.load_state_dict(torch.load(lock['models'][name]['refs']['checkpoint']['path'],
                                           map_location='cpu', weights_only=True), strict=True)
            models[name] = net.to('cuda').eval()
        print('Authenticating raw source bytes; no test particles decoded yet.', flush=True)
        paths = [data.authenticate_source(lock['raw_container'], record) for record in foundation['files']]
        # Repeat validation-only acceptance on a retry. Its evidence is attempt-specific.
        proof = accept(lock, execution, foundation, members, paths, models, 'cuda')
        proof_path = root/'acceptance'/f'{os.environ["SLURM_JOB_ID"]}.json'
        write_immutable_json(proof_path, proof)
        c.require_access(lock, execution, proof)
        requests = list(expected_shards(foundation, members, lock['protocol']['shard_rows']))
        refs, rows = [], 0
        for key, fi, entries in requests:
            folder = root/'predictions'/key
            if not (folder/'receipt.json').exists():
                # Uncommitted payloads are never reused. Exact deterministic replay
                # may publish the same bytes; differing bytes fail closed.
                decoded = list(decode_entries(paths[fi], foundation['files'][fi], members[fi], entries,
                    conventions(foundation['content_hash']), role=2, permission=(lock, execution, proof)))
                arrays = predict_rows(models, decoded, {n:128 for n in c.MODELS}, device='cuda')
                atomic_publish_bytes(folder/'predictions.npz', deterministic_npz_bytes(arrays))
                rec = c.artifact('SHARD', parents=dict(finalist=lock['content_hash'], execution=execution['content_hash']),
                    key=key, rows=len(entries), payload=file_ref(folder/'predictions.npz', root=root),
                    acceptance=file_ref(proof_path, root=root), final_test_accessed=True)
                write_immutable_json(folder/'receipt.json', rec)
            check_shard(root, key, lock, execution, foundation['files'][fi], members[fi], entries)
            refs.append(file_ref(folder/'receipt.json', root=root))
            rows += len(entries)
            print(f'TEST export {len(refs)}/{len(requests)} shards; {rows:,}/1,500,000 jets', flush=True)
        if rows != lock['protocol']['expected_rows']:
            raise ValueError('Incomplete final-test coverage')
        # Recheck selected inputs and source after inference, before completion.
        registration.check_inputs(lock)
        for record in foundation['files']:
            data.authenticate_source(lock['raw_container'], record)
        manifest = c.artifact('PREDICTIONS', parents=dict(finalist=lock['content_hash'], execution=execution['content_hash']),
            shards=refs, rows=rows, final_test_accessed=True)
        write_immutable_json(root/'prediction_manifest.json', manifest)
        return manifest
