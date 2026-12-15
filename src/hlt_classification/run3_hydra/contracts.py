"""Run 3 immutable envelopes and payloads. Paths in payload receipts are local basenames."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from ..data.cache_contracts import sha256_file
from .registry import unique

PREFIX = 'SCOUTING_RUN3_HYDRA_'
SCOPES = ('technical', 'development_validation')


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plain(path):
    path = Path(path).absolute()
    require(not path.is_symlink() and path == path.resolve(), f'Noncanonical path {path}')
    return path


def parse(path):
    return json.loads(plain(path).read_bytes(), object_pairs_hook=unique)


def array_hash(name, value, axes='canonical'):
    value = np.asarray(value)
    require(value.dtype.kind in 'iufbS' and value.dtype.isnative, f'Invalid array {name}')
    h = hashlib.sha256(encode([name, value.dtype.str, value.shape, axes]))
    if value.size:
        h.update(memoryview(np.ascontiguousarray(value)).cast('B'))
    return h.hexdigest()


def record(kind, scope, source, parents, **data):
    require(scope in SCOPES and all(re.fullmatch('[0-9a-f]{64}', h) for h in (source, *parents.values())),
            'Invalid artifact scope or parents')
    result = dict(contract=PREFIX + kind + '/v2', schema_version=2, scope=scope, source=source,
                  parents=parents, data=data, final_test_accessed=False, final_test_sealed=True,
                  event_independence_verified=False)
    return {**result, 'content_hash': digest(result)}


def read(path, kind, scope, source, parents=None, keys=None):
    obj = parse(path)
    expected = record(kind, scope, source, obj['parents'] if parents is None else parents, **obj['data'])
    require(encode(obj) == encode(expected), f'Corrupt or foreign {path}')
    if keys is not None:
        require(set(keys) == set(obj['data']), f'Unexpected fields {path}')
    return obj


def sync(folder):
    if os.name == 'posix':
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def ref(path):
    path = plain(path)
    require(path.is_file(), f'Missing file {path}')
    return dict(name=path.name, bytes=path.stat().st_size, sha256=sha256_file(path))


def verify(folder, entry, name=None):
    name = entry['name'] if name is None else name
    require(Path(name).name == name and name not in ('', '.', '..'), 'Invalid payload name')
    path = plain(Path(folder) / name)
    require(ref(path) == entry, f'Payload changed {path}')
    return path


def write(path, writer):
    path = plain(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    fd, tmp = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        item = dict(ref(tmp), name=path.name)
        try:
            os.link(tmp, path)
        except FileExistsError:
            require(ref(path) == item, f'Conflict at {path}')
        sync(path.parent)
        return item
    finally:
        os.unlink(tmp)


def publish(path, obj):
    write(path, lambda f: f.write(encode(obj) + b'\n'))
    return obj


def arrays(path, data):
    require(all(a.dtype.kind in 'iufbS' for a in data.values()), 'Invalid array type')
    return write(path, lambda f: np.savez(f, **data))


def load(folder, entry, name=None):
    with np.load(verify(folder, entry, name), allow_pickle=False) as src:
        require(len(src.files) == len(set(src.files)), 'Duplicate array name')
        return dict(src)
