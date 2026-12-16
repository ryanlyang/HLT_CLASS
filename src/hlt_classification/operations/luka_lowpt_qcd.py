"""Read-only EOS transfer and local scalar inventory of Luka's extra QCD sample."""
from collections import Counter
from pathlib import Path, PureWindowsPath
import hashlib
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time

import numpy as np
import uproot

from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, load_json, sha256_file, validate_content_hash,
    with_content_hash, write_immutable_json,
)
from hlt_classification.jetclass2_delphes.inventory import latest_tree
from hlt_classification.jetclass2_delphes.schema import validate_tree_schema
from hlt_classification.luka_fullsim.contracts import SCALARS
from hlt_classification.luka_fullstat.data import eligible


SOURCE = '/eos/user/l/llambrec/jetclass/output_20261213_fullsim_fullstat_qcdlowpt'
HOST = 'ryang@lxplus.cern.ch'
TRANSFER = 'LUKA_LOWPT_QCD_TRANSFER/v1'
INVENTORY = 'LUKA_LOWPT_QCD_INVENTORY/v1'
EDGES = (200, 400, 600, 1000, 2000)
GIB = 1024**3


def _send(directory):
    """Self-contained read-only sender run by the system Python on lxplus."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import sys

    def fail(error):
        raise error

    def listing():
        files = []
        for folder, dirs, names in os.walk(directory, onerror=fail):
            if any((Path(folder)/d).is_symlink() for d in dirs):
                raise ValueError('Unexpected directory symlink in source')
            for name in names:
                if name.lower().endswith('.root'):
                    path = Path(folder)/name
                    if path.is_symlink() or not path.is_file():
                        raise ValueError('Unexpected ROOT source: ' + str(path))
                    info = path.stat()
                    files.append((path.relative_to(directory).as_posix(), info.st_size, info.st_mtime_ns))
        return sorted(files)

    files = listing()
    out = sys.stdout.buffer
    out.write(json.dumps([(name, size) for name, size, _ in files]).encode() + b'\n')
    out.flush()
    # One round trip per inventory. Existing files still get a source checksum.
    skip = set(json.loads(sys.stdin.buffer.readline()))
    for name, size, _ in files:
        digest = hashlib.sha256()
        with (Path(directory)/name).open('rb') as stream:
            remaining = size
            while remaining:
                block = stream.read(min(1024**2, remaining))
                if not block:
                    raise IOError('Short source file: ' + name)
                digest.update(block)
                remaining -= len(block)
                if name not in skip:
                    out.write(block)
            if stream.read(1):
                raise IOError('Source grew: ' + name)
        out.write(digest.digest())
    if files != listing():
        raise ValueError('Source changed during transfer')


def sender_command(directory):
    return ['-I', '-u', '-B', '-c', inspect.getsource(_send) + '\n_send(' + repr(str(directory)) + ')']


def _paths(raw, listing):
    if not listing:
        raise ValueError('No ROOT files found in ' + SOURCE)
    paths = {}
    seen = set()
    for name, size in listing:
        if (type(size) is not int or size <= 0 or not name.lower().endswith('.root')
                or name.casefold() in seen):
            raise ValueError(f'Invalid or duplicate ROOT file: {name!r}')
        seen.add(name.casefold())
        p = raw
        for component in name.split('/'):
            if (not re.fullmatch(r'[A-Za-z0-9._+ =-]+', component)
                    or component.endswith(('.', ' ')) or PureWindowsPath(component).is_reserved()):
                raise ValueError(f'Unsafe ROOT path: {name!r}')
            p = p/component
            if p.is_symlink() or p.resolve() != p.absolute():
                raise ValueError(f'Unexpected link: {p}')
        if p.exists() and (not p.is_file() or p.stat().st_size != size):
            raise FileExistsError(f'Conflicting local file: {p}')
        paths[name] = p
    extra = {p.relative_to(raw).as_posix() for p in raw.rglob('*')
             if p.suffix.lower() == '.root'} - paths.keys()
    if extra:
        raise ValueError(f'Unexpected local ROOT files: {sorted(extra)[:3]}')
    return paths


def _receive(stream, path, size, reuse):
    if reuse:
        digest = sha256_file(path)
        if stream.read(32).hex() != digest:
            raise ValueError(f'Existing file differs from source: {path}')
        return digest
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix='.part')
    try:
        with os.fdopen(fd, 'wb') as target:
            remaining = size
            while remaining:
                block = stream.read(min(1024**2, remaining))
                if not block:
                    raise EOFError(f'Transfer interrupted at {path}. Rerun to resume.')
                target.write(block)
                remaining -= len(block)
            target.flush()
            os.fsync(target.fileno())
        expected = stream.read(32).hex()
        if sha256_file(tmp) != expected:
            raise ValueError(f'Source SHA-256 mismatch: {path}')
        os.link(tmp, path)
        return expected
    finally:
        os.unlink(tmp)


def download(folder):
    raw = folder/'raw'
    raw.mkdir(parents=True, exist_ok=True)
    cmd = ['ssh', '-T', '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=30',
           HOST, shlex.join(['python3', *sender_command(SOURCE)])]
    print('Sign in to CERN at the SSH prompts. Reading', SOURCE, flush=True)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            header = proc.stdout.readline(32*1024**2)
            if not header.endswith(b'\n'):
                raise RuntimeError('No complete file list from CERN. Check the SSH messages above.')
            listing = json.loads(header)
            paths = _paths(raw, listing)
            skip = {name for name, p in paths.items() if p.exists()}
            size = sum(n for _, n in listing)
            needed = sum(n for name, n in listing if name not in skip)
            print(f'{len(paths):,} ROOT files, {size/GIB:.2f} GiB, {needed/GIB:.2f} GiB to copy.',
                  flush=True)
            if needed + 2*GIB > shutil.disk_usage(raw).free:
                raise OSError('Insufficient space for the transfer plus a 2 GiB reserve')
            proc.stdin.write(json.dumps(sorted(skip)).encode() + b'\n')
            proc.stdin.close()
            records, done, last = [], 0, 0
            for name, n in listing:
                digest = _receive(proc.stdout, paths[name], n, name in skip)
                records.append(dict(path=name, bytes=n, sha256=digest))
                done += n
                if time.monotonic() - last > 15 or done == size:
                    print(f'Verified {len(records):,}/{len(paths):,} files, '
                          f'{done/GIB:.2f}/{size/GIB:.2f} GiB', flush=True)
                    last = time.monotonic()
            if proc.stdout.read(1) or proc.wait() != 0:
                raise RuntimeError('Remote transfer did not complete cleanly')
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise
    manifest = with_content_hash(dict(contract=TRANSFER, schema_version=1, source=SOURCE,
                                      files=records, bytes=size))
    atomic_publish_bytes(folder/'source.txt', (SOURCE+'\n').encode())
    atomic_publish_bytes(folder/'source.sha256',
                         ''.join(r['sha256']+'  '+r['path']+'\n' for r in records).encode())
    write_immutable_json(folder/'transfer.json', manifest)


def _count(path):
    flow = Counter()
    bins = np.zeros(len(EDGES)+1, dtype=np.int64)
    with uproot.open(path) as f:
        cycle, tree = latest_tree(f)
        result = dict(tree=cycle, entries=int(tree.num_entries))
        try:
            validate_tree_schema(tree)
            if 'jet_eta' not in tree:
                raise ValueError('Missing offline jet_eta for score export')
        except ValueError as exc:
            result['schema_warning'] = str(exc)
        for arrays in tree.iterate(list(SCALARS), library='np', step_size=100_000):
            keep, _, counts = eligible(arrays, 'qcd')
            flow.update(counts)
            bins += np.bincount(np.searchsorted(EDGES, arrays['jet_pt'][keep], side='right'),
                                minlength=len(bins))
        if sum(flow.values()) != tree.num_entries or bins.sum() != flow['selected']:
            raise ValueError('Scalar count mismatch')
    return dict(result, flow=dict(flow), pt_counts=bins.tolist())


def inspect_download(folder):
    manifest = load_json(folder/'transfer.json')
    parent = validate_content_hash(manifest, expected_contract=TRANSFER)
    if manifest['source'] != SOURCE:
        raise ValueError('Unexpected source')
    files = manifest['files']
    paths = _paths(folder/'raw', [(r['path'], r['bytes']) for r in files])
    total = Counter()
    bins = np.zeros(len(EDGES)+1, dtype=np.int64)
    rows = []
    for i, record in enumerate(files, 1):
        name = record['path']
        path = paths[name]
        if not path.is_file() or sha256_file(path) != record['sha256']:
            raise ValueError('Local ROOT file differs: ' + name)
        try:
            row = _count(path)
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f'Could not count {name}: {exc}') from exc
        rows.append(dict(path=name, **row))
        total.update(row['flow'])
        bins += row['pt_counts']
        if i == 1 or i % 100 == 0 or i == len(files):
            print(f'Counted {i:,}/{len(files):,} files, {sum(total.values()):,} raw entries',
                  flush=True)
    issues = []
    if len({r['sha256'] for r in files}) != len(files):
        issues.append('Duplicate ROOT content. Counts may include repeated jets.')
    if len({'merged' in Path(name).parts for name in paths}) > 1:
        issues.append('Mixed merged and other files. Check for double counting.')
    if any('schema_warning' in row for row in rows):
        issues.append('Schema warnings in summary.json. Check compatibility before inference.')
    result = with_content_hash(dict(
        contract=INVENTORY, schema_version=1, parents={'transfer': parent}, source=SOURCE,
        files=rows, entries=sum(total.values()), flow=dict(total), pt_edges_gev=list(EDGES),
        pt_counts=bins.tolist(), warnings=issues, overlap_with_original_verified=False,
    ))
    write_immutable_json(folder/'summary.json', result)
    print(f"\nRaw entries      {result['entries']:>12,}\n"
          f"Unmatched        {total['excluded_unmatched']:>12,}\n"
          f"Matched, empty   {total['excluded_empty']:>12,}\n"
          f"Usable QCD pairs {total['selected']:>12,}\n\nOffline pT (GeV)     QCD pairs")
    for label, count in zip(['<200', '[200,400)', '[400,600)', '[600,1000)', '[1000,2000)',
                             '>=2000'], bins):
        print(f'{label:<17}{count:>12,}')
    for issue in issues:
        print('WARNING:', issue)
    print('Overlap with the previous sample has not been checked.')
    print('Summary:', folder/'summary.json')
    return result
