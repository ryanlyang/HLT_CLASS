"""Authenticated local inventory and optional one-session transfer to Hydra."""
import base64
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import zlib

from ..run3_pilot import transfer
from .contracts import parse, plain, require

HOME = '/cs/home/rlyang/hlt_u100_pairs/run3_hydra'
DEST = HOME+'/datasets/'+transfer.LOCKED_BUNDLE[:16]


def inventory(bundle, *, local=False, with_files=False):
    bundle = plain(bundle)
    manifest = parse(bundle/'manifest.json')
    require(manifest.get('content_hash') == transfer.LOCKED_BUNDLE, 'Wrong pilot subset')
    transfer._manifest(bundle)
    expected = ['manifest.json'] + [row['path'] for row in manifest['shards']]
    require(len(expected) == 44 and sorted(expected) == sorted(p.name for p in bundle.iterdir()),
            'Incomplete or unexpected bundle')
    if local:
        _,files = transfer.inventory(bundle)
        if with_files:
            return manifest,files
    else:
        transfer.staged_manifest(bundle)
    return manifest


def receive(destination, checksum, free, source, replies):
    import hashlib
    import json
    import os
    from pathlib import Path
    import shutil

    header = source.readline(65536)
    if hashlib.sha256(header).hexdigest() != checksum:
        raise ValueError('Unexpected upload inventory')
    files = json.loads(header)
    folder = Path(destination)
    if folder.resolve() != folder or (folder.exists() and
            any(p.name not in {k for k,_,_ in files} for p in folder.iterdir())):
        raise ValueError('Unexpected Hydra destination')
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    need = sum(n for name,n,_ in files if not (folder/name).exists())
    if need + max(4*2**30, .15*free) > min(free, shutil.disk_usage(folder).free):
        raise OSError('Insufficient staging headroom')

    class Stream:
        def readline(self, limit):
            return header

        def read(self, n):
            return source.read(n)

    # Keep the final acknowledgement until the installed names are durable.
    class Replies:
        def write(self, line):
            if line != checksum:
                replies.write(line)

        def flush(self):
            replies.flush()

    receive_files(destination, checksum, Stream(), Replies())
    if source.read(1):
        raise ValueError('Unexpected trailing transfer bytes')
    if os.name=='posix':
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    print(checksum, file=replies, flush=True)


def upload(bundle, host, free_bytes, *, identity=None):
    require(host and not host.startswith('-') and free_bytes > 0, 'Provide SSH host and verified free bytes')
    args = ['ssh', '-T', '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=30']
    if identity is not None:
        identity = Path(identity).expanduser().absolute()
        require(identity.is_file(), 'Local SSH identity file is unavailable')
        args.extend(['-o', 'IdentitiesOnly=yes', '-i', str(identity)])
    bundle = plain(bundle)
    _, files = inventory(bundle,local=True,with_files=True)
    data = (json.dumps(files)+'\n').encode()
    sha = hashlib.sha256(data).hexdigest()
    code = (inspect.getsource(transfer.receive).replace('def receive(', 'def receive_files(')
            + '\n' + inspect.getsource(receive) + '\nimport sys\n'
            + f'receive({DEST!r},{sha!r},{int(free_bytes)},sys.stdin.buffer,sys.stdout)')
    blob = base64.b64encode(zlib.compress(code.encode())).decode()
    command = shlex.join(['/usr/bin/python3', '-I', '-u', '-B', '-c',
                          f"import base64,zlib;exec(zlib.decompress(base64.b64decode('{blob}')))"])
    args.extend([host,command])
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        proc.stdin.write(data)
        proc.stdin.flush()
        reply = proc.stdout.readline()
        require(reply, 'No transfer response from Hydra. Check SSH login, destination and quota messages above.')
        need = json.loads(reply)
        require(need == [n for n, _, _ in files if n in need], 'Bad transfer request')
        print(f'Hydra verified {len(files)-len(need)}/{len(files)} existing files. Sending {len(need)}.',flush=True)
        for name in need:
            with (bundle/name).open('rb') as stream:
                shutil.copyfileobj(stream, proc.stdin, 1024**2)
            proc.stdin.flush()
            require(proc.stdout.readline().decode().strip() == name, 'Missing confirmation')
            print('Verified', name, flush=True)
        proc.stdin.close()
        require(proc.stdout.read().decode().strip() == sha and proc.wait() == 0, 'Missing final receipt')
    print(f'Verified {len(files)}/{len(files)} files on Hydra.',flush=True)
    return DEST
