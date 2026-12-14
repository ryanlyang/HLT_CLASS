"""Verify a staged pilot or transfer it in one restartable SSH connection."""
from __future__ import annotations

import base64
import hashlib
import inspect
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import zlib

from ..data.cache_contracts import sha256_file, validate_content_hash
from ..scouting.splits import role_records, validate_split_manifest
from .data import CONTRACT, NAMES, QUOTAS, SOURCE, SPLIT

DEST = "/oscar/scratch/rlyang/hlt_classification/datasets/scouting_run3_pilot_v1"
LOCKED_BUNDLE = "0b46575fe616b8e4799a800f5dba03969dca41b0618d21f3b1ccb402af85b934"
# Same shard hashes and metadata, except for the Windows writer's source hash.
REPACKED_BUNDLE = "eb9c1c339d6eb0e82b7565dd0ad46fd736a676fbe3b50002704daa76873172e2"


def _manifest(bundle):
    path = bundle / "manifest.json"
    if bundle.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular pilot manifest")
    raw = path.read_bytes()
    report = json.loads(raw)
    validate_content_hash(report, expected_contract=CONTRACT, expected_schema_version=1)
    if (report["parents"] != {"source": SOURCE, "split": SPLIT}
            or report["classes"] != list(NAMES) or report["final_test_included"] is not False
            or report["quotas"] != {key: list(v) for key, v in QUOTAS.items()}):
        raise ValueError("Unexpected pilot identity")
    return report, raw


def _verify_shard(bundle, row):
    name = row["path"]
    path = bundle / name
    if (Path(name).name != name or path.is_symlink() or not path.is_file()
            or path.stat().st_size != row["bytes"] or sha256_file(path) != row["sha256"]):
        raise ValueError(f"Pilot file missing or changed: {name}")


def staged_manifest(bundle):
    """Authenticate the Oscar copy without the local preparation directory.

    The exact manifest pin binds all roles, sources, quotas and shard hashes.
    Check it before following any shard path.
    """
    bundle = Path(bundle)
    report, _ = _manifest(bundle)
    if report["content_hash"] not in (LOCKED_BUNDLE, REPACKED_BUNDLE):
        raise ValueError("Unregistered staged pilot manifest")
    for row in report["shards"]:
        _verify_shard(bundle, row)
    return report


def inventory(bundle):
    report, raw = _manifest(bundle)
    split = json.loads((bundle.parent / "split.json").read_bytes())
    if validate_split_manifest(split, source_manifest_sha256=SOURCE) != SPLIT:
        raise ValueError("Unexpected pilot split")
    expected = {f"{role}_{i:02d}.npz": (role, r.path, r.sha256)
                for role in QUOTAS for i, r in enumerate(role_records(split, role))}
    totals = {role: [0] * len(NAMES) for role in QUOTAS}
    files = []
    for row in report["shards"]:
        name, role = row["path"], row["role"]
        if expected.pop(name, None) != (role, row["source"], row["source_sha256"]):
            raise ValueError("Unregistered shard or role")
        counts = row["counts"]
        if len(counts) != len(NAMES) or min(counts) < 0 or sum(counts) != row["rows"]:
            raise ValueError(f"Invalid counts for {name}")
        totals[role] = [a+b for a, b in zip(totals[role], counts)]
        _verify_shard(bundle, row)
        files.append((name, row["bytes"], row["sha256"]))
    if expected or totals != report["quotas"]:
        raise ValueError("Incomplete pilot")
    files.append(("manifest.json", len(raw), hashlib.sha256(raw).hexdigest()))
    return report["content_hash"], files


def receive(destination, inventory_sha, source, replies):
    """Self-contained Oscar-side receiver. No command or filename comes from user input."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import shutil
    import tempfile

    data = source.readline(65536)
    if hashlib.sha256(data).hexdigest() != inventory_sha:
        raise ValueError("Transfer inventory differs")
    records = json.loads(data)
    directory = Path(destination)
    if directory.is_symlink() or directory.parent.is_symlink():
        raise ValueError("Unexpected scratch link")
    directory.mkdir(mode=0o700, exist_ok=True, parents=True)
    directory = directory.resolve(strict=True)

    def verify(path, n, sha):
        if path.is_symlink() or not path.is_file() or path.stat().st_size != n:
            raise ValueError(f"Unexpected file: {path.name}")
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024**2), b""):
                h.update(block)
        if h.hexdigest() != sha:
            raise ValueError(f"Checksum differs: {path.name}")

    need = []
    for name, size, sha in records:
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Unexpected filename")
        path = directory / name
        if path.exists() or path.is_symlink():
            verify(path, size, sha)
        else:
            need.append(name)
    if sum(n for k, n, _ in records if k in need) > shutil.disk_usage(directory).free:
        raise OSError("Insufficient filesystem space")
    print(json.dumps(need), file=replies, flush=True)
    for name, size, sha in records:
        if name not in need:
            continue
        fd, tmp = tempfile.mkstemp(dir=directory)
        try:
            with os.fdopen(fd, "wb") as handle:
                remaining = size
                while remaining:
                    block = source.read(min(1024**2, remaining))
                    if not block:
                        raise EOFError(f"Short upload of {name}")
                    handle.write(block)
                    remaining -= len(block)
                handle.flush()
                os.fsync(handle.fileno())
            verify(Path(tmp), size, sha)
            os.link(tmp, directory / name)
        finally:
            os.unlink(tmp)
        print(name, file=replies, flush=True)
    print(inventory_sha, file=replies, flush=True)


def stage(bundle, upload=False):
    digest, files = inventory(bundle)
    dest = DEST + "/" + digest[:16]
    print(f"Verified {len(files) - 1} pilot shards, {sum(n for _, n, _ in files)/2**30:.2f} GiB")
    print(dest, flush=True)
    if not upload:
        print("Local check only. Use --upload for a single Oscar login.")
        return
    if digest not in (LOCKED_BUNDLE, REPACKED_BUNDLE):
        raise ValueError("Unexpected pilot bundle for this Oscar transfer")
    data = (json.dumps(files) + "\n").encode()
    sha = hashlib.sha256(data).hexdigest()
    code = (inspect.getsource(receive) + "\nimport sys\n"
            f"receive({dest!r},{sha!r},sys.stdin.buffer,sys.stdout)")
    # The Oscar gateway joins literal newlines in SSH commands.
    payload = base64.b64encode(zlib.compress(code.encode())).decode()
    run = f"import base64,zlib;exec(zlib.decompress(base64.b64decode('{payload}')))"
    cmd = ["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=30",
           "rlyang@ssh.ccv.brown.edu", shlex.join(["/usr/bin/python3", "-I", "-u", "-B", "-c", run])]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        proc.stdin.write(data)
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("No Oscar transfer response. Check login and connection.")
        need = json.loads(line)
        if not isinstance(need, list) or need != [k for k, _, _ in files if k in need]:
            raise ValueError("Unexpected transfer request")
        for i, name in enumerate(need, 1):
            with (bundle / name).open("rb") as handle:
                shutil.copyfileobj(handle, proc.stdin, length=1024**2)
            proc.stdin.flush()
            if proc.stdout.readline().decode().strip() != name:
                raise RuntimeError(f"Missing confirmation for {name}")
            print(f"Verified on Oscar {i}/{len(need)} {name}", flush=True)
        proc.stdin.close()
        if proc.stdout.readline().decode().strip() != sha or proc.wait() != 0:
            raise RuntimeError("No verified transfer receipt")
    print(f"Oscar subset verified at {dest}. No jobs submitted.")
