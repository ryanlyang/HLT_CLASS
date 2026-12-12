"""Content-addressed, immutable publication and confined payload references."""
from io import BytesIO
import os
import hashlib
import zlib
from pathlib import Path
import numpy as np
from . import ram_store

from hlt_classification.data.cache_contracts import (
    atomic_publish_bytes, load_json, sha256_file, write_immutable_json,
)


def confined(root, name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("Invalid relative payload path")
    if any(x in ("", ".", "..") for x in name.split("/")):
        raise ValueError("Unsafe payload path")
    base = Path(root).resolve()
    path = (base/name).resolve()
    if base not in path.parents:
        raise ValueError("Payload escaped its artifact root")
    return path


def sync_directory(path):
    if os.name=="posix":
        fd=os.open(path,os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)


def reference(root, name):
    path = confined(root, name)
    virtual=ram_store.payload(path)
    if virtual is not None: return dict(path=name,sha256=hashlib.sha256(virtual.read_bytes()).hexdigest(),bytes=virtual.stat().st_size)
    return dict(path=name, sha256=sha256_file(path), bytes=path.stat().st_size)


def authenticate(root, ref):
    path = confined(root, ref["path"])
    virtual=ram_store.payload(path)
    if virtual is not None:
        if virtual.stat().st_size!=ref["bytes"] or hashlib.sha256(virtual.read_bytes()).hexdigest()!=ref["sha256"]:
            raise ValueError("Corrupt or changed RAM payload: "+ref["path"])
        return virtual
    if path.stat().st_size != ref["bytes"] or sha256_file(path) != ref["sha256"]:
        raise ValueError("Corrupt or changed payload: " + ref["path"])
    return path


def exists(root,name):
    path=confined(root,name)
    return ram_store.contains(path) or path.exists()


def write_bytes(path,data):
    path=Path(path)
    if ram_store.covered(path): ram_store.put(path,data)
    else: atomic_publish_bytes(path,data); sync_directory(path.parent)


def rename_directory(source,destination):
    ram_store.rename(source,destination)


def array(root, name, value, *, compression=None):
    output = BytesIO()
    np.save(output, value, allow_pickle=False)
    raw=output.getvalue()
    if compression not in (None,"zlib"): raise ValueError("Undeclared array compression")
    shuffled=compression=="zlib" and len(raw)%4==0 and value.dtype==np.float32
    storage=np.frombuffer(raw,np.uint8).reshape(-1,4).T.copy().tobytes() if shuffled else raw
    encoded=zlib.compress(storage,level=6) if compression=="zlib" else raw
    compressed=compression=="zlib" and len(encoded)<len(raw)
    if compressed: name+=".zlib"
    path = confined(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes(path, encoded if compressed else raw)
    sync_directory(path.parent)
    result=reference(root,name)
    if compressed: result.update(encoding="NPY_BYTESHUFFLE4_ZLIB/v1" if shuffled else "NPY_ZLIB/v1",decoded_sha256=hashlib.sha256(raw).hexdigest(),decoded_bytes=len(raw))
    return result


def load_array(root, ref, *, mmap=True,working_root=None):
    path=authenticate(root,ref)
    if "encoding" not in ref:
        if isinstance(path,ram_store.Payload): return ram_store.array_view(path.path)
        return np.load(path,allow_pickle=False,mmap_mode="r" if mmap else None)
    if (ref["encoding"] not in ("NPY_ZLIB/v1","NPY_BYTESHUFFLE4_ZLIB/v1") or type(ref.get("decoded_bytes")) is not int or ref["decoded_bytes"]<=0
            or len(ref.get("decoded_sha256",""))!=64): raise ValueError("Invalid lossless array encoding")
    from hlt_classification.data.cache_contracts import require_sha256
    require_sha256(ref["decoded_sha256"],name="decoded array")
    cache=None
    if working_root is not None:
        cache=confined(working_root,ref["decoded_sha256"]+".npy")
        if ram_store.contains(cache):
            virtual=ram_store.payload(cache)
            if virtual.stat().st_size!=ref["decoded_bytes"] or hashlib.sha256(virtual.read_bytes()).hexdigest()!=ref["decoded_sha256"]:
                raise ValueError("Corrupt materialized RAM lossless array")
            return ram_store.array_view(cache)
        if cache.exists():
            if cache.stat().st_size!=ref["decoded_bytes"] or sha256_file(cache)!=ref["decoded_sha256"]:
                raise ValueError("Corrupt materialized lossless array")
            return np.load(cache,allow_pickle=False,mmap_mode="r" if mmap else None)
    decoder=zlib.decompressobj()
    raw=decoder.decompress(path.read_bytes(),ref["decoded_bytes"]+1)
    if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data or len(raw)!=ref["decoded_bytes"]:
        raise ValueError("Lossless array decoded size differs")
    if ref["encoding"]=="NPY_BYTESHUFFLE4_ZLIB/v1":
        if len(raw)%4: raise ValueError("Invalid byte-shuffle length")
        raw=np.frombuffer(raw,np.uint8).reshape(4,-1).T.copy().tobytes()
    if hashlib.sha256(raw).hexdigest()!=ref["decoded_sha256"]: raise ValueError("Lossless array decoded bytes differ")
    if cache is not None:
        cache.parent.mkdir(parents=True,exist_ok=True); write_bytes(cache,raw)
        sync_directory(cache.parent)
        if ram_store.contains(cache): return ram_store.array_view(cache)
        return np.load(cache,allow_pickle=False,mmap_mode="r" if mmap else None)
    return np.load(BytesIO(raw),allow_pickle=False)


def publish(root, name, value):
    path = confined(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_immutable_json(path, value)
    # Payloads are durable before the manifest is made visible; sync its directory too.
    sync_directory(path.parent)
    return value


def read(root, name):
    return load_json(confined(root, name))
