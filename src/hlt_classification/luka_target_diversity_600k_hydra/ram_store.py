"""Process-owned immutable working payloads; OS reclamation on every job exit.

Only explicitly registered, fresh working roots use this backend. Scientific
persistent roots never do. JSON metadata remains named; NPY/PT bytes live in
the allocated process and have no large orphan files after a killed job.
"""
from io import BytesIO
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np

_roots=set()
_budgets={}
_root_refs={}
_usage={}
_files={}
_blobs={}
_references={}
_peak=0
_current=0


def register(root,*,max_bytes=None):
    root=Path(root).resolve()
    if root in _roots: return root
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes<=0): raise ValueError("Invalid RAM payload budget")
    if any(root in old.parents or old in root.parents for old in _roots): raise ValueError("Overlapping RAM ownership roots")
    root.mkdir(parents=True,exist_ok=False)
    _roots.add(root)
    _budgets[root]=max_bytes
    _root_refs[root]={}; _usage[root]=0
    return root


def covered(path):
    path=Path(path).resolve()
    return any(root in path.parents for root in _roots)


def contains(path): return Path(path).resolve() in _files


def put(path,data):
    global _peak,_current
    path=Path(path).resolve()
    if not covered(path) or not isinstance(data,bytes): raise PermissionError("RAM payload escaped its explicit ownership root")
    digest=hashlib.sha256(data).hexdigest()
    if path in _files:
        old=_files[path]
        if old!=digest or _blobs[old]!=data: raise FileExistsError("RAM payload identity is immutable")
        return
    if path.exists(): raise FileExistsError("RAM publication refuses an existing named payload")
    owner=next(root for root in _roots if root in path.parents)
    if _budgets[owner] is not None and digest not in _root_refs[owner]:
        if _usage[owner]+len(data)>_budgets[owner]: raise MemoryError("Working RAM payload budget exceeded before publication")
    if digest not in _blobs:
        _blobs[digest]=data; _references[digest]=0; _current+=len(data)
    elif _blobs[digest]!=data: raise ValueError("RAM content-hash collision")
    _files[path]=digest; _references[digest]+=1
    if digest not in _root_refs[owner]: _root_refs[owner][digest]=0; _usage[owner]+=len(data)
    _root_refs[owner][digest]+=1
    _peak=max(_peak,_current)


def retire(path):
    global _current
    path=Path(path).resolve()
    digest=_files.pop(path)
    owner=next(root for root in _roots if root in path.parents)
    _root_refs[owner][digest]-=1
    if not _root_refs[owner][digest]: del _root_refs[owner][digest]; _usage[owner]-=len(_blobs[digest])
    _references[digest]-=1
    if not _references[digest]:
        _current-=len(_blobs[digest]); del _references[digest]; del _blobs[digest]


def payload(path):
    path=Path(path).resolve()
    if path not in _files: return None
    return Payload(path)


class Payload:
    def __init__(self,path): self.path=path
    def read_bytes(self): return _blobs[_files[self.path]]
    def stat(self): return SimpleNamespace(st_size=len(self.read_bytes()),st_dev=0,st_ino=0)
    def unlink(self): retire(self.path)
    def is_file(self): return contains(self.path)
    def exists(self): return contains(self.path)


def array_view(path):
    data=payload(path).read_bytes(); stream=BytesIO(data)
    version=np.lib.format.read_magic(stream)
    if version==(1,0): shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
    elif version==(2,0): shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
    else: raise ValueError("Unsupported working NPY header version")
    if dtype.hasobject: raise ValueError("RAM arrays never unpickle object data")
    count=int(np.prod(shape,dtype=np.int64)); offset=stream.tell()
    if offset+count*dtype.itemsize!=len(data): raise ValueError("Working NPY byte coverage differs")
    return np.frombuffer(data,dtype=dtype,count=count,offset=offset).reshape(shape,order="F" if fortran else "C")


def rename(source,destination):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    selected={old:destination/old.relative_to(source) for old in _files if source in old.parents}
    if selected and (not covered(destination) or any(new in _files for new in selected.values())):
        raise ValueError("RAM directory rename escaped ownership or would overwrite payloads")
    if selected and next(root for root in _roots if source in root.parents or root in source.parents)!=next(root for root in _roots if destination in root.parents or root in destination.parents):
        raise ValueError("RAM directory rename cannot cross ownership roots")
    source.rename(destination)
    for old,new in selected.items(): _files[new]=_files.pop(old)


def names(folder):
    folder=Path(folder).resolve()
    return {path.name for path in _files if path.parent==folder}


def inventory(root):
    root=Path(root).resolve(); result={}; seen=set()
    for path,digest in _files.items():
        if root not in path.parents or digest in seen: continue
        seen.add(digest); group=path.relative_to(root).parts[0]
        result[group]=result.get(group,0)+len(_blobs[digest])
    return result


def statistics():
    return dict(current_unique_payload_bytes=_current,peak_unique_payload_bytes=_peak,
        logical_payloads=len(_files),unique_payloads=len(_blobs),named_large_payload_files=0,
        lifetime="allocated_process; kernel reclaims memory on exit or kill")


def budget(root): return _budgets[Path(root).resolve()]


def discard_working_subtree(folder):
    folder=Path(folder).resolve()
    if not covered(folder): raise PermissionError("Working discard escaped RAM ownership")
    for path in list(_files):
        if folder in path.parents: retire(path)


def release(root):
    root=Path(root).resolve()
    if root not in _roots: raise PermissionError("RAM root was not owned by this process")
    for path in list(_files):
        if root in path.parents: retire(path)
    _roots.remove(root)
    _budgets.pop(root)
    _root_refs.pop(root); _usage.pop(root)
