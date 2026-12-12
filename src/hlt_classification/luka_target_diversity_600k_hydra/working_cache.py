"""Rebuildable node-local inputs; persistent metadata authenticates every byte."""
from contextlib import contextmanager
import os
from pathlib import Path
import numpy as np

from hlt_classification.cms_proxy_ladder.views import match_particles
from . import artifacts as a,contracts as c,registry as r,reader,physical_cache,tree_cache
from .physics import hybrid,union
from . import ram_store


def workspace(root):
    value=c.validate(a.read(root,"control/workspace.json"),"TECHNICAL_SPEC",technical=True)
    if (value.get("policy")!="node_local_rebuildable_inputs_and_technical_qualification/v1" or not Path(value["working_root"]).is_absolute()
            or value.get("backend")!="process_owned_ram/v1"):
        raise ValueError("Unqualified working storage policy")
    return value


def allocate(base,source_hash,population_hash,*,development=False):
    job=os.environ.get("SLURM_JOB_ID","")
    if not development and (not job.isdigit() or int(job)<=0):
        raise PermissionError("Working RAM must belong to an allocated Slurm process")
    root=Path(base)/"allocations"/f"{job or 'local'}_{os.getpid()}"/source_hash/population_hash
    memory=os.environ.get("SLURM_MEM_PER_NODE")
    if memory is None and os.environ.get("SLURM_MEM_PER_CPU","").isdigit():
        memory=str(int(os.environ["SLURM_MEM_PER_CPU"])*int(os.environ.get("SLURM_CPUS_PER_TASK","1")))
    if not development and (memory is None or not memory.isdigit() or int(memory)<=0):
        raise PermissionError("Working RAM requires an explicit allocated memory budget")
    cap=int(.75*int(memory)*1024**2) if memory is not None and memory.isdigit() else None
    return ram_store.register(root,max_bytes=cap)


def runtime(root):
    value=workspace(root)
    return allocate(value["working_root"],value["parents"]["source"],value["parents"]["population"])


@contextmanager
def claim(root,name):
    path=a.confined(root,"claims/"+name+".lock"); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as handle:
        if os.name=="posix":
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX)
        else:
            import msvcrt
            if handle.tell()==0: handle.write(b"0"); handle.flush()
            handle.seek(0); msvcrt.locking(handle.fileno(),msvcrt.LK_LOCK,1)
        try: yield
        finally:
            if os.name=="posix": fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
            else: handle.seek(0); msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def retain_metadata(prepared,persistent,*,technical=False):
    """Copy authenticated manifests only, without a persistent physical/tree copy."""
    prepared,persistent=Path(prepared),Path(persistent)
    value=c.validate(a.read(prepared,"inputs.json"),"INPUTS",technical=technical)
    for name in ("conventions.json","inputs.json"):
        a.publish(persistent,name,a.read(prepared,name))
    for entry in value["caches"].values():
        path=a.authenticate(prepared,entry["manifest"])
        metadata=a.read(path.parent,path.name)
        if metadata["content_hash"]!=entry["content_hash"]: raise ValueError("Cache metadata identity differs")
        a.publish(persistent,entry["manifest"]["path"],metadata)
    return value


def ensure(metadata,working,population,task,*,source_hash,technical=False,roles=("train","validation")):
    metadata,working=Path(metadata),Path(working)
    if not roles or len(set(roles))!=len(roles): raise ValueError("Invalid working-cache role inventory")
    for role in roles: c.role(role)
    value=c.validate(a.read(metadata,"inputs.json"),"INPUTS",technical=technical)
    if value["parents"].get("source")!=source_hash or value["parents"].get("population")!=population.manifest["content_hash"]:
        raise ValueError("Working cache source/population differs")
    working.mkdir(parents=True,exist_ok=True)
    for name in ("conventions.json","inputs.json"): a.publish(working,name,a.read(metadata,name))
    definition=r.cell(task); kind=definition.get("bank")
    needed=["D000"] if definition["role"]=="student" else ["D000","OFFLINE"] if kind=="F" else ["U100"] if kind=="U" else ["CONCAT"] if kind=="C" else ["OFFLINE"]
    caches={}
    def obtain(view,role):
        if (view,role) in caches: return caches[view,role]
        entry=value["caches"][view+"_"+role]
        expected_path=a.authenticate(metadata,entry["manifest"])
        expected=a.read(expected_path.parent,expected_path.name)
        meta=population.arrays(role); folder=working/view/role
        if view in ("U100","CONCAT"):
            h,o=obtain("D000",role),obtain("OFFLINE",role)
        with claim(working,view+"_"+role):
            if not folder.exists():
                if view in ("D000","OFFLINE"):
                    side="hlt" if view=="D000" else "offline"
                    records=((rid,label,parts[side]) for rid,label,parts in reader.selected(population,role,sides=(side,)))
                else:
                    def derived():
                        for i in range(len(h)):
                            hp,op=h.particle(i),o.particle(i)
                            particle=union(hp,op) if view=="CONCAT" else hybrid(hp,op,match_particles(hp,op))
                            yield bytes(h.identities[i]),int(h.labels[i]),particle
                    records=derived()
                physical_cache.build(folder,records,view=view,role=role,identities=meta["identities"],labels=meta["labels"],parents=entry["parents"],technical=technical)
            cache=physical_cache.Cache(folder,view=view,role=role,identities=meta["identities"],labels=meta["labels"],parents=entry["parents"],technical=technical)
            if cache.manifest!=expected: raise ValueError("Rebuilt input bytes/manifest differ from authenticated preparation")
        caches[view,role]=cache
        return cache
    for role in roles:
        for view in needed: obtain(view,role)
        if kind in {f"T{i:02d}" for i in range(1,6)}:
            entry=value["caches"]["trees_"+role]; folder=working/"trees"/role
            path=a.authenticate(metadata,entry["manifest"]); expected=a.read(path.parent,path.name)
            normal=None if role=="train" else a.read(metadata,value["caches"]["trees_train"]["manifest"]["path"])["normalization"]
            with claim(working,"trees_"+role):
                if not folder.exists(): tree_cache.build(folder,caches["OFFLINE",role],parents=entry["parents"],normalization=normal,technical=technical)
                tree=tree_cache.Cache(folder,caches["OFFLINE",role],parents=entry["parents"],normalization_hash=normal["content_hash"] if normal else None,technical=technical)
                if tree.manifest!=expected: raise ValueError("Rebuilt full trees or TRAIN moments differ")
    return working
