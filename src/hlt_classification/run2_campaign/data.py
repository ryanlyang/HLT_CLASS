"""Frozen-role ROOT preparation and lossless packed FP32 particle populations."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import multiprocessing
import os
from pathlib import Path
import tempfile
from time import monotonic

import awkward as ak
import numpy as np
import uproot

from ..data.cache_contracts import load_npz_arrays
from ..run2_inputs import membership as frozen
from . import contracts as c, views

BLOCK = 32768
READ_ROWS = 1024
BUILD_ROWS = 128


def foundation(root, expected=c.MEMBERSHIP):
    root=Path(root).absolute()
    m=frozen.read(frozen.checked_path(root,"membership_manifest.json"),"MANIFEST")
    if (m["content_hash"]!=expected or not m["final_test_inference_sealed"]
            or m["input_contract"]["content_hash"]!=c.inputs.contract()["content_hash"]
            or m["policy"]["classes"]!=list(c.NAMES)):
        raise ValueError("Unexpected frozen Run2 membership")
    return m


def membership_arrays(root, ref):
    p=frozen.checked_path(root,ref["membership"]["path"])
    if p.stat().st_size!=ref["membership"]["bytes"] or c.sha256_file(p)!=ref["membership"]["sha256"]:
        raise ValueError("Frozen membership payload differs")
    a=load_npz_arrays(p)
    if (not np.array_equal(frozen.class_labels(a),a["labels"])
            or a["roles"].dtype!=np.uint8 or a["roles"].shape!=(ref["rows"],)):
        raise ValueError("Invalid frozen membership arrays")
    return a


def selection(root, m, recipe):
    rows=[(r,membership_arrays(root,r)) for r in m["files"]]
    if [r["sha256"] for r,_ in rows]!=sorted(r["sha256"] for r,_ in rows):
        raise ValueError("Frozen source order differs")
    plan={r["sha256"]:{} for r,_ in rows}
    for role in ("train","validation"):
        groups=[np.where(a["roles"]==frozen.ROLES.index(role),a["labels"],-1).astype(np.int8) for _,a in rows]
        labels=np.concatenate(groups)
        keep=np.zeros(len(labels),bool)
        for cls,quota in enumerate(recipe["quotas"][role]):
            ix=np.flatnonzero(labels==cls)
            if recipe["mode"]=="mini":
                rng=np.random.Generator(np.random.PCG64([recipe["seed"],int(role=="validation"),cls,4343]))
                if len(ix)<quota:
                    raise ValueError("Insufficient miniature class population")
                ix=rng.choice(ix,quota,replace=False)
            if len(ix)!=quota:
                raise ValueError("Frozen role quotas differ from recipe")
            keep[ix]=True
        offset=0
        for ref,a in rows:
            ix=np.flatnonzero(keep[offset:offset+len(a["roles"])])
            plan[ref["sha256"]][role]=ix
            offset+=len(a["roles"])
    return plan


def identity_keys(sha, entries):
    prefix=b"RUN2_JET/v1\0"+bytes.fromhex(sha)
    return np.array([hashlib.sha256(prefix+int(e).to_bytes(8,"little")).hexdigest().encode()
                     for e in entries],dtype="S64")


def save_npy(path, array):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            np.save(f,array,allow_pickle=False)
            f.flush();os.fsync(f.fileno())
        try:
            os.link(tmp,path)
        except FileExistsError:
            if path.is_symlink() or c.sha256_file(tmp)!=c.sha256_file(path):
                raise FileExistsError("Conflicting packed array")
    finally:
        os.unlink(tmp)
    return c.ref(path)


def pack_groups(groups):
    result={}
    for i,g in enumerate(groups):
        n=g.mask.sum(axis=(1,2)).astype(np.int64)
        mask=g.mask[:,0]
        result[f"offsets{i}"]=np.r_[0,np.cumsum(n)].astype(np.int64)
        result[f"values{i}"]=np.concatenate((g.features.transpose(0,2,1)[mask],
                                            g.vectors.transpose(0,2,1)[mask]),axis=1).astype(np.float32)
    return result


def join_packed(parts, view):
    out={}
    for i,_ in enumerate(c.LAYOUTS[view]):
        offsets=[np.zeros(1,np.int64)];values=[];total=0
        for a in parts:
            offsets.append(a[f"offsets{i}"][1:]+total)
            values.append(a[f"values{i}"]);total+=len(values[-1])
        out[f"offsets{i}"]=np.concatenate(offsets)
        out[f"values{i}"]=np.concatenate(values,axis=0)
    return out


def selected_arrays(tree, start, stop, keep):
    """Apply role selection inside Uproot; application never receives final-test rows."""
    if keep.dtype!=bool or keep.shape!=(stop-start,):
        raise ValueError("Invalid frozen ROOT cut")
    language=uproot.language.python.PythonLanguage(functions={"frozen_membership":lambda _:keep})
    a=tree.arrays(cut="frozen_membership(jet_label)",entry_start=start,entry_stop=stop,
                  library="ak",how=dict,language=language)
    if len(a["jet_label"])!=int(keep.sum()):
        raise ValueError("Frozen ROOT cut was not applied")
    return a


def _block(spec, ref, start, stop, chosen, members=None):
    name=ref["sha256"]+f"_{start:09d}"
    folder=Path(spec["cache"])/"shards"/name
    parents=dict(spec=spec["content_hash"],membership=spec["parents"]["membership"])
    if (folder/"shard.json").exists():
        saved=c.read(folder/"shard.json","CACHE_SHARD",parents)
        verify_shard(spec,saved)
        return saved
    source=frozen.checked_path(spec["raw"],ref["path"])
    members=membership_arrays(spec["foundation"],ref) if members is None else members
    # Validation of each selected index is independent of the plan's construction.
    for role,entries in chosen.items():
        if not np.all(members["roles"][entries]==frozen.ROLES.index(role)):
            raise PermissionError("Attempt to prepare particles outside an ordinary frozen role")
    rows={role:[] for role in chosen};meta={role:[] for role in chosen}
    timings={view:0. for view in c.LAYOUTS}
    with uproot.open(source,num_workers=1) as f:
        tree=f[ref["tree"]]
        if tree.num_entries!=ref["rows"]:
            raise ValueError("Source ROOT rows differ")
        for begin in range(start,stop,READ_ROWS):
            end=min(begin+READ_ROWS,stop)
            selected={role:ix[(ix>=begin)&(ix<end)] for role,ix in chosen.items()}
            entries=np.sort(np.concatenate(list(selected.values())))
            if not len(entries):
                continue
            keep=np.zeros(end-begin,bool);keep[entries-begin]=True
            a=selected_arrays(tree,begin,end,keep)
            if (not np.array_equal(ak.to_numpy(a["jet_label"]),members["jet_label"][entries])
                    or not np.all(ak.to_numpy(a["hlt_matched"]))):
                raise ValueError("Raw labels or matched identities differ")
            for j in range(0,len(entries),BUILD_ROWS):
                ix=entries[j:j+BUILD_ROWS]
                small={k:v[j:j+BUILD_ROWS] for k,v in a.items()}
                ids=identity_keys(ref["sha256"],ix)
                t=monotonic();groups,_=views.build(small,[x.decode() for x in ids])
                elapsed=monotonic()-t
                for view in timings:
                    timings[view]+=elapsed # overall builder time; not a sum across views
                for role in chosen:
                    mask=np.isin(ix,selected[role],assume_unique=True)
                    if not mask.any():
                        continue
                    packet={}
                    for view,values in groups.items():
                        subset=[type(g)(g.features[mask],g.vectors[mask],g.mask[mask],g.raw_lengths[mask]) for g in values]
                        packet[view]=pack_groups(subset)
                    rows[role].append(packet)
                    meta[role].append(dict(identities=ids[mask],labels=members["labels"][ix[mask]].astype(np.int64),
                                           source_entry=ix[mask].astype(np.int64),
                                           jet_pt=ak.to_numpy(small["jet_pt"])[mask].astype(np.float32),
                                           jet_eta=ak.to_numpy(small["jet_eta"])[mask].astype(np.float32)))
    result=[]
    for role,packets in rows.items():
        if not packets:
            continue
        common={k:np.concatenate([a[k] for a in meta[role]]) for k in meta[role][0]}
        files={}
        class_bytes={}
        for view in c.LAYOUTS:
            packed=join_packed([a[view] for a in packets],view)
            sizes=np.zeros(len(common["labels"]),np.int64)
            for i,(width,_) in enumerate(c.LAYOUTS[view]):
                sizes+=np.diff(packed[f"offsets{i}"])*(width+4)*4+8
            class_bytes[view]=[int(sizes[common["labels"]==k].sum()) for k in range(6)]
            files[view]={key:save_npy(folder/role/view/(key+".npy"),value) for key,value in packed.items()}
        common_ref=c.save_arrays(folder/role/"rows.npz",common)
        result.append(dict(role=role,rows=len(common["labels"]),counts=np.bincount(common["labels"],minlength=6).tolist(),
                           common=common_ref,views=files,view_class_bytes=class_bytes,
                           identity_sha256=hashlib.sha256(common["identities"].tobytes()).hexdigest()))
    return c.publish(folder/"shard.json","CACHE_SHARD",parents,name=name,source=ref["sha256"],
                     start=start,stop=stop,roles=result,builder_seconds=max(timings.values()),
                     logical_roles=["train","validation"],final_test_returned=False)


def verify_shard(spec, shard):
    if shard["parents"]!={"spec":spec["content_hash"],"membership":spec["parents"]["membership"]}:
        raise ValueError("Foreign packed shard")
    for row in shard["roles"]:
        if row["role"] not in ("train","validation"):
            raise PermissionError("Final-test particles cannot enter the cache")
        root=Path(spec["cache"])/"shards"/shard["name"]/row["role"]
        c.verified(root,row["common"],"rows.npz")
        for view,arrays in row["views"].items():
            for key,ref in arrays.items():
                c.verified(root/view,ref,key+".npy")
    return shard


def _source_task(args):
    spec,ref,selected=args
    p=frozen.checked_path(spec["raw"],ref["path"]);before=p.stat()
    if before.st_size!=ref["bytes"] or c.sha256_file(p)!=ref["sha256"]:
        raise ValueError("Source ROOT payload differs")
    out=[]
    members=membership_arrays(spec["foundation"],ref)
    for start in range(0,ref["rows"],BLOCK):
        stop=min(start+BLOCK,ref["rows"])
        selected_block={r:ix[(ix>=start)&(ix<stop)] for r,ix in selected.items()}
        if any(len(ix) for ix in selected_block.values()):
            out.append(_block(spec,ref,start,stop,selected_block,members))
    now=p.stat()
    if (before.st_size,before.st_mtime_ns)!=(now.st_size,now.st_mtime_ns):
        raise ValueError("Source ROOT changed while preparing")
    return out


def prepare(spec, *, workers=4, job=None):
    begin=monotonic()
    m=foundation(spec["foundation"],spec["parents"]["membership"])
    if (Path(spec["root"])/"population.json").exists():
        existing=c.read(Path(spec["root"])/"population.json","POPULATION",dict(spec=spec["content_hash"]))
        for shard in existing["shards"]:
            verify_shard(spec,shard)
        return existing
    plan=selection(spec["foundation"],m,spec["recipe"])
    tasks=[(spec,ref,plan[ref["sha256"]]) for ref in m["files"]
           if any(len(ix) for ix in plan[ref["sha256"]].values())]
    shards=[]
    if workers==1:
        for task in tasks:
            shards.extend(_source_task(task))
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            for result in pool.map(_source_task,tasks):
                shards.extend(result)
                print(f"Prepared {len(shards)} packed source blocks",flush=True)
    shards.sort(key=lambda x:(x["source"],x["start"]))
    sizes={view:sum(ref["bytes"] for sh in shards for row in sh["roles"]
                    for ref in row["views"][view].values()) for view in c.LAYOUTS}
    result=c.publish(Path(spec["root"])/"population.json","POPULATION",dict(spec=spec["content_hash"]),
                     shards=shards,seconds=monotonic()-begin,job=job,view_bytes=sizes,
                     bytes=sum(sizes.values())+sum(row["common"]["bytes"] for sh in shards for row in sh["roles"]))
    return result


@dataclass
class Population:
    role: str
    view: str
    ids: np.ndarray
    labels: np.ndarray
    arrays: dict

    def batch(self, ix, device):
        import torch
        out=[]
        index=np.arange(*ix.indices(len(self.ids))) if isinstance(ix,slice) else np.asarray(ix)
        for i,(width,cap) in enumerate(c.LAYOUTS[self.view]):
            offsets=self.arrays[f"offsets{i}"];values=self.arrays[f"values{i}"]
            lengths=offsets[index+1]-offsets[index]
            columns=np.arange(cap)[None,:]
            positions=offsets[index,None]+columns%np.maximum(lengths[:,None],1)
            positions=np.where(lengths[:,None]>0,positions,len(values)-1)
            packed=values[positions]
            arrays=(packed[:,:,:width].transpose(0,2,1).copy(),packed[:,:,width:].transpose(0,2,1).copy(),
                    (columns<lengths[:,None])[:,None,:])
            tensors=[]
            for x in arrays:
                t=torch.from_numpy(np.ascontiguousarray(x))
                if device.type=="cuda":
                    t=t.pin_memory()
                tensors.append(t.to(device,non_blocking=device.type=="cuda"))
            out.append(tuple(tensors))
        return out


def load(spec, population, stage, role):
    if role not in ("train","validation"):
        raise PermissionError("Final test is sealed")
    if population["parents"]!={"spec":spec["content_hash"]}:
        raise ValueError("Foreign packed population")
    view=c.VIEWS[stage];parts=[];ids=[];labels=[]
    for shard in population["shards"]:
        for row in shard["roles"]:
            if row["role"]!=role:
                continue
            root=Path(spec["cache"])/"shards"/shard["name"]/role
            common=load_npz_arrays(c.verified(root,row["common"],"rows.npz"))
            if (common["identities"].dtype!=np.dtype("S64") or common["labels"].dtype!=np.int64
                    or len(common["labels"])!=row["rows"]
                    or np.bincount(common["labels"],minlength=6).tolist()!=row["counts"]
                    or hashlib.sha256(common["identities"].tobytes()).hexdigest()!=row["identity_sha256"]):
                raise ValueError("Packed row identities/labels differ")
            ids.append(common["identities"]);labels.append(common["labels"])
            # These arrays are concatenated into resident memory below. Eager NPY
            # reads close each file immediately; retained memmaps exhaust the
            # descriptor limit when the population contains many source blocks.
            arrays={key:np.load(c.verified(root/view,ref,key+".npy"),allow_pickle=False)
                    for key,ref in row["views"][view].items()}
            for i,(width,cap) in enumerate(c.LAYOUTS[view]):
                o,v=arrays[f"offsets{i}"],arrays[f"values{i}"]
                if (o.dtype!=np.int64 or o.shape!=(row["rows"]+1,) or o[0]!=0 or o[-1]!=len(v)
                        or np.any(np.diff(o)<0) or np.any(np.diff(o)>cap)
                        or v.dtype!=np.float32 or v.shape!=(int(o[-1]),width+4) or not np.isfinite(v).all()):
                    raise ValueError("Invalid packed particle array")
            parts.append(arrays)
    keys,y=np.concatenate(ids),np.concatenate(labels)
    if (np.bincount(y,minlength=6).tolist()!=spec["recipe"]["quotas"][role]
            or len(np.unique(keys))!=len(keys)):
        raise ValueError("Packed population coverage differs")
    arrays=join_packed(parts,view)
    parts.clear()
    # A final zero row is used only for empty collections, never as an input token.
    for i,(width,_) in enumerate(c.LAYOUTS[view]):
        arrays[f"values{i}"]=np.concatenate((arrays[f"values{i}"],np.zeros((1,width+4),np.float32)))
    return Population(role,view,keys,y,arrays)
