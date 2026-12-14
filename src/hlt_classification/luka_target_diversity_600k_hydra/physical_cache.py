"""Bounded, immutable ragged physical/native inputs with exact ordered joins."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch

from hlt_classification.literature_context.transform import build_inputs
from hlt_classification.data.cache_contracts import array_sha256
from . import contracts as c,artifacts as a
from .physics import Physical

MAX_ROWS,MAX_PARTICLES = 8192,250000
PHYSICAL_FIELDS = ("p4","charge","category","tracking","valid")


def _population(ids,y,role,technical):
    c.role(role)
    if (ids.dtype != np.uint8 or ids.shape != (len(y),32) or y.dtype != np.int64 or y.ndim != 1
            or not len(y) or np.any((y < 0)|(y > 5)) or len(np.unique(ids,axis=0)) != len(y)
            or (not technical and len(y) != c.COUNTS[role])):
        raise ValueError("Invalid ordered input population")


def build(folder, rows, *, view, role, identities, labels, parents, technical=False):
    if view not in ("D000","OFFLINE","U100","CONCAT"):
        raise PermissionError("Undeclared physical view")
    ids,y = np.asarray(identities),np.asarray(labels)
    _population(ids,y,role,technical)
    c.artifact("PHYSICAL_CACHE",parents=parents,technical=technical)
    if not {"source","population","conventions"} <= set(parents):
        raise ValueError("Physical cache source/role/convention bindings missing")
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=False)
    shards = []; pending = []; tokens = cursor = 0
    maxima = total_tokens = zero_pt = 0
    def flush():
        nonlocal cursor,pending,tokens
        if not pending: return
        offsets = np.r_[0,np.cumsum([len(p) for p in pending])].astype(np.int64)
        values = {name:np.concatenate([getattr(p,name) for p in pending]) for name in PHYSICAL_FIELDS}
        native = [build_inputs(p,capacity=max(16,len(p))) for p in pending]
        values.update(offsets=offsets,features=np.concatenate([x.features for x in native]),
                      vectors=np.concatenate([x.vectors for x in native]))
        refs = {name:a.array(folder,f"shards/{cursor:06d}_{name}.npy",x) for name,x in values.items()}
        shards.append(dict(start=cursor,stop=cursor+len(pending),tokens=int(offsets[-1]),payloads=refs))
        cursor += len(pending); pending = []; tokens = 0
    for row_id,label,p in rows:
        index = cursor+len(pending)
        if index >= len(y) or bytes(row_id) != bytes(ids[index]) or int(label) != int(y[index]):
            raise ValueError("Physical reader identity/label/order differs")
        if not isinstance(p,Physical): raise ValueError("Use the TD600K physical convention")
        if pending and (len(pending) >= MAX_ROWS or tokens+len(p) > MAX_PARTICLES): flush()
        # A single unusually long row remains complete even above the shard target.
        pending.append(p); tokens += len(p)
        maxima = max(maxima,len(p)); total_tokens += len(p); zero_pt += int(np.count_nonzero(p.pt == 0))
        if (index+1)%16384==0 or index+1==len(y):
            print(f"TD600K input preparation {view}/{role}: rows={index+1}/{len(y)}",flush=True)
    flush()
    if cursor != len(y): raise ValueError("Incomplete physical reader coverage")
    result = c.artifact("PHYSICAL_CACHE",parents=parents,technical=technical,view=view,role=role,
        rows=len(y),total_particles=total_tokens,max_support=maxima,zero_pt_constituents=zero_pt,
        identities=a.array(folder,"identities.npy",ids),labels=a.array(folder,"labels.npy",y),
        identity_hash=array_sha256(role+"_identities",ids),label_hash=array_sha256(role+"_labels",y),
        physical_dtype="float64",native_dtype="float32",native_features=17,
        native_frontend="literature_context.transform.build_inputs",trim=False,minimum_padding=16,
        shard_max_rows=MAX_ROWS,shard_target_particles=MAX_PARTICLES,shards=shards)
    return a.publish(folder,"physical_cache.json",result)


class Cache:
    def __init__(self, folder, *, view, role, identities, labels, parents, technical=False):
        c.role(role)
        self.folder = Path(folder)
        v = c.validate(a.read(folder,"physical_cache.json"),"PHYSICAL_CACHE",parents,technical=technical)
        ids,y = np.asarray(identities),np.asarray(labels)
        _population(ids,y,role,technical)
        if (view not in ("D000","OFFLINE","U100","CONCAT") or v["view"] != view or v["role"] != role
                or v["rows"] != len(y) or v["physical_dtype"] != "float64" or v["native_dtype"] != "float32"
                or v["native_features"] != 17 or v["trim"] is not False or v["minimum_padding"] != 16
                or v["shard_max_rows"] != MAX_ROWS or v["shard_target_particles"] != MAX_PARTICLES):
            raise ValueError("Physical cache scientific contract differs")
        if (not np.array_equal(a.load_array(folder,v["identities"]),ids)
                or not np.array_equal(a.load_array(folder,v["labels"]),y)
                or v["identity_hash"] != array_sha256(role+"_identities",ids)
                or v["label_hash"] != array_sha256(role+"_labels",y)):
            raise ValueError("Physical cache population differs")
        self.manifest,self.identities,self.labels = v,ids,y
        self.role,self.view = role,view
        self.starts,self.parts = [],[]
        cursor = total = maximum = zero_pt = 0
        for shard in v["shards"]:
            start,stop = shard["start"],shard["stop"]
            if start != cursor or not start < stop <= len(y) or stop-start > MAX_ROWS:
                raise ValueError("Noncontiguous physical cache")
            if set(shard["payloads"]) != {*PHYSICAL_FIELDS,"offsets","features","vectors"}:
                raise ValueError("Unexpected physical payload inventory")
            p = {name:a.load_array(folder,ref) for name,ref in shard["payloads"].items()}
            off = p["offsets"]
            if off.dtype != np.int64 or off.shape != (stop-start+1,) or off[0] != 0 or np.any(np.diff(off) <= 0):
                raise ValueError("Physical cache offsets lost constituents")
            n = int(off[-1]); count = np.diff(off)
            expected = dict(p4=(np.float64,(n,4)),charge=(np.int8,(n,)),category=(np.int8,(n,)),
                tracking=(np.float64,(n,4)),valid=(np.bool_,(n,4)),features=(np.float32,(n,17)),vectors=(np.float32,(n,4)))
            for name,(dtype,shape) in expected.items():
                x = p[name]
                if x.dtype != dtype or x.shape != shape or not np.isfinite(x).all():
                    raise ValueError("Malformed/nonfinite physical cache field")
            if n != shard["tokens"] or (n > MAX_PARTICLES and stop-start != 1):
                raise ValueError("Physical cache shard bounds differ")
            self.starts.append(start); self.parts.append(p)
            cursor = stop; total += n; maximum = max(maximum,int(count.max()))
            zero_pt += int(np.count_nonzero(np.hypot(p["p4"][:,0],p["p4"][:,1]) == 0))
        if cursor != len(y) or total != v["total_particles"] or maximum != v["max_support"] or zero_pt != v["zero_pt_constituents"]:
            raise ValueError("Physical support summary differs")
        self.starts = np.asarray(self.starts,np.int64)

    def __len__(self): return len(self.labels)

    def _index(self,index):
        if not isinstance(index,(int,np.integer)) or not 0 <= index < len(self): raise ValueError("Physical cache index out of range")
        shard = int(np.searchsorted(self.starts,index,side="right")-1)
        p = self.parts[shard]; local = int(index-self.starts[shard])
        return p,slice(int(p["offsets"][local]),int(p["offsets"][local+1]))

    def particle(self,index):
        p,s = self._index(index)
        return Physical(*(p[name][s] for name in PHYSICAL_FIELDS),tuple(map(str,range(s.stop-s.start))))

    def batch(self,indices,*,device="cpu"):
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices): raise ValueError("Invalid input batch indices")
        parts = [self._index(int(i)) for i in indices]
        counts = [s.stop-s.start for _,s in parts]
        cap = max(16,max(counts)); b = len(indices)
        features,vectors,mask = np.zeros((b,17,cap),np.float32),np.zeros((b,4,cap),np.float32),np.zeros((b,1,cap),bool)
        for i,(p,s) in enumerate(parts):
            n = counts[i]; features[i,:,:n] = p["features"][s].T; vectors[i,:,:n] = p["vectors"][s].T; mask[i,0,:n] = True
        return {name:torch.as_tensor(value,device=device) for name,value in dict(features=features,vectors=vectors,mask=mask).items()}
