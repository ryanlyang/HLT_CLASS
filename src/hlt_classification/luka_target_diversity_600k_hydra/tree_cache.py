"""Immutable full C/A descriptors, TRAIN-only feature moments and cached relations."""
from pathlib import Path
import hashlib
import numpy as np

from . import artifacts as a,contracts as c,trees,tree_preparation
from .normalization import Moments

FIELDS = ("leaves","p4","children","parents","features","primary")


def build(folder, physical, *, parents, normalization=None, technical=False,workers=None):
    if physical.view != "OFFLINE" or physical.role not in ("train","validation"):
        raise PermissionError("Tree cache requires declared pure OFFLINE roles")
    if (normalization is None) != (physical.role == "train"):
        raise PermissionError("Only unique TRAIN rows can fit tree moments")
    c.artifact("TREE_CACHE",parents=parents,technical=technical)
    if parents.get("physical") != physical.manifest["content_hash"] or "source" not in parents:
        raise ValueError("Tree/physical source lineage differs")
    if normalization is not None:
        c.validate(normalization,"NORMALIZATION",technical=technical)
        if normalization["role"] != "train" or normalization["normalization_kind"] != "full_split_features":
            raise ValueError("Invalid frozen TRAIN tree moments")
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=False)
    pending = []; relation_pairs = []; shards = []; cursor = nodes = relations_count = 0
    moments = Moments(5)
    probes = sorted(range(len(physical)),key=lambda i:hashlib.sha256(b"TD600K_TREE_WITNESS/v1\0"+bytes(physical.identities[i])).digest())[:16]
    def flush():
        nonlocal cursor,pending,relation_pairs,relations_count
        if not pending: return
        leaf_counts = [len(t.leaves) for t in pending]
        split_counts = [n-1 for n in leaf_counts]
        payloads = {name:np.concatenate([getattr(t,name) for t in pending],axis=0) for name in FIELDS}
        payloads.update(leaf_offsets=np.r_[0,np.cumsum(leaf_counts)].astype(np.int64),
            p4_offsets=np.r_[0,np.cumsum([2*n-1 for n in leaf_counts])].astype(np.int64),
            split_offsets=np.r_[0,np.cumsum(split_counts)].astype(np.int64),
            relation_offsets=np.r_[0,np.cumsum([n*n for n in split_counts])].astype(np.int64),
            relation=np.concatenate([x[0].reshape(-1) for x in relation_pairs]).astype(np.uint8),
            distance=np.concatenate([x[1].reshape(-1) for x in relation_pairs]).astype(np.uint8))
        refs = {name:a.array(folder,f"shards/{cursor:06d}_{name}.npy",value) for name,value in payloads.items()}
        shards.append(dict(start=cursor,stop=cursor+len(pending),payloads=refs))
        cursor += len(pending); pending = []; relation_pairs = []; relations_count = 0
    for index,(tree,relation) in enumerate(tree_preparation.descriptors(physical,workers=workers)):
        if index in probes:
            reference = trees.reference_cluster(physical.particle(index).p4)
            if any(not np.array_equal(getattr(tree,name),getattr(reference,name)) for name in FIELDS):
                raise ValueError("Full tree/reference witness differs")
        if pending and (len(pending) >= 512 or relations_count+len(tree.features)**2 > 2000000): flush()
        pending.append(tree); relation_pairs.append(relation)
        relations_count += len(tree.features)**2; nodes += len(tree.features)
        if physical.role == "train": moments.update(tree.features)
        if (index+1)%8192==0 or index+1==len(physical):
            print(f"TD600K input preparation trees/{physical.role}: rows={index+1}/{len(physical)}",flush=True)
    flush()
    if normalization is None:
        if moments.count:
            mean,scale,floored = moments.finish()
        else:
            mean,scale,floored = np.zeros(5),np.full(5,.001),np.ones(5,bool)
        normalization = c.artifact("NORMALIZATION",parents=dict(physical=physical.manifest["content_hash"]),
            technical=technical,role="train",normalization_kind="full_split_features",mean=mean.tolist(),scale=scale.tolist(),
            count=moments.count,floored=int(floored.sum()),dtype="float64",floor=.001,
            empty_support_policy="zero_mean_std_floor",weighting="all_valid_full_tree_splits_once")
    result = c.artifact("TREE_CACHE",parents=parents,technical=technical,role=physical.role,
        rows=len(physical),splits=nodes,leaf_counts_preserved=True,normalization=normalization,
        identity_hash=physical.manifest["identity_hash"],shards=shards,reference_witness_indices=probes,
        convention="exclusive_CA_full_FP64_rapidity_Escheme_physical_multiset_ties_v1")
    return a.publish(folder,"tree_cache.json",result)


class Cache:
    def __init__(self, folder, physical, *, parents, normalization_hash=None, technical=False):
        self.folder = Path(folder)
        v = c.validate(a.read(folder,"tree_cache.json"),"TREE_CACHE",parents,technical=technical)
        if (physical.view != "OFFLINE" or v["role"] != physical.role or v["rows"] != len(physical)
                or v["identity_hash"] != physical.manifest["identity_hash"] or v["leaf_counts_preserved"] is not True
                or v["convention"] != "exclusive_CA_full_FP64_rapidity_Escheme_physical_multiset_ties_v1"):
            raise ValueError("Tree cache physical/role convention differs")
        norm = c.validate(v["normalization"],"NORMALIZATION",technical=technical)
        if norm["role"] != "train" or norm["normalization_kind"] != "full_split_features" or norm["floor"] != .001:
            raise ValueError("Wrong node normalization")
        if physical.role == "train":
            c.validate(norm,"NORMALIZATION",dict(physical=physical.manifest["content_hash"]),technical=technical)
            if norm["count"] != v["splits"]: raise ValueError("TRAIN node weighting differs")
        elif normalization_hash is None or norm["content_hash"] != normalization_hash:
            raise ValueError("Validation tree cache must bind expected frozen TRAIN moments")
        self.mean,self.scale = np.asarray(norm["mean"],np.float64),np.asarray(norm["scale"],np.float64)
        if (self.mean.shape != (5,) or self.scale.shape != (5,) or not np.isfinite(self.mean).all()
                or not np.isfinite(self.scale).all() or np.any(self.scale < .001)):
            raise ValueError("Invalid tree moments")
        self.parts,self.starts = [],[]
        cursor = splits = 0
        inventory = {*FIELDS,"leaf_offsets","p4_offsets","split_offsets","relation_offsets","relation","distance"}
        for shard in v["shards"]:
            if shard["start"] != cursor or not cursor < shard["stop"] <= len(physical):
                raise ValueError("Noncontiguous tree cache")
            if set(shard["payloads"]) != inventory: raise ValueError("Tree payload inventory differs")
            part = {name:a.load_array(folder,ref) for name,ref in shard["payloads"].items()}
            n = shard["stop"]-cursor
            for name in ("leaf_offsets","p4_offsets","split_offsets","relation_offsets"):
                off = part[name]
                if off.dtype != np.int64 or off.shape != (n+1,) or off[0] != 0 or np.any(np.diff(off) < 0):
                    raise ValueError("Malformed tree offsets")
            leaves = np.diff(part["leaf_offsets"]); counts = np.diff(part["split_offsets"])
            if (np.any(leaves < 1) or not np.array_equal(counts,leaves-1)
                    or not np.array_equal(np.diff(part["p4_offsets"]),2*leaves-1)
                    or not np.array_equal(np.diff(part["relation_offsets"]),counts**2)):
                raise ValueError("Tree lost leaves or relations")
            shapes = dict(leaves=(int(part["leaf_offsets"][-1]),4),p4=(int(part["p4_offsets"][-1]),4),
                children=(int(part["split_offsets"][-1]),2),parents=(int(part["split_offsets"][-1]),),
                features=(int(part["split_offsets"][-1]),5),primary=(int(part["split_offsets"][-1]),),
                relation=(int(part["relation_offsets"][-1]),),distance=(int(part["relation_offsets"][-1]),))
            for name,shape in shapes.items():
                x = part[name]
                dtype = np.float64 if name in ("leaves","p4","features") else np.bool_ if name == "primary" else np.uint8 if name in ("relation","distance") else np.int64
                if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all(): raise ValueError("Malformed tree payload")
            if np.any(part["relation"] > 5) or np.any(part["distance"] > 8): raise ValueError("Invalid attention relation indices")
            self.starts.append(cursor); self.parts.append(part)
            cursor = shard["stop"]; splits += int(counts.sum())
        if cursor != len(physical) or splits != v["splits"]: raise ValueError("Incomplete tree coverage")
        self.starts = np.asarray(self.starts,np.int64)
        self.manifest,self.physical = v,physical

    def get(self,index):
        if not isinstance(index,(int,np.integer)) or not 0 <= index < len(self.physical): raise ValueError("Tree index out of range")
        shard = int(np.searchsorted(self.starts,index,side="right")-1); local = int(index-self.starts[shard]); p = self.parts[shard]
        def span(name): return slice(int(p[name][local]),int(p[name][local+1]))
        leaf,split,all_p4 = span("leaf_offsets"),span("split_offsets"),span("p4_offsets")
        tree = trees.SplitTree(p["leaves"][leaf],p["p4"][all_p4],p["children"][split],p["parents"][split],p["features"][split],p["primary"][split])
        n = len(tree.features); rel = span("relation_offsets")
        return tree,(p["relation"][rel].reshape(n,n),p["distance"][rel].reshape(n,n))

    def batch(self,indices,*,device="cpu"):
        from .graph_inputs import collate
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices): raise ValueError("Invalid tree batch")
        rows = [self.get(int(i)) for i in indices]
        return collate([t for t,_ in rows],self.mean,self.scale,device=device,relation_distance=[d for _,d in rows])
