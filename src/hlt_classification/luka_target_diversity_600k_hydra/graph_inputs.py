"""CPU collation of immutable tree metadata; no per-node CUDA synchronization."""
import numpy as np
import torch
from .trees import relations


def _pack(trees, mean, scale, *, primary_only, device):
    nodes,edges,primary,counts,primary_counts = [],[],[],[],[]
    offset = 0
    for tree in trees:
        x = ((tree.features-mean)/scale).astype(np.float32)
        e = tree.edges
        mask = tree.primary
        if primary_only:
            chosen = np.flatnonzero(mask)
            mapping = np.full(len(x),-1,np.int64); mapping[chosen] = np.arange(len(chosen))
            good = mask[e[:,0]] & mask[e[:,1]]
            e = mapping[e[good]]
            x = x[mask]; mask = np.ones(len(x),bool)
        count = len(x)
        degree = np.bincount(e[:,0],minlength=count)
        isolated = np.flatnonzero(degree == 0)
        e = np.concatenate((e,np.column_stack((isolated,isolated))))
        if len(e): e = e[np.lexsort((e[:,1],e[:,0]))]
        nodes.append(x); edges.append(e+offset); primary.append(mask)
        counts.append(count); primary_counts.append(int(mask.sum())); offset += count
    e = np.concatenate(edges).reshape(-1,2)
    edge_counts = np.bincount(e[:,0],minlength=offset)
    tensor = lambda x:torch.as_tensor(x,device=device)
    return dict(nodes=tensor(np.concatenate(nodes)),centers=tensor(e[:,0]),neighbors=tensor(e[:,1]),
        edge_counts=tensor(edge_counts),counts=counts,primary=tensor(np.concatenate(primary)),primary_counts=primary_counts)


def collate(trees, mean, scale, *, device="cpu", relation_distance=None):
    mean,scale = np.asarray(mean),np.asarray(scale)
    if (mean.shape != (5,) or scale.shape != (5,) or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or np.any(scale < .001) or not trees):
        raise ValueError("Invalid TRAIN-fitted tree moments")
    relation_distance = [relations(t) for t in trees] if relation_distance is None else relation_distance
    if len(relation_distance) != len(trees): raise ValueError("Cached relation row count differs")
    return dict(graph_full=_pack(trees,mean,scale,primary_only=False,device=device),
        graph_primary=_pack(trees,mean,scale,primary_only=True,device=device),
        splits=[torch.as_tensor(((t.features-mean)/scale).astype(np.float32),device=device) for t in trees],
        relation=[torch.tensor(x[0],device=device,dtype=torch.long) for x in relation_distance],
        distance=[torch.tensor(x[1],device=device,dtype=torch.long) for x in relation_distance])
