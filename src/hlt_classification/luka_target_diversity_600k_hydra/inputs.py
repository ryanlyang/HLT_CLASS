"""Exact native frontend plus explicitly teacher-only physical descriptors."""
import numpy as np
import torch

from hlt_classification.literature_context.transform import build_inputs
from . import trees
from .graph_inputs import collate as collate_trees


def frontend(particles, *, device="cpu"):
    if not particles or any(not len(p) for p in particles):
        raise ValueError("Native source views must have complete nonempty support")
    cap = max(16,max(map(len,particles)))
    f = np.zeros((len(particles),17,cap),np.float32)
    v = np.zeros((len(particles),4,cap),np.float32)
    mask = np.zeros((len(particles),1,cap),bool)
    for i,p in enumerate(particles):
        value = build_inputs(p,capacity=cap)
        f[i,:,:len(p)] = value.features.T
        v[i,:,:len(p)] = value.vectors.T
        mask[i,0,:len(p)] = True
    return {k:torch.as_tensor(x,device=device) for k,x in dict(features=f,vectors=v,mask=mask).items()}


def teacher_batch(particles, kind, *, device="cpu", tree_values=None, tree_moments=None):
    if kind not in {f"T{i:02d}" for i in range(1,12)}:
        raise ValueError("Physical descriptors are only for registered Family 1 teachers")
    if kind in {"T01","T02","T03","T04","T05"}:
        if tree_values is None or tree_moments is None:
            raise ValueError("Tree teachers require authenticated cached full trees and TRAIN moments")
        if len(tree_values) != len(particles): raise ValueError("Tree/particle row count differs")
        for p,t in zip(particles,tree_values):
            if len(p) != len(t.leaves): raise ValueError("Tree lost source constituents")
        return collate_trees(tree_values,*tree_moments,device=device)
    if not particles or any(not len(p) for p in particles):
        raise ValueError("Teacher source support is nonempty")
    if kind in ("T10","T11"):
        b,cap = len(particles),max(16,max(map(len,particles)))
        mask = np.zeros((b,1,cap),bool)
        for i,p in enumerate(particles): mask[i,0,:len(p)] = True
        out = dict(mask=torch.as_tensor(mask,device=device))
    else:
        out = frontend(particles,device=device)
        b,_,cap = out["features"].shape
    if kind in {"T06","T07","T08"}:
        geometry = np.zeros((b,cap,2),np.float32)
        ranks = np.zeros((b,cap),np.int64)
        for i,p in enumerate(particles):
            x = p.p4
            geometry[i,:len(p),0] = np.arcsinh(x[:,2]/np.maximum(np.hypot(x[:,0],x[:,1]),1e-12))
            geometry[i,:len(p),1] = np.arctan2(x[:,1],x[:,0])
            # Physical fields only. Every genuine duplicate retains multiplicity.
            columns = np.column_stack((p.p4,p.charge,p.category,p.tracking,p.valid))
            order = np.lexsort(tuple(columns[:,j] for j in reversed(range(columns.shape[1]))))
            ranks[i,:len(p)][order] = np.arange(len(p))
        out.update(geometry=torch.as_tensor(geometry,device=device),canonical_rank=torch.as_tensor(ranks,device=device))
    if kind == "T10":
        angles = np.zeros((b,cap,2),np.float32)
        weights = np.zeros((b,cap),np.float32)
        for i,p in enumerate(particles):
            x = trees.physical_p4(p.p4)
            order = sorted(range(len(x)),key=lambda j:tuple(x[j]))
            total = x[order].sum(0)
            y,phi = trees.rapidity_phi(x); ay,aphi = trees.rapidity_phi(total)
            pt = np.hypot(x[:,0],x[:,1]); denominator = float(pt[order].sum())
            if denominator <= 0: raise ValueError("EFN needs positive scalar transverse momentum")
            angles[i,:len(p)] = np.column_stack((y-ay,trees.wrap(phi-aphi)))
            weights[i,:len(p)] = pt/denominator
        out.update(efn_angles=torch.as_tensor(angles,device=device),efn_weights=torch.as_tensor(weights,device=device))
        # Enforce EFN field access at its model boundary, not only in prose.
    if kind == "T11":
        scalars = np.zeros((b,cap,7),np.float32)
        vectors = np.zeros((b,4,cap),np.float32)
        for i,p in enumerate(particles):
            x = trees.physical_p4(p.p4)
            flags = np.zeros((len(p),5),np.float64)
            known = p.category < 5
            flags[np.flatnonzero(known),p.category[known]] = 1
            scalars[i,:len(p)] = np.column_stack((p.charge,flags,np.log1p(trees.mass2(x))))
            vectors[i,:,:len(p)] = x.T
        out["lorentz_scalars"] = torch.as_tensor(scalars,device=device)
        out["vectors"] = torch.as_tensor(vectors,device=device)
    return out
