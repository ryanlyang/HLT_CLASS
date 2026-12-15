"""Run 3 radiation tree and dynamic neighborhoods. No labels or cross-jet graph edges."""
import heapq
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from .contracts import require


def cluster(p4):
    """Exclusive Cambridge/Aachen with deterministic physical multiset tie breaking."""
    v = np.array(p4,dtype=np.float64,copy=True)
    n = len(v)
    require(n and v.shape==(n,4) and np.isfinite(v).all() and (v[:,3]>=0).all(), 'Invalid tree input')
    v[v==0] = 0.
    v = v[np.lexsort(v.T[::-1])]
    vectors = np.empty((2*n-1,4),np.float64)
    vectors[:n] = v
    features = np.empty((n-1,5),np.float64)
    children = np.empty((n-1,2),np.int16)
    keys = [(tuple(x),) for x in v]
    y,phi = np.empty((2,2*n-1))
    queue,live = [],set()

    def validate(x):
        e2,p2 = x[...,3]**2,(x[...,:3]**2).sum(-1)
        require((e2-p2 >= -1.e-6*np.maximum(1.,np.maximum(e2,p2))).all(),'Bad invariant mass')
        return np.sqrt(np.maximum(e2-p2,0.))

    def add(i):
        px,py,pz,e = vectors[i]
        y[i] = .5*np.log(max(e+pz,1.e-12)/max(e-pz,1.e-12))
        phi[i] = np.arctan2(py,px)
        if live:
            ids = np.fromiter(live,np.int64)
            dp = phi[i]-phi[ids]
            d2 = (y[i]-y[ids])**2+np.arctan2(np.sin(dp),np.cos(dp))**2
            for j,dist in zip(ids.tolist(),d2.tolist()):
                a,b = (j,i) if keys[j] <= keys[i] else (i,j)
                heapq.heappush(queue,(dist,keys[a],keys[b],a,b))
        live.add(i)

    validate(v)
    for i in range(n):
        add(i)
    for j in range(n-1):
        while True:
            *_,a,b = heapq.heappop(queue)
            if a in live and b in live:
                break
        pa,pb = (float(np.hypot(*vectors[t,:2])) for t in (a,b))
        if (-pa,keys[a]) > (-pb,keys[b]):
            a,b,pa,pb = b,a,pb,pa
        dy = y[b]-y[a]
        dp = phi[b]-phi[a]
        dp = np.arctan2(np.sin(dp),np.cos(dp))
        dr = math.hypot(dy,dp)
        vectors[n+j] = vectors[a]+vectors[b]
        mass = validate(vectors[n+j])
        features[j,:4] = np.log(np.maximum(1.e-8,[pb*dr,dr,pb/(pa+pb) if pa+pb else 0.,mass]))
        features[j,4] = math.atan2(dy,dp)/math.pi if dy or dp else 0.
        children[j] = a,b
        live.difference_update([a,b])
        keys.append(tuple(sorted(keys[a]+keys[b])))
        add(n+j)
    return features,children,vectors[-1]


def trees(groups):
    n = len(groups[0].mask)
    nodes = np.zeros((n,149,5),np.float64)
    children = np.full((n,149,2),-1,np.int16)
    counts = np.empty(n,np.int64)
    for i in range(n):
        leaves = np.concatenate([g.vectors[i].T[g.mask[i,0]] for g in groups])
        x,edges,_ = cluster(leaves)
        counts[i] = len(x)
        nodes[i,:len(x)] = x
        children[i,:len(x)] = np.maximum(edges-len(leaves),-1)
    return dict(nodes=nodes,children=children,counts=counts)


def normalize(arrays,role,moments):
    if role=='train':
        require(moments is None, 'Refit TRAIN tree moments')
        x = arrays['nodes'][np.arange(149)<arrays['counts'][:,None]]
        moments = dict(mean=x.mean(0).tolist(),scale=x.std(0).clip(.001).tolist()) if len(x) else dict(
            mean=[0.]*5,scale=[1.]*5)
    require(moments is not None,'Validation requires frozen tree statistics')
    data = arrays['nodes']
    data -= moments['mean']
    data /= moments['scale']
    arrays['nodes'] = data.astype(np.float32)
    return moments


class ValidBN(nn.BatchNorm1d):
    def forward(self,x):
        if len(x)<2:
            return fn.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,
                                 training=False,eps=self.eps)
        return super().forward(x)


def pool(x,n):
    if not len(x):
        return x.new_zeros((len(n),x.shape[1]))+x.sum()
    return torch.segment_reduce(x,'sum',lengths=n)/n.clamp_min(1)[:,None]


def tree_graph(side):
    n = side['counts']
    valid = torch.arange(149,device=n.device)[None,:]<n[:,None]
    nodes = side['nodes'][valid]
    offsets = n.cumsum(0)-n
    children = side['children'].long()
    b,i,j = (children>=0).nonzero(as_tuple=True)
    a,c = offsets[b]+i,offsets[b]+children[b,i,j]
    singleton = offsets[n==1]
    row = torch.cat((a,c,singleton))
    col = torch.cat((c,a,singleton))
    by_edge = (row*max(1,len(nodes))+col).argsort()
    degree = torch.zeros(len(nodes),dtype=torch.long,device=n.device)
    degree.scatter_add_(0,row,torch.ones_like(row))
    return nodes,(row[by_edge],col[by_edge],degree),n


@torch.no_grad()
def neighbors(values,valid,angular):
    """Stable rank, then sort the chosen neighbors by physical slot for accumulation."""
    x = values.detach().double()
    if angular:
        eta,phi = x.unbind(2)
        dp = phi[:,:,None]-phi[:,None,:]
        d = (eta[:,:,None]-eta[:,None,:]).square()+torch.atan2(dp.sin(),dp.cos()).square()
    else:
        # No quadratic feature tensor, no Gram cancellation at short distances.
        d = torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist').square()
    size = x.shape[1]
    diag = torch.eye(size,dtype=torch.bool,device=x.device)
    n = valid.sum(1)
    d.masked_fill_(~valid[:,None,:] | (diag & (n>1)[:,None,None]),float('inf'))
    k = (n-1).clamp(1,16)
    selected = d.argsort(stable=True)[:,:,:16]
    keep = valid[:,:,None] & (torch.arange(selected.size(2),device=x.device)<k[:,None,None])
    selected = selected.masked_fill(~keep,size).sort(-1).values
    pos = valid.long().flatten().cumsum(0).reshape_as(valid)-1
    batch,center,rank = keep.nonzero(as_tuple=True)
    return pos[batch,center],pos[batch,selected[batch,center,rank]],k[:,None].expand_as(valid)[valid]


class EdgeBlock(nn.Module):
    def __init__(self,dim,width,repeats):
        super().__init__()
        layers = []
        for j in range(repeats):
            layers.extend([nn.Linear(width if j else 2*dim,width), ValidBN(width), nn.ReLU()])
        self.mlp = nn.Sequential(*layers)
        self.skip = nn.Linear(dim,width) if dim!=width else nn.Identity()

    def forward(self,x,edges):
        i,j,degree = edges
        center = x[i]
        message = self.mlp(torch.cat((center,x[j]-center),1))
        return (self.skip(x)+pool(message,degree)).relu()


def coordinates(p4):
    x,y,z,e = p4.double().unbind(-1)
    pt = torch.hypot(x,y)
    phi = torch.atan2(y,x)
    eta = torch.asinh(z/pt.clamp_min(1.e-8))
    return (torch.stack((pt.clamp_min(1.e-6).log(),eta,phi.sin(),phi.cos(),
                         e.clamp_min(1.e-6).log()),-1).float(), torch.stack((eta,phi),-1))


class GraphTeacher(nn.Module):
    def __init__(self,tree):
        super().__init__()
        self.tree = tree
        if tree:
            self.empty = nn.Parameter(torch.zeros(384))
            widths,dim,out = [32,32,64,64,128,128],5,384
        else:
            self.stems = nn.ModuleList(nn.Sequential(nn.Linear(d+5,64),nn.GELU(),nn.Linear(64,64),
                                                    nn.LayerNorm(64)) for d in (30,7,11))
            widths,dim,out = [64,128,256],64,1024
        self.blocks = nn.ModuleList(EdgeBlock(d,w,2 if tree else 3)
                                    for d,w in zip([dim]+widths,widths))
        self.merge = nn.Sequential(nn.Linear(448,out), ValidBN(out), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(out,256),nn.ReLU(),nn.Dropout(.1),
                                     nn.Linear(256,128),nn.LayerNorm(128))
        self.classifier = nn.Linear(128,6)

    def forward(self,groups,side):
        if self.tree:
            x,edges,n = tree_graph(side)
        else:
            inputs,angles,valid = [],[],[]
            for stem,(feat,p4,m,_) in zip(self.stems,groups,strict=True):
                coords,angle = coordinates(p4.transpose(1,2))
                inputs.append(stem(torch.cat((feat.transpose(1,2),coords),2)))
                angles.append(angle)
                valid.append(m[:,0])
            mask = torch.cat(valid,1)
            x = torch.cat(inputs,1)[mask]
            n = mask.sum(1)
            edges = neighbors(torch.cat(angles,1),mask,True)
        states = []
        for i,block in enumerate(self.blocks):
            if not self.tree and i:
                dense = x.new_zeros((*mask.shape,x.size(1)))
                dense[mask] = x.detach()
                edges = neighbors(dense,mask,False)
            x = block(x,edges)
            states.append(x)
        pooled = pool(self.merge(torch.cat(states,1)),n)
        if self.tree:
            pooled = torch.where(n[:,None]>0,pooled,self.empty)
        e = self.readout(pooled)
        return {'logits':self.classifier(e),'E':e}
