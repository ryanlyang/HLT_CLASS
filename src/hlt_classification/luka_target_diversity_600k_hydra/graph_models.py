"""Full-support graph/tree/set teachers; masks never become learned features."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ValidBN(nn.BatchNorm1d):
    def forward(self, x):
        if x.ndim != 2: raise ValueError("BN accepts only real flat nodes/edges")
        if not len(x): return x
        if self.training and len(x) < 2:
            return F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,False,0.,self.eps)
        return super().forward(x)


def segment_mean(x, counts):
    counts = torch.as_tensor(counts,device=x.device,dtype=torch.long)
    total = torch.segment_reduce(x,"sum",lengths=counts)
    return total/counts.clamp(min=1).unsqueeze(-1)


class EdgeConv(nn.Module):
    def __init__(self, in_dim, widths):
        super().__init__()
        layers = []; current = 2*in_dim
        for width in widths:
            layers += [nn.Linear(current,width),ValidBN(width),nn.ReLU()]
            current = width
        self.messages = nn.Sequential(*layers)
        self.shortcut = nn.Identity() if in_dim == current else nn.Linear(in_dim,current)

    def forward(self, x, centers, neighbors, counts):
        messages = self.messages(torch.cat((x[centers],x[neighbors]-x[centers]),dim=-1))
        return F.relu(segment_mean(messages,counts)+self.shortcut(x))


def connected_zero(module):
    # CUDA replicas expose autograd broadcast tensors through _former_parameters
    # rather than parameters(). Empty graphs still need connected zero gradients.
    values=[]; seen=set()
    for child in module.modules():
        for p in (*child._parameters.values(),*getattr(child,"_former_parameters",{}).values()):
            if p is not None and p.numel() and id(p) not in seen:
                seen.add(id(p)); values.append(p)
    return sum((p.reshape(-1)[0]*0 for p in values),start=0.)


def readout(in_dim, activation=nn.ReLU):
    return nn.Sequential(nn.Linear(in_dim,256),activation(),nn.Dropout(.1),
                         nn.Linear(256,128),nn.LayerNorm(128))


class Lund(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        widths = [32,32,64,64,128,128]; current = 3 if name == "T01" else 5
        self.blocks = nn.ModuleList()
        for width in widths:
            self.blocks.append(EdgeConv(current,[width,width])); current = width
        self.merge = nn.Sequential(nn.Linear(448,384),ValidBN(384),nn.ReLU())
        self.empty = nn.Parameter(torch.zeros(384))
        self.heads = nn.ModuleDict({"global":readout(384)})
        if name == "T05": self.heads["primary"] = readout(384)
        self.classifier = nn.Linear(256 if name == "T05" else 128,6)

    def forward(self, batch):
        graph = batch["graph_primary" if self.name == "T03" else "graph_full"]
        counts = graph["counts"]
        x = graph["nodes"][:,:3 if self.name == "T01" else 5]
        if len(x):
            states = []
            for block in self.blocks:
                x = block(x,graph["centers"],graph["neighbors"],graph["edge_counts"]); states.append(x)
            x = self.merge(torch.cat(states,dim=-1))
            pooled = segment_mean(x,counts)
            valid = torch.tensor(counts,device=x.device).unsqueeze(-1)>0
            pooled = torch.where(valid,pooled,self.empty)
        else:
            pooled = self.empty.expand(len(counts),-1)+connected_zero(self.blocks)+connected_zero(self.merge)
        exports = {"global":self.heads["global"](pooled)}
        if self.name == "T05":
            primary = graph["primary"]
            primary_counts = graph["primary_counts"]
            second = segment_mean(x[primary],primary_counts) if len(x) else self.empty.expand(len(counts),-1)
            valid = torch.tensor(primary_counts,device=x.device).unsqueeze(-1)>0
            exports["primary"] = self.heads["primary"](torch.where(valid,second,self.empty))
        # The empty readout also has explicit zero gradients when no jet uses it.
        logits = self.classifier(torch.cat(list(exports.values()),dim=-1))+self.empty.sum()*0
        return logits,exports


class TreeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1,self.norm2 = nn.LayerNorm(128),nn.LayerNorm(128)
        self.attn = nn.MultiheadAttention(128,8,.1,batch_first=True)
        self.ff = nn.Sequential(nn.Linear(128,512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,128))
        self.dropout = nn.Dropout(.1)
        self.relation = nn.Embedding(6,8); self.distance = nn.Embedding(9,8)

    def forward(self, x, padding, relation, distance):
        bias = (self.relation(relation)+self.distance(distance)).permute(0,3,1,2)
        bias = bias.masked_fill(padding[:,None,None,:],float("-inf")).flatten(0,1)
        u = self.norm1(x)
        x = x+self.dropout(self.attn(u,u,u,attn_mask=bias,need_weights=False)[0])
        return x+self.dropout(self.ff(self.norm2(x)))


class TreeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(5,128),nn.GELU(),nn.Linear(128,128))
        self.blocks = nn.ModuleList([TreeAttention() for _ in range(8)])
        self.empty = nn.Parameter(torch.zeros(128))
        self.head = nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.LayerNorm(128))
        self.classifier = nn.Linear(128,6)

    def forward(self, batch):
        nodes = batch["splits"]; selected = [i for i,x in enumerate(nodes) if len(x)]
        pooled = self.empty.expand(len(nodes),-1).clone()
        if selected:
            count = [len(nodes[i]) for i in selected]; cap = max(count)
            padding = torch.arange(cap,device=pooled.device)[None,:] >= torch.tensor(count,device=pooled.device)[:,None]
            values = torch.stack([F.pad(nodes[i],(0,0,0,cap-len(nodes[i]))) for i in selected])
            relation = torch.stack([F.pad(batch["relation"][i],(0,cap-count[j],0,cap-count[j]),value=5) for j,i in enumerate(selected)])
            distance = torch.stack([F.pad(batch["distance"][i],(0,cap-count[j],0,cap-count[j]),value=8) for j,i in enumerate(selected)])
            x = self.embed(values)
            for block in self.blocks: x = block(x,padding,relation,distance)
            pooled[selected] = (x.masked_fill(padding.unsqueeze(-1),0).sum(1)/torch.tensor(count,device=x.device).unsqueeze(-1))
        else:
            pooled = pooled+connected_zero(self.embed)+connected_zero(self.blocks)
        h = self.head(pooled)
        return self.classifier(h),{"global":h}


def neighbors(x, geometry, counts, rank, k):
    centers,adjacent,lengths = [],[],[]
    offset = 0
    for n in counts:
        values = x[offset:offset+n]
        if n == 1:
            ix = torch.zeros((1,1),device=x.device,dtype=torch.long)
        else:
            if geometry:
                dy = values[:,0,None]-values[None,:,0]
                dp = values[:,1,None]-values[None,:,1]
                d = dy.square()+torch.atan2(dp.sin(),dp.cos()).square()
            else:
                d = (values[:,None,:]-values[None,:,:]).square().sum(-1)
            d.fill_diagonal_(float("inf"))
            canonical = torch.argsort(rank[offset:offset+n],stable=True)
            ix = canonical[torch.argsort(d[:,canonical],dim=-1,stable=True)[:,:min(k,n-1)]]
        count = ix.shape[1]
        centers.append(torch.arange(n,device=x.device).repeat_interleave(count)+offset)
        adjacent.append(ix.flatten()+offset)
        lengths.extend([count]*n); offset += n
    return torch.cat(centers),torch.cat(adjacent),torch.tensor(lengths,device=x.device)


class ParticleNet(nn.Module):
    def __init__(self, *, fixed=False, k=16):
        super().__init__()
        self.fixed,self.k = fixed,k
        self.blocks = nn.ModuleList([EdgeConv(17,[64]*3),EdgeConv(64,[128]*3),EdgeConv(128,[256]*3)])
        self.merge = nn.Sequential(nn.Linear(448,1024),ValidBN(1024),nn.ReLU())
        self.head = nn.Sequential(nn.Linear(1024,256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,128),nn.LayerNorm(128))

    def forward(self, batch):
        mask = batch["mask"][:,0]
        x = batch["features"].transpose(1,2)[mask]
        geometry = batch["geometry"][mask]
        rank = batch["canonical_rank"][mask]
        counts = mask.sum(-1).tolist()
        edges = neighbors(geometry,True,counts,rank,self.k)
        states = []
        for index,block in enumerate(self.blocks):
            if index and not self.fixed: edges = neighbors(x.detach(),False,counts,rank,self.k)
            x = block(x,*edges); states.append(x)
        return self.head(segment_mean(self.merge(torch.cat(states,dim=-1)),counts))


class ParticleTeacher(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.branches = nn.ModuleList([ParticleNet(fixed=name == "T07",k=k) for k in ([8,32] if name == "T08" else [16])])
        self.classifier = nn.Linear(256 if name == "T08" else 128,6)

    def forward(self, batch):
        outputs = [branch(batch) for branch in self.branches]
        names = ["small_scale","large_scale"] if self.name == "T08" else ["global"]
        return self.classifier(torch.cat(outputs,dim=-1)),dict(zip(names,outputs))


class SetTeacher(nn.Module):
    def __init__(self, *, energy_flow=False):
        super().__init__()
        self.energy_flow = energy_flow
        self.phi = nn.Sequential(nn.Linear(2 if energy_flow else 17,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,256),nn.ReLU())
        self.head = nn.Sequential(nn.Linear(256,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.LayerNorm(128))
        self.classifier = nn.Linear(128,6)

    def forward(self, batch):
        mask = batch["mask"][:,0]
        if self.energy_flow:
            values,weights = batch["efn_angles"],batch["efn_weights"]
            if torch.any(weights < 0) or not torch.allclose((weights*mask).sum(-1),torch.ones(len(mask),device=mask.device),atol=1e-6,rtol=0):
                raise ValueError("Invalid EFN transverse-energy weights")
        else:
            values = batch["features"].transpose(1,2); weights = torch.ones_like(mask,dtype=values.dtype)
        mapped = self.phi(values).masked_fill(~mask.unsqueeze(-1),0)
        h = self.head((mapped*weights.unsqueeze(-1)).sum(1))
        return self.classifier(h),{"global":h}
