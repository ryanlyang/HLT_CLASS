"""Explicit LorentzNet-style campaign adaptation; no upstream source port."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .graph_models import connected_zero


def mlp(i,o):
    return nn.Sequential(nn.Linear(i,128),nn.SiLU(),nn.Linear(128,o))


def dot(x,y):
    return x[...,0]*y[...,0]-(x[...,1:]*y[...,1:]).sum(-1)


def psi(x):
    return x.sign()*torch.log1p(x.abs())


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = mlp(259,128)
        self.attention = nn.Linear(128,1)
        self.scalar = mlp(256,128)
        self.coordinate = mlp(128,1)
        self.norm = nn.LayerNorm(128)
        self.checkpoint_chunks = True

    def _chunk(self,h,x,start,stop):
        n = len(x); a,b = x[start:stop,None],x[None,:]
        hi = h[start:stop,None].expand(-1,n,-1); hj = h[None,:].expand(stop-start,-1,-1)
        invariants = torch.stack((dot(a,a).expand(-1,n),dot(a,b),dot(b,b).expand(stop-start,-1)),dim=-1)
        m = self.edge(torch.cat((hi,hj,psi(invariants)),dim=-1))
        valid = torch.arange(start,stop,device=x.device)[:,None] != torch.arange(n,device=x.device)[None,:]
        aggregate = (self.attention(m).sigmoid()*m).masked_fill(~valid.unsqueeze(-1),0).sum(1)/(n-1)
        increment = ((a-b)*self.coordinate(m).tanh()).masked_fill(~valid.unsqueeze(-1),0).sum(1)/(n-1)
        return (self.norm(h[start:stop]+self.scalar(torch.cat((h[start:stop],aggregate),dim=-1))),
                x[start:stop]+.001*increment)

    def forward(self,h,x,*,chunk):
        n = len(x)
        if n == 1:
            aggregate = torch.zeros_like(h)
            zero = sum((connected_zero(m) for m in (self.edge,self.attention,self.coordinate)),start=0.)
            updated = x+zero
            return self.norm(h+self.scalar(torch.cat((h,aggregate),dim=-1)))+zero,updated
        scalars,coordinates = [],[]
        for start in range(0,n,chunk):
            stop = min(start+chunk,n)
            if self.checkpoint_chunks and self.training and torch.is_grad_enabled():
                hnew,xnew = checkpoint(self._chunk,h,x,start,stop,use_reentrant=False,preserve_rng_state=True)
            else:
                hnew,xnew = self._chunk(h,x,start,stop)
            scalars.append(hnew); coordinates.append(xnew)
        return torch.cat(scalars),torch.cat(coordinates)


class LorentzTeacher(nn.Module):
    def __init__(self, *, chunk=32):
        super().__init__()
        if type(chunk) is not int or chunk < 1: raise ValueError("Invalid exact pair chunk")
        self.chunk = chunk
        self.embed = mlp(7,128)
        self.blocks = nn.ModuleList([Block() for _ in range(6)])
        # The final coordinate update has no subsequent scalar message block.
        # Its defined diagnostic output is retained, but unused coefficients
        # must not pretend to be learnable classifier parameters.
        self.blocks[-1].coordinate.requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Dropout(.1),nn.LayerNorm(128))
        self.classifier = nn.Linear(128,6)

    def forward(self,batch):
        outputs = []
        for i,mask in enumerate(batch["mask"][:,0]):
            x = batch["vectors"][i,:,mask].transpose(0,1)[:,[3,0,1,2]]/1000.
            h = self.embed(batch["lorentz_scalars"][i,mask])
            for block in self.blocks: h,x = block(h,x,chunk=self.chunk)
            outputs.append(h.mean(0))
        h = self.head(torch.stack(outputs))
        return self.classifier(h),{"global":h}
