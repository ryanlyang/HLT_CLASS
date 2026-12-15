"""One-pass Weaver access and independently seeded removable components."""
import hashlib
from contextlib import contextmanager

import torch
from torch import nn

from .contracts import encode, require


@contextmanager
def initialization(table,component,slot,shape):
    key = ['r3h-v1',12345,component,slot,shape]
    seed = int.from_bytes(hashlib.sha256(encode(key)).digest()[:8],'big') & ((1<<63)-1)
    table[component+'/'+slot] = seed
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        yield


def gather(x,index):
    return x.gather(1,index.clamp_min(0).unsqueeze(-1).expand(-1,-1,x.size(2)))


def encode_groups(native,groups,match=None):
    """Carry the raw slot and packed position alongside p4 through the same permutation."""
    tokens,vec,masks,positions = [],[],[],[]
    for i,((x,v,m,raw),embed,trim,width) in enumerate(zip(
            groups,native.embeds,native.trim,native.widths,strict=True)):
        require(x.size(1)==width and v.shape==(len(x),4,x.size(2)) and raw.shape==m[:,0].shape
                and raw.dtype==torch.long and m.dtype==torch.bool,'Invalid input shape')
        rank = torch.arange(x.size(-1),device=x.device).expand_as(raw).masked_fill(~m[:,0],-1)
        x,(v,slot,pos),m,_ = trim(x,[v,raw[:,None],rank[:,None]],m)
        pos = pos[:,0]
        # Equality with the original sidecar checks even uncapped raw indices.
        if not torch.equal(slot>=0,m) or not torch.equal(
                raw.gather(1,pos.clamp_min(0)).masked_fill(~m[:,0],-1),slot[:,0]):
            raise ValueError('Trimmer lost slot alignment')
        t = embed(x)
        if i==0 and match is not None:
            projection,rows = match
            selected = gather(rows,pos)
            t = t+projection(selected)*selected[...,11:12]*m.transpose(1,2)
        tokens.append(t)
        vec.append(v)
        masks.append(m)
        positions.append(pos)
    require(not native.part.include_global_token, 'Unexpected global token')
    memory,padding = native.part._forward_encoder(torch.cat(tokens,1),torch.cat(vec,2),torch.cat(masks,2))
    require(memory.shape==(*padding.shape,128),'Unexpected Weaver layout')
    return memory,padding,positions


def forward_native(native,groups,match=None):
    tokens,padding,pos = encode_groups(native,groups,match)
    h = native.part._forward_aggregator(tokens,padding)
    return native.classifier(h),h,tokens,padding,pos


def snapshot(model):
    def cpu(d):
        return {k:v.detach().cpu().clone() for k,v in d.items()}
    return dict(weights=cpu(model.state_dict()),trim=cpu({k:v for k,v in model.named_buffers()
                                                         if k.endswith('._counter')}))


def restore(model,state):
    model.load_state_dict(state['weights'],strict=True)
    counters = {k:v for k,v in model.named_buffers() if k.endswith('._counter')}
    require(counters.keys()==state['trim'].keys(),'Trimmer inventory changed')
    for k,v in counters.items():
        t = state['trim'][k]
        require(t.dtype==v.dtype and t.shape==v.shape and 0<=int(t.item())<=5,'Invalid trim state')
        v.copy_(t)
    return model
