"""Canonical state digests without RNG consumption or in-place state changes."""
import hashlib,json
import numpy as np
import torch


def tree_hash(value):
    digest=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous().numpy();digest.update(b'tensor');visit((a.dtype.str,a.shape));digest.update(a.tobytes())
        elif isinstance(x,np.ndarray):
            if x.dtype.hasobject:raise ValueError('Object state hashing forbidden')
            digest.update(b'array');visit((x.dtype.str,x.shape));digest.update(x.tobytes())
        elif isinstance(x,dict):
            digest.update(b'dict'+str(len(x)).encode())
            for key in sorted(x,key=lambda k:(type(k).__name__,repr(k))):visit(key);visit(x[key])
        elif isinstance(x,(tuple,list)):
            digest.update(type(x).__name__.encode()+str(len(x)).encode())
            for item in x:visit(item)
        elif x is None or isinstance(x,(str,int,float,bool)):
            encoded=json.dumps(x,allow_nan=False,separators=(',',':')).encode();digest.update(type(x).__name__.encode()+str(len(encoded)).encode()+b':'+encoded)
        else:raise TypeError('Unsupported state digest type: '+type(x).__name__)
    visit(value);return digest.hexdigest()


def trajectory(state):
    from .artifacts import components
    return dict(components=components(state['model']),optimizer_sha256=tree_hash(state['optimizer']),
        rank_rng_sha256=tree_hash(state['rng']),averages_sha256=tree_hash(state.get('averages',{})),
        controller_sha256=tree_hash(state.get('controller_state',{})))
