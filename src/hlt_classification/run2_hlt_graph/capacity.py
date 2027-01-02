"""Synthetic maximum-cap GPU memory probe; no scientific population or selection."""
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F

from ..run2_campaign import training as donor
from . import contracts as c
from ..run2_t02 import models


def run(spec,device,job):
    if spec['mode']!='mini' or device.type!='cuda':
        raise PermissionError('Capacity evidence requires the genuine Oscar GPU miniature')
    b=spec['recipe']['batch'];result={}
    for task in ('T02',):
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device);donor._seed(12345)
        begin=monotonic();net=(models.teacher() if task=='T02' else models.student()).to(device)
        optimizer=torch.optim.AdamW(net.parameters(),lr=3e-4,**(dict(foreach=False,fused=False) if task=='T02' else {}))
        labels=torch.arange(b,device=device)%6
        if task=='T02':
            children=torch.full((b,149,2),-1,dtype=torch.int16,device=device)
            children[:,1:,0]=torch.arange(148,device=device,dtype=torch.int16)
            side=dict(nodes=torch.randn(b,149,5,device=device),children=children,
                      counts=torch.full((b,),149,dtype=torch.int64,device=device))
            loss=F.cross_entropy(net(None,side)['logits'],labels)
        if not torch.isfinite(loss):raise ValueError('Nonfinite graph capacity loss')
        loss.backward()
        if any(not torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None):raise ValueError('Nonfinite graph capacity gradient')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in net.parameters()):raise ValueError('Nonfinite graph capacity parameters')
        torch.cuda.synchronize(device)
        result[task]=dict(gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),seconds=monotonic()-begin)
        del optimizer,net,loss
        if task=='T02':del side,children
        torch.cuda.empty_cache()
    return c.publish(Path(spec['root'])/'capacity.json','CAPACITY',dict(spec=spec['content_hash']),
        job=job,synthetic=True,batch=b,caps=[90,60],tree_internal_nodes=149,results=result,
        device=torch.cuda.get_device_name(device),final_test_accessed=False)
