"""Synthetic maximum-cap GPU memory probe; no scientific population or selection."""
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F

from ..run2_campaign import training as donor
from . import contracts as c, models


def run(spec,device,job):
    if spec['mode']!='mini' or device.type!='cuda':
        raise PermissionError('Capacity evidence requires the genuine Oscar GPU miniature')
    b=spec['recipe']['batch'];result={}
    for task in ('T02','W50'):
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
        else:
            groups=[]
            for width,cap in ((19,90),(7,60)):
                p4=torch.randn(b,4,cap,device=device);p4[:,3]=torch.linalg.vector_norm(p4[:,:3],dim=1)+.1
                groups.append((torch.randn(b,width,cap,device=device),p4,torch.ones(b,1,cap,dtype=torch.bool,device=device)))
            # Disable trimming warmup's later random removal: this is the
            # production initial full-cap native forward, with all tokens valid.
            with torch.autocast('cuda',dtype=torch.bfloat16):out=net(*groups)
            loss=F.cross_entropy(out[0].float(),labels)
            loss+=sum(x.square().mean() for x in list(out[2].values())+list(out[3].values())+[out[4]])
            term,_=models.graph_term(net,out,torch.randn(b,128,device=device),50.)
            loss+=term
        loss.backward();optimizer.step();torch.cuda.synchronize(device)
        result[task]=dict(gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),seconds=monotonic()-begin)
        del optimizer,net,loss
        if task=='T02':del side,children
        else:del out,groups,term
        torch.cuda.empty_cache()
    return c.publish(Path(spec['root'])/'capacity.json','CAPACITY',dict(spec=spec['content_hash']),
        job=job,synthetic=True,batch=b,caps=[90,60],tree_internal_nodes=149,results=result,
        device=torch.cuda.get_device_name(device),final_test_accessed=False)
