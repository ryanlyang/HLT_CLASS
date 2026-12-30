"""Actual DE000 objective at W200 and full native caps; synthetic GPU evidence."""
import math
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from ..run2_campaign import training as native, ema
from ..run2_t02 import models, training as donor
from ..run3_pilot import objectives
from . import contracts as c


def loss(net,groups,labels,banks,ix,recipe,matching,rng,target,device):
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        out=net(*groups)
    total,terms=objectives.objective('DE000',out,labels,banks,ix,recipe,3.,matching=matching,rng=rng)
    graph,raw=models.graph_term(net,out,target,200.)
    gradient=donor.gradient_evidence(terms['ce'],graph,net)
    return total+graph,dict(terms,graph=graph,graph_raw=raw),gradient


def run(spec,device,job):
    if spec['mode']!='mini' or device.type!='cuda' or spec['recipe']!=c.recipe('mini'):
        raise PermissionError('W200 full-cap evidence requires the genuine version-2 Oscar miniature')
    begin=monotonic();r=spec['recipe'];b=r['batch'];cfg=r['contrastive']
    per_class=(cfg['broad']+5)//6+max(cfg['same']+1,(cfg['pool']+4)//5)
    count=6*max(per_class,b)
    torch.cuda.empty_cache();native._seed(r['seed'])
    net=models.student().to(device);average=ema.Average(net.native)
    opt=torch.optim.AdamW(net.parameters(),lr=r['peak_lr'],betas=tuple(r['betas']),eps=r['eps'],weight_decay=r['weight_decay'])
    banks={name:(torch.randn(count,128,device=device),torch.randn(count,6,device=device))
           for name in ('OFFLINE','CONCAT','DE050')}
    train=SimpleNamespace(role='train',labels=np.arange(count,dtype=np.int64)%6)
    matching=objectives.OfflineMatching(train,banks['OFFLINE'][0],cfg)
    ix=np.arange(b);labels=torch.as_tensor(train.labels[ix],device=device);groups=[]
    for width,cap in ((19,90),(7,60)):
        p4=torch.randn(b,4,cap,device=device);p4[:,3]=torch.linalg.vector_norm(p4[:,:3],dim=1)+.1
        groups.append((torch.randn(b,width,cap,device=device),p4,torch.ones(b,1,cap,dtype=torch.bool,device=device)))
    target=torch.randn(b,128,device=device);torch.cuda.reset_peak_memory_stats(device)
    net.train();opt.zero_grad(set_to_none=True)
    total,terms,gradient=loss(net,groups,labels,banks,ix,r,matching,np.random.default_rng(r['seed']),target,device)
    if not torch.isfinite(total):raise ValueError('Nonfinite full-cap W200 loss')
    total.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),math.inf,error_if_nonfinite=True)
    opt.step();average.update(net.native);torch.cuda.synchronize(device)
    for network in (net,average.model):
        if any(not torch.isfinite(v).all() for v in network.state_dict().values()):
            raise ValueError('Nonfinite updated W200 parameter/EMA')
    return c.publish(Path(spec['root'])/'capacity.json','CAPACITY',dict(spec=spec['content_hash']),job=job,
        synthetic=True,scientific_population=False,batch=b,caps=[90,60],peak_weight=200,applied_graph_coefficient=200.,
        precision='native_BF16_aux_FP32',objective='unchanged_DE000_plus_T02',synthetic_bank_rows=count,
        full_coefficient_at_peak_lr=True,losses={k:float(v.detach()) for k,v in terms.items()},
        total_loss=float(total.detach()),gradient_norm=float(norm),gradient=gradient,
        parameters_and_ema_finite=True,gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
        device=torch.cuda.get_device_name(device),seconds=monotonic()-begin,final_test_accessed=False)


def completed(spec):
    row=c.read(Path(spec['root'])/'capacity.json','CAPACITY',dict(spec=spec['content_hash']))
    required=dict(synthetic=True,scientific_population=False,batch=128,caps=[90,60],peak_weight=200,
        applied_graph_coefficient=200.,precision='native_BF16_aux_FP32',objective='unchanged_DE000_plus_T02',
        full_coefficient_at_peak_lr=True,parameters_and_ema_finite=True,final_test_accessed=False)
    if (any(row.get(k)!=v for k,v in required.items()) or 'L40S' not in row['device']
            or not 0<row['gpu_reserved_bytes']<43*2**30 or row['synthetic_bank_rows']<128
            or not all(math.isfinite(v) for v in (*row['losses'].values(),row['total_loss'],row['gradient_norm']))):
        raise ValueError('Missing/nonfinite full-cap W200 evidence')
    if not math.isclose(row['losses']['graph'],200.*row['losses']['graph_raw'],rel_tol=1e-6):
        raise ValueError('Capacity graph coefficient differs')
    return row
