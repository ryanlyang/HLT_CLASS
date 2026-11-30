"""Three authorized longest rows, before full HLT resident input construction."""
import gc
import time
from pathlib import Path
import numpy as np
import torch
from hlt_classification.data.cache_contracts import write_immutable_json
from hlt_classification.luka_fullsim.preflight_v2 import memory_snapshot
from hlt_classification.luka_sixclass_wide_b256_oscar.early_memory import witnesses
from . import contracts as c, model, training


def run(spec,stage,loaded,device,folder):
    c.main_policy(stage)
    begun=time.monotonic();device=torch.device(device)
    caches,records=witnesses(spec,stage,loaded)
    print(f'B{c.BATCH} early memory: longest authorized HLT rows loaded',flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    net=model.new_model(stage).to(device).train();opt=training.optimizer(net,c.recipe())
    raw=caches['train'].batch(np.zeros(c.BATCH,np.int64))
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        logits=model.forward(net,raw,device,bf16=True)
        loss=torch.nn.functional.cross_entropy(logits.float(),torch.as_tensor(raw['labels'],device=device,dtype=torch.long))
        loss.backward()
        if not torch.isfinite(loss):raise ValueError('Nonfinite early loss')
        bad=[name for name,p in net.mod.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        if bad:raise ValueError('Nonfinite/disconnected native gradient: '+', '.join(bad))
        opt.step();del logits,loss
    opt.zero_grad(set_to_none=True);net.eval()
    with torch.inference_mode():
        for role in ('validation','outside_validation'):
            out=model.forward(net,caches[role].batch(np.zeros(c.EVAL_BATCH,np.int64)),device,bf16=True)
            if not torch.isfinite(out).all():raise ValueError('Nonfinite validation witness')
            del out
    torch.cuda.synchronize(device);memory=memory_snapshot(torch)
    if memory['gpu_peak_bytes']>torch.cuda.get_device_properties(device).total_memory*.92:
        raise MemoryError('Early CUDA witness lacks headroom')
    if memory['peak_rss_bytes']+12*2**30>spec['memory_mb']*1024**2*.95:
        raise MemoryError('Early host memory lacks headroom')
    record=c.artifact('EARLY_MEMORY',parents=dict(spec=spec['content_hash']),stage=stage,
        witnesses=records,batch_size=c.BATCH,evaluation_batch_size=c.EVAL_BATCH,
        native_steps=3,seconds=time.monotonic()-begun,memory=memory,passed=True,
        scope='native_graph_only_full_objective_acceptance_still_required')
    write_immutable_json(Path(folder)/'early_memory.json',record)
    del net,opt,caches,raw;gc.collect();torch.cuda.empty_cache()
    return record
