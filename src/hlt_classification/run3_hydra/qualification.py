"""Compute-node conformance and cost measurements. Only the technical scope may use them."""
from pathlib import Path
import gc
import os
import tempfile
import time

import numpy as np
import torch

from ..run3_pilot import sampling, objectives
from . import banks, contracts as c, host_memory, native, parallel, population, registry, resources, restart, training

DEV = parallel.DEVICES


def equal(a,b):
    if isinstance(a,torch.Tensor):
        c.require(a.dtype==b.dtype and torch.equal(a.cpu(),b.cpu()),'Replica or continuation differs')
    elif isinstance(a,dict):
        c.require(a.keys()==b.keys(),'State keys differ')
        for k in a:
            equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        for x,y in zip(a,b,strict=True):
            equal(x,y)
    else:
        c.require(a==b,'State differs')


def parity(run,key):
    """Test the bound model with long real groups and an asymmetric artificial batch."""
    store = run.store(key,'train')
    count = sum(v.sum((1,2)) for k,v in store.arrays.items() if k.startswith('m') and k[1:].isdigit())
    ix = np.argsort(-count,kind='stable')[:128]
    if key=='OFFLINE':
        for name in ('x2','p2','m2','slot2'):
            v = store.arrays[name].copy()
            v[ix[:32]] = -1 if name=='slot2' else 0
            store.arrays[name] = v
    store.labels = store.labels.copy()
    store.labels[ix] = np.repeat(np.arange(4),32)
    results = []
    for serial in (True,False):
        model = run.create(key,{}).to(DEV[0])
        opt = training.optimizer(model,run.cfg)
        restart.seed(456)
        rng = np.random.default_rng(456)
        history = []
        for i in range(1,8):
            # Memory-limited CONCAT checks use offload on both full batches.
            # The tail compares hooks directly with ordinary storage.
            batch = ix if i%2 else ix[:64]
            hooks = key=='CONCAT' and (not serial or len(batch)==128)
            stats,_ = training.update(model,opt,store,batch,{},None,rng,run.cfg,i,96,DEV,
                                    serial=serial,offload=hooks)
            snap = native.snapshot(model)
            c.require(all(t.item()==(0 if '.part.trimmer.' in name else min(i,5))
                          for name,t in snap['trim'].items()),'Bad trim clock')
            history.append({k:v.cpu() for k,v in stats.items()})
            if i==5 and not serial:
                state = restart.state(model,opt,rng,1,5,{},None)
                with tempfile.TemporaryDirectory(dir=run.root) as tmp:
                    ref = restart.save(Path(tmp)/'fixture.pt',state)
                    model = run.create(key,{}).to(DEV[0])
                    opt = training.optimizer(model,run.cfg)
                    restart.restore(model,opt,rng,restart.load(tmp,ref,'fixture.pt'),1,5,{})
        weights = native.snapshot(model)
        gradients = [p.grad.cpu() for p in model.parameters()]
        results.append((weights,gradients,restart.capture(),history,
                        [{k:v.cpu() for k,v in state.items()} for state in opt.state.values()]))
        del model,opt
    equal(*results)
    return dict(steps=7,tail=64,reload=5,history=c.digest([{k:v.tolist() for k,v in row.items()}
                for row in history]),weights=banks.signature({k:v.numpy() for k,v in weights['weights'].items()}))


def continuation(run):
    """Two miniature epochs, uninterrupted vs a new optimizer restored from disk."""
    train,val = (run.store('M0HLT',role) for role in ('train','validation'))
    results = []
    cfg = dict(run.cfg,epochs=2)
    with tempfile.TemporaryDirectory(dir=run.root) as tmp:
        for method in ('continuous','resume'):
            folder = Path(tmp)/method
            for stop in ([None] if method=='continuous' else [1,None]):
                model = run.create('M0HLT',{}).to(DEV[0])
                j = restart.Journal(folder,run.scope,run.source,{'spec':run.lock},cfg)
                training.train(model,train,val,{},j,DEV,stop_after=stop)
                del model
            row = j.chain[-1]
            state = restart.load(j.live,row['data']['state'],'epoch-02.pt')
            # Wall times in the predecessor receipt are not numerical state.
            state.pop('parents')
            results.append(state)
    equal(*results)
    return dict(epochs=2,updates=state['update'],selected=state['winning']['epoch'])


def replay_layouts(run):
    """Catch head-dependent CUDA rounding before releasing any miniature fits."""
    from .students import Deployment
    c.require(run.scope=='technical','Technical worker only')
    # All students share the Scouting-only validation view. Exercise actual
    # four-device packing after trim warmup without loading any target banks.
    val = run.store('M0HLT','validation')
    hashes = {}
    for key in ('R02','R03','R04','R05','R06','R10','M03','M08','M15'):
        fit = run.create(key,{}).to(DEV[0])
        for trim in fit.selected.trim:
            trim._counter.fill_(trim.warmup_steps)
        before = training.predict(fit,val,DEV)['logits']
        exported = Deployment(native.snapshot(fit.selected)).to(DEV[0])
        after = training.predict(exported,val,DEV)['logits']
        hashes[key] = c.array_hash('logits',before)
        c.require(hashes[key]==c.array_hash('logits',after),f'Deployment replay layout differs for {key}')
        del fit, exported
    print('Exact Scouting replay before miniature training:',list(hashes),flush=True)
    return hashes


def start_memory(run):
    job,limits = os.environ['SLURM_JOB_ID'],run.spec['data']['limits']
    c.require(run.workers==host_memory.WORKERS,'Unqualified loader concurrency')
    initial = host_memory.read()
    print('Hydra host memory source',initial,flush=True)
    resources.check_host_budget(initial,job,limits,startup=True)
    return initial


def mechanics(run):
    c.require(run.scope=='technical','Technical worker only')
    initial = start_memory(run)
    evidence = dict(replay_layouts=replay_layouts(run),
                    parity={k:parity(run,k) for k in ('M0HLT','OFFLINE','CONCAT')},
                    continuation=continuation(run))
    counter = host_memory.final(initial)
    resources.check_host_budget(counter,os.environ['SLURM_JOB_ID'],run.spec['data']['limits'])
    print('Hydra mechanics host memory',counter,flush=True)
    return dict(host_counter=counter,**evidence)


class Meter:
    def __init__(self):
        self.peak = [0]*4
        self.non_torch = [0]*4
        self.total = [0]*4

    def sample(self):
        for j,d in enumerate(DEV):
            torch.cuda.synchronize(d)
            free,total = torch.cuda.mem_get_info(d)
            self.total[j] = total
            self.peak[j] = max(self.peak[j],total-free)
            self.non_torch[j] = max(self.non_torch[j],total-free-torch.cuda.memory_reserved(d))
        return time.monotonic()

    def devices(self):
        self.sample()
        out = []
        for j,d in enumerate(DEV):
            reserved = torch.cuda.max_memory_reserved(d)
            out.append(dict(allocated=torch.cuda.max_memory_allocated(d),reserved=reserved,
                            peak=max(self.peak[j],reserved+self.non_torch[j]),
                            observed=self.peak[j],total=self.total[j]))
        return out


def profile(run,key,startup,attempt,parents):
    """Use real full layouts and actual miniature-selected frozen teachers for timing only."""
    import resource
    c.require(run.scope=='technical','Technical worker only')
    initial = start_memory(run)
    job, limits = os.environ['SLURM_JOB_ID'],run.spec['data']['limits']
    key_spec = registry.FITS[key]
    meter = Meter()
    start = meter.sample()
    checked = {}
    run.verify(key,checked)
    cfg = registry.recipe()
    pop = population.register(run.pop.bundle,cfg)
    idx = pop.indices['train']
    startup += meter.sample()-start
    runs,bench = [],[]
    sizes = dict(state=0,selected=0,unpublished=0)
    export_info = None
    for trial in range(3):
        before = meter.sample()
        loaded = {}
        for p in key_spec.parents:
            if p=='COMMON' and key in registry.FROZEN:
                continue
            folder,info = parents[p]
            loaded[p] = banks.verify(idx,c.load(folder,info['ref'],'benchmark.npz'),info['proof'])
        build_start = meter.sample()
        train = population.prepare(pop,key_spec,'train',workers=run.workers)
        val = population.prepare(pop,key_spec,'validation',workers=run.workers,moments=train.stats.get('tree'))
        view_time = meter.sample()-build_start
        base = banks.attach(key_spec,train,loaded,DEV[0])
        del loaded
        train.signature()
        val.signature()
        model = run.create(key,checked).to(DEV[0])
        opt = training.optimizer(model,cfg)
        match = objectives.OfflineMatching(train,base['OFFLINE'][0],cfg['contrastive']) if key_spec.student else None
        order = sampling.order(train,cfg,1)
        rng = np.random.default_rng([cfg['seed'],1,1])
        restart.seed(cfg['seed']+1)
        timing = dict(startup=startup,build=meter.sample()-before,warmup=16,blocks=[])
        def update(j,ix,probe=False):
            training.update(model,opt,train,ix,base,match,rng,cfg,3*4688+j+1,4688,DEV,diagnose=probe)
        # Stress long sequences and dense supervision before trimming starts.
        occupancy = sum((v.reshape(len(idx.ids),-1).sum(1,dtype=np.int32)
                         for k,v in {**train.arrays,**train.targets}.items() if v.dtype==np.bool_),
                        np.zeros(len(idx.ids),np.int32))
        if 'counts' in train.arrays:
            occupancy += train.arrays['counts'].astype(np.int32)
        longest = np.argsort(-occupancy,kind='stable')[:128]
        t = meter.sample()
        update(0,longest,True)
        timing['probe'] = meter.sample()-t
        for j in range(1,16):
            update(j,order[128*j:128*(j+1)])
        for j in range(4):
            t = meter.sample()
            for k in range(16+64*j,80+64*j):
                update(k,order[128*k:128*(k+1)])
            timing['blocks'].append((meter.sample()-t)/64)
        t = meter.sample()
        update(272,order[-64:])
        timing['tail'] = meter.sample()-t
        t = meter.sample()
        metrics,logits,_ = training.validation(model,val,DEV)
        timing['validation'] = meter.sample()-t
        t = meter.sample()
        win = dict(epoch=1,validation=metrics,selected=native.snapshot(model.selected),logits=torch.from_numpy(logits))
        with tempfile.TemporaryDirectory(dir=attempt) as tmp:
            path = Path(tmp)
            saved = restart.save(path/'sample.pt',restart.state(model,opt,rng,1,273,{},win))
            c.verify(path,saved)
            timing['commit'] = meter.sample()-t
            t = meter.sample()
            sel = restart.save(path/'selected.pt',win['selected'])
            pred = c.arrays(path/'val.npz',dict(logits=logits,labels=val.labels,identities=val.ids))
            native.restore(model.selected,restart.load(path,sel,'selected.pt'))
            repeated = training.predict(model,val,DEV)['logits']
            c.require(np.array_equal(logits,repeated),'Profile replay mismatch')
            timing['replay'] = meter.sample()-t+startup+view_time
        for name,v in [('state',saved),('selected',sel),('unpublished',pred)]:
            sizes[name] = max(sizes[name],v['bytes'])
        timing['export'] = 0.
        if not key_spec.student:
            # Always use the same mini-selected state to make the teaching target reproducible.
            native.restore(model.selected,run.state(key,checked[key]['selected']))
            t = meter.sample()
            data,proof = banks.generate(key,train,training.predict(model,train,DEV,export=True))
            cold = meter.sample()-t
            t = meter.sample()
            ref = c.arrays(attempt/'benchmark.npz',data)
            write = meter.sample()-t
            del data
            t = meter.sample()
            banks.verify(idx,c.load(attempt,ref,'benchmark.npz'),proof)
            warm = meter.sample()-t
            export_info = dict(proof=proof,ref=ref)
            # Extra room for the manifest, normalization evidence and the atomic link.
            bench.append(dict(cold=cold+view_time,warm=warm,write=write,peak_bytes=ref['bytes']+(1<<20)))
            timing['export'] = cold+write+warm
        t = meter.sample()
        del train,val,base,match,model,opt,win
        gc.collect()
        torch.cuda.empty_cache()
        timing['teardown'] = meter.sample()-t
        runs.append(timing)
        print('Profile',key,trial+1,timing,flush=True)
    cache = None
    if bench and key not in registry.CORE:
        cache = {k:max(v[k] for v in bench) for k in bench[0]}
    if key in registry.CORE:
        sizes['unpublished'] += export_info['ref']['bytes']
    # Include space for container overhead, an independent interpreter and replay.
    devices = meter.devices()
    counter = host_memory.final(initial)
    print('Hydra profile host memory',counter,flush=True)
    return dict(runs=runs,cache=cache,benchmark=export_info,devices=devices,
                host_counter=counter,host_peak=resources.check_host_budget(counter,job,limits),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **sizes)
