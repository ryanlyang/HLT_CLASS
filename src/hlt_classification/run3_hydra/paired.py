"""Same-allocation controls using the original technical population and teacher banks."""
import gc
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch

from ..run3_pilot import objectives, sampling
from . import (banks, contracts as c, host_memory, native, parallel, qualification,
               registry, resources, restart, segments, training)

PAIR = ('R00','C03')
PROBE = 'extra_S.full_detached'


def detached(probes):
    groups = probes[PROBE]
    c.require(set(groups)=={'encoder','class','particle'} and
              all(x['norm']==0. for x in groups.values()),'C03 decoder gradient reached native parameters')
    return groups


def fingerprint(value):
    """Preserve dtype, shape and bytes, including signed zeros."""
    if isinstance(value,torch.Tensor):
        return c.array_hash('tensor',value.detach().cpu().numpy())
    if isinstance(value,dict):
        return {k:fingerprint(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [fingerprint(x) for x in value]
    return value


def trace(model,opt,rng):
    # Include the full shared student (including its KD and embedding heads).
    return {k:c.digest(fingerprint(v)) for k,v in dict(
        network=native.snapshot(model.net),
        gradients={n:p.grad for n,p in model.net.named_parameters()},
        adam={n:opt.state.get(p,{}) for n,p in model.net.named_parameters()},
        rng=restart.capture(),negative=rng.bit_generator.state).items()}


def fixture(run,key,train,base,devices):
    cfg = run.cfg
    order = sampling.order(train,cfg,1)
    c.require(len(order)>=960,'Insufficient draws for the full/tail fixture')
    match = objectives.OfflineMatching(train,base['OFFLINE'][0],cfg['contrastive'])
    model = run.create(key,{}).train().to(devices[0])
    opt = training.optimizer(model,cfg)
    restart.seed(cfg['seed']+1)
    rng = np.random.default_rng([cfg['seed'],1,1])
    evidence = [trace(model,opt,rng)]
    for step in range(1,9):
        ix = order[(step-1)*128:step*128] if step<8 else order[-64:]
        _,diag = training.update(model,opt,train,ix,base,match,rng,cfg,step,(len(order)+127)//128,
                                 devices,diagnose=step==1)
        if key=='C03' and step==1:
            detached(diag)
        evidence.append(trace(model,opt,rng))
    return evidence


def compare(left,right):
    for step,(a,b) in enumerate(zip(left,right,strict=True)):
        different = [k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)]
        c.require(not different,f'R00/C03 diverged at step {step} in {sorted(different)}')


def miniature(run,key,folder,train,val,base,devices):
    model = run.create(key,{}).to(devices[0])
    journal = restart.Journal(folder,run.scope,run.source,dict(spec=run.lock),run.cfg)
    training.train(model,train,val,base,journal,devices)
    row, = journal.chain
    data = row['data']
    state = restart.load(journal.live,data['state'],'epoch-01.pt')
    indices = state['optimizer']['param_groups'][0]['params']
    params = [n for n,p in model.named_parameters() if p.requires_grad]
    adam = {n:state['optimizer']['state'][i] for n,i in zip(params,indices,strict=True)
            if n.startswith('net.')}
    c.require(adam and len(adam)==len(list(model.net.parameters())),'Missing shared optimizer slots')
    if key=='C03':
        detached(data['diagnostics']['probes'])
        c.require(any(n.startswith('heads.') and i in state['optimizer']['state']
                      for n,i in zip(params,indices)),'Missing detached decoder update')
    return {k:c.digest(fingerprint(v)) for k,v in dict(
        network=native.snapshot(model.net),winner=state['winning'],adam=adam,
        rng=state['rng'],negative=state['negative'],sampling=data['sampling']).items()}


def controls(run,old,folder,devices):
    checked = {}
    results = {}
    for key in PAIR:
        old.verify(key,checked)
        train,val = (run.store(key,r) for r in ('train','validation'))
        references = c.read(old.folder(key)/'parents.json','PARENTS',old.scope,old.source)['data']
        for store in (train,val):
            c.require(store.signature()['inputs']==references[store.role]['inputs'],
                      f'{key} {store.role} technical inputs changed')
        c.require(set(registry.FITS[key].parents)==set(registry.CORE) and set(registry.CORE)<=old.warm,
                  'Expected the three archived TRAIN banks')
        base = banks.attach(registry.FITS[key],train,old.materialize(key,checked,devices),devices[0])
        steps = fixture(run,key,train,base,devices)
        if key=='C03':
            compare(results['R00']['steps'],steps)
        summary = miniature(run,key,folder/key,train,val,base,devices)
        results[key] = dict(steps=steps,final=summary)
        print('Control',key,summary,flush=True)
        del base,train,val
    compare([results['R00']['final']],[results['C03']['final']])
    return results


def concat(run,folder,devices):
    """Exercise the exact 8+7 boundary with 15 epochs of 128+64 draws each."""
    train,val = (run.store('CONCAT',r) for r in ('train','validation'))
    cfg = dict(run.cfg,epochs=15,draws_per_epoch=192)
    results = {}
    for method in ('continuous','resumed'):
        def journal():
            return restart.Journal(folder/method,run.scope,run.source,dict(spec=run.lock),cfg)
        model = run.create('CONCAT',{}).to(devices[0])
        j = journal()
        if method=='continuous':
            training.train(model,train,val,{},j,devices)
        else:
            seal = segments.train(model,train,val,{},j,devices,segments.FIRST,None)
            del model,j
            restart.seed(42)
            model = run.create('CONCAT',{}).to(devices[0])
            j = journal()
            segments.train(model,train,val,{},j,devices,seal,None)
        c.require(len(j.chain)==15 and j.steps==2,'Incomplete CONCAT rehearsal')
        state = restart.load(j.live,j.chain[-1]['data']['state'],'epoch-15.pt')
        state.pop('parents')  # timings and journal ancestry are allocation-specific
        results[method] = c.digest(fingerprint(state))
        del model,j,state
    c.require(results['continuous']==results['resumed'],'CONCAT restart changed numerical state')
    return dict(epochs=15,updates=30,cut=segments.CUT,boundary=seal,**results)


def check(output):
    checks = output['controls']
    for key in PAIR:
        steps = checks[key]['steps']
        final = checks[key]['final']
        c.require(len(steps)==9 and set(final)=={'network','winner','adam','rng','negative','sampling'}
                  and all(set(row)=={'network','gradients','adam','rng','negative'} for row in steps)
                  and all(re.fullmatch('[0-9a-f]{64}',x) for row in (*steps,final) for x in row.values()),
                  'Incomplete paired evidence')
    c.require(checks['R00']==checks['C03'],'Paired state differs')
    trial = output['concat']
    c.require((trial['epochs'],trial['updates'],trial['cut'])==(15,30,8)
              and trial['boundary']['data']['update']==16 and trial['continuous']==trial['resumed']
              and re.fullmatch('[0-9a-f]{64}',trial['continuous']),
              'Invalid continuation evidence')


def execute(run,old,attempt):
    c.require(run.scope==old.scope=='technical' and run.pop.fingerprints==old.pop.fingerprints,
              'Diagnostic needs matching miniature populations')
    initial = qualification.start_memory(run)
    with tempfile.TemporaryDirectory(dir=attempt) as tmp:
        controls_result = controls(run,old,Path(tmp),parallel.DEVICES)
        gc.collect()
        torch.cuda.empty_cache()
        trial = concat(run,Path(tmp),parallel.DEVICES)
    counter = host_memory.final(initial)
    resources.check_host_budget(counter,os.environ['SLURM_JOB_ID'],run.spec['data']['limits'])
    output = dict(controls=controls_result,concat=trial,node=os.uname().nodename.split('.')[0],
                  host_counter=counter)
    check(output)
    return output
