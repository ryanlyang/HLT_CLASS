"""Real acceptance inside each science allocation; probes never initialize a fit."""
from contextlib import nullcontext
import gc
import math
import time
import numpy as np
import torch
from hlt_classification.operations import fullstat_pt_metadata as meta
from .model import installed_parity
from hlt_classification.jetclass2_delphes.dzfix_fusion_model import parity_backend
from .model import forward
from hlt_classification.luka_fullsim.preflight_v2 import memory_snapshot
from hlt_classification.luka_new_fullstat_hydra.training import subset
from hlt_classification.luka_fullstat_balanced_ladder.artifacts import save_state
from .training import predict
from .reporting import evaluate_probabilities
from hlt_classification.jetclass2_delphes.runner import selection_key
from . import contracts as c, training, model
from .ema import Average
from hlt_classification.luka_sixclass_wide_b256_oscar import views
from . import contrastive


def sync(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)


def estimate(stage,train_step,val_step,export_step,elapsed,remaining_checks=40):
    if (any(not math.isfinite(x) or x<=0 for x in (train_step,val_step))
            or not math.isfinite(export_step) or export_step<0 or not math.isfinite(elapsed) or elapsed<0
            or type(remaining_checks)!=int or not 0<=remaining_checks<=c.CHECKS or (export_step==0)!=(stage=='DE000')):
        raise ValueError('Invalid timing witness')
    done=c.CHECKS-remaining_checks
    remaining_updates=c.EPOCHS*c.STEPS-(c.cursor(done)['update'] if done else 0)
    # Both readouts at each remaining check, plus their final selected exports.
    seconds=elapsed+3600+1.3*(remaining_updates*train_step+
        2*(remaining_checks+1)*(math.ceil(c.COUNTS['validation']/c.EVAL_BATCH)+math.ceil(c.OUTSIDE['validation']/c.EVAL_BATCH))*val_step+math.ceil(c.ELIGIBLE/c.EXPORT_BATCH)*export_step)
    return dict(train_step=train_step,val_step=val_step,export_step=export_step,elapsed=elapsed,
        remaining_checks=remaining_checks,remaining_updates=remaining_updates,
        remaining_epochs=remaining_updates/c.STEPS,validation_readouts=2,checks_per_epoch=2,
        conservative_minutes=math.ceil(seconds/60),timing_factor=1.3,fixed_margin_minutes=60)


def run(spec,stage,tr,val,banks,sampler,matching,device,folder,started,remaining_checks=40,outside=None,pair_storage=False,pointwise_dgrad=False):
    def record(name,**fields):
        value=c.artifact('STARTUP_PHASE',parents=dict(spec=spec['content_hash']),stage=stage,phase=name,**fields)
        meta.write_immutable_json(folder/'startup_diagnostics'/f'{name}.json',value)
        print('BALANCED startup '+name,flush=True)
    record('begin')
    with parity_backend(device):weaver=installed_parity(tr,device=device)
    net=model.new_model(stage,pair_storage=pair_storage,pointwise_dgrad=pointwise_dgrad).to(device).eval();native=net.deployed().to(device)
    raw=tr.batch(np.arange(min(4,len(tr))));errors={}
    with parity_backend(device),torch.no_grad():
        for bf16 in (False,True):
            a=forward(net,raw,device,bf16=bf16);b=forward(native,raw,device,bf16=bf16)
            torch.testing.assert_close(a.float(),b.float(),rtol=1e-2 if bf16 else 2e-5,atol=1e-2 if bf16 else 2e-5)
            errors[str(bf16)]=float((a.float()-b.float()).abs().max())
    del native
    average=Average(net)
    diagnostic=matching.diagnostic_sampler() if matching is not None else None
    if diagnostic is not None:
        serial=object.__new__(contrastive.SerialReference);serial.__dict__.update(diagnostic.__dict__)
        ids=np.array([0,0,1,2],np.int64);positions=np.arange(4,dtype=np.int64)
        a,_=serial.occurrences(ids,1,positions);b,_=diagnostic.sample(ids,1,positions)
        if not np.array_equal(a,b):raise ValueError('Serial/optimized occurrence candidate mismatch')
    record('parity',initial_errors=errors,installed_weaver_parity=True,weaver=weaver,matching_parity=diagnostic is not None)
    mini_ix=np.concatenate([np.flatnonzero(tr.labels==k)[:4] for k in range(6)])
    val_ix=np.concatenate([np.flatnonzero(val.labels==k)[:2] for k in range(6)])
    if len(mini_ix)!=24 or len(val_ix)!=12:raise ValueError('Integrated miniature lacks all classes')
    mini_val=subset(val,val_ix);mini_val.coordinate_name=val.coordinate_name
    mini_opt=training.optimizer(net,c.recipe());mini_rows=[];best_state=None;ema_best=None
    for check in (1,2,3,4):
        epoch=(check+1)//2
        net.train();mini_opt.zero_grad(set_to_none=True)
        candidates=diagnostic.sample(mini_ix,epoch,np.arange(len(mini_ix))+(check-1)%2*len(mini_ix),evidence=False)[0] if diagnostic else None
        loss,_=model.objective(net,tr.batch(mini_ix),mini_ix,banks,update=check,steps=2,device=device,
                               sampler=diagnostic,candidates=candidates)
        loss.backward();training.finite_gradients(net);mini_opt.step();average.update(net);net.clear();net.capture=False
        measured=evaluate_probabilities(mini_val.labels,predict(net,mini_val,device))
        row=dict(epoch=check/2,check_index=check,validation=measured,ema=evaluate_probabilities(mini_val.labels,predict(average.model,mini_val,device)))
        mini_rows.append(row)
        if max(mini_rows,key=lambda r:selection_key(r['validation'],r['epoch'])) is row:
            best_state=training.cpu_state(net.state_dict())
        if max(mini_rows,key=lambda r:selection_key(r['ema'],r['epoch'])) is row:
            ema_best=average.state()
    save_state(folder/'miniature.pt',best_state)
    net.load_state_dict(torch.load(folder/'miniature.pt',map_location=device,weights_only=True),strict=True)
    chosen=max(mini_rows,key=lambda r:selection_key(r['validation'],r['epoch']))
    if evaluate_probabilities(mini_val.labels,predict(net,mini_val,device))!=chosen['validation']:
        raise ValueError('Integrated miniature checkpoint reload differs')
    save_state(folder/'miniature_ema.pt',ema_best)
    ema_chosen=max(mini_rows,key=lambda r:selection_key(r['ema'],r['epoch']))
    average.restore(torch.load(folder/'miniature_ema.pt',map_location='cpu',weights_only=True),ema_chosen['check_index'])
    if evaluate_probabilities(mini_val.labels,predict(average.model,mini_val,device))!=ema_chosen['ema']:
        raise ValueError('Integrated EMA miniature checkpoint reload differs')
    record('miniature',history=mini_rows,selected_epoch=chosen['epoch'],checkpoint_reload_verified=True,
           ema_selected_epoch=ema_chosen['epoch'],ema_reload_verified=True,ema_policy=c.ema_policy(),checks=4)
    del mini_opt,mini_val,best_state,loss
    ids=np.full(c.BATCH,int(np.argmax(views.lengths(tr))),np.int64)
    opt=training.optimizer(net,c.recipe());net.train()
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        candidates=diagnostic.sample(ids,1,np.arange(step*c.BATCH,(step+1)*c.BATCH),evidence=False)[0] if diagnostic else None
        loss,parts=model.objective(net,tr.batch(ids),ids,banks,update=3*c.STEPS,steps=c.STEPS,
                                  device=device,sampler=diagnostic,candidates=candidates)
        grads=torch.autograd.grad(model.main_loss(parts,stage),tuple(net.mod.fc.parameters()),retain_graph=True)
        loss.backward();training.finite_gradients(net)
        for p,g in zip(net.mod.fc.parameters(),grads):torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
        opt.step();average.update(net);net.clear()
    record('stress',maximum_support=int(views.lengths(tr).max()),steps=3,
           main_head=c.main_policy(stage),classifier_objective_verified=True)
    opt.zero_grad(set_to_none=True);del loss,parts,grads
    net.eval();net.capture=False;native=net.deployed().to(device)
    with parity_backend(device),torch.inference_mode():
        torch.testing.assert_close(forward(net,raw,device,bf16=False),forward(native,raw,device,bf16=False),rtol=0,atol=0)
        out=forward(native,val.batch(np.full(c.EVAL_BATCH,int(np.argmax(views.lengths(val))),np.int64)),device,bf16=True)
        if not torch.isfinite(out).all():raise ValueError('Invalid max-support validation')
        if outside is not None and len(outside):
            extra=forward(native,outside.batch(np.full(c.EVAL_BATCH,int(np.argmax(views.lengths(outside))),np.int64)),device,bf16=True)
            if not torch.isfinite(extra).all():raise ValueError('Invalid max-support outside validation')
            del extra
        if stage!='DE000':
            _,h=forward(native,tr.batch(ids[:c.EXPORT_BATCH]),device,bf16=False,capture=True)
            if not torch.isfinite(h).all():raise ValueError('Invalid max-support FP32 export')
            del h
    del native,out
    record('deployment',native_parity=True,validation_and_export_full_support=True)
    order=sampler.draw(1,draws=68*c.BATCH);net.train()
    pool_context=contrastive.CPUWorkers(diagnostic,workers=spec['candidate_workers']) if diagnostic else nullcontext(None)
    with pool_context as pool:
        batches_context=contrastive.Lookahead(diagnostic,order,1,batch_size=c.BATCH) if diagnostic else nullcontext(
            ((ix,None) for _,ix in sampler.batches(order,batch_size=c.BATCH)))
        with batches_context as batches:
            for step,(ix,candidates) in enumerate(batches):
                if step==4:sync(device);begun=time.monotonic()
                opt.zero_grad(set_to_none=True)
                loss,parts=model.objective(net,tr.batch(ix),ix,banks,update=3*c.STEPS,steps=c.STEPS,
                    device=device,sampler=diagnostic,candidates=candidates)
                loss.backward();training.finite_gradients(net);opt.step();average.update(net);net.clear()
        sync(device);train_step=(time.monotonic()-begun)/64
        pool_bytes=pool.memory() if pool is not None else 0
    opt.zero_grad(set_to_none=True);del loss,parts
    rng=np.random.default_rng(84639);net.eval();net.capture=False;validation_times={}
    if outside is None:raise ValueError('Outside validation timing is required')
    for name,cache in [('in_range',val),('outside_range',outside)]:
        sync(device);begun=time.monotonic()
        with torch.inference_mode():
            for _ in range(16):
                logits=forward(net,cache.batch(rng.integers(0,len(cache),c.EVAL_BATCH)),device,bf16=True)
                if not torch.isfinite(logits).all():raise ValueError('Nonfinite validation benchmark')
                logits.float().softmax(-1).cpu().numpy()
        sync(device);validation_times[name]=(time.monotonic()-begun)/16
    val_step=max(validation_times.values());export_step=0.
    if stage!='DE000':
        sync(device);begun=time.monotonic()
        with torch.inference_mode():
            for ix in order[:16*c.EXPORT_BATCH].reshape(16,c.EXPORT_BATCH):
                raw=tr.batch(ix);_,h=forward(net,raw,device,bf16=False,capture=True)
                logits=forward(net,raw,device,bf16=True)
                if not torch.isfinite(h).all() or not torch.isfinite(logits).all():raise ValueError('Nonfinite export benchmark')
                h.float().cpu().numpy();(logits.float()/2).softmax(-1).cpu().numpy()
        sync(device);export_step=(time.monotonic()-begun)/16
    memory=memory_snapshot(torch);memory['candidate_worker_peak_bytes']=pool_bytes
    timing=estimate(stage,train_step,val_step,export_step,time.monotonic()-started,remaining_checks)
    timing['validation_step_seconds_by_role']=validation_times
    record('measurements',timing=timing,memory=memory)
    # Reserve temporary banks, normalization, selected states and OS overhead.
    if memory['peak_rss_bytes']+pool_bytes+12*2**30>spec['memory_mb']*1024**2*.95:
        raise MemoryError('Measured host memory plus export reserve exceeds allocation')
    if memory['gpu_peak_bytes']>torch.cuda.get_device_properties(device).total_memory*.92:
        raise MemoryError('Measured full-support CUDA peak lacks headroom')
    if timing['conservative_minutes']>spec['minutes']['train_'+stage]:
        raise RuntimeError('Measured remaining work exceeds walltime; retained diagnostic requires explicit resource revision')
    storage_stats=dict(net.pair_storage.stats) if pair_storage else None
    if pair_storage:
        from .pair_storage import validate_storage_stats
        validate_storage_stats(storage_stats,calls=storage_stats['calls'])
    pointwise={}
    if pointwise_dgrad:
        from .pair_convolution import POLICY,validate_stats
        stats=dict(net.pair_convolution.stats);validate_stats(stats,require_fallback=True)
        pointwise=dict(pointwise_policy=POLICY,pointwise_statistics=stats)
    del net,opt,diagnostic,average,ema_best;gc.collect();torch.cuda.empty_cache()
    return c.artifact('STARTUP',parents=dict(spec=spec['content_hash']),stage=stage,initial_errors=errors,
        installed_weaver_parity=True,finite_connected_gradients=True,classifier_objective_verified=True,
        main_head=c.main_policy(stage),
        native_deployment_parity=True,full_support=True,matching_serial_parity=stage=='DE000',
        integrated_two_epoch_miniature=True,miniature_checks=4,validation_policy=c.validation_policy(),
        ema_reload_verified=True,ema_policy=c.ema_policy(),probe_discarded=True,memory=memory,timing=timing,
        **({'pair_storage':storage_stats} if pair_storage else {}),**pointwise)
