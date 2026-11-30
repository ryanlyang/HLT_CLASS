"""5af66449 RAW fit with an explicitly separate, restartable EMA companion.

The kernel, draws, loss/schedule, RAW selection and original artifact schemas
are reused verbatim. Extra copy-only state is bound inside the full restart.
"""
from pathlib import Path
import math
import time
import numpy as np
import torch
from hlt_classification.data.cache_contracts import write_immutable_json,atomic_publish_bytes,deterministic_npz_bytes
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_sixclass_balanced_oscar.reporting import evaluate_probabilities,summary
from hlt_classification.luka_fullstat_readout.training import cpu_state
from hlt_classification.luka_subclass_ddp_hydra import distributed as d
from . import contracts as repair,ema


def fit(execution,old,spec,task,caches,targets,bank,pt,ctx,folder,job,*,validation_pt,end_epoch=20):
    c=old.contracts;training=old.training;artifacts=old.artifacts;kernel=old.kernel;readouts=old.readouts
    repair.require(type(end_epoch)==int and end_epoch in (5,10,15,20),'Registered segment endpoint required')
    tr,val=caches['train'],caches['validation'];training.check_inputs(spec,task,tr,val,pt,bank,targets)
    repair.require(np.asarray(validation_pt).shape==(len(val),) and np.all((validation_pt>=200)&(validation_pt<2600)),
        'Invalid natural validation pT population')
    repair.require(ctx.world==c.RESOURCES['gpus'],'Science requires the registered GPU rank count')
    parents=training.fit_parents(spec,task,bank,None if targets is None else targets.normalization)
    folder=Path(folder);ctx.main(lambda:folder.mkdir(parents=True,exist_ok=False))
    # The training/reader qualification is retained; real companion cost and
    # native-copy/serialization acceptance run inside this allocation.
    ema.acceptance(execution,old,task,caches,pt,ctx,folder,job)
    state,expected=artifacts.start(spec,task)
    net,opt=kernel.build(task,spec['maximum'],ctx,state)
    actual=artifacts.components(net.state_dict());parts=('native','predictor','decoder') if c.cell(task)['reconstruction'] else ('native','predictor')
    repair.require(all(actual[k]==expected[k] for k in parts),'Canonical starting tensors differ')
    initialization=c.artifact('INITIALIZATION',parents=parents,task=task,components=actual,seeds=c.seeds(task),world=ctx.world)
    ctx.main(lambda:write_immutable_json(folder/'initialization.json',initialization))
    sampler=training.BalancedSampler(tr.labels,pt,seed=c.seeds(task)['sampler'])
    membership=readouts.membership(tr,pt,spec['population']['content_hash'])
    averages=readouts.Averages(task);history=[];selected={};best={}
    companion=ema.Companion(execution,old,task,parents,ctx)
    resume=ctx.main(lambda:artifacts.restore(spec,task,parents))
    if resume is not None:
        repair.require(len(resume['rng'])==ctx.world and resume['initial_components']==expected,'Resume rank/start differs')
        net.load_state_dict(resume['model'],strict=True);opt.load_state_dict(resume['optimizer'])
        averages.restore(resume['averages'],ctx.device)
        history=resume['history'];selected=resume['selected'];best=resume['best']
        companion.restore(resume.get('future_ema'),len(history))
        torch.set_rng_state(resume['rng'][ctx.rank]['cpu'])
        if ctx.device.type=='cuda':torch.cuda.set_rng_state(resume['rng'][ctx.rank]['cuda'],ctx.device)
    del state,resume
    repair.require(len(history)<=end_epoch,'Segment is behind committed progress')
    for epoch in range(len(history)+1,end_epoch+1):
        order=sampler.draw(epoch,draws=c.COUNTS['train']);sums=None;ctx.barrier();ctx.sync();begun=time.monotonic()
        for start in range(0,len(order),c.BATCH):
            ix=order[start:start+c.BATCH];position=epoch-1+(start+len(ix))/len(order)
            target=targets.batch(ix) if targets is not None else None
            emb=np.asarray(bank.targets[ix]) if bank is not None and c.cell(task)['embedding_weight'] else None
            q=np.asarray(bank.probabilities[ix]) if bank is not None and c.cell(task)['main_kd_weight'] else None
            losses=kernel.update(net,opt,tr.batch(ix),emb,q,target,task,ctx,position)
            averages.update(net,position,len(ix));companion.averages.update(net,position,len(ix))
            if sums is None:sums=dict.fromkeys(losses,0.)
            for name,value in losses.items():sums[name]+=value*len(ix)
            if ctx.rank==0 and ((start//c.BATCH)%128==0 or start+len(ix)==len(order)):
                elapsed=time.monotonic()-begun
                print(f'BALANCED_RECO {task} epoch={epoch}/{c.EPOCHS} batch={start//c.BATCH+1}/{math.ceil(len(order)/c.BATCH)} elapsed={elapsed:.1f}',flush=True)
        ctx.sync();train_seconds=max(ctx.all(time.monotonic()-begun));begun=time.monotonic()
        measured=readouts.evaluate_all(net,averages,tr,val,membership,ctx,training.evaluate,kernel.native,
            old.model.NativeParticleTransformer,task=task)
        metrics={name:value[0] for name,value in measured.items()}
        extra=ema.evaluate(old,net,companion.averages,tr,val,membership,ctx)
        update=epoch*math.ceil(c.COUNTS['train']/c.BATCH)
        companion.observe(epoch,update,extra,membership);del extra
        row=dict(epoch=epoch,update=update,position=float(epoch),learning_rate=c.learning_rate(epoch),
            sampling=sampler.evidence(order),readouts=metrics,losses={k:v/len(order) for k,v in sums.items()},
            train_seconds=train_seconds,validation_seconds=max(ctx.all(time.monotonic()-begun)),
            bn_membership=membership['content_hash'])
        for name,(metric,prob,state) in measured.items():
            if name not in selected or training.selection_key(metric,row['update'])>training.selection_key(selected[name]['validation'],selected[name]['update']):
                selected[name]=dict(epoch=epoch,update=row['update'],validation=metric);best[name]=state
        del measured
        row=ctx.main(lambda:row);history.append(row)
        rng=ctx.all(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(ctx.device) if ctx.device.type=='cuda' else torch.empty(0,dtype=torch.uint8)))
        def checkpoint():
            saved=cpu_state(dict(model=net.state_dict(),optimizer=opt.state_dict(),averages=averages.values,
                epoch=epoch,history=history,selected=selected,best=best,rng=rng,initial_components=expected,
                future_ema=companion.state()))
            artifacts.commit_epoch(spec,task,folder,row,saved,parents,job)
            companion.publish_epochs()
        ctx.main(checkpoint)
        if ctx.rank==0:
            for name,value in metrics.items():print(f'BALANCED_RECO {task} {name} epoch={epoch} AUC={value["macro_ovr_auc"]:.8f}',flush=True)
            last=companion.history[-1]['metrics']
            if last is not None:print(f'D20_FUTURE_EMA {task} epoch={epoch} AUC={last["macro_ovr_auc"]:.8f}',flush=True)
    if end_epoch<c.EPOCHS:
        del net,opt,averages,best,companion;d.release_memory(ctx)
        return dict(completed_epochs=len(history),scientific_complete=False)
    repair.require(set(selected)==set(c.readouts(task)),'Incomplete selected RAW readouts')
    files={}
    for name in c.readouts(task):
        native=training.readouts_native(best[name],ctx);p=training.predict(native,val,ctx)
        measured=evaluate_probabilities(val.labels,p)
        repair.require(measured==selected[name]['validation'],'Selected RAW native reload differs')
        def publish_readout():
            out=folder/name;out.mkdir(exist_ok=False)
            artifacts.save_state(out/'selected.pt',best[name])
            atomic_publish_bytes(out/'predictions.npz',deterministic_npz_bytes(dict(identities=val.identities,labels=val.labels,probabilities=p)))
            per_pt={}
            for low in range(200,2600,100):
                mask=(validation_pt>=low)&(validation_pt<low+100)
                per_pt[f'{low}_{low+100}']=summary(val.labels[mask],p[mask])
            record=c.artifact('METRICS',parents=parents,task=task,readout=name,selected=selected[name],
                measurements=summary(val.labels,p),per_pt=per_pt,
                validation_600_2600=summary(val.labels[validation_pt>=600],p[validation_pt>=600]))
            write_immutable_json(out/'metrics.json',record)
            return {f'{name}_{k}':file_ref(out/f) for k,f in [('checkpoint','selected.pt'),('predictions','predictions.npz'),('metrics','metrics.json')]}
        files.update(ctx.main(publish_readout));del native
    report=c.artifact('TRAINING_REPORT',parents=parents,task=task,cell=c.cell(task),recipe=c.recipe(),
        counts=c.COUNTS,epochs=c.EPOCHS,history=history,selected=selected,primary='RAW',
        initialization=initialization['content_hash'],world=ctx.world,precision='FP32_TF32_off',native_reload=True)
    ctx.main(lambda:write_immutable_json(folder/'training_report.json',report))
    files.update(report=file_ref(folder/'training_report.json'),initialization=file_ref(folder/'initialization.json'))
    # Companion is durable before the original RESULT can trigger checkpoint
    # retirement or the worker's already-completed shortcut on an export retry.
    companion.finish(folder,val,np.asarray(validation_pt),report,job)
    def publish_result():
        old.campaign.check(spec)
        receipt=c.artifact('RESULT',parents=dict(spec=spec['content_hash'],report=report['content_hash']),
            fit_parents=parents,task=task,job_id=job,files=files)
        write_immutable_json(artifacts.fit_root(spec,task)/'result.json',receipt)
        artifacts.completed(spec,task)
        ema.completed(execution,old,task,raw_report=report)
        artifacts.compact(spec,task,parents,published=True)
        return receipt
    receipt=ctx.main(publish_result);del net,opt,averages,best,companion;d.release_memory(ctx)
    return receipt
