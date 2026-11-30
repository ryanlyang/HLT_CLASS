"""Explicit EMA05 companions for registered zero-epoch fits; RAW stays primary."""
from pathlib import Path
import math
import time
import numpy as np
import torch
from hlt_classification.cms_proxy_ladder.contracts import file_ref,validate_file_ref
from hlt_classification.data.cache_contracts import atomic_publish_bytes,deterministic_npz_bytes
from hlt_classification.luka_fullstat_readout.training import cpu_state
from hlt_classification.luka_reconstruction_stability_hydra.optimization import isolated_rng
from hlt_classification.luka_sixclass_balanced_oscar.reporting import summary,recovery
from . import contracts as c


def publish(path,value):
    path=Path(path)
    if path.exists():c.require(c.read(path)==value,'Existing EMA artifact differs: '+str(path))
    else:c.publish(path,value)


def location(spec,task):return Path(spec['root'])/'ema'/task


def parents(spec,old,fit_parents):
    return dict(repair=spec['content_hash'],science=old.spec['content_hash'],
        policy=c.ema_policy()['content_hash'],fit=fit_parents)


def equal(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def evaluate(old,net,averages,train,val,membership,ctx):
    """Evaluate a recalibrated native copy without touching training buffers/RNG."""
    if not averages.values:return None
    buffers={n:v.detach().clone() for n,v in net.named_buffers()}
    rng=torch.get_rng_state().clone()
    cuda_rng=torch.cuda.get_rng_state(ctx.device).clone() if ctx.device.type=='cuda' else None
    with isolated_rng(ctx.device,seed=2026113005):
        state=net.deployment_state() if hasattr(net,'deployment_state') else cpu_state(net.state_dict())
        c.require(all(k.startswith('mod.') for k in state),'EMA copy contains non-native parameters')
        state.update(cpu_state(averages.values['EMA05']))
        copied=old.readouts.native_copy(state,ctx,old.model.NativeParticleTransformer)
        old.readouts.recalibrate(copied,train,membership,ctx,old.kernel.native)
        metric,probability=old.training.evaluate(copied,val,ctx)
        state=cpu_state(copied.state_dict());del copied
    c.require(all(torch.equal(v,buffers[n]) for n,v in net.named_buffers()),'EMA changed live training buffers')
    c.require(torch.equal(rng,torch.get_rng_state()) and (cuda_rng is None
        or torch.equal(cuda_rng,torch.cuda.get_rng_state(ctx.device))),'EMA changed live training RNG')
    return metric,probability,state


class Companion:
    def __init__(self,spec,old,task,fit_parents,ctx):
        c.require(task in spec['future_ema_fits'],'Fit was not registered for future EMA')
        self.spec,self.old,self.task,self.ctx=spec,old,task,ctx
        self.parents=parents(spec,old,fit_parents)
        self.averages=old.readouts.Averages(task);self.averages.enabled=True
        self.history=[];self.selected=None;self.best=None

    def restore(self,state,epoch):
        c.require(state is not None and state['parents']==self.parents and state['task']==self.task,
            'Missing/incompatible full-history EMA restart; never backfill a RAW-only fit')
        c.require([r['epoch'] for r in state['history']]==list(range(1,epoch+1)), 'EMA restart cursor differs')
        self.averages.restore(state['averages'],self.ctx.device)
        self.history=state['history'];self.selected=state['selected'];self.best=state['best']
        candidates=[r for r in self.history if r['metrics'] is not None]
        expected=None
        if candidates:
            row=max(candidates,key=lambda r:self.old.training.selection_key(r['metrics'],r['update']))
            expected=dict(epoch=row['epoch'],update=row['update'],validation=row['metrics'])
        c.require(self.selected==expected and (self.best is not None)==bool(candidates)
            and bool(self.averages.values)==bool(candidates),'EMA restart selection/average differs')
        self.ctx.main(self.publish_epochs)

    def observe(self,epoch,update,measured,membership):
        c.require(epoch==len(self.history)+1,'EMA epoch sequence differs')
        c.require((measured is not None)==(epoch>=3),'EMA start clock differs')
        metric=None if measured is None else measured[0]
        row=dict(epoch=epoch,update=update,metrics=metric,bn_membership=membership['content_hash'])
        if measured is not None and (self.selected is None or self.old.training.selection_key(metric,update)>
                self.old.training.selection_key(self.selected['validation'],self.selected['update'])):
            self.selected=dict(epoch=epoch,update=update,validation=metric);self.best=cpu_state(measured[2])
        self.history.append(row)

    def state(self):
        return cpu_state(dict(parents=self.parents,task=self.task,averages=self.averages.values,
            history=self.history,selected=self.selected,best=self.best))

    def publish_epochs(self):
        for row in self.history:
            path=Path(self.old.spec['root'])/'fits'/self.task/'epochs'/f'{row["epoch"]:02d}.json'
            if not path.exists():continue
            original=c.read(path)
            c.require(original['task']==self.task and original['epoch']==row['epoch'], 'EMA/RAW epoch join differs')
            value=c.artifact('EMA_EPOCH',parents=self.parents,task=self.task,readout='EMA05',row=row,
                raw_epoch=c.ref(path),job=original['job_id'])
            publish(location(self.spec,self.task)/'epochs'/path.name,value)

    def finish(self,folder,val,validation_pt,raw_report,job):
        c.require(len(self.history)==self.old.contracts.EPOCHS and self.selected is not None,'Incomplete EMA companion')
        destination=location(self.spec,self.task)/'result.json'
        if destination.exists():return completed(self.spec,self.old,self.task,raw_report=raw_report)
        net=self.old.training.readouts_native(self.best,self.ctx)
        p=self.old.training.predict(net,val,self.ctx)
        measured=self.old.training.evaluate_probabilities(val.labels,p)
        c.require(measured==self.selected['validation'],'EMA selected native reload differs')
        del net
        def write():
            out=Path(folder)/'EMA05';out.mkdir(exist_ok=False)
            self.old.artifacts.save_state(out/'selected.pt',self.best)
            atomic_publish_bytes(out/'predictions.npz',deterministic_npz_bytes(dict(
                identities=val.identities,labels=val.labels,probabilities=p)))
            per_pt={f'{low}_{low+100}':summary(val.labels[(validation_pt>=low)&(validation_pt<low+100)],
                p[(validation_pt>=low)&(validation_pt<low+100)]) for low in range(200,2600,100)}
            metric=c.artifact('EMA_METRICS',parents=self.parents,task=self.task,readout='EMA05',selected=self.selected,
                measurements=summary(val.labels,p),per_pt=per_pt,
                validation_600_2600=summary(val.labels[validation_pt>=600],p[validation_pt>=600]))
            c.publish(out/'metrics.json',metric)
            report=c.artifact('EMA_REPORT',parents=self.parents,task=self.task,history=self.history,
                selected=self.selected,policy=c.ema_policy(),primary='RAW',raw_report=raw_report['content_hash'],
                complete_history=True,native_reload=True,training_feedback=False)
            c.publish(out/'report.json',report)
            result=c.artifact('EMA_RESULT',parents=self.parents,task=self.task,readout='EMA05',job=job,
                raw_report=raw_report['content_hash'],selected=self.selected,files={name:c.ref(out/file) for name,file in
                    [('checkpoint','selected.pt'),('predictions','predictions.npz'),('metrics','metrics.json'),('report','report.json')]})
            publish(destination,result);return result
        return self.ctx.main(write)


def completed(spec,old,task,*,raw_report=None):
    result=c.validate(c.read(location(spec,task)/'result.json'),'EMA_RESULT')
    raw_report=raw_report or old.artifacts.completed(old.spec,task,payloads=False)['report']
    expected=parents(spec,old,raw_report['parents'])
    c.require(result['task']==task and task in spec['future_ema_fits'] and result['parents']==expected
        and result['raw_report']==raw_report['content_hash'] and result['readout']=='EMA05', 'EMA result lineage differs')
    accepted=old.campaign.accepted_jobs(old.spec,unambiguous=False)
    c.require(any(r['task']==task+'_p04' and r['job']==result['job']
        and r.get('execution_recovery')==spec['content_hash'] for r in accepted), 'EMA publisher job binding differs')
    c.require(set(result['files'])=={'checkpoint','predictions','metrics','report'},'EMA output inventory differs')
    for ref in result['files'].values():c.referenced(ref)
    report=c.validate(c.read(c.referenced(result['files']['report'])),'EMA_REPORT')
    metric=c.validate(c.read(c.referenced(result['files']['metrics'])),'EMA_METRICS')
    c.require(report['parents']==metric['parents']==expected and report['task']==metric['task']==task
        and report['policy']==c.ema_policy() and report['raw_report']==raw_report['content_hash']
        and report['selected']==metric['selected']==result['selected']
        and report['complete_history'] is True and report['native_reload'] is True
        and report['training_feedback'] is False,'EMA report/metric binding differs')
    c.require([r['epoch'] for r in report['history']]==list(range(1,21)), 'EMA history incomplete')
    c.require(all((r['metrics'] is not None)==(r['epoch']>=3)
        and r['update']==r['epoch']*math.ceil(old.contracts.COUNTS['train']/old.contracts.BATCH)
        for r in report['history']),'EMA history clock/readout differs')
    rows=[r for r in report['history'] if r['metrics'] is not None]
    selected=max(rows,key=lambda r:old.training.selection_key(r['metrics'],r['update']))
    c.require(result['selected']==dict(epoch=selected['epoch'],update=selected['update'],validation=selected['metrics'])
        and metric['measurements']['summary']==selected['metrics'],'EMA checkpoint selection differs')
    return result


def acceptance(spec,old,task,caches,pt,ctx,folder,job):
    """Real native copy/serialization and added full-validation resource acceptance."""
    state,_=old.artifacts.start(old.spec,task)
    net=old.training.readouts_native({k:v for k,v in state.items() if k.startswith('mod.')},ctx)
    averages=old.readouts.Averages(task);averages.enabled=True
    averages.update(net,3.,old.contracts.BATCH)
    with torch.no_grad():next(net.parameters()).add_(.001)
    averages.update(net,3.1,old.contracts.BATCH)
    path=Path(folder)/'ema_acceptance.pt'
    ctx.main(lambda:old.artifacts.save_state(path,cpu_state(averages.values)))
    saved=torch.load(validate_file_ref(ctx.main(lambda:file_ref(path))),map_location='cpu',weights_only=True)
    restored=old.readouts.Averages(task);restored.enabled=True;restored.restore(saved,ctx.device)
    averages.update(net,3.2,old.contracts.BATCH);restored.update(net,3.2,old.contracts.BATCH)
    c.require(equal(averages.values,restored.values),'Serialized EMA changes next update')
    membership=old.readouts.membership(caches['train'],pt,old.spec['population']['content_hash'])
    ctx.sync();begun=time.monotonic()
    measured=evaluate(old,net,averages,caches['train'],caches['validation'],membership,ctx)
    ctx.sync();extra=max(ctx.all(time.monotonic()-begun))
    native=old.training.readouts_native(measured[2],ctx)
    p=old.training.predict(native,caches['validation'],ctx)
    c.require(np.array_equal(p,measured[1]),'EMA acceptance native reload differs')
    ctx.sync();begun=time.monotonic()
    for _ in range(32):averages.update(net,4.,old.contracts.BATCH)
    ctx.sync();update=max(ctx.all((time.monotonic()-begun)/32))
    q=old.resources.qualification(old.spec)
    qualified=c.read(c.referenced(q['files'][old.contracts.cell(task)['arm']]))['measured']
    # Five epoch readouts, one selected export and both acceptance passes.
    seconds=qualified['conservative_seconds']+1.5*(8*extra+5*old.contracts.recipe()['updates_per_epoch']*update)+120
    c.require(seconds<=old.contracts.RESOURCES['minutes']*60,'EMA validation exceeds registered48h segment envelope')
    size=sum(v.numel()*v.element_size() for v in net.state_dict().values())
    memory=qualified['memory']
    if ctx.device.type=='cuda':
        limit=torch.cuda.get_device_properties(ctx.device).total_memory*.88
        c.require(all(r['gpu_peak_bytes']+2*size<limit for r in memory['ranks']), 'EMA native copies exceed GPU envelope')
    c.require(memory['host_peak_bytes']+6*size*ctx.world<old.contracts.RESOURCES['memory_mb']*1024**2*.85,
        'EMA companion exceeds host memory envelope')
    value=c.artifact('EMA_ACCEPTANCE',parents=dict(repair=spec['content_hash'],science=old.spec['content_hash']),
        task=task,job=job,policy=c.ema_policy(),serialized_next_update_exact=True,native_reload_exact=True,
        buffers_and_rng_preserved=True,complete_validation_rows=len(caches['validation']),
        companion_validation_seconds=extra,update_seconds=update,conservative_seconds=seconds,
        native_bytes=size,serialized_state=c.ref(path),discarded=True,passed=True)
    ctx.main(lambda:publish(location(spec,task)/'acceptance'/(job+'.json'),value))
    del net,native,averages,restored,state,saved,measured,p
    from hlt_classification.luka_subclass_ddp_hydra import distributed
    distributed.release_memory(ctx)
    return value


def recover(measured,lo,hi):
    if lo is None or hi is None:return None
    result={name:recovery(measured['summary'][name],lo['summary'][name],hi['summary'][name])
        for name in ('accuracy','macro_ovr_auc')}
    for eff in ('R50','R30'):
        result[eff]={label:recovery(row.get('rejection'),lo[eff][label].get('rejection'),hi[eff][label].get('rejection'))
            for label,row in measured[eff].items()}
    return result


def report(spec,old,*,job=None,publish_report=False,rejections=False):
    values={};raw_values={}
    for task in old.contracts.FITS:
        if not (Path(old.spec['root'])/'fits'/task/'result.json').exists():continue
        raw=old.artifacts.completed(old.spec,task,payloads=False)
        raw_values[task]=c.read(validate_file_ref(raw['receipt']['files']['RAW_metrics']))['measurements']
        if task in spec['future_ema_fits']:
            result=completed(spec,old,task)
            metric=c.read(c.referenced(result['files']['metrics']))
            values[task]=dict(source='future_EMA05_companion',selected=metric['selected'],measurements=metric['measurements'])
        elif 'EMA05' in old.contracts.readouts(task):
            metric=c.read(validate_file_ref(raw['receipt']['files']['EMA05_metrics']))
            values[task]=dict(source='original_teacher_EMA05',selected=metric['selected'],measurements=metric['measurements'])
    for task,row in values.items():
        seed=old.contracts.cell(task)['seed'];lo=values.get(f'M0HLT_s{seed}');hi=values.get(f'OFFLINE_s{seed}')
        row['matched_ema_recovery']=recover(row['measurements'],None if lo is None else lo['measurements'],
            None if hi is None else hi['measurements'])
        row['RAW_anchor_comparison']=recover(row['measurements'],raw_values.get(f'M0HLT_s{seed}'),
            raw_values.get(f'OFFLINE_s{seed}'))
        row['RAW_anchor_label']='EMA05_model_compared_to_RAW_anchors_not_matched_EMA_recovery'
        row['anchor_status']='matched_EMA05' if lo and hi else 'unavailable_missing_EMA05_anchor'
    value=c.artifact('EMA_RESULTS',parents=dict(repair=spec['content_hash'],science=old.spec['content_hash']),
        models=values,primary='RAW',future_ema_fits=spec['future_ema_fits'],
        missing=[t for t in spec['future_ema_fits'] if t not in values],raw_models_unchanged=True)
    if publish_report:
        c.require(job is not None,'Report publication needs bound job')
        publish(Path(spec['root'])/'ema'/('report-'+job+'.json'),value)
    print('EMA05 companion; RAW remains primary. Missing EMA M0HLT anchors yield no matched recovery.')
    print(f'{"Model":23} {"Epoch":>5} {"AUC":>12} {"EMA-matched rec.%":>18} {"RAW-anchor comp.%":>18}')
    for task,row in values.items():
        rec=row['matched_ema_recovery'];secondary=row['RAW_anchor_comparison']
        text='unavailable' if rec is None or rec['macro_ovr_auc'] is None else f'{rec["macro_ovr_auc"]:.2f}'
        other='unavailable' if secondary is None or secondary['macro_ovr_auc'] is None else f'{secondary["macro_ovr_auc"]:.2f}'
        print(f'{task:23} {row["selected"]["epoch"]:5d} {row["measurements"]["summary"]["macro_ovr_auc"]:12.8f} {text:>18} {other:>18}')
    if rejections:
        for eff in ('R50','R30'):
            print('\n'+eff+' at each EMA05 AUC-selected checkpoint; no rejection reselection.')
            print(f'{"Model":23} {"Class":8} {"Rejection":>11} {"QCD passing":>12} {"EMA rec.%":>12} {"RAW-anchor %":>13}')
            for task,row in values.items():
                for label,point in row['measurements'][eff].items():
                    number='censored' if point.get('rejection') is None else f'{point["rejection"]:.1f}'
                    a=row['matched_ema_recovery'];b=row['RAW_anchor_comparison']
                    a=None if a is None else a[eff][label];b=None if b is None else b[eff][label]
                    a='-' if a is None else f'{a:.2f}';b='-' if b is None else f'{b:.2f}'
                    print(f'{task:23} {label:8} {number:>11} {point["background_passing"]:12d} {a:>12} {b:>13}')
    print('Missing future companions:',', '.join(value['missing']) or 'none')
    return value


def install(spec,old):
    native=old.training.fit
    def fit(science_spec,task,*args,**kwargs):
        if task not in spec['future_ema_fits']:return native(science_spec,task,*args,**kwargs)
        c.require(science_spec==old.spec,'EMA fit escaped registered science')
        from .ema_training import fit as extended
        return extended(spec,old,science_spec,task,*args,**kwargs)
    old.training.fit=fit
