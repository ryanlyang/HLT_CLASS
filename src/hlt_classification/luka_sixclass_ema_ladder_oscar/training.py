"""Uncapped epochs with raw/EMA half-epoch checks and exact update continuation."""
from contextlib import nullcontext
import math
import time
import numpy as np
import torch
from .contracts import learning_rate
from hlt_classification.luka_fullstat_readout.training import optimizer, finite_gradients, cpu_state
from hlt_classification.luka_u100_multiview.training import gradient_diagnostic
from .reporting import evaluate_probabilities, binary_hbb, validate_roles, validate_hbb, hbb_selected
from hlt_classification.jetclass2_delphes.runner import selection_key
from . import contracts as c, model
from . import contrastive
from .sampling import BalancedSampler
from .ema import Average
from hlt_classification.jetclass2_delphes.offline_aux.model import state_hash


def join(tr,val,banks,sampler,stage):
    if (not isinstance(sampler,BalancedSampler) or tr.role!='train' or val.role!='validation' or tr.coordinate_name!=c.COORDINATES[stage]
            or val.coordinate_name!=c.COORDINATES[stage] or tr.foundation_sha256!=val.foundation_sha256
            or not np.array_equal(tr.labels,sampler.labels) or len(tr)!=len(sampler.indices)
            or set(banks)!=set(c.TEACHERS[stage])):
        raise ValueError('Training population/coordinate/supervision differs')
    for bank in banks.values():
        if not np.array_equal(bank.identities,tr.identities) or not np.array_equal(bank.labels,tr.labels):
            raise ValueError('Ordered teacher/student join differs')



def validation_pair(net,average,val,outside,device):
    """Observe both readouts without changing the fit's mode or Torch RNG."""
    was_training=net.training
    devices=list(range(torch.cuda.device_count())) if torch.device(device).type=='cuda' else []
    labels=np.concatenate((val.labels,outside.labels))
    result=[]
    try:
        with torch.random.fork_rng(devices=devices):
            for readout in (net,average.model):
                inside=predict(readout,val,device);out=predict(readout,outside,device)
                full=np.concatenate((inside,out))
                result.append(dict(validation=evaluate_probabilities(val.labels,inside),
                    full_validation=evaluate_probabilities(labels,full),full_hbb=binary_hbb(labels,full)))
    finally:
        net.train(was_training)
    result[1]['updates']=average.updates
    return result


def train(tr,val,*,banks,sampler,stage,parents,device,save_epoch,matching=None,resume=None,
          outside=None,pair_storage=False,pointwise_dgrad=False,stop_check=None):
    stop_check=c.CHECKS if stop_check is None else stop_check
    if type(stop_check)!=int or not 1<=stop_check<=c.CHECKS:
        raise ValueError('Invalid validation-check endpoint')
    join(tr,val,banks,sampler,stage)
    if outside is None or len(val)!=c.COUNTS['validation'] or len(outside)!=c.OUTSIDE['validation']:
        raise ValueError('Registered in/outside validation required at every check')
    validate_roles(val,outside)
    if (matching is None)!=(stage!='DE000'):raise ValueError('Matching stage differs')
    if matching is not None and (not np.array_equal(matching.identities,tr.identities)
                                or not np.array_equal(matching.labels,tr.labels)):
        raise ValueError('Matching bank join differs')
    net=model.new_model(stage,pair_storage=pair_storage,pointwise_dgrad=pointwise_dgrad).to(device)
    opt=optimizer(net,c.recipe());average=Average(net)
    history=[];selected=ema_selected=best=ema_best=None;update=0
    if resume is not None:
        state=resume['state'];history=list(resume['history']);best=resume['best'];ema_best=resume['best_ema']
        if not history or state['cursor']!=c.cursor(len(history)) or state['update']!=state['cursor']['update']:
            raise ValueError('Resume check/update cursor differs')
        for check,row in enumerate(history,1):check_row(row,check,stage,len(val),sampler)
        selected=max(history,key=lambda r:selection_key(r['validation'],r['update']))
        ema_selected=max(history,key=lambda r:selection_key(r['ema']['validation'],r['update']))
        if best['cursor']!=selected['cursor'] or ema_best['cursor']!=ema_selected['cursor']:
            raise ValueError('Resume raw/EMA selection cursor differs')
        average.restore(state['ema'],state['update'])
        if state['draw_order_sha256']!=history[-1]['sampling']['order_sha256']:
            raise ValueError('Resume draw prefix differs')
        net.load_state_dict(state['student'],strict=True);opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        if torch.device(device).type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
        elif state['cuda_rng']:raise ValueError('CUDA continuation cannot move to CPU')
        update=state['update']
    if len(history)>stop_check:raise ValueError('Resume exceeds segment endpoint')
    start_epoch=update//c.STEPS+1
    for epoch in range(start_epoch,c.EPOCHS+1):
        if len(history)==stop_check:break
        offset=update%c.STEPS
        net.train();order=sampler.draw(epoch,draws=c.DRAWS)
        begun=time.monotonic();sums=None;names=None;diagnostic=None;interval_draws=0
        iterator=(contrastive.Lookahead(matching,order,epoch,batch_size=c.BATCH,start_update=offset)
                  if matching is not None else nullcontext(
                      ((ix,None) for _,ix in sampler.batches(order,start_update=offset,batch_size=c.BATCH))))
        with iterator as batches:
            for done,(ix,candidates) in enumerate(batches,offset+1):
                update+=1;lr=learning_rate(update/c.STEPS)
                for group in opt.param_groups:group['lr']=lr
                opt.zero_grad(set_to_none=True)
                loss,parts=model.objective(net,tr.batch(ix),ix,banks,update=update,steps=c.STEPS,device=device,
                                           sampler=matching,candidates=candidates)
                if done==1 and epoch in (1,3,10,20):
                    diagnostic=gradient_diagnostic({k:v for k,v in parts.items() if k not in ('total','weighted_matching')},net)
                loss.backward();finite_gradients(net);opt.step();average.update(net)
                values=torch.stack([v.detach() for v in parts.values()]).cpu().numpy().astype(np.float64)
                if sums is None:sums=np.zeros_like(values);names=list(parts)
                sums+=values*len(ix);interval_draws+=len(ix);net.clear()
                if done%128==0:
                    seconds=time.monotonic()-begun
                    print(f'EMA_LADDER progress stage={stage} epoch={epoch}/{c.EPOCHS} batch={done}/{c.STEPS} '
                          f'interval_train_seconds={seconds:.1f}',flush=True)
                if done not in ((c.STEPS+1)//2,c.STEPS):continue
                seconds=time.monotonic()-begun;validation_start=time.monotonic()
                raw,ema=validation_pair(net,average,val,outside,device)
                check=len(history)+1;cursor=c.cursor(check)
                if cursor['update']!=update or cursor['batch']!=done:raise ValueError('Validation clock drift')
                exposure=sampler.evidence(order[:cursor['draws_consumed']])
                row=dict(pass_number=check,cursor=cursor,update=update,learning_rate=lr,**raw,ema=ema,
                    main_head=c.main_policy(stage),losses=dict(zip(names,(sums/interval_draws).tolist())),
                    loss_draws=interval_draws,sampling=exposure,matching_coefficient=c.coefficient(stage,update,c.STEPS),
                    train_seconds=seconds,validation_seconds=time.monotonic()-validation_start,gradient_diagnostic=diagnostic)
                state=dict(student=cpu_state(net.state_dict()),optimizer=cpu_state(opt.state_dict()),
                    cursor=cursor,update=update,ema=average.state(),draw_order_sha256=exposure['order_sha256'],
                    cpu_rng=torch.get_rng_state().clone(),
                    cuda_rng=[x.cpu() for x in torch.cuda.get_rng_state_all()] if torch.device(device).type=='cuda' else [])
                save_epoch(check,row,state);history.append(row)
                if selected is None or selection_key(raw['validation'],update)>selection_key(selected['validation'],selected['update']):
                    selected=row;best=state
                if ema_selected is None or selection_key(ema['validation'],update)>selection_key(ema_selected['ema']['validation'],ema_selected['update']):
                    ema_selected=row;ema_best=state
                print(f'EMA_LADDER check={check}/{c.CHECKS} epoch={cursor["epoch_fraction"]:.1f} stage={stage} '
                      f'auc={raw["validation"]["macro_ovr_auc"]:.8f} ema_auc={ema["validation"]["macro_ovr_auc"]:.8f} '
                      f'best_epoch={selected["cursor"]["epoch_fraction"]:.1f} ema_best_epoch={ema_selected["cursor"]["epoch_fraction"]:.1f}',flush=True)
                sums=None;names=None;diagnostic=None;interval_draws=0;begun=time.monotonic()
                if check==stop_check:break
    if stop_check<c.CHECKS:return None,None,None
    if len(history)!=c.CHECKS:raise ValueError('Incomplete fit cannot publish')
    net.load_state_dict(best['student'],strict=True);net.eval();net.capture=False;net.clear()
    report=c.artifact('TRAINING_REPORT',parents=dict(parents,recipe=c.recipe()['content_hash']),
        stage=stage,node=c.node(stage),passes=c.CHECKS,full_epochs=c.EPOCHS,validation_policy=c.validation_policy(),
        selected_pass=selected['pass_number'],selected_epoch=selected['cursor']['epoch_fraction'],
        validation=selected['validation'],validation_history=history,selected_weights_restored=True,
        ema_policy=c.ema_policy(),ema_selected_state_sha256=state_hash(ema_best['ema']['model']),
        ema_selected_pass=ema_selected['pass_number'],
        ema_selected_epoch=ema_selected['cursor']['epoch_fraction'],ema_validation=ema_selected['ema']['validation'],
        full_hbb_selected_pass=hbb_selected(history)['pass_number'],full_hbb_selected=hbb_selected(history)['full_hbb'],
        scientific_fit=True,deployed_graph='native_HLT' if stage in ('M0HLT','DE000') else 'privileged_native')
    return net,report,dict(normal=best,ema=ema_best['ema']['model'])

def check_row(row,epoch,stage,validation_rows,sampler=None):
    steps=c.STEPS;losses=row['losses'];names=c.TEACHERS[stage];cursor=c.cursor(epoch)
    expected={'ce','total',*('embedding_'+t for t in names),*('kd_'+t for t in names)}
    if stage=='DE000':expected|={'matching','weighted_matching'}
    if set(losses)!=expected or row.get('main_head')!=c.main_policy(stage):
        raise ValueError('Epoch main-head objective differs')
    total=model.main_loss(losses,stage)+sum(10/len(names)*losses['embedding_'+t]+1/len(names)*losses['kd_'+t] for t in names)
    total+=losses.get('weighted_matching',0.)
    if (row['pass_number']!=epoch or row['cursor']!=cursor or row['update']!=cursor['update'] or row['learning_rate']!=learning_rate(cursor['update']/steps)
            or row['validation']['rows']!=validation_rows or set(losses)!=expected
            or not np.isfinite(list(losses.values())).all() or min(losses.values()) < -1e-6
            or not math.isclose(losses['total'],total,rel_tol=2e-6,abs_tol=1e-7)
            or row['matching_coefficient']!=c.coefficient(stage,cursor['update'],steps)
            or any(not math.isfinite(row[k]) or row[k]<0 for k in ('train_seconds','validation_seconds'))):
        raise ValueError('Epoch science/schedule differs')
    validate_hbb(row['full_hbb'],validation_rows+c.OUTSIDE['validation'])
    ema=row['ema']
    if ema['updates']!=row['update']:raise ValueError('EMA update cursor differs')
    validate_hbb(ema['full_hbb'],validation_rows+c.OUTSIDE['validation'])
    for summary,count in ((ema['validation'],validation_rows),(ema['full_validation'],validation_rows+c.OUTSIDE['validation'])):
        if (summary['rows']!=count or any(not math.isfinite(summary[k]) or not 0<=summary[k]<=1 for k in ('macro_ovr_auc','accuracy'))
                or not math.isfinite(summary['cross_entropy']) or summary['cross_entropy']<0):
            raise ValueError('EMA validation summary differs')
    full=row['full_validation']
    if (full['rows']!=validation_rows+c.OUTSIDE['validation']
            or any(not math.isfinite(full[k]) or not 0<=full[k]<=1 for k in ('macro_ovr_auc','accuracy'))
            or not math.isfinite(full['cross_entropy']) or full['cross_entropy']<0):
        raise ValueError('Full validation summary differs')
    e=row['sampling'];counts=np.asarray(e['class_bin_counts']);draws=cursor['draws_consumed']
    interval_draws=draws if epoch%2 else draws-c.cursor(epoch-1)['draws_consumed']
    if row['loss_draws']!=interval_draws:raise ValueError('Loss interval differs')
    if (e['draws']!=draws or counts.shape!=(6,c.BINS) or counts.dtype.kind not in 'iu'
            or np.any(counts<0) or counts.sum()!=draws or not 1<=e['unique_jets']<=draws
            or e['repeated_draws']!=draws-e['unique_jets']):
        raise ValueError('Draw exposure receipt differs')
    if sampler is not None and e!=sampler.evidence(sampler.draw(cursor['epoch'],draws=c.DRAWS)[:draws]):
        raise ValueError('Draw sequence/exposure replay differs')


def validate_report(report,stage,parents,validation_rows,sampler=None):
    c.validate(report,'TRAINING_REPORT',dict(parents,recipe=c.recipe()['content_hash']))
    h=report['validation_history']
    if (report['stage']!=stage or report['node']!=c.node(stage) or report['passes']!=c.CHECKS or len(h)!=c.CHECKS or report['full_epochs']!=c.EPOCHS or report['validation_policy']!=c.validation_policy()
            or report['scientific_fit'] is not True or report['selected_weights_restored'] is not True
            or report['deployed_graph']!=('native_HLT' if stage in ('M0HLT','DE000') else 'privileged_native')):
        raise ValueError('Completed training report differs')
    for epoch,row in enumerate(h,1):check_row(row,epoch,stage,validation_rows,sampler)
    chosen=hbb_selected(h)
    if report['full_hbb_selected_pass']!=chosen['pass_number'] or report['full_hbb_selected']!=chosen['full_hbb']:
        raise ValueError('Diagnostic full-Hbb selection differs')
    best=max(h,key=lambda r:selection_key(r['validation'],r['update']))
    if report['selected_pass']!=best['pass_number'] or report['selected_epoch']!=best['cursor']['epoch_fraction'] or report['validation']!=best['validation']:
        raise ValueError('Selected checkpoint differs')
    ema_best=max(h,key=lambda r:selection_key(r['ema']['validation'],r['update']))
    if (report['ema_policy']!=c.ema_policy() or report['ema_selected_pass']!=ema_best['pass_number']
            or report['ema_validation']!=ema_best['ema']['validation'] or report['ema_selected_epoch']!=ema_best['cursor']['epoch_fraction']):
        raise ValueError('Selected EMA checkpoint differs')
    digest=report['ema_selected_state_sha256']
    if not isinstance(digest,str) or len(digest)!=64 or any(x not in '0123456789abcdef' for x in digest):
        raise ValueError('Selected EMA state identity differs')


def predict(net, cache, device):
    net.eval()
    if hasattr(net, 'capture'): net.capture = False; net.clear()
    values = []
    with torch.no_grad():
        for start in range(0, len(cache), c.EVAL_BATCH):
            raw = cache.batch(np.arange(start, min(start+c.EVAL_BATCH,len(cache))))
            logits = model.forward(net, raw, device, bf16=torch.device(device).type=='cuda')
            p = logits.float().softmax(1).cpu().numpy()
            if not np.isfinite(p).all(): raise ValueError('Nonfinite prediction')
            values.append(p)
    return np.concatenate(values)
