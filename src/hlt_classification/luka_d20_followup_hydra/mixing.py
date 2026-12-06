"""Checkpoint-parameter and prediction mixtures; no training or final-test capability."""
from pathlib import Path
import math
import time
import numpy as np
import torch
from hlt_classification.data.cache_contracts import atomic_publish_bytes,deterministic_npz_bytes,write_immutable_json,load_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_sixclass_balanced_oscar.reporting import summary
from hlt_classification.luka_reconstruction_stability_hydra.readouts import native_copy,recalibrate
from . import contracts as c,model,kernel,training,optimization,parents,mix_inputs
from .identity import tree_hash

ENDPOINT_TOLERANCES=dict(macro_ovr_auc=5e-6,accuracy=1e-4,cross_entropy=1e-4)


def completed(spec,seed,*,payloads=True):
    from .campaign import accepted_jobs
    task=f'MIX_s{seed}';folder=Path(spec['root'])/'mixing'/task
    result=load_json(folder/'result.json');source=parents.load_sources(spec,seed)
    c.validate(result,'MIX_RESULT',dict(spec=spec['content_hash'],sources=source['content_hash']))
    if (result['task']!=task or result['seed']!=seed or result['optimizer_updates']!=0
            or result['role']!='development_validation' or result['originals_mutated'] is not False
            or result['endpoint_tolerances']!=ENDPOINT_TOLERANCES
            or not any(r['task']==task and r['job']==result['job'] for r in accepted_jobs(spec,unambiguous=False))):
        raise ValueError('Mixing result capability or scheduler binding differs')
    expected=set()
    for switch in ('ON','OFF'):
        expected.update(f'{switch}_e{e:02d}' for e in c.MIX_EPOCHS)
        expected.update(f'{switch}_{name}_e07' for name in ('EMA05','EMA10'))
        for left,right in c.MIX_PAIRS:
            for alpha in c.MIX_ALPHAS:
                name=f'{switch}_p{left}_{right}_a{int(alpha*100):03d}'
                expected.update((name,name+'_ensemble'))
    if set(result['points'])!=expected:raise ValueError('Incomplete checkpoint mixing grid')
    for point in result['points'].values():
        metric=point['measurements']['summary']
        if metric['rows']!=c.COUNTS['validation'] or any(not math.isfinite(metric[k]) for k in ('accuracy','macro_ovr_auc','cross_entropy')):
            raise ValueError('Invalid mixing validation measurements')
    if payloads:parents.checked_ref(result['files']['predictions'],folder/'runs'/result['job'])
    return result


def interpolate(left,right,alpha,names):
    if alpha not in c.MIX_ALPHAS or set(left)!=set(right) or not set(names)<=set(left):
        raise ValueError('Unregistered interpolation grid or native inventory')
    result={k:v.detach().clone() for k,v in left.items()}
    for name in names:
        a,b=left[name],right[name]
        if a.dtype!=torch.float32 or b.dtype!=a.dtype or b.shape!=a.shape:
            raise ValueError('Require identical FP32 parameter layouts')
        result[name]=(a*(1.-alpha)+b*alpha).float()
    return result


def probability_mixture(left,right,alpha):
    if alpha not in c.MIX_ALPHAS or left.shape!=right.shape or left.ndim!=2 or left.shape[1]!=6:
        raise ValueError('Invalid aligned probability mixture')
    result=np.asarray((1.-alpha)*left+alpha*right,np.float32)
    if not np.isfinite(result).all() or (result<0).any() or not np.allclose(result.sum(1),1.,atol=2e-6,rtol=0):
        raise ValueError('Nonfinite/non-normalized mixture')
    return result


def evaluate_state(state,train,val,membership,ctx):
    before=tree_hash(state)
    net=native_copy(state,ctx,model.NativeParticleTransformer)
    recalibrate(net,train,membership,ctx,kernel.native)
    probabilities=training.predict(net,val,ctx)
    digest=tree_hash(net.state_dict());del net
    if tree_hash(state)!=before:raise ValueError('Evaluation mutated its source state')
    return probabilities,digest


def verify_endpoint(measured,expected):
    for key,tolerance in ENDPOINT_TOLERANCES.items():
        if (not math.isfinite(measured[key]) or abs(measured[key]-expected[key])>tolerance):
            raise ValueError('Retained RAW_BN endpoint no longer reproduces: '+key)
    if measured['rows']!=expected['rows']:raise ValueError('Endpoint validation population differs')


def technical(spec,caches,pt,ctx):
    """Real-input four-rank miniature of the mixing worker; all models discarded."""
    from . import artifacts,readouts,resources
    state,_=artifacts.start(spec,c.FITS[0])
    left={n:p.clone() for n,p in state.items() if n.startswith('mod.')}
    with optimization.isolated_rng(ctx.device,seed=2026120601):template=model.NativeParticleTransformer()
    names=set(dict(template.named_parameters()));del template,state
    right={n:p.clone() for n,p in left.items()}
    first=sorted(names)[0];right[first]=right[first]+1e-4
    midpoint=interpolate(left,right,.5,names)
    indices,_=resources.representative(caches['validation'])
    val=resources.Subset(caches['validation'],indices)
    membership=readouts.membership(caches['train'],pt,c.POPULATION_HASH)
    probabilities=[];measurements=[]
    for native in (left,right,midpoint):
        p,digest=evaluate_state(native,caches['train'],val,membership,ctx)
        probabilities.append(p);measurements.append(summary(val.labels,p))
    ensemble=probability_mixture(probabilities[0],probabilities[1],.5)
    measurements.append(summary(val.labels,ensemble))
    size=len(deterministic_npz_bytes(dict(identities=val.identities,labels=val.labels,probabilities=ensemble)))
    projected=1.5*(2*spec['parent_measured']['input_build_seconds']+22*(
        spec['parent_measured']['validation_pass_seconds']+spec['parent_measured']['bn_seconds']))+600
    measured=resources.memory(ctx)
    peak=max(ctx.all(torch.cuda.max_memory_allocated(ctx.device))) if ctx.device.type=='cuda' else 0
    total=min(ctx.all(torch.cuda.get_device_properties(ctx.device).total_memory)) if ctx.device.type=='cuda' else 1
    if (projected>c.MIX_RESOURCES['minutes']*60-600 or peak>total*.88
            or measured['host_peak_bytes']>c.MIX_RESOURCES['memory_mb']*1024**2*.85):
        raise RuntimeError('Measured mixing envelope exceeds registered allocation')
    return dict(passed=True,world=ctx.world,discarded=True,optimizer_updates=0,
                parameter_alpha=.5,probability_alpha=.5,measurements=measurements,serialized_bytes=size,
                validation_rows=len(val),source_states_preserved=True,conservative_seconds=projected,
                memory=measured,gpu_peak_bytes=peak,gpu_total_bytes=total)


def run(spec,seed,caches,ctx,job):
    source,states=parents.native_states(spec,seed)
    train,val=caches['train'],caches['validation']
    if (train.role!='train' or val.role!='validation' or len(val)!=c.COUNTS['validation']
            or train.coordinate_name!='D000' or val.coordinate_name!='D000'
            or train.foundation_sha256!=c.POPULATION_HASH or val.foundation_sha256!=c.POPULATION_HASH):
        raise PermissionError('Mixing evaluation requires the original HLT development roles')
    membership=mix_inputs.calibration(spec,seed,train)
    with optimization.isolated_rng(ctx.device,seed=2026120601):
        template=model.NativeParticleTransformer()
    names=set(dict(template.named_parameters()));del template
    payload=dict(identities=val.identities,labels=val.labels)
    points={};endpoints={};begun=time.monotonic()
    for switch in ('ON','OFF'):
        old=load_json(parents.checked_ref(source['models'][switch]['report'],
                      Path(c.REPLAY_PARENT)/'fits'/source['models'][switch]['task']))
        endpoints[switch]={}
        for epoch in c.MIX_EPOCHS:
            key=f'{switch}_e{epoch:02d}'
            if ctx.rank==0:print('FOLLOWUP_MIX endpoint '+key,flush=True)
            p,digest=evaluate_state(states[switch][str(epoch)],train,val,membership,ctx)
            measured=summary(val.labels,p)
            verify_endpoint(measured['summary'],old['history'][epoch-1]['readouts']['RAW_BN'])
            endpoints[switch][epoch]=p;payload['probabilities_'+key]=p
            points[key]=dict(kind='RAW_BN_endpoint',epoch=epoch,measurements=measured,
                native_state_sha256=digest,source=source['models'][switch]['epochs'][str(epoch)]['state'])
        for left,right in c.MIX_PAIRS:
            for alpha in c.MIX_ALPHAS:
                token=f'{switch}_p{left}_{right}_a{int(alpha*100):03d}'
                if ctx.rank==0:print(f'FOLLOWUP_MIX parameters {token} elapsed_s={time.monotonic()-begun:.1f}',flush=True)
                if alpha in (0.,1.):
                    epoch=left if alpha==0 else right
                    p=endpoints[switch][epoch];digest=points[f'{switch}_e{epoch:02d}']['native_state_sha256']
                else:
                    state=interpolate(states[switch][str(left)],states[switch][str(right)],alpha,names)
                    p,digest=evaluate_state(state,train,val,membership,ctx);del state
                payload['probabilities_'+token]=p
                points[token]=dict(kind='parameter_mixture',left=left,right=right,alpha=alpha,
                    measurements=summary(val.labels,p),native_state_sha256=digest)
                q=probability_mixture(endpoints[switch][left],endpoints[switch][right],alpha)
                payload['probabilities_'+token+'_ensemble']=q
                points[token+'_ensemble']=dict(kind='prediction_mixture_diagnostic_ensemble',left=left,right=right,
                                               alpha=alpha,measurements=summary(val.labels,q))
        for readout in ('EMA05','EMA10'):
            key=switch+'_'+readout+'_e07'
            p,digest=evaluate_state(states[switch][readout+'_7'],train,val,membership,ctx)
            measured=summary(val.labels,p)
            verify_endpoint(measured['summary'],old['history'][6]['readouts'][readout])
            payload['probabilities_'+key]=p
            points[key]=dict(kind='authentic_retained_EMA',readout=readout,epoch=7,
                             measurements=measured,native_state_sha256=digest)
    task=f'MIX_s{seed}'
    def publish():
        folder=Path(spec['root'])/'mixing'/task/'runs'/job;folder.mkdir(parents=True,exist_ok=False)
        path=folder/'predictions.npz';atomic_publish_bytes(path,deterministic_npz_bytes(payload))
        result=c.artifact('MIX_RESULT',parents=dict(spec=spec['content_hash'],sources=source['content_hash']),
            task=task,seed=seed,job=job,points=points,calibration=membership,files=dict(predictions=file_ref(path)),
            endpoint_tolerances=ENDPOINT_TOLERANCES,elapsed_seconds=time.monotonic()-begun,
            optimizer_updates=0,role='development_validation',ensembles='diagnostic_only',originals_mutated=False)
        write_immutable_json(Path(spec['root'])/'mixing'/task/'result.json',result)
        return result
    return ctx.main(publish)
