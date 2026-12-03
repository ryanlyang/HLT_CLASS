"""Component VJPs and genuine cloned-state AdamW counterfactuals."""
from copy import deepcopy
import ast
import inspect
import math
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from hlt_classification.luka_d20_full_hydra import contracts as science,kernel
from hlt_classification.luka_next_supervision_hydra.reconstruction_training import decode_backward
from hlt_classification.luka_reconstruction_stability_hydra.optimization import isolated_rng
from . import contracts as c

def groups(names):
    encoder=[n for n in names if n.startswith('mod.') and not n.startswith('mod.fc.')]
    return dict(encoder=encoder,classifier=[n for n in names if n.startswith('mod.fc.')],
        input_embedding=[n for n in encoder if not n.startswith(('mod.blocks.','mod.cls_blocks.'))],
        particle_blocks_1_4=[n for n in encoder if n.startswith(tuple(f'mod.blocks.{i}.' for i in range(4)))],
        particle_blocks_5_8=[n for n in encoder if n.startswith(tuple(f'mod.blocks.{i}.' for i in range(4,8)))],
        class_blocks=[n for n in encoder if n.startswith('mod.cls_blocks.')])

def dot(a,b,names):
    return sum(float((a[n].double()*b[n].double()).sum()) for n in names if a.get(n) is not None and b.get(n) is not None)

def norm(a,names):return math.sqrt(max(0.,dot(a,a,names)))
def ratio(a,b):return None if b==0 else a/b
def cosine(a,b,names):
    denominator=norm(a,names)*norm(b,names)
    return None if denominator==0 else max(-1.,min(1.,dot(a,b,names)/denominator))

def combine(*terms):
    names=set().union(*(set(values) for _,values in terms));out={}
    for n in names:
        active=[weight*values[n] for weight,values in terms if weight!=0 and values.get(n) is not None]
        out[n]=sum(active[1:],active[0].clone()) if active else None
    return out

def host(values):return {n:None if value is None else value.detach().cpu().clone() for n,value in values.items()}
def native_parameters(net):return {n:p.detach().cpu().clone() for n,p in net.named_parameters() if n.startswith('mod.')}

def reduce(values,ctx):
    flags=tuple(v is not None for v in values.values())
    if any(row!=flags for row in ctx.all(flags)):raise ValueError('Rank gradient participation differs')
    for value in values.values():
        if value is not None:
            if ctx.world>1:dist.all_reduce(value)
            if not torch.isfinite(value).all():raise ValueError('Nonfinite component gradient')
    return values

def restore(net,opt,state,ctx,position):
    net.load_state_dict(state['model'],strict=True);opt.load_state_dict(deepcopy(state['optimizer']))
    opt.zero_grad(set_to_none=True);net.clear()
    for group in opt.param_groups:group['lr']=science.learning_rate(position)
    torch.set_rng_state(state['rng'][ctx.rank]['cpu'])
    if ctx.device.type=='cuda':torch.cuda.set_rng_state(state['rng'][ctx.rank]['cuda'],ctx.device)

def component_gradients(net,opt,raw,embedding,targets,task,ctx,position):
    x=c.task(task);n=len(raw['labels'])
    if n!=c.BATCH or ctx.world>n or embedding.shape!=(n,128) or len(targets)!=n:
        raise ValueError('Require one aligned global256 TRAIN batch and complete targets')
    ix=np.array_split(np.arange(n),ctx.world)[ctx.rank];fraction=len(ix)/n
    named={n:p for n,p in net.named_parameters() if p.requires_grad};params=list(named.values())
    net.train();net.capture=True;opt.zero_grad(set_to_none=True)
    logits=kernel.native(net,{k:v[ix] for k,v in raw.items()},ctx.device)
    ce=F.cross_entropy(logits,torch.as_tensor(raw['labels'][ix],device=ctx.device).long())
    target=torch.as_tensor(embedding[ix],device=ctx.device)
    if not torch.isfinite(target).all():raise ValueError('Nonfinite teacher target')
    emb=F.smooth_l1_loss(net.prediction,target)
    ew,dw=science.weights(task,position)
    # A NO_PREP checkpoint can legitimately have a zero decoder coefficient.
    # Measure its latent unweighted VJP without changing the scheduled update.
    divisor=dw if dw>0 else 1.
    with isolated_rng(ctx.device,seed=science.seeds(task)['decoder_dropout']):
        loss,parts,gh,gt,_=decode_backward(net.aux,net.jet,net.particle_tokens,net.particle_mask,
            [targets[i] for i in ix],divisor*fraction,chunk=8,consistency=False)
    decoder={n:None if p.grad is None else p.grad.detach().clone() for n,p in named.items()}
    if dw==0:decoder={n:None if v is None else torch.zeros_like(v) for n,v in decoder.items()}
    ce_g=dict(zip(named,torch.autograd.grad(ce*fraction,params,allow_unused=True,retain_graph=True)))
    emb_g=dict(zip(named,torch.autograd.grad(emb*fraction,params,allow_unused=True,retain_graph=True)))
    reco_g=dict(zip(named,torch.autograd.grad((net.jet,net.particle_tokens),params,
        grad_outputs=(gh/divisor,gt/divisor),allow_unused=True)))
    # Tap norms are not native parameter norms; report them separately.
    taps=dict(pooled_unweighted_l2=float((gh/divisor).double().square().sum()),
        tokens_unweighted_l2=float((gt/divisor).double().square().sum()))
    taps={k:math.sqrt(sum(row[k] for row in ctx.all(taps))) for k in taps}
    losses=torch.tensor([float(ce.detach()),float(emb.detach()),loss],dtype=torch.float64,device=ctx.device)*fraction
    if ctx.world>1:dist.all_reduce(losses)
    values={name:host(reduce(value,ctx)) for name,value in
        [('ce',ce_g),('embedding',emb_g),('reconstruction',reco_g),('decoder',decoder)]}
    net.clear();opt.zero_grad(set_to_none=True)
    return values,dict(zip(('ce','embedding','reconstruction'),losses.cpu().tolist())),taps

def gradient_report(values,weight,reco_weight):
    ce,emb,reco=values['ce'],values['embedding'],values['reconstruction']
    embedding=combine((weight,emb));reconstruction=combine((reco_weight,reco))
    base=combine((1.,ce),(weight,emb));total=combine((1.,base),(1.,reconstruction))
    result={}
    for group,names in groups(ce).items():
        result[group]=dict(parameters=len(names),ce_norm=norm(ce,names),
            embedding_unweighted_norm=norm(emb,names),embedding_weighted_norm=norm(embedding,names),
            reconstruction_unweighted_norm=norm(reco,names),reconstruction_weighted_norm=norm(reconstruction,names),
            base_norm=norm(base,names),total_norm=norm(total,names),
            reconstruction_to_base_norm=ratio(norm(reconstruction,names),norm(base,names)),
            ce_embedding_cosine=cosine(ce,emb,names),ce_reconstruction_cosine=cosine(ce,reco,names),
            embedding_reconstruction_cosine=cosine(emb,reco,names),base_reconstruction_cosine=cosine(base,reco,names))
    return result

def difference(a,b):
    return {n:(None if a[n] is None and b[n] is None else
        -b[n].double() if a[n] is None else a[n].double() if b[n] is None else a[n].double()-b[n].double()) for n in a}

def production_variant(weight,encoder_weight):
    """Private globals and one tap-capture fix; never mutate a donor module.

    Preserve the literal production backward/reduction/AdamW path. Summing
    separately computed gradients is insufficient for an exact update probe:
    near-zero gradients can amplify FP32 roundoff through AdamW's denominator.
    """
    tree=ast.parse(inspect.getsource(kernel.update));count=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Attribute) and isinstance(t.value,ast.Name)
                and t.value.id=='net' and t.attr=='capture' for t in node.targets):
            node.value=ast.parse("bool(x['embedding_weight'] or x['reconstruction'])",mode='eval').body;count+=1
    if count!=1:raise ValueError('Production tap-capture source changed')
    class Controls:
        def __getattr__(self,name):return getattr(science,name)
        def cell(self,task):return dict(science.cell(task),embedding_weight=weight)
        def weights(self,task,position):return encoder_weight,science.weights(task,position)[1]
    namespace=dict(kernel.update.__globals__,c=Controls())
    exec(compile(ast.fix_missing_locations(tree),'<isolated production coefficient probe>','exec'),namespace)
    return namespace['update']

def counterfactual_step(net,opt,state,ctx,position,raw,embedding,targets,task,weight,encoder_weight):
    restore(net,opt,state,ctx,position)
    update=production_variant(weight,encoder_weight)
    update(net,opt,raw,embedding if weight else None,None,targets,task,ctx,position)
    return native_parameters(net)

def parity(expected,actual,names):
    error=norm(difference(expected,actual),names);reference=norm(expected,names)
    relative=ratio(error,reference)
    passed=error<=1e-9 if reference==0 else relative<=c.TOLERANCE
    return dict(absolute_l2=error,reference_l2=reference,relative_l2=relative,passed=passed)

def measure(net,opt,state,raw,embedding,targets,task,ctx,position):
    """Discard every alternative update; the caller owns only copied state."""
    restore(net,opt,state,ctx,position);initial=native_parameters(net)
    values,losses,taps=component_gradients(net,opt,raw,embedding,targets,task,ctx,position)
    ew,dw=science.weights(task,position);actual_weight=c.task(task)['embedding_weight']
    measurements={};expected_update=None;expected_gradient=None
    for weight in c.EMBEDDING_WEIGHTS:
        base=combine((1.,values['ce']),(weight,values['embedding']),(1.,values['decoder']))
        full=combine((1.,base),(ew,values['reconstruction']))
        a=counterfactual_step(net,opt,state,ctx,position,raw,embedding,targets,task,weight,0.)
        b=counterfactual_step(net,opt,state,ctx,position,raw,embedding,targets,task,weight,ew)
        base_update=difference(a,initial);full_update=difference(b,initial);increment=difference(b,a)
        groups_out={}
        for group,names in groups(initial).items():
            groups_out[group]=dict(base_update_norm=norm(base_update,names),with_reconstruction_update_norm=norm(full_update,names),
                reconstruction_increment_norm=norm(increment,names),
                reconstruction_increment_to_base=ratio(norm(increment,names),norm(base_update,names)),
                base_with_reconstruction_cosine=cosine(base_update,full_update,names),
                base_reconstruction_increment_cosine=cosine(base_update,increment,names))
        measurements[str(weight)]=dict(gradients=gradient_report(values,weight,ew),updates=groups_out)
        if weight==actual_weight:expected_update=full_update;expected_gradient=full
    if expected_update is None:raise ValueError('Actual embedding coefficient not measured')
    restore(net,opt,state,ctx,position)
    actual_losses=kernel.update(net,opt,raw,embedding,None,targets,task,ctx,position)
    actual_gradient=host({n:p.grad for n,p in net.named_parameters() if n.startswith('mod.')})
    actual_update=difference(native_parameters(net),initial);checks={}
    for group,names in groups(initial).items():
        checks[group]=dict(gradients=parity({n:expected_gradient[n] for n in initial},actual_gradient,names),
            updates=parity(expected_update,actual_update,names))
    accepted=all(p['passed'] for group in checks.values() for p in group.values())
    for name in ('ce','embedding')+(('reconstruction',) if dw>0 else ()):
        if not math.isclose(losses[name],actual_losses[name],rel_tol=1e-5,abs_tol=1e-6):accepted=False
    ranks=ctx.all(dict(passed=accepted,groups=checks))
    if not all(r['passed'] for r in ranks):raise ValueError('Component/AdamW update differs from production kernel: '+str(ranks))
    restore(net,opt,state,ctx,position)
    return dict(task=task,position=position,learning_rate=science.learning_rate(position),embedding_weight=actual_weight,
        encoder_reconstruction_weight=ew,decoder_reconstruction_weight=dw,losses=losses,tap_vjps=taps,
        production_decoder_skipped=dw==0,
        counterfactuals=measurements,production_parity=ranks,updates_discarded=True,
        interpretation='instantaneous_same_checkpoint_effect_not_future_training_performance')
