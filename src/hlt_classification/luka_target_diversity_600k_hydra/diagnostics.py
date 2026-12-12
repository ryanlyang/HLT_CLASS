"""Fixed TRAIN gradient probes; no optimizer steps or scientific RNG consumption."""
import math
import numpy as np
import torch

from hlt_classification.data.cache_contracts import canonical_sha256,array_sha256
from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
from . import contracts as c,artifacts as a,teacher_models,metrics
from .initialization import auxiliary_seed
from .runtime_state import preserve
from .kernel import finite_tensors

EPOCHS = (1,4,8,12,16,20)


def membership(train):
    if train.role != "train": raise PermissionError("Gradient probes are TRAIN only")
    return BalancedSampler(train.labels,train.pt,seed=2026121102).draw(1,draws=128)


def _inner(left,right):
    values = [(a.detach().double()*b.detach().double()).sum() for a,b in zip(left,right) if a is not None and b is not None]
    return float(torch.stack(values).sum().cpu()) if values else 0.


def gradients(kernel, epoch):
    if epoch not in EPOCHS or kernel.definition["role"] != "student": return None
    net = kernel.net
    indices = membership(kernel.train)
    named = [(name,p) for name,p in net.named_parameters() if name.startswith("mod.") and not name.startswith("mod.fc.") and p.requires_grad]
    names,parameters = zip(*named)
    seed = auxiliary_seed(kernel.definition["seed"],"gradient_probe",epoch,"dropout")
    capture = net.capture
    predictions,query=net.predictions,net.query
    try:
        with preserve(net):
            torch.random.default_generator.manual_seed(seed)
            if kernel.device.type == "cuda": torch.cuda.manual_seed_all(seed)
            net.train(); net.capture = True
            sampler = kernel.sampler.diagnostic_sampler() if kernel.sampler is not None else None
            _,parts = kernel.objective(indices,epoch=epoch,position=c.position(kernel.draws),sampler=sampler)
            components = dict(ce=parts["ce"])
            embeddings = [parts["weighted_"+name] for name in ("U","C","F") if "weighted_"+name in parts]
            if embeddings: components["base_embedding"] = sum(embeddings)
            if "weighted_contrastive" in parts: components["contrastive"] = parts["weighted_contrastive"]
            for group in kernel.definition["groups"]:
                name = group["target"]; components[name] = parts["weighted_"+name]
            ce = torch.autograd.grad(components["ce"],parameters,retain_graph=True,allow_unused=True)
            finite_tensors([x for x in ce if x is not None],"Nonfinite CE probe gradient")
            ce_norm = math.sqrt(max(_inner(ce,ce),0.))
            result = {}
            for name,value in components.items():
                grad = ce if name == "ce" else torch.autograd.grad(value,parameters,retain_graph=True,allow_unused=True)
                finite_tensors([x for x in grad if x is not None],"Nonfinite component probe gradient")
                norm = math.sqrt(max(_inner(grad,grad),0.))
                cosine = _inner(grad,ce)/(norm*ce_norm) if norm and ce_norm else None
                if cosine is not None and not math.isfinite(cosine): raise ValueError("Nonfinite diagnostic cosine")
                result[name] = dict(weighted_loss=float(value.detach().cpu()),encoder_gradient_norm=norm,cosine_with_ce=cosine)
    finally:
        net.capture = capture
        net.predictions,net.query=predictions,query
    return dict(epoch=epoch,mode="TRAIN_with_isolated_dropout",dropout_seed=seed,
        membership_hash=array_sha256("probe_train_identities",kernel.train.identities[indices]),
        encoder="native_mod_excluding_fc",parameter_names_hash=canonical_sha256(list(names)),
        parameters=sum(p.numel() for p in parameters),components=result,
        optimizer_steps=0,rng_restored=True,buffers_restored=True,
        interpretation="gradient observations; not AdamW update magnitudes or a causal transfer proof")


def bank_summary(bank):
    """Fixed canonical TRAIN witnesses; target degeneracy never rejects a fit."""
    samples = {name:[] for name,_ in bank.slots}
    for witness in bank.manifest["witnesses"]:
        ix = np.arange(witness["start"],witness["stop"],dtype=np.int64)
        for name,x in bank.gather(ix).items(): samples[name].append(x)
    result = {}
    for name,width in bank.slots:
        if not samples[name]:
            result[name] = dict(rows=0,status="no_full_export_batch_witness")
            continue
        x = np.concatenate(samples[name]).astype(np.float64)
        centered = x-x.mean(0)
        covariance = centered.T@centered/len(x)
        spectrum = np.maximum(np.linalg.eigvalsh(covariance),0.)
        total = float(spectrum.sum())
        probabilities = spectrum/total if total else spectrum
        positive = probabilities[probabilities > 0]
        effective_rank = float(np.exp(-(positive*np.log(positive)).sum())) if len(positive) else 0.
        result[name] = dict(rows=len(x),width=width,trace=total,effective_rank=effective_rank,
            floored_coordinates=bank.manifest["normalization"][name]["floored"],
            mean_squared_norm=float(np.mean((x*x).sum(1))))
    raw = {name:[] for name,_ in bank.slots}
    for witness in bank.manifest["witnesses"]:
        for name,_ in bank.slots:
            raw[name].append(a.load_array(bank.folder,witness["slots"][name]["raw"],mmap=False))
    raw = {name:np.concatenate(values).astype(np.float64) for name,values in raw.items() if values}
    similarities = {}
    for i,(left,width) in enumerate(bank.slots):
        for right,right_width in bank.slots[i+1:]:
            if width != right_width or left not in raw or right not in raw: continue
            x,y = raw[left],raw[right]
            den = np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
            valid = den > 0
            similarities[left+"/"+right] = dict(
                mean_nonzero_row_cosine=float(np.mean((x[valid]*y[valid]).sum(1)/den[valid])) if valid.any() else None,
                defined_rows=int(valid.sum()),undefined_zero_norm_rows=int((~valid).sum()))
    return dict(scope="fixed_TRAIN_export_witnesses_normalized_coordinates",slots=result,
        raw_slot_coordinate_cosines=similarities,
        cosine_interpretation="coordinate dependent; separate slot projections do not certify aligned physics axes",quality_gate=False)


@torch.no_grad()
def teacher_scores(net,task,train):
    if train.role != "train" or train.task != task: raise PermissionError("Teacher probe requires declared TRAIN inputs")
    indices = membership(train)
    with preserve(net):
        net.eval()
        logits,_ = teacher_models.forward(net,task,train.batch(indices,device=next(net.parameters()).device))
        p = torch.softmax(logits.float(),dim=-1).cpu().numpy()
    return dict(scope="fixed_TRAIN_probe_nonselecting",selection_eligible=False,
        membership_hash=array_sha256("probe_train_identities",train.identities[indices]),
        measured=metrics.evaluate(train.labels[indices],p))
