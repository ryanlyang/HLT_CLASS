"""Unchanged six-output native ParT with pinned, removable training taps."""
from copy import deepcopy
import torch
from torch import nn

from hlt_classification.models.particle_transformer import (
    canonical_particle_transformer_config, load_weaver_particle_transformer_class,
)
from .initialization import isolated, seeds


def config():
    result = canonical_particle_transformer_config()
    result.update(num_classes=6,trim=False)
    return result


class Native(nn.Module):
    def __init__(self):
        super().__init__()
        self.mod = load_weaver_particle_transformer_class()(**config())
        if not hasattr(self.mod,"_forward_encoder") or self.mod.cls_token.shape != (1,1,128):
            raise ValueError("TD600K requires the qualified batch-first Weaver interface")

    def forward(self, features, vectors, mask):
        if (features.ndim != 3 or features.shape[1] != 17
                or vectors.shape != (len(features),4,features.shape[-1])
                or mask.shape != (len(features),1,features.shape[-1]) or mask.dtype != torch.bool
                or not mask.any(-1).all() or not torch.isfinite(features).all()
                or not torch.isfinite(vectors).all()):
            raise ValueError("Invalid native HLT frontend tensors")
        return self.mod(features,v=vectors,mask=mask)

    def no_weight_decay(self):
        return {"mod.cls_token"}


def fresh(index):
    with isolated(seeds(index)["native"]):
        return Native()


def tapped(net, features, vectors, mask, *, particles=False):
    final, tokens = [], []
    handles = [net.mod.fc.register_forward_pre_hook(lambda _m,args: final.append(args[0]))]
    if particles:
        handles.append(net.mod.blocks[-1].register_forward_hook(lambda _m,_args,out: tokens.append(out)))
    try:
        logits = Native.forward(net,features,vectors,mask)
    finally:
        for handle in handles: handle.remove()
    if len(final) != 1 or final[0].shape != (len(logits),128):
        raise ValueError("Native preclassifier tap differs")
    if particles and (len(tokens) != 1 or tokens[0].shape != (len(logits),features.shape[-1],128)):
        raise ValueError("Final particle-block tap differs")
    return logits,final[0],tokens[0] if particles else None


class QueryPool(nn.Module):
    def __init__(self, blocks, norm):
        super().__init__()
        self.blocks = deepcopy(blocks)
        self.norm = deepcopy(norm)
        for module in self.modules():
            if isinstance(module,nn.Dropout): module.p = 0.
            if hasattr(module,"attn") and hasattr(module.attn,"dropout"): module.attn.dropout = 0.

    def forward(self, tokens, padding, queries):
        # Each query sees itself and particles; different query streams never
        # share an attention context. Pooling weights, including normalization,
        # are shared. Dropout is zero for auxiliary student branches only.
        outputs = []
        for query in queries:
            q = query.view(1,1,-1).expand(len(tokens),1,-1)
            for block in self.blocks: q = block(tokens,x_cls=q,padding_mask=padding)
            outputs.append(self.norm(q[:,0]))
        return torch.stack(outputs,dim=1)
