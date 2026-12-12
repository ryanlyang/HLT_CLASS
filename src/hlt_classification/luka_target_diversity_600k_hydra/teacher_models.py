"""Independent six-class teacher ownership, declared adaptations, paired starts."""
from __future__ import annotations

import torch
from torch import nn

from . import native, registry as r
from .graph_models import Lund,TreeTransformer,ParticleTeacher,SetTeacher
from .lorentz import LorentzTeacher
from .query_teachers import ClassQueries
from .initialization import isolated,auxiliary_seed,seeds,teacher_seeds,state_hash,seed_entry


def _physical(name):
    if name in ("T01","T02","T03","T05"): return Lund(name)
    if name == "T04": return TreeTransformer()
    if name in ("T06","T07","T08"): return ParticleTeacher(name)
    if name in ("T09","T10"): return SetTeacher(energy_flow=name == "T10")
    if name == "T11": return LorentzTeacher()
    raise ValueError("Not a new physical teacher")


def physical(name):
    canonical_name = "T02" if name in ("T01","T02","T03","T05") else "T06" if name in ("T06","T07") else name
    seed = auxiliary_seed(10,["teacher",name],"architecture","initialization")
    with isolated(seed): result = _physical(name)
    result.auxiliary_seed_table = dict(architecture=seed_entry(10,["teacher",name],"architecture","initialization"))
    if canonical_name != name:
        with isolated(auxiliary_seed(10,["teacher",canonical_name],"architecture","initialization")):
            authority = _physical(canonical_name)
        incoming = authority.state_dict(); current = result.state_dict()
        copied = {k:v for k,v in incoming.items() if k in current and v.shape == current[k].shape}
        current.update(copied); result.load_state_dict(current,strict=True)
        result.initialization_copy_keys = sorted(copied)
        result.initialization_copy_source_hash = state_hash(authority)
        result.auxiliary_seed_table["canonical_copy_source"] = seed_entry(10,["teacher",canonical_name],"architecture","initialization")
    else:
        result.initialization_copy_keys = []
    return result


def fusion():
    # Reuse the proven full-pair synchronous storage path and cross-injections.
    # Construct six-output streams directly; do not patch the old 11-class factory.
    from hlt_classification.luka_fullsim.alljets_fusion_sync import SynchronousFusionModel
    from hlt_classification.jetclass2_delphes.salience_learned_model import (
        DelphesAdjacentFusionParticleTransformer,_CrossInjection,INJECTION_BLOCKS,
    )
    class SixClassFusion(SynchronousFusionModel):
        forward = DelphesAdjacentFusionParticleTransformer.forward
        def __init__(self):
            nn.Module.__init__(self)
            seed_table = teacher_seeds("teacher_FUSION_s10")
            with isolated(seed_table["initialization"]): self.primary_mod = native.Native().mod
            with isolated(seed_table["context"]):
                self.context_mod = native.Native().mod
                self.cross_pair_mod = native.Native().mod
                self.injections = nn.ModuleList([_CrossInjection(128,8) for _ in INJECTION_BLOCKS])
            for name,p in self.context_mod.named_parameters(): p.requires_grad_(name.startswith(("embed.","pair_embed.","blocks.")))
            for name,p in self.cross_pair_mod.named_parameters(): p.requires_grad_(name.startswith("pair_embed."))
            self.pair_offload = True
            self.reset_pair_offload_stats()
        def no_weight_decay(self):
            return {"primary_mod.cls_token"}
    return SixClassFusion()


def new(task):
    row = r.cell(task)
    if row["role"] != "teacher": raise ValueError("Not a teacher task")
    bank = row["bank"]
    if bank == "F": return fusion()
    if bank is None or bank == "O": return native.fresh(row["seed"])
    if bank in ("U","C"):
        with isolated(teacher_seeds(task)["initialization"]): return native.Native()
    if bank.startswith("Q"): return ClassQueries(bank)
    return physical(bank)


def forward(net, task, batch):
    row = r.cell(task)
    if row["role"] != "teacher": raise ValueError("Not a teacher task")
    bank = row["bank"]
    if bank == "F":
        embeddings = []
        handle = net.primary_mod.fc.register_forward_pre_hook(lambda _m,args:embeddings.append(args[0]))
        try:
            logits = net(*(batch[k] for k in ("features","vectors","mask","context_features","context_vectors","context_mask")))
        finally: handle.remove()
        if len(embeddings) != 1: raise ValueError("FUSION tap count differs")
        return logits,{"global":embeddings[0]}
    if bank is None or bank in ("O","U","C"):
        logits,h,_ = native.tapped(net,*(batch[k] for k in ("features","vectors","mask")))
        return logits,{"global":h}
    if bank.startswith("Q"):
        return net(*(batch[k] for k in ("features","vectors","mask")))
    return net(batch)
