"""Isolated CPU construction domains and materialized state evidence."""
from contextlib import contextmanager
import hashlib
import json
import numpy as np
import torch

from hlt_classification.data.cache_contracts import array_sha256, canonical_sha256


def auxiliary_seed(seed, geometry, slot, domain):
    data = ["TD600K",seed,geometry,slot,domain]
    digest = hashlib.sha256(json.dumps(data,separators=(",",":"),ensure_ascii=True).encode()).digest()
    return int.from_bytes(digest[:4],"little")


def seed_entry(seed,geometry,slot,domain):
    return dict(arguments=["TD600K",seed,geometry,slot,domain],
                value=auxiliary_seed(seed,geometry,slot,domain))


def seeds(index):
    if index not in (10,11): raise ValueError("Unregistered seed")
    return dict(native=2026111911+1000003*index,dropout=2026111917+1000003*index,
                sampler=2026111921+1000003*index)


def teacher_seeds(task):
    from .registry import cell
    row = cell(task)
    if row["role"] != "teacher": raise ValueError("Not a teacher initialization")
    name = task.rsplit("_s",1)[0].removeprefix("teacher_")
    base = seeds(row["seed"])
    initial = base["native"] if name == "OFFLINE" else auxiliary_seed(row["seed"],["teacher",name],"architecture","initialization")
    dropout = base["dropout"] if name == "OFFLINE" else auxiliary_seed(row["seed"],["teacher",name],"architecture","dropout")
    return dict(initialization=initial,dropout=dropout,sampler=base["sampler"],
        context=initial+200000 if name == "FUSION" else None,
        canonical_Q_trunk=seeds(10)["native"] if name.startswith("Q") else None)


@contextmanager
def isolated(seed):
    # Construct CPU tensors only. Do not call torch.manual_seed, which also
    # perturbs live CUDA generators even when fork_rng(devices=[]) is used.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        yield


def state_hash(module):
    return canonical_sha256({k:array_sha256(k,v.detach().cpu().numpy()) for k,v in module.state_dict().items()})


def optimizer_groups(module):
    exceptions = set(module.no_weight_decay()) if hasattr(module,"no_weight_decay") else set()
    names = {n for n,p in module.named_parameters() if p.requires_grad}
    if not exceptions <= names:
        raise ValueError("No-decay inventory contains absent/frozen parameters")
    groups = []
    evidence = []
    for decay in (0.,.01):
        selected = sorted(n for n in names if (n in exceptions) == (decay == 0.))
        if selected:
            parameters = dict(module.named_parameters())
            groups.append(dict(params=[parameters[n] for n in selected],weight_decay=decay))
            evidence.append(dict(names=selected,weight_decay=decay))
    if sum(len(g["params"]) for g in groups) != len(names):
        raise ValueError("Optimizer group coverage differs")
    return groups,evidence
