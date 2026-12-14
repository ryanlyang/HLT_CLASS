"""Frozen six-class pilot recipe and immutable, parent-bound artifacts."""
from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile

import numpy as np

from ..data.cache_contracts import (
    atomic_publish_bytes, load_json, sha256_file, validate_content_hash,
    with_content_hash, write_immutable_json,
)
from .data import NAMES, QUOTAS

PREFIX = "SCOUTING_RUN3_PILOT_"
STAGES = ("M0HLT", "OFFLINE", "CONCAT", "DE050", "DE000")
TEACHERS = {name: () for name in STAGES[:3]}
TEACHERS.update(DE050=("OFFLINE", "CONCAT", "M0HLT"), DE000=("OFFLINE", "CONCAT", "DE050"))
VIEWS = {"M0HLT": "scouting", "OFFLINE": "offline", "CONCAT": "concat",
         "DE050": "de050", "DE000": "scouting"}
MINI = {"train": (3072,) + (1024,) * 5, "validation": (704,) + (64,) * 5}
BATCH = 128
SEED = 12345


def recipe(mode):
    if mode not in ("mini", "pilot"):
        raise ValueError("Unknown pilot mode")
    quotas = MINI if mode == "mini" else QUOTAS
    return dict(mode=mode, classes=list(NAMES), quotas={k: list(v) for k, v in quotas.items()},
                views=VIEWS.copy(), teachers={k: list(v) for k, v in TEACHERS.items()},
                epochs=1 if mode == "mini" else 15, seed=SEED, batch=BATCH,
                optimizer="AdamW", betas=[.9, .999], weight_decay=.01, eps=1e-8,
                peak_lr=3e-4, floor_lr=1.5e-5, warmup_epochs=2, decay_end_epoch=15,
                sampler="PCG64_global_permutation_per_epoch", precision="bf16_train_fp32_loss_eval_export",
                embedding="smooth_l1_beta1_train_zscore_floor_0.001", embedding_weight=10.,
                logit_weight=1., kd_temperature=2., ce_weight=1.,
                contrastive=dict(stage="DE000", teacher="OFFLINE", temperature=.1, weight=.3,
                                 ramp_epochs=3, broad=512, same=256, pool=4096, ranks=[257, 1024],
                                 hard=256, sampling="six_class_disjoint_broad_then_same_then_hard"),
                selection=["max_macro_ovr_auc", "min_cross_entropy", "earliest_epoch"],
                recovery="100*(DE000-M0HLT)/(OFFLINE-M0HLT)_positive_gap", final_test=False)


def record(kind, parents, **values):
    return with_content_hash(dict(contract=PREFIX + kind + "/v1", schema_version=1,
                                  parents=parents, **values))


def publish(path, kind, parents, **values):
    obj = record(kind, parents, **values)
    write_immutable_json(path, obj)
    return obj


def read(path, kind, parents=None):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Unexpected linked metadata")
    obj = load_json(path)
    validate_content_hash(obj, expected_contract=PREFIX + kind + "/v1")
    if parents is not None and obj["parents"] != parents:
        raise ValueError(f"Parent binding differs for {path}")
    return obj


def ref(path):
    return dict(name=path.name, bytes=path.stat().st_size, sha256=sha256_file(path))


def verified(directory, item, name):
    path = Path(directory) / name
    if (path.name != name or path.is_symlink() or not path.is_file()
            or item.get("name") != name or ref(path) != item):
        raise ValueError(f"Missing or corrupt pilot artifact {path}")
    return path


def save_arrays(path, arrays):
    """Stream uncompressed arrays to disk so large shards are never duplicated in RAM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.is_symlink() or sha256_file(tmp) != sha256_file(path):
                raise FileExistsError(f"Conflicting arrays at {path}")
    finally:
        os.unlink(tmp)
    return ref(path)


def save_state(path, state):
    import torch
    data = io.BytesIO()
    torch.save(state, data)
    atomic_publish_bytes(path, data.getvalue())
    return ref(path)


def load_state(folder, item, name):
    import torch
    return torch.load(verified(folder, item, name), map_location="cpu", weights_only=True)
