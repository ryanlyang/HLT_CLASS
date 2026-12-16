"""Versioned full Run 2 recipe and immutable artifact helpers."""
from __future__ import annotations

import json
from pathlib import Path

from ..data.cache_contracts import (
    atomic_publish_bytes, canonical_json_bytes, canonical_sha256, load_json,
    sha256_file, validate_content_hash, with_content_hash, write_immutable_json,
)
from ..run2_inputs import contracts as inputs, membership
from ..run3_pilot.contracts import ref, verified, save_arrays, save_state, load_state
from ..run3_pilot import contracts as donor

PREFIX = "RUN2_EXTRA_FEATURES_CAMPAIGN_"
MEMBERSHIP = "1ccf434338c32af9202699361b84f4a72cdea4c7a859f3765c06198ebad6de19"
STAGES = donor.STAGES
TEACHERS = donor.TEACHERS
VIEWS = dict(M0HLT="hlt",OFFLINE="offline",CONCAT="concat",DE050="de050",DE000="hlt")
LAYOUTS = dict(hlt=((19,90),(7,60)),offline=((30,90),(7,60),(11,10)),
               concat=((19,180),(7,120)),de050=((19,90),(7,60)))
NAMES = membership.audit.NAMES
SAMPLER = "PCG64_equal_class_replacement_global_shuffle_per_epoch"
SAMPLING = "RUN2_SIXCLASS_EQUAL_CLASS_SAMPLING/v1"
QUOTAS = dict(train=[3812212,137844,138062,137822,138142,143444],
              validation=[845744,30581,30629,30576,30647,31823])


def recipe(mode):
    if mode not in ("mini","full"):
        raise ValueError("Expected mini or full campaign")
    r = json.loads(canonical_json_bytes(donor.recipe("pilot")))
    r.update(mode=mode,epochs=2 if mode=="mini" else 20,decay_end_epoch=20,
             quotas=QUOTAS if mode=="full" else dict(train=[1024]*6,validation=[128]*6),
             views=VIEWS,teachers={k:list(v) for k,v in TEACHERS.items()},
             sampler=SAMPLER,sampling_contract=SAMPLING,sampling_replacement=True,
             draws_per_epoch=12288 if mode=="mini" else 4507392,
             loss_class_weights=None,pt_sampling=None,cache_precision="float32_valid_particles",
             chunk_epochs=5,
             native_inputs=inputs.contract()["content_hash"],membership=MEMBERSHIP)
    # Callers cannot mutate the closed registry through returned nested objects.
    return json.loads(canonical_json_bytes(r))


def record(kind, parents=None, **fields):
    return with_content_hash(dict(contract=PREFIX+kind+"/v1",schema_version=1,
                                  parents={} if parents is None else parents,**fields))


def read(path, kind, parents=None):
    p = Path(path)
    if p.is_symlink():
        raise ValueError("Linked campaign metadata")
    obj = load_json(p)
    validate_content_hash(obj,expected_contract=PREFIX+kind+"/v1")
    if parents is not None and obj["parents"]!=parents:
        raise ValueError("Campaign parent binding differs")
    return obj


def publish(path, kind, parents, **fields):
    obj = record(kind,parents,**fields)
    write_immutable_json(path,obj)
    return obj
