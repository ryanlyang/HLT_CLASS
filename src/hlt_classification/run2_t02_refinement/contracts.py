"""Closed new registry; the original T02 registry remains unchanged."""
import math
from pathlib import Path

from ..data.cache_contracts import (load_json, with_content_hash, validate_content_hash as _validate_content_hash,
    write_immutable_json, sha256_file, canonical_sha256)
from ..run2_t02 import contracts as old

PREFIX='RUN2_T02_REFINEMENT_'
VERSION=2
WEIGHTS=(30,40,75,100,125,150,200)
FITS=tuple('W'+str(w) for w in WEIGHTS)
ref,verified=old.ref,old.verified
save_arrays,save_state,load_state=old.save_arrays,old.save_state,old.load_state


def recipe(mode):
    if mode not in ('mini','full'):raise ValueError('Expected mini or full refinement')
    result=old.recipe(mode)
    if mode=='mini':result['epochs']=3
    return result


def policy():
    return dict(weights=list(WEIGHTS),original_policy=old.policy(),bank='original_full_TRAIN_frozen_RAW_E128',
        initialization='fresh_original_seed_and_projection',ramp_epochs=3,
        base_objectives='unchanged',readouts=['raw','ema'],selection='max_auc_min_ce_earliest_epoch',
        exploratory_validation_refinement=True,final_test_accessed=False)


def validate_content_hash(obj,*,expected_contract):
    return _validate_content_hash(obj,expected_contract=expected_contract,expected_schema_version=VERSION)


def peak(task):
    if task not in FITS:raise ValueError('Unknown refinement weight')
    return int(task[1:])


def coefficient(peak_weight,update,steps):
    if not (type(peak_weight) in (int,float) and math.isfinite(peak_weight) and peak_weight>0
            and type(update) is int and update>0 and type(steps) is int and steps>0):
        raise ValueError('Invalid graph weight/update clock')
    return peak_weight*min(1.,update/(3*steps))


def steps(r):return math.ceil(r['draws_per_epoch']/r['batch'])


def record(kind,parents=None,**fields):
    return with_content_hash(dict(contract=PREFIX+kind+f'/v{VERSION}',schema_version=VERSION,
        parents={} if parents is None else parents,**fields))


def read(path,kind,parents=None):
    path=Path(path)
    if path.is_symlink():raise ValueError('Linked refinement metadata')
    obj=load_json(path);validate_content_hash(obj,expected_contract=PREFIX+kind+f'/v{VERSION}')
    if parents is not None and obj['parents']!=parents:raise ValueError('Refinement parent binding differs')
    return obj


def publish(path,kind,parents=None,**fields):
    obj=record(kind,parents,**fields);write_immutable_json(Path(path),obj);return obj
