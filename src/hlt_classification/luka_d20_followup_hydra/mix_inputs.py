"""Exact original TRAIN BN identities plus complete original validation; HLT only."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
from hlt_classification.data.cache_contracts import load_json,load_npz_arrays,write_immutable_json
from hlt_classification.luka_d20_replay_hydra import readouts as original_readouts
from . import contracts as c,setup,parents,population,inputs


def selection(spec,seed,arrays):
    source=parents.load_sources(spec,seed)
    train=SimpleNamespace(role='train',labels=arrays['train_labels'],identities=arrays['train_identities'])
    original=original_readouts.membership(train,arrays['train_pt'],c.POPULATION_HASH)
    for row in source['models'].values():
        report=load_json(setup.checked_ref(row['report'],Path(c.REPLAY_PARENT)/'fits'/row['task']))
        if any(record['bn_membership']!=original['content_hash'] for record in report['history']):
            raise ValueError('Original BN calibration membership differs')
    draw=np.asarray(original['indices'],np.int64);unique=np.unique(draw)
    local=np.searchsorted(unique,draw)
    value=c.artifact('MIX_SELECTION',parents=dict(spec=spec['content_hash'],sources=source['content_hash']),
        seed=seed,original_membership=original,unique_train_rows=unique.tolist(),local_calibration_rows=local.tolist(),
        validation_rows=c.COUNTS['validation'],role='train_calibration_and_development_validation',
        offline_particle_targets=False)
    path=Path(spec['root'])/'mix_sources'/f'selection_{seed}.json'
    if path.exists():
        existing=load_json(path);c.validate(existing,'MIX_SELECTION',value['parents'])
        if existing!=value:raise ValueError('Existing mixing selection differs')
    else:write_immutable_json(path,value)
    return value


def load_selection(spec,seed):
    value=load_json(Path(spec['root'])/'mix_sources'/f'selection_{seed}.json')
    source=parents.load_sources(spec,seed)
    c.validate(value,'MIX_SELECTION',dict(spec=spec['content_hash'],sources=source['content_hash']))
    if (value['seed']!=seed or value['validation_rows']!=c.COUNTS['validation']
            or value['offline_particle_targets'] is not False):raise PermissionError('Mixing input roles differ')
    original=value['original_membership']
    original_readouts.c.validate(original,'BN_MEMBERSHIP',dict(population=c.POPULATION_HASH))
    draw=np.asarray(original['indices'],np.int64);unique=np.unique(draw)
    if (len(draw)!=c.BN_ROWS or draw.min()<0 or draw.max()>=c.COUNTS['train']
            or original['role']!='train' or original['global_batch']!=128 or original['dropout'] is not False
            or value['unique_train_rows']!=unique.tolist()
            or value['local_calibration_rows']!=np.searchsorted(unique,draw).tolist()):
        raise ValueError('Mixing calibration selection/map differs')
    for row in source['models'].values():
        report=load_json(setup.checked_ref(row['report'],Path(c.REPLAY_PARENT)/'fits'/row['task']))
        if any(record['bn_membership']!=original['content_hash'] for record in report['history']):
            raise ValueError('Calibration differs from original replay membership')
    return value


def prepare(spec,seed,node,*,workers=4):
    selection=load_selection(spec,seed)
    full,parent,arrays=population.load(spec['dataset'],Path(spec['root'])/'population')
    if full!=spec['population']:raise ValueError('Mixing source population differs')
    chosen=dict(train=np.asarray(selection['unique_train_rows'],np.int64),
                validation=np.arange(c.COUNTS['validation'],dtype=np.int64))
    selected=dict(arrays)
    for role in c.COUNTS:
        for key in ('parent_indices','identities','labels','pt'):
            selected[role+'_'+key]=arrays[role+'_'+key][chosen[role]]
    particles={role:dict(hlt=0,offline=0) for role in c.COUNTS}
    for _,_,a,codes,keep in population.selections(parent,selected):
        for code,role in enumerate(c.COUNTS):
            ix=np.flatnonzero(keep&(codes==code))
            particles[role]['hlt']+=int(a['hlt_jet_nparticles'][ix].sum())
            particles[role]['offline']+=int(a['jet_nparticles'][ix].sum())
    subset=c.artifact('MIX_INPUT_POPULATION',parents=dict(spec=spec['content_hash'],population=c.POPULATION_HASH),
        counts={role:len(chosen[role]) for role in c.COUNTS},particles=particles,
        selection=selection['content_hash'],coordinate='D000',offline_particle_targets=False)
    return inputs.prepare_node(spec,node,'D000',targets=False,workers=workers,
                               loaded=(subset,parent,selected),subset_population=subset)


def calibration(spec,seed,train):
    value=load_selection(spec,seed);original=value['original_membership']
    ix=np.asarray(value['local_calibration_rows'],np.int64)
    if (len(ix)!=c.BN_ROWS or len(train)!=len(value['unique_train_rows'])
            or [bytes(train.identities[i]).hex() for i in ix]!=original['identities']):
        raise ValueError('Mixing calibration identities/order differ')
    return c.artifact('MIX_BN_MEMBERSHIP',parents=dict(spec=spec['content_hash'],selection=value['content_hash']),
        role='train',indices=ix.tolist(),identities=original['identities'],global_batch=128,dropout=False,
        original_membership=original['content_hash'])
