"""Fixed TRAIN-only cap applied to frozen extended roles before particle reads."""
from pathlib import Path
import numpy as np
from hlt_classification.data.cache_contracts import (
    load_json,load_npz_arrays,deterministic_npz_bytes,atomic_publish_bytes,write_immutable_json)
from hlt_classification.cms_proxy_ladder.contracts import file_ref,validate_file_ref
from hlt_classification.luka_sixclass_wide_b256_oscar import population as wide
from . import contracts as c
from .sampling import BalancedSampler

original,extend,ROLES,parent=wide.original,wide.extend,wide.ROLES,wide.parent
masks,selected=wide.masks,wide.selected


def retain_indices(labels,pt):
    """No validation/test arguments. The same canonical TRAIN input gives one subset."""
    sampler=BalancedSampler(labels,pt)
    codes=labels*c.BINS+np.searchsorted(c.EDGES,pt,side='right')-1
    selected=[]
    for cls in range(6):
        for b in range(c.BINS):
            ix=np.flatnonzero(codes==cls*c.BINS+b)
            if len(ix)>c.CAP:
                rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([c.CAP_SEED,cls,b])))
                ix=rng.choice(ix,size=c.CAP,replace=False)
            selected.append(ix)
    result=np.sort(np.concatenate(selected))
    if len(result)!=np.minimum(sampler.counts,c.CAP).sum():raise ValueError('Capped size differs')
    return result,sampler.counts


def cap_roles(members,roles):
    """255 is a transient particle-read exclusion; persisted source roles are untouched."""
    eligible=[masks(a,r)['train'] for a,r in zip(members,roles,strict=True)]
    labels=np.concatenate([a['labels'][m] for a,m in zip(members,eligible,strict=True)])
    pt=np.concatenate([a['jet_pt'][m] for a,m in zip(members,eligible,strict=True)])
    chosen,counts=retain_indices(labels,pt)
    keep=np.zeros(len(labels),bool);keep[chosen]=True
    result=[];cursor=0
    for a,rs,mask in zip(members,roles,eligible,strict=True):
        out=rs.copy();positions=np.flatnonzero(mask);n=len(positions)
        out[positions[~keep[cursor:cursor+n]]]=255
        for role in ('validation','outside_validation'):
            if not np.array_equal(masks(a,rs)[role],masks(a,out)[role]):raise ValueError('Validation membership changed')
        # Includes test, out-of-range TRAIN and unused rows: none may be relabeled.
        if not np.array_equal(out[~mask],rs[~mask]):raise ValueError('Noneligible roles changed')
        result.append(out);cursor+=n
    return result,chosen,counts


def describe(f,members,roles,folder,production):
    capped,indices,original_counts=cap_roles(members,roles)
    counts,outside,particles,maxima,arrays,class_counts=wide.inventory(f,members,capped)
    if production and (counts!=dict(c.COUNTS,unused=c.UNUSED) or outside!=c.OUTSIDE
                       or int(original_counts.sum())!=c.ORIGINAL_ELIGIBLE):
        raise ValueError('Audited capped population differs')
    sampler=BalancedSampler(arrays['train_labels'],arrays['train_pt'])
    if not np.array_equal(sampler.counts,np.minimum(original_counts,c.CAP)):
        raise ValueError('Selected class/bin occupancy differs')
    arrays['retained_train_indices']=indices.astype(np.int64)
    fields=dict(policy=c.population_policy(),counts=counts,outside_counts=outside,
        role_particles=particles,maximum_support=maxima,class_counts=class_counts,
        class_bin_counts=sampler.counts.tolist(),original_class_bin_counts=original_counts.tolist(),
        excluded_train=int(original_counts.sum())-len(indices),production=production,
        role_population=file_ref(Path(folder)/'role_parent/population.json',root=folder))
    return arrays,fields,capped


def build(dataset,folder,*,production=True):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    print('CAP50K: replaying frozen roles and selecting TRAIN subset from scalar metadata.',flush=True)
    parent.build(dataset,folder/'role_parent',production=production)
    p,f,members,roles,_,_=parent.load(dataset,folder/'role_parent',production=production)
    if production and p['content_hash']!=c.ROLE_POPULATION_HASH:raise ValueError('Wrong role parent')
    arrays,fields,_=describe(f,members,roles,folder,production)
    atomic_publish_bytes(folder/'rows.npz',deterministic_npz_bytes(arrays))
    report=c.artifact('POPULATION',parents=dict(foundation=f['content_hash'],role_population=p['content_hash']),
                      rows=file_ref(folder/'rows.npz',root=folder),**fields)
    if production and report['content_hash']!=c.POPULATION_HASH:raise ValueError('Local cap audit differs')
    write_immutable_json(folder/'population.json',report)
    return report


def load(dataset,folder,*,production=True):
    folder=Path(folder)
    p,f,members,roles,_,_=parent.load(dataset,folder/'role_parent',production=production)
    report=load_json(folder/'population.json')
    c.validate(report,'POPULATION',dict(foundation=f['content_hash'],role_population=p['content_hash']))
    if production and (report['content_hash']!=c.POPULATION_HASH or p['content_hash']!=c.ROLE_POPULATION_HASH
                       or report['production'] is not True):raise ValueError('Frozen population identity differs')
    arrays,fields,capped=describe(f,members,roles,folder,production)
    if any(report[k]!=v for k,v in fields.items()):raise ValueError('Capped summary replay differs')
    validate_file_ref(report['role_population'],root=folder)
    saved=load_npz_arrays(validate_file_ref(report['rows'],root=folder))
    if set(saved)!=set(arrays) or any(saved[k].dtype!=v.dtype or not np.array_equal(saved[k],v)
                                    for k,v in arrays.items()):raise ValueError('Capped row replay differs')
    sampler=BalancedSampler(arrays['train_labels'],arrays['train_pt'],expected_counts=report['class_bin_counts'])
    return report,f,members,capped,arrays,sampler
