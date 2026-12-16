"""Authenticated, role-specific, in-RAM training materialization. No persistent dense caches."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..run3_pilot import population as pilot, data, views as native
from ..scouting import schema, labels
from . import views, targets, sets, stage
from .contracts import array_hash, require
from .registry import LOCAL, SUMMARY


@dataclass
class Index:
    role: str
    ids: np.ndarray
    labels: np.ndarray

    def proof(self):
        require(self.role in ('train','validation') and self.labels.dtype == np.int64
                and self.ids.dtype == 'S64' and self.labels.shape == self.ids.shape
                and self.ids.ndim == 1 and len(np.unique(self.ids)) == len(self.ids), 'Invalid identities')
        return dict(role=self.role, rows=len(self.ids), counts=np.bincount(self.labels,minlength=6).tolist(),
                    ids=array_hash('identities',self.ids), labels=array_hash('labels',self.labels))


@dataclass
class HostStore(Index):
    arrays: dict
    targets: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    def signature(self):
        return dict(index=self.proof(), inputs={k:array_hash(k,x) for k,x in self.arrays.items()},
                    targets={k:array_hash(k,x) for k,x in self.targets.items()}, statistics=self.stats)

    def batch(self, ix, device):
        import torch
        require(ix.ndim==1 and ix.dtype==np.int64 and 0 <= ix.min() and ix.max()<len(self.ids),
                'Batch indices out of range')
        require(self.role == 'train' or self.role=='validation' and not self.targets,
                'Forbidden evaluation target')
        def pick(values):
            return {k:torch.from_numpy(v[ix]).to(device) for k,v in values.items()
                    if not k.startswith('audit_')}
        values = pick(self.arrays)
        groups = []
        while f'x{len(groups)}' in values:
            i = str(len(groups))
            groups.append(tuple(values.pop(k+i) for k in ('x','p','m','slot')))
        return dict(groups=groups, side=values, target=pick(self.targets))


def metadata(bundle, row, tree, ix):
    require(row['role'] in ('train','validation') and tree == schema.TREE_NAME,'Unexpected role or tree')
    with np.load(bundle/row['path'], allow_pickle=False) as z:
        y,entries = z['class_id'],z['source_entry']
        info = {k:z[k] for k in schema.BASELINE_BRANCHES+schema.LABEL_BRANCHES}
    require(y.dtype == np.int8 and y.shape == (row['rows'],) and entries.shape == y.shape
            and entries.dtype == np.int64 and (entries>=0).all() and (np.diff(entries)>0).all()
            and np.bincount(y,minlength=6).tolist() == row['counts'] and labels.baseline_mask(info).all()
            and np.array_equal(labels.multiclass_labels(info),np.asarray(data.IDS)[y]),'Source rows differ')
    prefix = (row['source']+'\0'+tree+'\0').encode()
    ids = np.array([sha256(prefix+str(j).encode()).hexdigest() for j in entries[ix]],'S64')
    return ids,y[ix].astype(np.int64)


@dataclass
class Population:
    bundle: Path
    plans: dict
    indices: dict
    fingerprints: dict


def register(bundle, cfg):
    path = Path(bundle)
    manifest = stage.inventory(path)
    plans = dict(train=[],validation=[])
    files = set()
    for row,ix in pilot._plan(path, manifest,cfg):
        require(row['source'] not in files, 'Duplicate source allocation')
        files.add(row['source'])
        plans[row['role']].append((row,ix))
    indices, fingerprints = {}, {}
    for role, rows in plans.items():
        pairs = [metadata(path,row,manifest['tree'],ix) for row,ix in rows]
        index = Index(role, *(np.concatenate(x) for x in zip(*pairs)))
        proof = index.proof()
        require(proof['counts'] == cfg['quotas'][role], 'Wrong class mixture')
        fingerprints[role] = proof
        indices[role] = index
    require(not np.intersect1d(*(v.ids for v in indices.values()),assume_unique=True).size,'Role overlap')
    return Population(path,plans,indices,fingerprints)


def columns(path, need_scout=True, need_offline=True, need_sv=True):
    counts = dict(schema.COLLECTION_COUNT_BRANCHES,cpfcandlt='n_cpfcands')
    include = set()
    if need_scout:
        include.add('scoutpfcand')
    if need_offline:
        include.update(('cpfcandlt','npfcand'))
    if need_sv:
        include.add('sv')
    names = {counts[k] for k in include}
    if need_offline:
        names.add('n_lts')
    with np.load(path,allow_pickle=False) as z:
        result = {}
        for key in names:
            n = z[key]
            require(n.ndim == 1 and n.dtype.kind in 'iu' and (n>=0).all() and (n<=2**30-1).all(),
                    'Invalid particle multiplicity')
            result[key] = n.astype(np.int64)
        for k in z.files:
            prefix = k.partition('_')[0]
            if prefix in include:
                n = result[counts[prefix]]
                if prefix == 'cpfcandlt':
                    n = n+result['n_lts']
                result[k] = z[k]
                require(result[k].shape == (n.sum(),) and np.isfinite(result[k]).all(),
                        'Invalid flattened field '+k)
    return result


def construct(view,a,ids,physical=None):
    groups,side = views.build(view,a,ids)
    aux = {}
    if physical in LOCAL:
        aux = targets.spatial(a,groups,physical)
    elif physical in SUMMARY:
        aux = targets.summaries(a,physical)
    elif physical in sets.SETS:
        aux = sets.build(a,groups,physical)
    else:
        require(physical is None,'Unknown target')
    if view=='t02':
        from .graphs import trees
        return trees(groups),aux
    if view in ('scouting','scout_sv','scout_sv_match'):
        slots = views.scouting_slots(a)
    elif view in ('common','joint','frozen','multi','context'):
        slots = [views.slots(views.order(a,True),90)]
    elif view in ('offline','q07','t06'):
        slots = [views.slots(views.order(a),90)]
    else:
        slots = []
    for j,g in enumerate(groups):
        slot = slots[j] if j<len(slots) else np.where(g.mask[:,0],np.arange(g.mask.shape[2]),-1)
        require(np.array_equal(slot>=0,g.mask[:,0]), 'Invalid slot map')
        for key,value in zip(('x','p','m','slot'),(g.features,g.vectors,g.mask,slot)):
            side[key+str(j)] = value
    return side,aux


def _shard(request):
    path,view,ix,ids,physical = request
    offline = view not in ('scouting','scout_sv') or physical is not None
    source = columns(path,view in ('scouting','concat','de050','scout_sv','scout_sv_match'),
                     offline,offline or view=='scout_sv')
    # A spawned loader owns one output shard. Fill it incrementally instead of
    # keeping every chunk alive through a second whole-shard concatenation.
    result = ({},{})
    for i in range(0,len(ix),256):
        batch = slice(i,i+256)
        a = native.unpack(source,ix[batch])
        pair = construct(view,a,ids[batch].astype(str).tolist(),physical)
        require(bool(pair[0]),'Empty shard inputs')
        for dest,chunk in zip(result,pair,strict=True):
            require(not i or dest.keys()==chunk.keys(),'Changed shard fields')
            for name,x in chunk.items():
                if not i:
                    dest[name] = np.empty((len(ix),*x.shape[1:]),dtype=x.dtype)
                buf = dest[name][batch]
                require(buf.shape==x.shape and buf.dtype==x.dtype,'Changed shard layout')
                buf[:] = x
        del a,pair,chunk,x
    return result


def _ordered(requests,workers):
    if workers == 1:
        yield from map(_shard,requests)
        return
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from collections import deque
    from . import host_memory
    # Bound in-flight results. Workers never inherit a CUDA context via fork.
    ctx = multiprocessing.get_context('spawn')
    with (host_memory.loader_options(ctx,workers) as options,
          ProcessPoolExecutor(workers,mp_context=ctx,**options) as pool):
        pending = deque()
        for request in requests:
            pending.append(pool.submit(_shard,request))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def prepare(pop,spec,role,*,moments=None,workers=1,deploy=False):
    require(role in ('train','validation') and (not deploy or role=='validation'), 'Invalid read request')
    idx = pop.indices[role]
    physical = spec.physical if role=='train' else None
    view = 'scouting' if deploy else spec.view
    requests = []
    n = 0
    for row,ix in pop.plans[role]:
        require(row['role']==role,'Role mismatch')
        requests.append((pop.bundle/row['path'],view,ix,idx.ids[n:n+len(ix)],physical))
        n += len(ix)
    require(n == len(idx.ids),'Missing rows')
    store = HostStore(role,idx.ids,idx.labels,{})
    offset = 0
    for request,chunk in zip(requests,_ordered(requests,workers),strict=True):
        size = len(request[2])
        for dest,fields in zip((store.arrays,store.targets),chunk):
            require(not offset or dest.keys()==fields.keys(), 'Changed field layout')
            for k,x in fields.items():
                if not offset:
                    dest[k] = np.empty((n,*x.shape[1:]),x.dtype)
                out = dest[k][offset:offset+size]
                require(out.shape == x.shape and out.dtype == x.dtype and np.isfinite(x).all(), 'Invalid '+k)
                out[:] = x
        offset += size
        del chunk,fields,x
    if physical:
        from . import diagnostics
        norm = sets.normalize if physical in sets.SETS else targets.normalize
        store.stats['target'] = norm(physical,store.targets)
        store.stats['constant_train_reference'] = diagnostics.reference(physical,store.targets,store.stats['target'])
    if view=='t02':
        from .graphs import normalize
        store.stats['tree'] = normalize(store.arrays,role,moments)
    if 'audit_match' in store.arrays:
        audit = store.arrays['audit_match']
        for i,name in enumerate(data.NAMES):
            values = audit[idx.labels==i]
            ok = values[:,:,0]==4
            store.stats[name] = dict(reason_counts=np.bincount(values[:,:,0].astype(int).ravel(),minlength=5).tolist(),
                dr_ratio_quantiles=np.quantile(values[ok][:,1:],[.1,.5,.9],axis=0).tolist() if ok.any() else [])
    for v in (*store.arrays.values(),*store.targets.values()):
        v.flags.writeable = False
    return store
