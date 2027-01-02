"""Bounded frozen-role C/A preparation and shared normalized tree arrays."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import multiprocessing
import os
from pathlib import Path
import tempfile
from time import monotonic
from types import SimpleNamespace

import awkward as ak
import numpy as np
import uproot

from ..data.cache_contracts import load_npz_arrays
from ..run2_campaign import data as old, contracts as base
from ..run2_inputs import membership
from ..run3_hydra import graphs
from . import contracts as c

BLOCK = 8192
BRANCHES = ('hlt_part_px','hlt_part_py','hlt_part_pz','hlt_part_energy','hlt_part_charge',
            'jet_label','hlt_matched')


def host_peak():
    try:
        import resource
    except ImportError:
        return 0  # Windows local mechanics do not qualify Oscar resources.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def leaves(a):
    """Same HLT p4/caps as M0HLT; no Offline fields enter this function."""
    if any('hlt_part_'+k not in a for k in ('px','py','pz','energy','charge')):
        raise ValueError('HLT tree requires HLT p4 and charge')
    groups = []
    n = len(a['hlt_part_charge'])
    columns = [ak.to_list(a['hlt_part_'+k]) for k in ('px','py','pz','energy','charge')]
    for charged, cap in ((True,90),(False,60)):
        vectors = np.zeros((n,4,cap),np.float32)
        mask = np.zeros((n,1,cap),bool)
        for i in range(n):
            if len({len(x[i]) for x in columns}) != 1:
                raise ValueError('PF field lengths differ')
            v = np.column_stack([x[i] for x in columns[:4]]).astype(np.float32)
            q = np.asarray(columns[4][i])
            if (not np.isfinite(v).all() or not np.isfinite(q).all()
                    or np.any(q != np.rint(q)) or np.any(v[:,3] <= 0)
                    or np.any(np.hypot(v[:,0],v[:,1]) <= 0)):
                raise ValueError('Invalid ordinary PF four-vectors/charge')
            v = v[(q != 0) if charged else (q == 0)]
            ix = np.argsort(-np.hypot(v[:,0],v[:,1]),kind='stable')[:cap]
            vectors[i,:,:len(ix)] = v[ix].T
            mask[i,0,:len(ix)] = True
        groups.append(SimpleNamespace(vectors=vectors, mask=mask))
    return groups


def moments(x):
    x = np.asarray(x,dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Invalid moment observations')
    if not len(x):
        return dict(count=0,mean=np.zeros(x.shape[1]).tolist(),m2=np.zeros(x.shape[1]).tolist())
    mean = x.mean(0)
    return dict(count=len(x),mean=mean.tolist(),m2=np.square(x-mean).sum(0).tolist())


def merge(parts, width):
    n = 0; mean = np.zeros(width,np.float64); m2 = mean.copy()
    for p in parts:
        k = p['count']; b = np.asarray(p['mean']); v = np.asarray(p['m2'])
        if type(k) is not int or k < 0 or b.shape != (width,) or v.shape != (width,) or not np.isfinite([b,v]).all() or np.any(v<0):
            raise ValueError('Invalid canonical moments')
        if k:
            delta = b-mean; total = n+k
            m2 += v+np.square(delta)*(n*k/total)
            mean += delta*(k/total); n = total
    return dict(count=n,mean=mean.tolist(),scale=np.sqrt(m2/n).clip(.001).tolist() if n else [1.]*width)


def standardize(x, stats):
    return ((x.astype(np.float64)-stats['mean'])/stats['scale']).astype(np.float32)


@contextmanager
def mapped_output(path, shape, dtype):
    """Atomic publish of a large NPY without a second resident copy."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent);os.close(fd)
    value=None
    try:
        value=np.lib.format.open_memmap(tmp,mode='w+',dtype=dtype,shape=shape)
        yield value
        value.flush();value._mmap.close();value=None
        with open(tmp,'r+b') as f:
            os.fsync(f.fileno())
        try:
            os.link(tmp,path)
        except FileExistsError:
            if path.is_symlink() or c.sha256_file(tmp)!=c.sha256_file(path):
                raise ValueError('Conflicting array publication: '+str(path))
    finally:
        if value is not None:
            value._mmap.close()
        os.unlink(tmp)


def selection(spec, parent):
    m=old.foundation(parent['foundation'])
    return m,old.selection(parent['foundation'],m,spec['recipe'])


def raw_verified(parent, ref):
    path=membership.checked_path(parent['raw'],ref['path'])
    if path.stat().st_size != ref['bytes'] or c.sha256_file(path)!=ref['sha256']:
        raise ValueError('Raw ROOT checksum differs')
    return path


def _shard(task):
    spec,parent,population,ref,start,stop,chosen = task
    key=ref['sha256']+f'_{start:09d}'
    folder=Path(spec['cache'])/'tree_shards'/key
    parents=dict(spec=spec['content_hash'],source=ref['sha256'])
    members=old.membership_arrays(parent['foundation'],ref)
    for role,ix in chosen.items():
        if role not in ('train','validation'):
            raise PermissionError('Final-test particles are sealed')
        if (ix.dtype.kind not in 'iu' or ix.ndim!=1 or np.any(np.diff(ix)<=0)
                or np.any(ix<start) or np.any(ix>=stop)):
            raise ValueError('Invalid selected tree entries')
        if np.any(members['roles'][ix]!=membership.ROLES.index(role)):
            raise PermissionError('Final-test particles are sealed')
    if (folder/'shard.json').exists():
        row=c.read(folder/'shard.json','TREE_SHARD',parents)
        if row.get('native_hlt_p4_parity_verified') is not True or row['key']!=key or row['start']!=start or row['stop']!=stop or set(row['roles'])!={k for k,v in chosen.items() if len(v)}:
            raise ValueError('Prepared shard request differs')
        for role,r in row['roles'].items():
            a=c.file_set(folder/role,r['files'],mmap=True)
            if not np.array_equal(a['identities'],old.identity_keys(ref['sha256'],chosen[role])) or not np.array_equal(a['labels'],members['labels'][chosen[role]]):
                raise ValueError('Prepared shard identity or label join differs')
        return row
    ids=np.sort(np.concatenate(list(chosen.values())))
    if not len(ids) or len(np.unique(ids))!=len(ids):
        raise ValueError('Empty or overlapping tree shard')
    path=membership.checked_path(parent['raw'],ref['path'])
    packets=[]; entries=[]; begin=monotonic()
    with uproot.open(path,num_workers=1) as f:
        tree=f[ref['tree']]
        if tree.num_entries!=ref['rows']:
            raise ValueError('ROOT row count differs')
        for lo in range(start,stop,1024):
            hi=min(stop,lo+1024); ix=ids[(ids>=lo)&(ids<hi)]
            if not len(ix):
                continue
            keep=np.zeros(hi-lo,bool);keep[ix-lo]=True
            language=uproot.language.python.PythonLanguage(functions={'frozen_membership':lambda _:keep})
            a=tree.arrays(list(BRANCHES),cut='frozen_membership(jet_label)',
                entry_start=lo,entry_stop=hi,language=language,library='ak',how=dict)
            if (len(a['jet_label'])!=len(ix) or not np.array_equal(ak.to_numpy(a['jet_label']),members['jet_label'][ix])
                    or not np.all(ak.to_numpy(a['hlt_matched']))):
                raise ValueError('Selected raw particle rows differ from membership')
            groups=leaves(a)
            from .parity import verify
            verify(parent,population,ref,ix,groups,members['labels'][ix])
            packets.append(graphs.trees(groups));entries.append(ix)
    entries=np.concatenate(entries)
    arrays={k:np.concatenate([a[k] for a in packets]) for k in ('nodes','children','counts')}
    result={}
    for role,ix in chosen.items():
        if not len(ix):
            continue
        select=np.isin(entries,ix,assume_unique=True)
        out={k:v[select] for k,v in arrays.items()}
        out.update(identities=old.identity_keys(ref['sha256'],entries[select]),labels=members['labels'][entries[select]].astype(np.int64))
        stat=moments(out['nodes'][np.arange(149)<out['counts'][:,None]])
        refs={k:old.save_npy(folder/role/(k+'.npy'),v) for k,v in out.items()}
        result[role]=dict(rows=int(select.sum()),files=refs,moments=stat,
            counts=np.bincount(out['labels'],minlength=6).tolist())
    return c.publish(folder/'shard.json','TREE_SHARD',parents,key=key,source=ref['sha256'],
        start=start,stop=stop,roles=result,seconds=monotonic()-begin,host_peak_bytes=host_peak(),native_hlt_p4_parity_verified=True)


def tasks(spec,parent,source,*,benchmark=False):
    m,plan=selection(spec,parent);ref=m['files'][source]
    from ..run2_campaign.oscar import _population
    population=_population(parent)
    chosen=plan[ref['sha256']]
    if benchmark:
        # Dense windows across the full source, not sparse per-class mini probes.
        members=old.membership_arrays(parent['foundation'],ref)
        ordinary=np.sort(np.concatenate(list(chosen.values())))
        peak=int(ordinary[np.argmax(members['hlt_jet_nparticles'][ordinary])])
        # Include a separate window around the highest PF multiplicity.
        starts=sorted(set([0,max(0,ref['rows']//2-512),max(0,ref['rows']-1024),
                          max(0,min(ref['rows']-1024,peak-512))]))
        # Overlap would count the same jet twice in the benchmark.
        intervals=[]
        for s in starts:
            if intervals and s<=intervals[-1][1]:
                intervals[-1]=(intervals[-1][0],max(intervals[-1][1],min(ref['rows'],s+1024)))
            else: intervals.append((s,min(ref['rows'],s+1024)))
    else:
        intervals=[(s,min(ref['rows'],s+BLOCK)) for s in range(0,ref['rows'],BLOCK)]
    return [(spec,parent,population,ref,start,stop,{role:ix[(ix>=start)&(ix<stop)] for role,ix in chosen.items()})
            for start,stop in intervals if any(np.any((ix>=start)&(ix<stop)) for ix in chosen.values())]


def prepare_source(spec,parent,source,job,*,benchmark=False):
    m,_=selection(spec,parent);ref=m['files'][source]
    raw_verified(parent,ref)
    path=Path(spec['cache'])/('benchmark_sources' if benchmark else 'tree_sources')/(str(source)+'.json')
    parents=dict(spec=spec['content_hash'],source=ref['sha256'])
    if path.exists():
        return c.read(path,'TREE_SOURCE',parents)
    work=tasks(spec,parent,source,benchmark=benchmark);start=monotonic()
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        shards=list(pool.map(_shard,work))
    return c.publish(path,'TREE_SOURCE',parents,source=source,job=job,benchmark=benchmark,
        seconds=monotonic()-start,shards=shards,
        raw_interval_rows=sum(stop-start for _,_,_,_,start,stop,_ in work),workers=min(8,len(work)),
        parent_peak_bytes=host_peak(),worker_peak_bytes=max(s['host_peak_bytes'] for s in shards),
        ordinary_rows=sum(r['rows'] for s in shards for r in s['roles'].values()))


def seal(spec,parent,job):
    folder=Path(spec['cache']);path=folder/'trees.json'
    if path.exists():
        return cache(spec)
    m,_=selection(spec,parent)
    sources=[c.read(folder/'tree_sources'/(str(i)+'.json'),'TREE_SOURCE',
                    dict(spec=spec['content_hash'],source=r['sha256'])) for i,r in enumerate(m['files'])]
    shards=[s for source in sources for s in source['shards']]
    if any(s['parents']['spec']!=spec['content_hash'] for s in shards):
        raise ValueError('Foreign prepared tree shard')
    stats=merge([s['roles']['train']['moments'] for s in shards if 'train' in s['roles']],5)
    roles={}
    for role in ('train','validation'):
        rows=[(folder/'tree_shards'/s['key']/role,s['roles'][role]) for s in shards if role in s['roles']]
        n=sum(r['rows'] for _,r in rows)
        if n!=sum(spec['recipe']['quotas'][role]):
            raise ValueError('Incomplete graph population')
        shapes=dict(nodes=((n,149,5),np.float32),children=((n,149,2),np.int16),counts=((n,),np.int64),
                    identities=((n,),np.dtype('S64')),labels=((n,),np.int64))
        files={}
        for key,(shape,dtype) in shapes.items():
            output=folder/'trees'/role/(key+'.npy')
            with mapped_output(output,shape,dtype) as dest:
                offset=0
                for directory,row in rows:
                    a=np.load(c.verified(directory,row['files'][key],key+'.npy'),allow_pickle=False,mmap_mode='r')
                    dest[offset:offset+len(a)]=standardize(a,stats) if key=='nodes' else a
                    offset+=len(a);del a
            files[key]=c.ref(output)
        roles[role]=dict(rows=n,files=files)
    return c.publish(path,'TREE_CACHE',dict(spec=spec['content_hash']),roles=roles,moments=stats,
        sources=[s['content_hash'] for s in sources],job=job,
        source_seconds=sum(s['seconds'] for s in sources))


def cache(spec):
    row=c.read(Path(spec['cache'])/'trees.json','TREE_CACHE',dict(spec=spec['content_hash']))
    for role in ('train','validation'):
        arrays=c.file_set(Path(spec['cache'])/'trees'/role,row['roles'][role]['files'],mmap=True)
        validate_tree(arrays,row['roles'][role]['rows'])
    return row


def validate_tree(a,n):
    shapes=dict(nodes=((n,149,5),np.float32),children=((n,149,2),np.int16),counts=((n,),np.int64),
                identities=((n,),np.dtype('S64')),labels=((n,),np.int64))
    for k,(shape,dtype) in shapes.items():
        if a[k].shape!=shape or a[k].dtype!=dtype:
            raise ValueError('Tree array shape/type differs: '+k)
    if len(np.unique(a['identities']))!=n or np.any((a['counts']<0)|(a['counts']>149)):
        raise ValueError('Invalid graph identities/counts')
    for lo in range(0,n,4096):
        x=a['nodes'][lo:lo+4096];ch=a['children'][lo:lo+4096];ct=a['counts'][lo:lo+4096]
        valid=np.arange(149)[None,:]<ct[:,None]
        if (not np.isfinite(x).all() or np.any(ch < -1) or np.any(ch[~valid]!=-1)
                or np.any(ch>=np.arange(149)[None,:,None])):
            raise ValueError('Invalid tree values/topology')


@dataclass
class Trees:
    role: str
    arrays: dict

    @property
    def ids(self): return self.arrays['identities']
    @property
    def labels(self): return self.arrays['labels']

    def batch(self,ix,device):
        import torch
        return {k:torch.from_numpy(np.array(self.arrays[k][ix],copy=True)).to(device)
                for k in ('nodes','children','counts')}


def load(spec,tree_cache,role):
    if role not in ('train','validation'):
        raise PermissionError('Final test is sealed')
    a=c.file_set(Path(spec['cache'])/'trees'/role,tree_cache['roles'][role]['files'],mmap=True)
    validate_tree(a,tree_cache['roles'][role]['rows'])
    return Trees(role,a)


def hlt(parent,population,role,tree_data):
    """Identical old HLT values; miniature reads only the selected packed rows."""
    if role!=tree_data.role or role not in ('train','validation'):
        raise PermissionError('Unexpected HLT role')
    full=len(tree_data.ids)==sum(parent['recipe']['quotas'][role])
    if full:
        result=old.load(parent,population,'DE000',role)
    else:
        parts=[];identities=[];labels=[]
        for shard in population['shards']:
            for row in shard['roles']:
                if row['role']!=role: continue
                root=Path(parent['cache'])/'shards'/shard['name']/role
                common=load_npz_arrays(c.verified(root,row['common'],'rows.npz'))
                ix=np.flatnonzero(np.isin(common['identities'],tree_data.ids))
                if not len(ix): continue
                arrays={}
                for i,_ in enumerate(base.LAYOUTS['hlt']):
                    off=np.load(c.verified(root/'hlt',row['views']['hlt']['offsets'+str(i)],'offsets'+str(i)+'.npy'),allow_pickle=False)
                    v=np.load(c.verified(root/'hlt',row['views']['hlt']['values'+str(i)],'values'+str(i)+'.npy'),allow_pickle=False,mmap_mode='r')
                    lengths=off[ix+1]-off[ix]
                    arrays['offsets'+str(i)]=np.r_[0,np.cumsum(lengths)].astype(np.int64)
                    arrays['values'+str(i)]=np.concatenate([v[off[j]:off[j+1]] for j in ix])
                    del v
                parts.append(arrays);identities.append(common['identities'][ix]);labels.append(common['labels'][ix])
        arrays=old.join_packed(parts,'hlt')
        for i,(width,_) in enumerate(base.LAYOUTS['hlt']):
            arrays['values'+str(i)]=np.concatenate((arrays['values'+str(i)],np.zeros((1,width+4),np.float32)))
        result=old.Population(role,'hlt',np.concatenate(identities),np.concatenate(labels),arrays)
    if not np.array_equal(result.ids,tree_data.ids) or not np.array_equal(result.labels,tree_data.labels):
        raise ValueError('Original HLT/tree canonical row join differs')
    return result


def bank_indices(ids,keys):
    if len(np.unique(ids))!=len(ids):
        raise ValueError('Duplicate bank identities')
    order=np.argsort(ids);pos=np.searchsorted(ids[order],keys)
    if np.any(pos>=len(ids)) or not np.array_equal(ids[order[pos]],keys):
        raise ValueError('Missing bank identities')
    return order[pos]
