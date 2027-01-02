"""Verify raw HLT graph leaves against authenticated native M0HLT tokens."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from ..data.cache_contracts import canonical_json_bytes,load_npz_arrays
from ..run2_campaign import contracts as base, data as packed


@lru_cache(maxsize=4)
def block(directory,common_ref,view_refs):
    root=Path(directory);common=json.loads(common_ref);refs=json.loads(view_refs)
    rows=load_npz_arrays(base.verified(root,common,'rows.npz'))
    arrays={k:np.load(base.verified(root/'hlt',ref,k+'.npy'),allow_pickle=False,mmap_mode='r')
        for k,ref in refs.items()}
    return rows,arrays


def verify(parent,population,source,entries,groups,labels):
    entries=np.asarray(entries)
    candidates=[s for s in population['shards'] if s['source']==source['sha256']
        and s['start']<=int(entries[-1]) and s['stop']>int(entries[0])]
    if not candidates:raise ValueError('HLT parity packed source interval missing')
    covered=np.zeros(len(entries),bool)
    for shard in candidates:
        for row in shard['roles']:
            if row['role'] not in ('train','validation'):raise PermissionError('Final test cannot enter graph parity')
            root=Path(parent['cache'])/'shards'/shard['name']/row['role']
            common,arrays=block(str(root),canonical_json_bytes(row['common']),canonical_json_bytes(row['views']['hlt']))
            raw=common['source_entry'];order=np.argsort(raw);pos=np.searchsorted(raw[order],entries)
            valid=pos<len(raw);where=np.flatnonzero(valid)
            valid[where]=raw[order[pos[where]]]==entries[where]
            ii=np.flatnonzero(valid);jj=order[pos[ii]]
            if np.any(covered[ii]) or not np.array_equal(common['identities'][jj],packed.identity_keys(source['sha256'],entries[ii])):
                raise ValueError('Native HLT identity join differs')
            if not np.array_equal(common['labels'][jj],np.asarray(labels)[ii]):raise ValueError('Native HLT label join differs')
            for group,(width,cap) in enumerate(base.LAYOUTS['hlt']):
                off=arrays['offsets'+str(group)];values=arrays['values'+str(group)]
                if off.dtype!=np.int64 or values.dtype!=np.float32 or values.shape[1]!=width+4:
                    raise ValueError('Invalid native HLT packed type')
                for i,j in zip(ii,jj):
                    expected=np.ascontiguousarray(values[off[j]:off[j+1],width:])
                    actual=np.ascontiguousarray(groups[group].vectors[i].T[groups[group].mask[i,0]])
                    if len(expected)>cap or expected.shape!=actual.shape or not np.array_equal(expected.view(np.uint32),actual.view(np.uint32)):
                        raise ValueError('HLT graph leaves differ from native M0HLT p4')
            covered[ii]=True
    if not covered.all():raise ValueError('Native M0HLT packed rows missing')
