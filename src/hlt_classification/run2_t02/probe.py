"""Optional real, frozen-TRAIN-only local p4/CA adapter parity evidence."""
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import uproot

from ..run2_campaign import data as old
from ..run2_inputs import inputs, contracts as fields, membership
from ..run3_hydra import graphs
from . import contracts as c, data


def run(metadata_root,raw_root,output):
    manifest=old.foundation(metadata_root);records=[];begin=monotonic()
    for ref in manifest['files']:
        path=Path(raw_root)/ref['path']
        if not path.is_file():continue
        data.raw_verified(dict(raw=str(raw_root)),ref)
        members=old.membership_arrays(metadata_root,ref)
        eligible=np.flatnonzero(members['roles']==membership.ROLES.index('train'))
        selected=np.unique(np.r_[eligible[:16],eligible[np.argmax(members['jet_nparticles'][eligible])]])
        clusters=[]
        with uproot.open(path,num_workers=1) as f:
            tree=f[ref['tree']]
            for lo in sorted(set((selected//1024*1024).tolist())):
                hi=min(lo+1024,ref['rows']);ix=selected[(selected>=lo)&(selected<hi)]
                keep=np.zeros(hi-lo,bool);keep[ix-lo]=True
                a=old.selected_arrays(tree,lo,hi,keep)
                actual=data.leaves(a);reference=[]
                for charged,cap,width in ((True,90,len(fields.FULL)),(False,60,len(fields.NEUTRAL))):
                    rows=inputs._particles(a,'part_',charged,charged,Counter())
                    reference.append(inputs._pack(inputs._sort(rows),width,cap))
                for x,y in zip(actual,reference,strict=True):
                    if not np.array_equal(x.mask,y.mask) or not np.array_equal(x.vectors.transpose(0,2,1)[x.mask[:,0]],y.vectors.transpose(0,2,1)[y.mask[:,0]]):
                        raise ValueError('PF-only adapter disagrees with native Run2 p4 selection')
                x=graphs.trees(actual);y=graphs.trees(reference)
                if any(not np.array_equal(x[k],y[k]) for k in x):raise ValueError('Native p4 C/A parity differs')
                clusters.extend(x['counts'].tolist())
        records.append(dict(source=ref['sha256'],rows=len(selected),maximum_internal_nodes=max(clusters),
            identities_sha256=c.base.canonical_sha256(old.identity_keys(ref['sha256'],selected).astype(str).tolist())))
    if len(records)<2:raise ValueError('Need at least the Higgs and QCD development files')
    return c.publish(Path(output),'LOCAL_PROBE',dict(membership=manifest['content_hash']),sources=records,
        seconds=monotonic()-begin,native_p4_exact=True,ca_exact=True,role='train',
        final_test_accessed=False,production_qualification=False)
