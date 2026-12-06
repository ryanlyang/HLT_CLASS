"""Small real-input acceptance set; complete scientific membership stays frozen."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from hlt_classification.data.cache_contracts import load_json,sha256_file,atomic_publish_bytes,deterministic_npz_bytes,write_immutable_json,load_npz_arrays
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_fullsim.preflight_cache import _block
from hlt_classification.jetclass2_delphes.cache import RamCache,RamBlock
from hlt_classification.luka_sixclass_balanced_oscar.sampling import BalancedSampler
from . import contracts as c,inputs,population,setup


def selected_arguments(spec,loaded,selected):
    p,parent,arrays=loaded;cursors=dict(train=0,validation=0)
    for index,record,a,codes,keep in population.selections(parent,arrays):
        selections=[]
        for code,role in enumerate(('train','validation')):
            entries=np.flatnonzero(keep&(codes==code));start=cursors[role];end=start+len(entries)
            lo,hi=np.searchsorted(selected[role],[start,end]);chosen=entries[selected[role][lo:hi]-start]
            cursors[role]=end
            for entry in chosen:
                if codes[entry]!=code:raise PermissionError('Unauthorized acceptance particle row')
                selections.append((int(entry),code))
        if selections and sha256_file(Path(spec['dataset'])/record['path'])!=record['sha256']:raise ValueError('Acceptance source changed')
        for entry,code in sorted(selections,key=lambda x:(x[1],x[0])):
            yield (spec['dataset'],record,index,entry,entry+1,code,np.ones(1,bool),'D000',code==0,parent[0]['content_hash'],
                dict(hlt=a['hlt_jet_nparticles'][entry:entry+1],offline=a['jet_nparticles'][entry:entry+1]))
    if cursors!=c.COUNTS:raise ValueError('Scientific subset coverage differs')


def selection(loaded):
    p,parent,a=loaded;sampler=BalancedSampler(a['train_labels'],a['train_pt'],seed=2026120403)
    chosen=list(sampler.draw(1,draws=2048));bins=np.searchsorted(np.arange(600,2700,100),a['train_pt'],side='right')-1
    codes=a['train_labels']*20+bins
    chosen += [int(j) for i in range(120) for j in np.flatnonzero(codes==i)[:2]]
    # Complete TRAIN support is derived from scalar counts, never validation caps.
    cursor=0;validation_cursor=0;largest_validation=(-1,-1);largest={name:(-1,-1) for name in ('hlt','offline')}
    for _,_,member,roles,keep in population.selections(parent,a):
        entries=np.flatnonzero(keep&(roles==0))
        for name,field in [('hlt','hlt_jet_nparticles'),('offline','jet_nparticles')]:
            values=member[field][entries]
            if len(values):
                i=int(values.argmax())
                if values[i]>largest[name][0]:largest[name]=(int(values[i]),cursor+i)
        cursor+=len(entries)
        vi=np.flatnonzero(keep&(roles==1));counts=member['hlt_jet_nparticles'][vi]
        if len(counts):
            j=int(counts.argmax())
            if counts[j]>largest_validation[0]:largest_validation=(int(counts[j]),validation_cursor+j)
        validation_cursor+=len(vi)
    if cursor!=c.COUNTS['train']:raise ValueError('Largest-support TRAIN join differs')
    chosen += [i for _,i in largest.values()]
    validation=list(range(min(256,c.COUNTS['validation'])))
    validation += [int(np.flatnonzero(a['validation_labels']==i)[0]) for i in range(6)]
    if validation_cursor!=c.COUNTS['validation'] or largest_validation[1]<0:raise ValueError('Validation support join differs')
    validation.append(largest_validation[1])
    return dict(train=np.unique(chosen),validation=np.unique(validation))


def prepare(spec,loaded):
    chosen=selection(loaded);arrays=loaded[2];items={r:[] for r in c.COUNTS};truth=[];cursors=dict.fromkeys(c.COUNTS,0)
    for arg,(rows,targets) in inputs.decoded(selected_arguments(spec,loaded,chosen),workers=4):
        role=('train','validation')[arg[5]];index=int(chosen[role][cursors[role]])
        if len(rows)!=1 or (role=='validation' and targets):raise PermissionError('Acceptance row/target role differs')
        rid,value=rows[0]
        if rid!=bytes(arrays[role+'_identities'][index]).hex():raise ValueError('Acceptance canonical identity differs')
        items[role].append((SimpleNamespace(identity=rid,label=int(arrays[role+'_labels'][index])),value));cursors[role]+=1
        truth.extend(targets)
    numeric={}
    for role in c.COUNTS:
        if cursors[role]!=len(chosen[role]):raise ValueError('Acceptance decoding incomplete')
        block=_block(-1,items[role])
        numeric.update({role+'_'+k:getattr(block,k) for k in ('offsets','features','vectors','identities','labels')})
        numeric[role+'_pt']=arrays[role+'_pt'][chosen[role]];numeric[role+'_canonical_rows']=chosen[role]
    norm=spec['normalization'];mean,scale=np.asarray(norm['mean']),np.asarray(norm['scale'])
    numeric.update(target_offsets=np.r_[0,np.cumsum([len(x) for x,_,_,_ in truth])],
        target_values=np.concatenate([((x-mean)/scale).astype(np.float32) for x,_,_,_ in truth]),
        target_bits=np.concatenate([np.packbits(v[:,14:18],axis=-1,bitorder='little')[:,0] for _,v,_,_ in truth]),
        target_frame=np.asarray([f for _,_,f,_ in truth]),target_aggregate=np.asarray([a for _,_,_,a in truth]))
    for seed in c.SEEDS:
        bank=setup.bank(spec,seed,arrays['train_identities'],arrays['train_labels']);numeric['embedding_'+str(seed)]=np.asarray(bank.targets[chosen['train']])
    path=Path(spec['root'])/'probe/arrays.npz';atomic_publish_bytes(path,deterministic_npz_bytes(numeric))
    result=c.artifact('PROBE_INPUTS',parents=dict(spec=spec['content_hash'],population=c.POPULATION_HASH),
        file=file_ref(path),counts=cursors,normalization=norm,technical_only=True,validation_targets=False)
    write_immutable_json(Path(spec['root'])/'probe/manifest.json',result);return result


def load(spec):
    record=load_json(Path(spec['root'])/'probe/manifest.json');c.validate(record,'PROBE_INPUTS',dict(spec=spec['content_hash'],population=c.POPULATION_HASH))
    if record['technical_only'] is not True or record['validation_targets'] is not False:raise PermissionError('Acceptance capabilities differ')
    a=load_npz_arrays(setup.checked_ref(record['file'],spec['root']));caches={}
    for role in c.COUNTS:
        b=RamBlock(-1,**{k:a[role+'_'+k] for k in ('offsets','features','vectors','identities','labels')})
        caches[role]=RamCache([b],role=role,foundation_sha256=c.POPULATION_HASH,coordinate_name='D000')
        if len(caches[role])!=record['counts'][role]:raise ValueError('Acceptance shape differs')
    truth=inputs.Targets(a,record['normalization'],caches['train'])
    for value in a.values():
        if value.dtype.kind=='f' and not np.isfinite(value).all():raise ValueError('Invalid acceptance payload')
    return caches,truth,{seed:a['embedding_'+str(seed)] for seed in c.SEEDS},a['train_pt'],a['validation_pt']
