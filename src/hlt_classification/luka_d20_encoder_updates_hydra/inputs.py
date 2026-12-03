"""Decode only a fixed balanced TRAIN probe; never fit statistics on it."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from hlt_classification.data.cache_contracts import load_json,load_npz_arrays,sha256_file,write_immutable_json,atomic_publish_bytes,deterministic_npz_bytes
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.jetclass2_delphes.cache import RamCache,RamBlock
from hlt_classification.luka_fullsim.preflight_cache import _block
from hlt_classification.luka_d20_full_hydra import contracts as science,population,normalization
from hlt_classification.luka_d20_emb0_hydra import inputs as donor,decode
from hlt_classification.luka_d20_emb0_hydra.setup import checked_ref
from hlt_classification.luka_sixclass_wide_b256_oscar.sampling import BalancedSampler
from . import contracts as c

def selected_arguments(parent,loaded,indices):
    """Single-entry original TRAIN spans; hash only selected physical files."""
    p,(unused,f,members,roles,arrays),canonical=loaded
    wanted=np.asarray(indices,np.int64)
    if wanted.ndim!=1 or not len(wanted) or not np.array_equal(wanted,np.unique(wanted)):
        raise ValueError('Sorted unique canonical TRAIN indices required')
    cursor=0;seen=0
    for index,(record,a,rs) in enumerate(zip(f['files'],members,roles,strict=True)):
        entries=np.flatnonzero(population.donor.masks(a,rs)['train']);end=cursor+len(entries)
        lo,hi=np.searchsorted(wanted,[cursor,end]);selected=wanted[lo:hi]
        if len(selected):
            path=Path(parent['dataset'])/record['path']
            if sha256_file(path)!=record['sha256']:raise ValueError('Selected raw file checksum differs')
            for canonical_index in selected:
                entry=int(entries[canonical_index-cursor])
                if rs[entry]!=0:raise PermissionError('Non-TRAIN particle read')
                identity=population.donor.original.identity(record,entry)
                if bytes(canonical['train_identities'][canonical_index]).hex()!=identity:raise ValueError('TRAIN identity join differs')
                yield (parent['dataset'],record,index,entry,entry+1,0,np.ones(1,bool),'D000',True,p['content_hash'],
                    dict(hlt=a['hlt_jet_nparticles'][entry:entry+1],offline=a['jet_nparticles'][entry:entry+1]))
                seen+=1
        cursor=end
    if seen!=len(wanted) or cursor!=science.COUNTS['train']:raise ValueError('Incomplete probe TRAIN coverage')

def bank(parent,snapshot,indices,arrays):
    task=snapshot['task'];teacher=science.cell(task)['teacher'];root=Path(parent['root'])
    result=load_json(root/'fits'/teacher/'result.json');science.validate(result,'RESULT')
    if result['task']!=teacher or result['parents']['spec']!=parent['content_hash']:
        raise ValueError('Same-seed teacher result differs')
    ref=result['files']['bank'];folder=Path(ref['path']).parent
    record=load_json(checked_ref(ref,root));science.validate(record,'BANK',dict(spec=parent['content_hash'],
        population=parent['population']['content_hash'],checkpoint=result['files']['EMA05_checkpoint']['sha256'],report=result['parents']['report']))
    original=snapshot['epoch_record']['parents']
    if (original['teacher']!=result['content_hash'] or original['bank']!=record['content_hash']
            or record['task']!=teacher or record['role']!='train' or record['rows']!=science.COUNTS['train']
            or record['readout']!='EMA05' or record['width']!=128 or record['coordinate']!='U100'):
        raise ValueError('Teacher bank binding differs')
    values={name:np.load(checked_ref(payload,folder),mmap_mode='r',allow_pickle=False) for name,payload in record['payloads'].items()}
    if (values['targets'].shape!=(science.COUNTS['train'],128)
            or values['identities'].shape!=(science.COUNTS['train'],32) or values['identities'].dtype!=np.uint8
            or values['labels'].shape!=(science.COUNTS['train'],) or values['labels'].dtype!=np.int64
            or not np.array_equal(values['identities'][indices],arrays['train_identities'][indices])
            or not np.array_equal(values['labels'][indices],arrays['train_labels'][indices])):raise ValueError('Teacher probe row join differs')
    out=np.asarray(values['targets'][indices]).copy()
    if out.dtype!=np.float32 or not np.isfinite(out).all():raise ValueError('Invalid standardized teacher rows')
    return out,dict(result=file_ref(root/'fits'/teacher/'result.json'),manifest=ref,content_hash=record['content_hash'])

def prepare(spec,parent):
    print('D20_ENCODER_UPDATES replaying authenticated scalar TRAIN membership',flush=True)
    root=Path(spec['root']);loaded=population.load(parent['dataset'],Path(parent['root'])/'population')
    p,_,arrays=loaded
    if p!=parent['population'] or p['content_hash']!=science.POPULATION_HASH:raise ValueError('Parent population differs')
    sampler=BalancedSampler(arrays['train_labels'],arrays['train_pt'],seed=c.SAMPLER_SEED,expected_counts=p['class_bin_counts'])
    draws=sampler.draw(1,draws=c.BATCH*c.BATCHES);unique=np.unique(draws)
    print(f'D20_ENCODER_UPDATES selected {len(unique)} unique TRAIN rows from {len(draws)} draws',flush=True)
    arguments=list(selected_arguments(parent,loaded,unique));items=[];targets=[]
    for i,(arg,(rows,truth)) in enumerate(decode.decoded(arguments,workers=4,function=donor.work_batch,batcher=donor.batches)):
        if arg[5]!=0 or len(rows)!=1 or len(truth)!=1:raise PermissionError('Probe accepts one TRAIN row per span')
        canonical_index=unique[i];identity,value=rows[0]
        if bytes(arrays['train_identities'][canonical_index]).hex()!=identity:raise ValueError('Decoded TRAIN identity differs')
        items.append((SimpleNamespace(identity=identity,label=int(arrays['train_labels'][canonical_index])),value));targets.extend(truth)
    if len(items)!=len(unique):raise ValueError('Probe decoding incomplete')
    qualification=load_json(Path(parent['root'])/'qualification.json');science.validate(qualification,'QUALIFICATION',dict(spec=parent['content_hash']))
    norm=load_json(checked_ref(qualification['target_normalization'],parent['root']))
    normalization.validate(norm,parent,expected_hash=qualification['target_normalization_sha256'])
    if any(row['epoch_record']['parents']['reconstruction_normalization']!=norm['content_hash'] for row in spec['snapshots'].values()):
        raise ValueError('Checkpoint target normalization differs')
    block=_block(-1,items);offsets=np.r_[0,np.cumsum([len(x) for x,_,_,_ in targets])]
    mean,scale=np.asarray(norm['mean']),np.asarray(norm['scale'])
    numeric={name:getattr(block,name) for name in ('offsets','features','vectors','identities','labels')}
    numeric.update(target_offsets=offsets,target_values=np.concatenate([((x-mean)/scale).astype(np.float32) for x,_,_,_ in targets]),
        target_valid=np.concatenate([valid[:,14:18] for _,valid,_,_ in targets]),
        target_frame=np.asarray([frame for _,_,frame,_ in targets]),target_aggregate=np.asarray([aggregate for _,_,_,aggregate in targets]),
        draw_rows=np.searchsorted(unique,draws).reshape(c.BATCHES,c.BATCH),canonical_rows=unique)
    path=root/'inputs/probe.npz';atomic_publish_bytes(path,deterministic_npz_bytes(numeric));files=dict(probe=file_ref(path));banks={}
    for task,snap in spec['snapshots'].items():
        print('D20_ENCODER_UPDATES validating selected teacher rows task='+task,flush=True)
        values,lineage=bank(parent,snap,unique,arrays);path=root/'inputs'/(task+'.npz')
        atomic_publish_bytes(path,deterministic_npz_bytes(dict(embedding=values)));files[task]=file_ref(path);banks[task]=lineage
    # Verify selected sources again; no broader raw particle read is authorized.
    for record in {arg[1]['path']:arg[1] for arg in arguments}.values():
        if sha256_file(Path(parent['dataset'])/record['path'])!=record['sha256']:raise ValueError('Probe source changed')
    result=c.artifact('INPUTS',parents=dict(spec=spec['content_hash'],population=p['content_hash']),files=files,banks=banks,
        normalization=norm,rows=len(unique),draws=c.BATCH*c.BATCHES,sampling=sampler.evidence(draws),
        role='train',physical_files=len({a[1]['path'] for a in arguments}),validation_rows=0,test_rows=0,
        sources=[dict(path=r['path'],sha256=r['sha256']) for r in {a[1]['path']:a[1] for a in arguments}.values()])
    write_immutable_json(root/'inputs/manifest.json',result);return result

def load(spec,task):
    root=Path(spec['root']);record=load_json(root/'inputs/manifest.json');c.validate(record,'INPUTS',dict(spec=spec['content_hash'],population=science.POPULATION_HASH))
    if record['role']!='train' or record['validation_rows'] or record['test_rows']:raise PermissionError('Probe holdout access forbidden')
    a=load_npz_arrays(checked_ref(record['files']['probe'],root));emb=load_npz_arrays(checked_ref(record['files'][task],root))['embedding']
    validate_arrays(record,a,emb)
    block=RamBlock(-1,**{name:a[name] for name in ('offsets','features','vectors','identities','labels')})
    cache=RamCache([block],role='train',foundation_sha256=science.POPULATION_HASH,coordinate_name='D000')
    norm=record['normalization'];mean,scale=np.asarray(norm['mean']),np.asarray(norm['scale'])
    class Targets:
        def batch(self,indices):
            return [dict(values=a['target_values'][lo:hi],valid=a['target_valid'][lo:hi],mean=mean,scale=scale,
                frame=a['target_frame'][i],aggregate=a['target_aggregate'][i])
                for i in indices for lo,hi in [a['target_offsets'][i:i+2]]]
    p=load_json(checked_ref(spec['parent_spec'],c.PARENT))
    normalization.validate(norm,p,expected_hash=spec['snapshots'][task]['epoch_record']['parents']['reconstruction_normalization'])
    return record,cache,Targets(),emb,a['draw_rows']


def validate_arrays(record,a,emb):
    required={'offsets','features','vectors','identities','labels','target_offsets','target_values','target_valid',
        'target_frame','target_aggregate','draw_rows','canonical_rows'}
    if set(a)!=required:raise ValueError('Probe array inventory differs')
    n=record['rows'];draws=a['draw_rows'];canonical=a['canonical_rows']
    if (not 0<n<=c.BATCH*c.BATCHES or record['draws']!=c.BATCH*c.BATCHES or emb.shape!=(n,128) or emb.dtype!=np.float32
            or draws.shape!=(c.BATCHES,c.BATCH) or draws.dtype!=np.int64 or np.any((draws<0)|(draws>=n))
            or canonical.shape!=(n,) or canonical.dtype!=np.int64 or np.any((canonical<0)|(canonical>=science.COUNTS['train']))
            or not np.array_equal(canonical,np.unique(canonical)) or len(np.unique(draws))!=n):raise ValueError('Probe draw/canonical row scope differs')
    if (a['identities'].shape!=(n,32) or a['identities'].dtype!=np.uint8
            or a['labels'].shape!=(n,) or a['labels'].dtype!=np.int64 or np.any((a['labels']<0)|(a['labels']>=6))
            or a['features'].ndim!=2 or a['features'].shape[1]!=17 or a['features'].dtype!=np.float32
            or a['vectors'].shape!=(len(a['features']),4) or a['vectors'].dtype!=np.float32
            or a['target_values'].ndim!=2 or a['target_values'].shape[1]!=22 or a['target_values'].dtype!=np.float32
            or a['target_valid'].shape!=(len(a['target_values']),4) or a['target_valid'].dtype!=np.bool_
            or a['target_frame'].shape!=(n,3) or a['target_aggregate'].shape!=(n,5)):
        raise ValueError('Probe native/target shape differs')
    for name,values in [('offsets',a['features']),('target_offsets',a['target_values'])]:
        offsets=a[name]
        if (offsets.shape!=(n+1,) or offsets.dtype!=np.int64 or offsets[0]!=0 or offsets[-1]!=len(values)
                or np.any(np.diff(offsets)<=0) or max(np.diff(offsets))>316):raise ValueError('Probe particle support differs')
    for value in (*a.values(),emb):
        if value.dtype.kind=='f' and not np.isfinite(value).all():raise ValueError('Nonfinite probe array')
