"""Authenticate historical evidence and copy only own starts/normalizer metadata."""
from pathlib import Path
import numpy as np
import torch
from hlt_classification.data.cache_contracts import load_json,write_immutable_json,atomic_publish_bytes
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_balanced_reconstruction_hydra import contracts as old,training as old_training,campaign as old_campaign
from hlt_classification.luka_d20_emb0_hydra.setup import checked_ref
from . import contracts as c,model,artifacts,normalization,population


def parent(spec=None):
    path=Path(c.PARENT)/'campaign_spec.json'
    if spec is not None:checked_ref(spec['parent_spec'],c.PARENT)
    value=load_json(path);old.validate(value,'SPEC')
    if (value['root']!=c.PARENT or value['commit']!=c.PARENT_COMMIT or value['recipe']!=old.recipe()
            or value['population']['content_hash']!=c.POPULATION_HASH or value['maximum']!=316
            or any(value['population']['counts'].get(k)!=v for k,v in c.COUNTS.items())):
        raise ValueError('Wrong original600k campaign; do not substitute the full-wide study')
    return value


def old_result(p,task):
    root=Path(p['root']);path=root/'fits'/task/'result.json';value=load_json(path);old.validate(value,'RESULT')
    if value['task']!=task or value['parents']['spec']!=p['content_hash']:raise ValueError('Historical result/spec binding differs')
    if not any(j['task']==task and j['job']==value['job_id'] for j in old_campaign.accepted_jobs(p,unambiguous=False)):
        raise ValueError('Historical result scheduler binding differs')
    report=load_json(checked_ref(value['files']['report'],root));old_training.validate_report(report,p,task,value['fit_parents'])
    if report['content_hash']!=value['parents']['report']:raise ValueError('Historical report differs')
    initial=load_json(checked_ref(value['files']['initialization'],root));old.validate(initial,'INITIALIZATION',value['fit_parents'])
    if initial['content_hash']!=report['initialization'] or initial['task']!=task:raise ValueError('Historical starting components differ')
    return value,report,initial


def evidence(project):
    p=parent();root=Path(c.PARENT)
    q=load_json(root/'qualification.json');old.validate(q,'QUALIFICATION',dict(spec=p['content_hash']))
    if (not q['passed'] or q['world']!=4 or q['target_normalization_sha256']!=c.NORMALIZATION_HASH
            or q['installed_weaver_parity'].get('passed') is not True):raise ValueError('Missing historical actual four-GPU qualification')
    measured=load_json(checked_ref(q['files']['D20'],root));old.validate(measured,'QUALIFIED_ARM',dict(spec=p['content_hash']))
    if (q['arms']['D20']!=measured['content_hash'] or measured['passed'] is not True
            or measured['measured']['full_support'] is not True):raise ValueError('Historical D20 measurements differ')
    norm_path=Path(project)/'configs/operations/balanced_reco_dc5920f0_normalization.json'
    norm=load_json(norm_path);normalization.validate(norm,p,expected_hash=c.NORMALIZATION_HASH)
    starts=load_json(root/'starts/manifest.json');old.validate(starts,'STARTS',dict(spec=p['content_hash']))
    if set(starts['seeds'])!={'10','11'} or any(v['untrained'] is not True for v in starts['seeds'].values()):raise ValueError('Historical starts differ')
    histories={};banks={}
    for seed in c.SEEDS:
        for arm in ('OFFLINE','M0HLT','U100_W5','D20','U100'):
            task=f'{arm}_s{seed}';result,report,initial=old_result(p,task)
            parts=('native','predictor','decoder') if arm=='D20' else ('native','predictor')
            if arm in ('U100_W5','D20') and any(initial['components'][n]!=starts['seeds'][str(seed)]['components'][n] for n in parts):
                raise ValueError('Original matched starting components differ')
            metrics={}
            for name in c.BASE_READOUTS:
                ref=result['files'][name+'_metrics'];value=load_json(checked_ref(ref,root));old.validate(value,'METRICS',result['fit_parents'])
                if value['task']!=task or value['readout']!=name or value['selected']!=report['selected'][name]:raise ValueError('Historical selection/metric differs')
                metrics[name]=dict(reference=ref,value=value)
            histories[task]=dict(result=file_ref(root/'fits'/task/'result.json'),report=result['files']['report'],history=report['history'],metrics=metrics)
            if arm=='U100':
                ref=result['files']['bank'];record=load_json(checked_ref(ref,root))
                old.validate(record,'BANK',dict(spec=p['content_hash'],population=c.POPULATION_HASH,
                    checkpoint=result['files']['EMA05_checkpoint']['sha256'],report=report['content_hash']))
                if (record['task']!=task or record['readout']!='EMA05' or record['role']!='train' or record['coordinate']!='U100'
                        or record['rows']!=c.COUNTS['train'] or record['width']!=128 or record['temperature'] is not None):raise ValueError('Wrong frozen U100 targets')
                checked_ref(result['files']['EMA05_checkpoint'],root)
                banks[str(seed)]=dict(result=histories[task]['result'],manifest=ref,content_hash=record['content_hash'])
    return dict(parent_spec=file_ref(root/'campaign_spec.json'),population=p['population'],maximum=p['maximum'],
        environment=p['environment'],qualification=file_ref(root/'qualification.json'),measured=measured['measured'],
        normalization=norm,starts=starts,historical=histories,banks=banks)


def prepare(spec):
    p=parent(spec);loaded=population.load(spec['dataset'],Path(spec['root'])/'population')
    if loaded[0]!=spec['population']:raise ValueError('Original600k membership replay differs')
    root=Path(spec['root']);seeds={}
    for seed in c.SEEDS:
        old_row=spec['parent_starts']['seeds'][str(seed)];source=checked_ref(old_row['state'],c.PARENT)
        state=torch.load(source,map_location='cpu',weights_only=True)
        if artifacts.components(state)!=old_row['components']:raise ValueError('Original starting tensors differ')
        fresh=model.fresh(f'W003_s{seed}',spec['maximum'])
        if artifacts.components(fresh.state_dict())!=old_row['components']:raise ValueError('Current installed graph cannot reproduce original start')
        del fresh
        path=root/'starts'/f'seed_{seed}.pt';atomic_publish_bytes(path,source.read_bytes())
        seeds[str(seed)]=dict(state=file_ref(path),components=old_row['components'],untrained=True)
    starts=c.artifact('STARTS',parents=dict(spec=spec['content_hash']),seeds=seeds)
    write_immutable_json(root/'starts/manifest.json',starts)
    write_immutable_json(root/'normalization/qualified.json',spec['normalization'])
    source=checked_ref(spec['population']['rows'],Path(c.PARENT)/'population')
    atomic_publish_bytes(root/'rows.npz',source.read_bytes())
    # Validate complete scientific banks once before any GPU job is released.
    for seed in c.SEEDS:bank(spec,seed,loaded[2]['train_identities'],loaded[2]['train_labels'])
    return loaded


def bank(spec,seed,identities,labels):
    from types import SimpleNamespace
    ref=spec['banks'][str(seed)]['manifest'];folder=checked_ref(ref,c.PARENT).parent
    result=load_json(checked_ref(spec['banks'][str(seed)]['result'],c.PARENT));old.validate(result,'RESULT')
    value=load_json(folder/'manifest.json');old.validate(value,'BANK',dict(spec=result['parents']['spec'],
        population=result['fit_parents']['population'],checkpoint=result['files']['EMA05_checkpoint']['sha256'],report=result['parents']['report']))
    if (result['task']!=f'U100_s{seed}' or result['files']['bank']!=ref or value['task']!=result['task']
            or value['role']!='train' or value['coordinate']!='U100' or value['readout']!='EMA05'
            or value['rows']!=c.COUNTS['train'] or value['width']!=128 or value['temperature'] is not None):
        raise ValueError('Frozen bank seed/role/lineage differs')
    if value['content_hash']!=spec['banks'][str(seed)]['content_hash']:raise ValueError('Original bank drift')
    shapes=dict(identities=((c.COUNTS['train'],32),np.uint8),labels=((c.COUNTS['train'],),np.int64),
        targets=((c.COUNTS['train'],128),np.float32),mean=((128,),np.float64),scale=((128,),np.float64))
    if set(value['payloads'])!=set(shapes):raise ValueError('Wrong bank payload inventory')
    arrays={}
    for name,(shape,dtype) in shapes.items():
        ref=value['payloads'][name]
        if ref['path']!=name+'.npy':raise PermissionError('Unexpected bank payload path')
        a=np.load(checked_ref(ref,folder),mmap_mode='r',allow_pickle=False)
        if a.shape!=shape or a.dtype!=dtype or not np.isfinite(a).all():raise ValueError('Invalid frozen target matrix')
        arrays[name]=a
    if not np.array_equal(arrays['identities'],identities) or not np.array_equal(arrays['labels'],labels) or (arrays['scale']<.001).any():
        raise ValueError('Canonical teacher TRAIN row/normalization differs')
    return SimpleNamespace(**arrays,manifest=value,teacher_receipt=result['content_hash'])
