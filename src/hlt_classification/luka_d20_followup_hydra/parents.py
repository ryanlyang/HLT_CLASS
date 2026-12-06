"""Authenticated read-only replay references and late-bound checkpoint snapshots."""
from pathlib import Path
import re
from hlt_classification.data.cache_contracts import load_json, write_immutable_json
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_d20_replay_hydra import contracts as replay, artifacts as ra, campaign as rc
from . import contracts as c
from .setup import checked_ref


def specification(spec=None):
    root=Path(c.REPLAY_PARENT)
    path=root/'campaign_spec.json'
    if root!=root.resolve(strict=True) or any(p.is_symlink() for p in (root,*root.parents)):
        raise PermissionError('Replay parent symlink/alias forbidden')
    if spec is not None:
        if checked_ref(spec['replay_spec'],root)!=path:raise ValueError('Replay reference path differs')
    value=load_json(path);replay.validate(value,'SPEC')
    if (value['root']!=str(root) or value['commit']!=c.REPLAY_COMMIT
            or value['recipe']!=replay.recipe() or value['population']['content_hash']!=c.POPULATION_HASH
            or value['normalization']['content_hash']!=c.NORMALIZATION_HASH
            or Path(value['parent_spec']['path'])!=Path(c.PARENT)/'campaign_spec.json'):
        raise ValueError('Wrong original 26-fit replay parent')
    source=value['source'];replay.validate(source,'SOURCE')
    pins=load_json(Path(__file__).with_name('donors.json'))
    if (source['commit']!=c.REPLAY_COMMIT or source.get('clean_tracked_worktree') is not True
            or source.get('pushed_origin_main') is not True
            or any(source['files'].get(path)!=record['sha256'] for path,record in pins['adapted_files'].items())):
        raise ValueError('Replay producer source does not match pinned donor bytes')
    return value


def parent_task(seed,switch):
    if seed not in c.SEEDS or switch not in ('ON','OFF'):raise ValueError('Unregistered parent cell')
    return f'B5_{switch}_s{seed}_r1'


def history(spec,task):
    from hlt_classification.luka_d20_replay_hydra.reporting import rows
    rp=specification(spec)
    if task not in c.reference_tasks():
        raise PermissionError('Unregistered original replay comparison')
    records=rows(rp,task)
    if records:
        values,commits=ra.history(rp,task,records[0]['parents'])
        if records!=commits:raise ValueError('Reference epochs differ from accepted producer history')
    if (Path(rp['root'])/'fits'/task/'result.json').is_file():
        fit=ra.completed(rp,task,payloads=False)
        if [r['row'] for r in records]!=fit['report']['history']:
            raise ValueError('Completed replay reference history differs')
    return records


def completed(spec,task):
    rp=specification(spec)
    return ra.completed(rp,task,payloads=False)


def active_dependencies(spec,seed):
    """Use live, campaign-bound IDs only; completed files need no old Slurm edge."""
    rp=specification(spec);accepted=rc.accepted_jobs(rp,unambiguous=False);jobs=[]
    from .worker import controller
    for switch in ('ON','OFF'):
        task=parent_task(seed,switch)
        if (Path(rp['root'])/'fits'/task/'result.json').is_file():
            completed(spec,task)
            continue
        candidates=[row for row in accepted if row['task']==task]
        if not candidates:raise RuntimeError('Required replay parent has no accepted job: '+task)
        job=candidates[-1]['job']
        fields=dict(x.split('=',1) for x in controller(['show','job','-o',job]).split() if '=' in x)
        expected=dict(JobId=job,JobName='lukar600_'+task,Comment=rp['content_hash']+':'+task,
                      WorkDir=rp['project'],Account='default',Partition='gpus')
        if any(fields.get(k)!=v for k,v in expected.items()) or fields.get('JobState') not in ('RUNNING','PENDING','CONFIGURING','COMPLETING'):
            raise RuntimeError('Incomplete replay parent is not a live exact bound job: '+task)
        jobs.append(job)
    return jobs


def freeze(spec,seed,job):
    """CPU-only binding after the original ON/OFF jobs finish; never copies their weights."""
    destination=Path(spec['root'])/'mix_sources'/f'seed_{seed}.json'
    if destination.exists():return load_sources(spec,seed)
    rp=specification(spec);records={}
    for switch in ('ON','OFF'):
        task=parent_task(seed,switch);fit=completed(spec,task);epochs={}
        for epoch in c.MIX_EPOCHS:
            path=fit['root']/'epochs'/f'{epoch:02d}.json'
            r=load_json(path);replay.validate(r,'EPOCH',fit['receipt']['fit_parents'])
            if r['task']!=task or r['epoch']!=epoch or r['row']!=fit['report']['history'][epoch-1]:
                raise ValueError('Retained replay milestone binding differs')
            state=checked_ref(r['state'],fit['root'])
            if state.name!=f'state_{epoch:02d}.pt' or not state.is_relative_to(fit['root']/'runs'):
                raise PermissionError('Retained milestone is outside its original fit')
            epochs[str(epoch)]=dict(record=file_ref(path),state=file_ref(state),trajectory=r['trajectory'])
        records[switch]=dict(task=task,result=file_ref(fit['root']/'result.json'),
                            report=fit['receipt']['files']['report'],fit_parents=fit['receipt']['fit_parents'],epochs=epochs)
    value=c.artifact('MIX_SOURCES',parents=dict(spec=spec['content_hash'],replay=rp['content_hash']),
                     seed=seed,job=job,models=records,role='development_validation',parent_read_only=True)
    write_immutable_json(destination,value)
    return value


def load_sources(spec,seed):
    rp=specification(spec);root=Path(spec['root'])
    path=root/'mix_sources'/f'seed_{seed}.json';value=load_json(path)
    c.validate(value,'MIX_SOURCES',dict(spec=spec['content_hash'],replay=rp['content_hash']))
    if value['seed']!=seed or value['parent_read_only'] is not True or set(value['models'])!={'ON','OFF'}:
        raise ValueError('Wrong mixing source capability')
    from .campaign import accepted_jobs
    if not any(r['job']==value['job'] and r['task']==f'MIX_PREPARE_s{seed}' for r in accepted_jobs(spec,unambiguous=False)):
        raise ValueError('Mixing source writer is not its accepted preparation job')
    for switch,row in value['models'].items():
        task=parent_task(seed,switch)
        if row['task']!=task or set(row['epochs'])!={str(e) for e in c.MIX_EPOCHS}:
            raise ValueError('Mixing source seed/task/epoch differs')
        fit=completed(spec,task)
        if checked_ref(row['result'],c.REPLAY_PARENT)!=fit['root']/'result.json' or row['fit_parents']!=fit['receipt']['fit_parents']:
            raise ValueError('Mixing result lineage differs')
        if row['report']!=fit['receipt']['files']['report']:raise ValueError('Mixing report binding differs')
        checked_ref(row['report'],fit['root'])
        for epoch,binding in row['epochs'].items():
            record=load_json(checked_ref(binding['record'],fit['root']))
            replay.validate(record,'EPOCH',row['fit_parents'])
            if (record['task']!=task or record['epoch']!=int(epoch) or record['state']!=binding['state']
                    or record['trajectory']!=binding['trajectory']):raise ValueError('Mixing milestone lineage differs')
            checked_ref(binding['state'],fit['root'])
    return value


def native_states(spec,seed):
    """Weights-only loader; hashes bind model/optimizer/RNG/history before extraction."""
    import torch
    from hlt_classification.luka_d20_replay_hydra.identity import trajectory
    source=load_sources(spec,seed);states={}
    for switch,row in source['models'].items():
        report=load_json(checked_ref(row['report'],Path(c.REPLAY_PARENT)/'fits'/row['task']))
        states[switch]={}
        for epoch,binding in row['epochs'].items():
            path=checked_ref(binding['state'],Path(c.REPLAY_PARENT)/'fits'/row['task'])
            full=torch.load(path,map_location='cpu',weights_only=True)
            if (full['epoch']!=int(epoch) or full['history']!=report['history'][:int(epoch)]
                    or trajectory(full)!=binding['trajectory']):raise ValueError('Retained full state differs from committed trajectory')
            native={n:p.clone() for n,p in full['model'].items() if n.startswith('mod.')}
            states[switch][epoch]=native
            if int(epoch)==7:
                for name in ('EMA05','EMA10'):
                    if name not in full['averages']:raise ValueError('Authentic retained EMA7 state missing')
                    states[switch][name+'_7']=dict(native,**{n:p.clone() for n,p in full['averages'][name].items()})
            del full
    return source,states
