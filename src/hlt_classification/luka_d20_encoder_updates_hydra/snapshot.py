"""Capture an active fit's immutable epoch state without its writer lock."""
from pathlib import Path
import hashlib
import time
import torch
from hlt_classification.data.cache_contracts import load_json,write_immutable_json,atomic_publish_bytes
from hlt_classification.cms_proxy_ladder.contracts import file_ref
from hlt_classification.luka_d20_full_hydra import contracts as science,campaign as old_campaign,training
from hlt_classification.luka_d20_emb0_hydra.setup import checked_ref
from . import contracts as c

def state_contract(state,row,parent):
    starts=load_json(Path(parent['root'])/'starts/manifest.json')
    science.validate(starts,'STARTS',dict(spec=parent['content_hash']))
    if (not {'model','optimizer','rng','history','epoch','initial_components'}<=state.keys()
            or state['epoch']!=row['epoch'] or len(state['rng'])!=4 or len(state['history'])!=row['epoch']
            or state['history'][-1]!=row['row'] or not any(k.startswith('aux.') for k in state['model'])
            or not state['optimizer']['state'] or row['parents']['starts']!=starts['content_hash']
            or state['initial_components']!=starts['seeds'][str(science.cell(row['task'])['seed'])]['components']):
        raise ValueError('Full-state snapshot/start lineage incomplete')
    for rng in state['rng']:
        if set(rng)!={'cpu','cuda'} or any(not isinstance(rng[k],torch.Tensor) or rng[k].dtype!=torch.uint8 or not rng[k].numel() for k in rng):
            raise ValueError('Recorded four-rank CPU/CUDA RNG incomplete')
    for ep,value in enumerate(state['history'],1):training.check_row(value,row['task'],ep,parent)


def capture(parent,task,folder,*,attempts=6):
    c.task(task);root=Path(parent['root']);folder=Path(folder)
    for attempt in range(attempts):
        if (root/'fits'/task/'result.json').exists():raise ValueError('Fit completed; its native checkpoint cannot replace full optimizer/decoder state: '+task)
        paths=sorted((root/'fits'/task/'epochs').glob('*.json'))
        if not paths:raise ValueError('No committed full epoch available: '+task)
        row=load_json(paths[-1]);science.validate(row,'EPOCH')
        if (row['task']!=task or not 1<=row['epoch']<20 or paths[-1].name!=f'{row["epoch"]:02d}.json'
                or row['parents']['spec']!=parent['content_hash'] or row['parents']['population']!=parent['population']['content_hash']):
            raise ValueError('Snapshot epoch/population differs')
        accepted=old_campaign.accepted_jobs(parent,unambiguous=False)
        if not any(r['job']==row['job_id'] and r['task'] in science.GPU_TASKS
                   and science.segment(r['task'])[0]==task for r in accepted):raise ValueError('Snapshot scheduler lineage differs')
        ref=row['state'];expected=root/'fits'/task/'runs'/row['job_id']/'fit'/f'state_{row["epoch"]:02d}.pt'
        if Path(ref['path'])!=expected or not 0<ref['bytes']<=512*2**20:raise PermissionError('Unexpected full-state snapshot path/size')
        try:
            # An open inode remains readable if the writer retires the filename.
            if any(p.is_symlink() for p in (expected,*expected.parents)):raise PermissionError('Snapshot symlink')
            data=expected.read_bytes()
        except FileNotFoundError:
            if attempt+1==attempts:raise RuntimeError('Source retired repeatedly during capture; retry capture, never use native-only state')
            time.sleep(1);continue
        if len(data)!=ref['bytes'] or hashlib.sha256(data).hexdigest()!=ref['sha256']:raise ValueError('Snapshot bytes differ')
        out=folder/task/(row['content_hash']+'.pt');atomic_publish_bytes(out,data);del data
        state=torch.load(out,map_location='cpu',weights_only=True)
        state_contract(state,row,parent)
        result=c.artifact('SNAPSHOT',parents=dict(science=parent['content_hash'],epoch=row['content_hash']),
            task=task,epoch=row['epoch'],epoch_record=row,state=file_ref(out),original_state=ref,
            position=row['epoch']+c.BATCH/science.COUNTS['train'],source_read_only=True)
        write_immutable_json(folder/task/'snapshot.json',result);return result
    raise RuntimeError('Could not capture complete state')

def load(record,parent,probe_root):
    c.validate(record,'SNAPSHOT');science.validate(record['epoch_record'],'EPOCH')
    if record['parents']!=dict(science=parent['content_hash'],epoch=record['epoch_record']['content_hash']):raise ValueError('Snapshot lineage differs')
    c.task(record['task']);row=record['epoch_record']
    if (record['task']!=row['task'] or record['epoch']!=row['epoch'] or not 1<=row['epoch']<20
            or record['position']!=row['epoch']+c.BATCH/science.COUNTS['train']
            or Path(record['state']['path'])!=Path(probe_root)/'snapshots'/record['task']/(row['content_hash']+'.pt')
            or record['source_read_only'] is not True):raise ValueError('Copied snapshot cursor/scope differs')
    state=torch.load(checked_ref(record['state'],probe_root),map_location='cpu',weights_only=True)
    state_contract(state,row,parent)
    return state
