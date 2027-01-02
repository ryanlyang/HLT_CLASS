"""Authenticated full-bank reuse and deterministic checked mini row maps."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..run2_t02 import contracts as old, recovery, parents, banks, data
from . import contracts as c


@dataclass
class Role:
    role: str
    ids: np.ndarray
    labels: np.ndarray


def authenticate(root,*,full_check=True,expected=None):
    root=Path(root)
    if full_check:
        original,tc,bank,w1,basis=recovery.basis(root)
    else:
        if expected is None:raise ValueError('Missing sealed reuse evidence')
        c.validate_content_hash(expected,expected_contract=c.PREFIX+f'REUSE/v{c.VERSION}')
        original=old.read(root/'campaign_spec.json','SPEC')
        if original['content_hash']!=recovery.ORIGINAL or original['source']['commit']!=recovery.COMMIT:
            raise ValueError('Original full T02 campaign changed')
        if recovery.science_compatibility(original)!=expected['basis']['compatibility']:
            raise ValueError('Original science implementation changed')
        tc=old.read(Path(original['cache'])/'trees.json','TREE_CACHE',dict(spec=original['content_hash']))
        bank=old.read(Path(original['cache'])/'graph_bank/bank.json','BANK')
        w1=old.read(root/'W1/training_report.json','FIT')
        basis=expected['basis']
    parent,population,fits,_=parents.reuse(original['parent_root'],original['environment'],original['parent_evidence'])
    teacher=old.read(root/'T02/training_report.json','FIT')
    if (original['root']!=str(root) or original['mode']!='full'
            or original['recipe']!=old.recipe('full') or original['policy']!=old.policy()
            or tc['content_hash']!=basis['preserved']['seal']
            or bank['content_hash']!=basis['preserved']['bank']
            or teacher['content_hash']!=basis['preserved']['T02']
            or w1['content_hash']!=basis['preserved']['W1']):
        raise ValueError('Frozen teacher/cache/W1 metadata changed')
    evidence=c.record('REUSE',dict(original=original['content_hash'],trees=tc['content_hash'],bank=bank['content_hash'],
        parent=parent['content_hash'],population=population['content_hash']),root=str(root),basis=basis,
        teacher=teacher['content_hash'],base_fits={k:v['content_hash'] for k,v in fits.items()},
        original_qualification=original['qualification']['content_hash'],
        resources=dict(epoch_checkpoint_bytes=w1['epoch_checkpoint_bytes'],hlt_bytes=population['view_bytes']['hlt']),
        final_test_accessed=False)
    if expected is not None and evidence!=expected:raise ValueError('Sealed reuse evidence changed')
    return original,tc,bank,parent,population,fits,evidence


def identities(original,tc,role):
    if role not in ('train','validation'):raise PermissionError('Final test is sealed')
    directory=Path(original['cache'])/'trees'/role
    a=old.file_set(directory,{k:tc['roles'][role]['files'][k] for k in ('identities','labels')},mmap=True)
    n=sum(original['recipe']['quotas'][role])
    if (a['identities'].shape!=(n,) or a['identities'].dtype!=np.dtype('S64')
            or a['labels'].shape!=(n,) or a['labels'].dtype!=np.int64
            or np.bincount(a['labels'],minlength=6).tolist()!=original['recipe']['quotas'][role]
            or len(np.unique(a['identities']))!=n):
        raise ValueError('Original role identities/counts differ')
    return Role(role,a['identities'],a['labels'])


def subset(full,recipe):
    if full.role not in ('train','validation'):raise PermissionError('Final test is sealed')
    if recipe['mode']=='full':ix=np.arange(len(full.ids),dtype=np.int64)
    else:
        ix=[]
        for cls,quota in enumerate(recipe['quotas'][full.role]):
            group=np.flatnonzero(full.labels==cls)
            rng=np.random.Generator(np.random.PCG64([recipe['seed'],int(full.role=='validation'),cls,4343]))
            ix.extend(rng.choice(group,quota,replace=False).tolist())
        ix=np.sort(np.asarray(ix,np.int64))
    selected=Role(full.role,full.ids[ix],full.labels[ix])
    if np.bincount(selected.labels,minlength=6).tolist()!=recipe['quotas'][full.role]:
        raise ValueError('Subset quotas differ')
    return selected,ix


def row_maps(original,tc,recipe,reuse_hash):
    roles={};selected={};indices={}
    for role in ('train','validation'):
        selected[role],indices[role]=subset(identities(original,tc,role),recipe)
        rows=selected[role]
        roles[role]=dict(rows=len(rows.ids),identity_sha256=hashlib.sha256(rows.ids.tobytes()).hexdigest(),
            labels_sha256=hashlib.sha256(rows.labels.tobytes()).hexdigest(),
            index_sha256=hashlib.sha256(indices[role].tobytes()).hexdigest())
    if np.intersect1d(selected['train'].ids,selected['validation'].ids).size:
        raise ValueError('TRAIN/validation overlap')
    return c.record('ROLE_MAPS',dict(reuse=reuse_hash),roles=roles),selected,indices


@dataclass
class Bundle:
    train: object
    validation: object
    graph: dict
    graph_index: np.ndarray
    base_banks: dict
    matching: object

    def target(self,ix,device):
        return torch.from_numpy(np.array(self.graph['targets'][self.graph_index[ix]],copy=True)).to(device)


def load(spec,device):
    original,tc,bank,parent,population,fits,reuse=authenticate(spec['parent_root'],full_check=False,expected=spec['reuse'])
    maps,roles,ix=row_maps(original,tc,spec['recipe'],reuse['content_hash'])
    if maps!=spec['role_maps']:raise ValueError('Frozen target lookup maps changed')
    train=data.hlt(parent,population,'train',roles['train'])
    val=data.hlt(parent,population,'validation',roles['validation'])
    teacher=old.read(Path(original['root'])/'T02/training_report.json','FIT')
    checked,arrays=banks.read(original,tc,teacher,identities(original,tc,'train'))
    if checked!=bank:raise ValueError('Graph bank changed')
    base=banks.base_banks(parent,fits,train,device)
    from ..run3_pilot.objectives import OfflineMatching
    matching=OfflineMatching(train,base['OFFLINE'][0],spec['recipe']['contrastive'])
    return Bundle(train,val,arrays,ix['train'],base,matching),fits
