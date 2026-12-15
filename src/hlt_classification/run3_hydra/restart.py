"""Atomic epoch boundaries. No partially filled state is resumable."""
from __future__ import annotations

from contextlib import contextmanager
import os
import random
from pathlib import Path

import numpy as np
import torch

from ..run3_pilot import reporting,sampling
from . import contracts as c,native


def capture():
    algo,keys,pos,has_gauss,cached = np.random.get_state()
    return dict(python=random.getstate(),numpy=(algo,keys.tolist(),pos,has_gauss,cached),
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def reset(rng):
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['cpu'])
    if rng['cuda']:
        c.require(len(rng['cuda'])==torch.cuda.device_count(),'CUDA topology changed')
        torch.cuda.set_rng_state_all(rng['cuda'])


def seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        for j in range(torch.cuda.device_count()):
            with torch.cuda.device(j):
                torch.cuda.manual_seed(seed+104729*j)


@contextmanager
def exclusive(folder):
    """OS lock releases even on SIGKILL. Scientific intent is separately journaled."""
    path = c.plain(folder)
    path.mkdir(parents=True,exist_ok=True)
    with c.plain(path/'.lock').open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save(path,state):
    return c.write(path,lambda f:torch.save(state,f))


def load(folder,item,name):
    return torch.load(c.verify(folder,item,name),map_location='cpu',weights_only=True)


def state(net,opt,rng,epoch,update,parents,winning):
    return dict(network=native.snapshot(net),optimizer=opt.state_dict(),rng=capture(),
                negative=rng.bit_generator.state,seeds=net.seeds,epoch=epoch,update=update,
                parents=parents,winning=winning)


def restore(net,opt,rng,data,epoch,update,parents):
    c.require((data['parents'],data['epoch'],data['update'],data['seeds'])==(parents,epoch,update,net.seeds),
              'Wrong restart boundary')
    native.restore(net,data['network'])
    opt.load_state_dict(data['optimizer'])
    reset(data['rng'])
    rng.bit_generator.state = data['negative']
    return data['winning']


class Journal:
    """Per-fit writer under an external exclusive lock. State embeds winner and predictions."""
    def __init__(self,path,scope,source,parents,cfg):
        self.path = c.plain(path)
        self.scope,self.source,self.parents,self.cfg = scope,source,parents,cfg
        self.live = self.path/'live'
        self.epochs = self.path/'epochs'
        self.steps = (cfg['draws_per_epoch']+127)//128
        self.chain = []

    def ancestry(self):
        return dict(self.parents,previous=self.chain[-1]['content_hash']) if self.chain else self.parents

    def scan(self,train,samples=None):
        self.chain = []
        files = sorted(self.epochs.glob('*.json'))
        c.require(len(files)<=self.cfg['epochs'],'Extra epoch')
        best = None
        for i,path in enumerate(files,1):
            c.require(path.name==f'{i:02d}.json','Missing epoch')
            row = c.read(path,'EPOCH',self.scope,self.source,self.ancestry(),
                         ('epoch','update','sampling','validation','diagnostics','state','best'))
            v = row['data']
            if best is None or reporting.selection(v)>reporting.selection(best):
                best = v
            proof = samples[i-1] if samples is not None else sampling.evidence(train,self.cfg,i)
            c.require(v['epoch']==i and v['update']==i*self.steps and v['best']==best['epoch']
                      and v['sampling']==proof,'Epoch selection or draws changed')
            self.chain.append(row)
        return self.chain

    def recover(self,net,opt,rng):
        # Uncommitted state cannot be promoted by filename. Keep an audited copy
        # out of the live namespace so replay always starts at the committed tip.
        orphan = self.live/f'epoch-{len(self.chain)+1:02d}.pt'
        if orphan.exists():
            payload = c.ref(orphan)
            dest = c.plain(self.path/'uncommitted'/payload['sha256'])
            dest.mkdir(exist_ok=True,parents=True)
            c.publish(dest/'proof.json',c.record('ORPHAN',self.scope,self.source,self.ancestry(),payload=payload))
            if not (dest/orphan.name).exists():
                os.link(orphan,dest/orphan.name)
            c.verify(dest,payload)
            c.sync(dest)
            orphan.unlink()
            c.sync(self.live)
        if not self.chain:
            return None
        for row in self.chain[-2:]:
            d = row['data']
            c.verify(self.live,d['state'],f"epoch-{d['epoch']:02d}.pt")
        i = len(self.chain)
        row = self.chain[-1]
        blob = load(self.live,row['data']['state'],f'epoch-{i:02d}.pt')
        winner = restore(net,opt,rng,blob,i,i*self.steps,row['parents'])
        c.require(winner['epoch']==row['data']['best'],'Winner state differs')
        return winner

    def commit(self,net,opt,rng,winner,proof,metrics,diagnostics):
        i = len(self.chain)+1
        c.require(i<=self.cfg['epochs'] and proof['epoch']==i,'Wrong epoch')
        ancestry = self.ancestry()
        blob = state(net,opt,rng,i,i*self.steps,ancestry,winner)
        ref = save(self.live/f'epoch-{i:02d}.pt',blob)
        row = c.record('EPOCH',self.scope,self.source,ancestry,epoch=i,update=i*self.steps,
                       sampling=proof,validation=metrics,diagnostics=diagnostics,state=ref,best=winner['epoch'])
        c.publish(self.epochs/f'{i:02d}.json',row)
        self.chain.append(row)
        self.retire(False)
        return row

    def retire(self,complete):
        if complete:
            c.require(len(self.chain)==self.cfg['epochs'] and (self.path/'fit.json').is_file(),
                      'Premature generation retirement')
        for row in (self.chain if complete else self.chain[:-2]):
            d = row['data']
            name = f"epoch-{d['epoch']:02d}.pt"
            path = self.live/name
            receipt = self.path/'retired'/(name+'.json')
            audit = c.record('RETIRE',self.scope,self.source,{'epoch':row['content_hash']},state=d['state'])
            if path.exists():
                c.verify(self.live,d['state'],name)
                c.publish(receipt,audit)
                path.unlink()
                c.sync(self.live)
            else:
                c.require(c.parse(receipt)==audit,'Unaccounted state retirement')
