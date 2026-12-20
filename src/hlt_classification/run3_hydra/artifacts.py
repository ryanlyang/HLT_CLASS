"""Fit protocol. Check upstream closure before any child update and on downstream audit."""
from dataclasses import dataclass
from pathlib import Path
import gc
import math
import subprocess

import numpy as np
import torch

from ..run3_pilot import reporting
from . import banks, contracts as c, native, placement, population, restart, students, training
from .registry import FITS, FROZEN, REPLAY_EPS, REPLAY_FIELDS


def check_predictions(key, val, arrays):
    """Verify the authenticated payload against the registered validation population."""
    c.require(set(arrays)=={'identities','labels','logits'},
              f'{key}: unexpected validation arrays {sorted(arrays)}')
    z = arrays['logits']
    c.require(z.dtype==np.float32 and z.shape==(len(val.ids),6) and np.isfinite(z).all(),
              f'{key}: invalid validation logits, shape={z.shape}, dtype={z.dtype}')
    expected = val.proof()
    try:
        actual = population.Index('validation',arrays['identities'],arrays['labels']).proof()
    except ValueError as exc:
        raise ValueError(f'{key}: invalid validation population: {exc}') from exc
    for field in expected:
        c.require(actual[field]==expected[field],f'{key}: validation population differs at {field}')
    return reporting.metrics(val.labels,z)


def check_metrics(key, saved, replayed, *, sealed):
    """Only a reader of a verified FIT may admit CPU softmax roundoff."""
    c.require(type(saved) is dict and saved.keys()==replayed.keys(),
              f'{key}: validation metric fields differ')
    for name, value in replayed.items():
        recorded = saved[name]
        if name in REPLAY_FIELDS:
            c.require(all(type(v) is float and math.isfinite(v) and v>=0
                          for v in (recorded,value)),f'{key}: invalid validation {name}')
            if recorded==value:
                continue
            if sealed and abs(recorded-value)<=REPLAY_EPS*max(1.,abs(recorded)):
                print(f'{key}: CPU metric roundoff {name} saved={recorded!r} replayed={value!r}',
                      flush=True)
                continue
        elif c.encode(recorded)==c.encode(value):
            continue
        raise ValueError(f'{key}: validation metric {name} differs, '
                         f'saved={recorded!r}, replayed={value!r}, sealed={sealed}')


@dataclass
class Run:
    root: Path
    spec: dict
    pop: population.Population
    workers: int = 1

    def __post_init__(self):
        self.scope,self.source = self.spec['scope'],self.spec['source']
        self.cfg = self.spec['data']['recipe']
        self.lock = self.spec['content_hash']
        self.warm = set(self.spec['data']['cache'])
        placement.verify_cache(self.spec['data']['cache'])
        c.require(self.pop.fingerprints==self.spec['data']['population'],'Foreign population')

    def folder(self,key):
        return c.plain(self.root/'fits'/FITS[key].name)

    def read(self,key,name,kind,parents,fields):
        return c.read(self.folder(key)/(name+'.json'),kind,self.scope,self.source,parents,fields)

    def write(self,key,name,kind,parents,**data):
        obj = c.record(kind,self.scope,self.source,parents,**data)
        return c.publish(self.folder(key)/(name+'.json'),obj)

    def journal(self,key,parents):
        return restart.Journal(self.folder(key),self.scope,self.source,parents,self.cfg)

    def lineage(self,key,checked):
        return dict(spec=self.lock,**{p:self.verify(p,checked)['fit']['content_hash'] for p in FITS[key].parents})

    def _selection_payload(self,key,checked,*,deploy=False):
        if deploy:
            # Parent payload closure runs in the owner process on either side
            # of this replay. The fresh deploy process needs only receipt hashes.
            parents = dict(spec=self.lock)
            for p in FITS[key].parents:
                seal = c.read(self.folder(p)/'fit.json','FIT',self.scope,self.source)
                c.require(seal['data']['id']==p,'Wrong teacher seal')
                parents[p] = seal['content_hash']
        else:
            parents = self.lineage(key,checked)
        dep = self.read(key,'dependencies','DEPENDENCIES',parents,('id','inputs'))
        c.require(c.encode(dep['data'])==c.encode(dict(id=key,inputs=FITS[key].record())),
                  'Input contract changed')
        binding = self.read(key,'parents','PARENTS',parents,('id','train','validation','seeds'))
        c.require(binding['data']['id']==key and all(binding['data'][role]['index']==value
                  for role,value in self.pop.fingerprints.items()),'Fit or population changed')
        journal = self.journal(key,{'binding':binding['content_hash']})
        chain = journal.scan(self.pop.indices['train'],getattr(self,'_samples',None))
        if len(chain)==self.cfg['epochs']:
            self._samples = [item['data']['sampling'] for item in chain]
        c.require(len(chain)==self.cfg['epochs'],'Incomplete fit')
        best = chain[-1]['data']['best']
        selected = self.read(key,'selected','SELECTED',dict(tip=chain[-1]['content_hash'],
                            epoch=chain[best-1]['content_hash']),('id','epoch','state','predictions','validation'))
        d = selected['data']
        c.require(d['epoch']==best and d['id']==key and
                  c.encode(d['validation'])==c.encode(chain[best-1]['data']['validation']),
                  f'{key}: selected epoch or metrics differ from the journal')
        folder = self.folder(key)
        c.verify(folder,d['state'],'selected.pt')
        arrays = c.load(folder,d['predictions'],'validation.npz')
        val = self.pop.indices['validation']
        return selected,arrays,check_predictions(key,val,arrays)

    def selection(self,key,checked,*,deploy=False):
        selected,arrays,replayed = self._selection_payload(key,checked,deploy=deploy)
        check_metrics(key,selected['data']['validation'],replayed,sealed=False)
        return selected,arrays

    def verify(self,key,checked):
        if key not in checked:
            selected,pred,replayed = self._selection_payload(key,checked)
            parents = {'selected':selected['content_hash']}
            bank = None
            if not FITS[key].student:
                bank = self.read(key,'bank','BANK',parents,('id','proof','cache','index'))
                b = bank['data']
                c.require(b['id']==key and b['index']==self.pop.fingerprints['train'] and
                          (b['cache'] is not None)==(key in self.warm),'Bank binding differs')
                if b['cache']:
                    banks.verify(self.pop.indices['train'],c.load(self.folder(key),b['cache'],'bank.npz'),b['proof'])
                parents = dict(parents,bank=bank['content_hash'])
            fit = self.read(key,'fit','FIT',parents,('id','replay','deployable'))
            c.require(fit['data']==dict(id=key,replay=c.array_hash('logits',pred['logits']),
                       deployable=FITS[key].student or key=='M0HLT'),f'{key}: invalid replay result')
            check_metrics(key,selected['data']['validation'],replayed,sealed=True)
            if FITS[key].student:
                students.Deployment(self.state(key,selected))
            checked[key] = dict(fit=fit,bank=bank,selected=selected)
        return checked[key]

    def state(self,key,selected):
        return restart.load(self.folder(key),selected['data']['state'],'selected.pt')

    def create(self,key,checked):
        state = self.state('COMMON',checked['COMMON']['selected']) if key in FROZEN else None
        return students.build_fit(FITS[key],state)

    def store(self,key,role,**kwargs):
        return population.prepare(self.pop,FITS[key],role,workers=self.workers,**kwargs)

    def cold(self,key,checked,devices):
        print('Rebuilding unique TRAIN bank',key,flush=True)
        train = self.store(key,'train')
        model = self.create(key,checked)
        native.restore(model.selected,self.state(key,checked[key]['selected']))
        model.to(devices[0])
        values = training.predict(model,train,devices,export=True)
        return banks.generate(key,train,values)

    def materialize(self,key,checked,devices):
        loaded = {}
        for parent in FITS[key].parents:
            if parent=='COMMON' and key in FROZEN:
                continue
            data = checked[parent]['bank']['data']
            if data['cache']:
                arrays = c.load(self.folder(parent),data['cache'],'bank.npz')
            else:
                c.require(parent not in self.warm and placement.family(parent)==placement.family(key),
                          'Cannot regenerate missing persistent or cross-family bank '+parent)
                arrays,proof = self.cold(parent,checked,devices)
                c.require(proof==data['proof'],'Cold export did not reproduce '+parent)
            loaded[parent] = banks.verify(self.pop.indices['train'],arrays,data['proof'])
        return loaded

    def replay(self,key,devices):
        """Independent restart of the selected inference path. No student TRAIN target access."""
        checked = {}
        deploy = FITS[key].student or key=='M0HLT'
        selected,arrays = self.selection(key,checked,deploy=deploy)
        state = self.state(key,selected)
        if deploy:
            model = students.Deployment(state)
            val = self.store(key,'validation',deploy=True)
        else:
            model = self.create(key,checked)
            native.restore(model.selected,state)
            moments = None
            if key=='T02':
                binding = c.parse(self.folder(key)/'parents.json')
                moments = binding['data']['train']['statistics']['tree']
            val = self.store(key,'validation',moments=moments)
        expected = c.read(self.folder(key)/'parents.json','PARENTS',self.scope,self.source)
        c.require(val.signature()==expected['data']['validation'],'Replay input changed')
        actual = training.predict(model.to(devices[0]),val,devices)['logits']
        expected = arrays['logits']
        digest = c.array_hash('logits',actual)
        if digest != c.array_hash('logits',expected):
            c.require(actual.shape==expected.shape and actual.dtype==expected.dtype,
                      f'Independent replay differs for {key}: logit layout changed')
            different = np.count_nonzero(actual.view(np.uint32)!=expected.view(np.uint32))
            maximum = np.max(np.abs(actual.astype(np.float64)-expected))
            raise ValueError(f'Independent replay differs for {key}: {different}/{expected.size} '
                             f'logits differ bitwise, max absolute difference {maximum:.9g}')
        return digest

    def execute(self,key,devices,*,replay_command=None,guard=None,segment=None):
        from . import segments
        if key==segments.KEY and 'recovery' in self.spec['data'].get('resources',{}):
            c.require(self.scope=='development_validation' and segment is not None,
                      'Reviewed CONCAT segment required')
        folder = self.folder(key)
        with restart.exclusive(folder):
            checked = {}
            if segment is not None:
                c.require(key==segments.KEY,'Unexpected segmented fit')
                if segment!=segments.FIRST:
                    segments.verify(self,segment)
                else:
                    c.require(not (folder/'fit.json').exists(),'CONCAT already published')
            if (folder/'fit.json').exists():
                self.verify(key,checked)
                self._retire_complete(key,checked)
                return checked[key]['fit']
            parents = self.lineage(key,checked)
            if guard:
                guard()
            print('Building fit',key,'parents',list(parents),flush=True)
            self.write(key,'dependencies','DEPENDENCIES',parents,id=key,inputs=FITS[key].record())
            loaded = self.materialize(key,checked,devices)
            train = self.store(key,'train')
            val = self.store(key,'validation',moments=train.stats.get('tree'))
            base = banks.attach(FITS[key],train,loaded,devices[0])
            del loaded
            model = self.create(key,checked).to(devices[0])
            binding = self.write(key,'parents','PARENTS',parents,id=key,train=train.signature(),
                                 validation=val.signature(),seeds=model.seeds)
            journal = self.journal(key,{'binding':binding['content_hash']})
            if segment is None:
                winner = training.train(model,train,val,base,journal,devices,before_commit=guard)
            else:
                winner = segments.train(model,train,val,base,journal,devices,segment,guard)
                if segment==segments.FIRST:
                    return winner
            if guard:
                guard()
            best = winner['epoch']
            pred = dict(logits=winner['logits'].numpy(),identities=val.ids,labels=val.labels)
            # All durable files are no-replace. Existing bytes must be identical on export retry.
            selected = self.write(key,'selected','SELECTED',
                dict(tip=journal.chain[-1]['content_hash'],epoch=journal.chain[best-1]['content_hash']),
                id=key,epoch=best,state=restart.save(folder/'selected.pt',winner['selected']),
                predictions=c.arrays(folder/'validation.npz',pred),validation=winner['validation'])
            refs = {'selected':selected['content_hash']}
            if not FITS[key].student:
                native.restore(model.selected,winner['selected'])
                values = training.predict(model,train,devices,export=True)
                outputs,proof = banks.generate(key,train,values)
                cache = c.arrays(folder/'bank.npz',outputs) if key in self.warm else None
                doc = self.write(key,'bank','BANK',refs,id=key,proof=proof,cache=cache,
                                 index=self.pop.fingerprints['train'])
                refs['bank'] = doc['content_hash']
                del values,outputs
            replay_hash = c.array_hash('logits',pred['logits'])
            del model,train,val,base,winner
            gc.collect()
            if devices[0].type=='cuda':
                torch.cuda.empty_cache()
            if replay_command:
                subprocess.run(replay_command,check=True)
            else:
                c.require(self.scope=='technical' and devices[0].type=='cpu','Need independent replay')
                self.replay(key,devices)
            fit = self.write(key,'fit','FIT',refs,id=key,replay=replay_hash,
                             deployable=FITS[key].student or key=='M0HLT')
            self.verify(key,checked)
            journal.retire(True)
            return fit

    def _retire_complete(self,key,checked):
        parent = self.lineage(key,checked)
        obj = self.read(key,'parents','PARENTS',parent,('id','train','validation','seeds'))
        journal = self.journal(key,{'binding':obj['content_hash']})
        journal.scan(self.pop.indices['train'])
        journal.retire(True)
