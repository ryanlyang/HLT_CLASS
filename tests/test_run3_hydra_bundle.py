"""Optional authenticated development bundle checks. No final-test source needed."""
from pathlib import Path
import os

import numpy as np
import pytest

from hlt_classification.run3_hydra import population, registry, views, targets, graphs, sets
from hlt_classification.run3_pilot import sampling

pytestmark = pytest.mark.skipif(not os.environ.get('R3H_BUNDLE'),reason='Requires the pinned local pilot')


def test_registered_boundary_views_and_sampling():
    cfg = registry.recipe()
    pop = population.register(Path(os.environ['R3H_BUNDLE']),cfg)
    print(pop.fingerprints)
    assert [len(pop.plans[k]) for k in ('train','validation')]==[32,11]
    train = pop.indices['train']
    for epoch in (1,2,15):
        proof = sampling.evidence(train,cfg,epoch)
        sampling.validate_evidence(proof,cfg,epoch)
        assert proof['class_exposures']==[100000]*6
        assert len(sampling.order(train,cfg,epoch)[4687*128:])==64
    for role,jobs in pop.plans.items():
        offset = 0
        for row,ix in jobs:
            edge = np.array([0,len(ix)-1])
            ids = pop.indices[role].ids[offset+edge].astype(str).tolist()
            a = views.pilot.unpack(population.columns(pop.bundle/row['path']),ix[edge])
            offset += len(ix)
            for view,original in [('scouting',views.pilot.scouting),('offline',views.pilot.offline),
                                  ('concat',views.pilot.concat),('de050',lambda a:views.pilot.de050(a,ids))]:
                groups,side = views.build(view,a,ids)
                assert not side
                for x,y in zip(groups,original(a),strict=True):
                    for name in ('features','vectors','mask'):
                        assert np.array_equal(getattr(x,name),getattr(y,name))
            if role=='train':
                for view in ('frozen','scout_sv_match','t02','context','extra'):
                    inputs,_ = population.construct(view,a,ids)
                    assert inputs
                for physical in (*registry.SUMMARY,*registry.LOCAL,*sets.SETS):
                    _,y = population.construct('scouting',a,ids,physical)
                    (sets.normalize if physical in sets.SETS else targets.normalize)(physical,y)


def test_production_reader_and_stripped_replay_inputs(monkeypatch):
    """Use real jets from multiple files, including both signals and QCD."""
    pop = population.register(Path(os.environ['R3H_BUNDLE']),registry.recipe(True))
    # Restrict only this fixture. The compute-node admission still requires every mini row.
    for role,requests in pop.plans.items():
        sizes = np.array([len(ix) for _,ix in requests])
        n = sizes.cumsum()-sizes
        positions = [0,len(requests)-1]
        take = np.concatenate([n[j]+np.arange(min(sizes[j],8)) for j in positions])
        rows = pop.indices[role]
        pop.plans[role] = [(requests[j][0],requests[j][1][:8]) for j in positions]
        pop.indices[role] = population.Index(role,rows.ids[take],rows.labels[take])
    spec = registry.FITS['R08']
    train = population.prepare(pop,spec,'train',workers=2)
    assert train.targets.keys()=={'F','F_mask','N','N_mask','V','V_mask'}
    assert train.stats['constant_train_reference']['loss']>0
    for k in ('M0HLT','OFFLINE','DE050','CONCAT','T02','SCOUT_SV_MATCH','FROZEN','R04'):
        data = population.prepare(pop,registry.FITS[k],'train')
        assert data.signature()['index']==train.proof()
        if k in ('M0HLT','R04'):
            assert data.signature()['inputs']==train.signature()['inputs']
    reader = population.columns
    reads = []
    def checked(path,scouting,offline,sv):
        assert scouting and not offline and not sv
        reads.append(path)
        return reader(path,scouting,offline,sv)
    monkeypatch.setattr(population,'columns',checked)
    a = population.prepare(pop,spec,'validation')
    b = population.prepare(pop,spec,'validation',deploy=True)
    assert len(reads)==4 and not a.targets and a.signature()==b.signature()


def test_saved_negative_sv_values():
    from hlt_classification.run3_hydra import stage
    root = Path(os.environ['R3H_BUNDLE'])
    doc = stage.inventory(root,local=True)
    counts = np.zeros(10,np.int64)
    displaced = []
    for row in doc['shards']:
        if row['role']=='train':
            with np.load(root/row['path'],allow_pickle=False) as z:
                ordinary,lost = z['n_cpfcands'].astype(np.int64),z['n_lts'].astype(np.int64)
                n = ordinary+lost
                offsets = np.r_[0,n.cumsum()]
                flag = z['cpfcandlt_isLostTrack']
                pt,sip = z['cpfcandlt_pt_nopuppi'],z['cpfcandlt_btagSip3dSig']
                o = np.arange(len(pt)) < np.repeat(offsets[:-1]+ordinary,n)
                charged = z['scoutpfcand_charge']!=0
                starts = np.r_[0,z['n_scoutpfcands'].astype(np.int64).cumsum()[:-1]]
                counts[:8] += [(z[k]<0).sum() for k in ('sv_normchi2','sv_mass')]+[
                    len(pt), (o & (flag==1)).sum(), np.add.reduceat(o & (flag==1),offsets[:-1]).astype(bool).sum(),
                    (~o & (flag==0)).sum(), (ordinary==0).sum(), (np.add.reduceat(charged,starts)==0).sum()]
                for i,j,m in zip(offsets,offsets[1:],ordinary):
                    slots = np.argsort(-pt[i:j],kind='stable')[:90]
                    changed = min(m,90)-(slots<m).sum()
                    counts[8] += changed>0
                    counts[9] += changed
                    displaced.append((sip[i:j][slots]>5).sum())
    assert counts.tolist()==[10757,1,23461230,76430,61159,0,0,77,8868,46879]
    assert (np.sum(displaced),np.median(displaced),max(displaced),displaced.count(0))==(4851716,7,68,10920)
