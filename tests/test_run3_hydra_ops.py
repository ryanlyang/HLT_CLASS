"""Offline tests of the exact scheduler argument vectors, scopes and failure protocols."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import hashlib
import sys
import subprocess

import numpy as np
import pytest
import torch

from test_run3_hydra_cycle import tiny, CPU
from hlt_classification.run3_hydra import (registry as reg, host_memory as hm, campaign as cp, cli, contracts as c, scheduler as s,
    resources as r, stage, restart, workflow, training, qualification, native, site, banks, placement, population)


def hardware(key):
    family = placement.family(key)
    model,cap = placement.DEVICES[family]
    return dict(family=family,names=['NVIDIA '+model]*4,capability=list(cap),
                driver=[placement.pools()['drivers'][family]],runtime='11.8',transport=dict(
                    devices=[f'cuda:{i}' for i in range(4)],reduction='0+1+2+3',peer_copy=False))


def local(root,tech=False,mode='operator'):
    limits = r.quota(36*r.GIB,100000,3,2880,196608,'cpu')
    return cp.bind(root,cp.TECH if tech else cp.SCIENCE,dict(project='/tmp/code',commit='1'*40),
                   {},'/tmp/bundle',SimpleNamespace(fingerprints={}),limits,mode,r.technical(limits),{})


def test_design_lock():
    filename = 'RUN3_SCOUTING_OFFLINE_SUPERVISION_HYDRA_IMPLEMENTATION_PLAN.md'
    plan = (Path(__file__).resolve().parents[1]/'docs/plans'/filename).read_text(encoding='utf8')
    values = json.loads(plan.split('```json\n',1)[1].split('```',1)[0],object_pairs_hook=reg.unique)
    assert reg.compile_registry(values)==reg.FITS
    ids = set()
    for key,fit in reg.FITS.items():
        assert set(fit.parents)<=ids
        ids.add(key)
        if fit.student:
            assert fit.parents[:3]==reg.CORE
            total = sum(w for k,w in fit.terms)
            expected = dict(R00=0,C03=2,M01=20,M03=22,M06=20,M08=30,M13=20,M15=22)
            if key.startswith(('R06','R07','R08')):
                assert float(total)=={'':2,'W0p5':.5,'W05':5,'W10':10,'W30':30}[key.partition('_')[2]]
            else:
                assert total==expected.get(key,10)
    assert len(ids)==60 and len(reg.SLOTS)==15 and len(r.PROFILES)==48
    assert len(cp.tasks(cp.TECH))==111
    for field in ('producers','students'):
        data = reg.design()
        data[field] = dict(reversed(list(data[field].items())))
        with pytest.raises(ValueError):
            reg.compile_registry(data)
    obj = reg.design()
    obj['students']['R01'][1]['sv_summary']='1'
    with pytest.raises(ValueError):
        reg.compile_registry(obj)


def test_hardware_blocks_and_tiers(tmp_path):
    p = placement.policy()
    assert p['contract']=='SCOUTING_RUN3_HYDRA_PLACEMENT/v3'
    assert p['drivers']=={'1080ti':'580.196.07','2080ti':'615.71.09'}
    assert list(p['family'].values()).count('1080ti')==list(p['family'].values()).count('2080ti')==30
    assert all(p['family'][k]=='1080ti' for k in (*reg.LADDER,'R00','C03','R08'))
    assert all(placement.family(k)==placement.family(cp.TASK+r.profile(k)) for k in reg.FITS)
    placement.verify_cache(reg.LADDER)
    for key in reg.LADDER:
        with pytest.raises(ValueError,match='Missing persistent'):
            placement.verify_cache(set(reg.LADDER)-{key})
    for bad in ('OFFLINE','R00'):
        with pytest.raises(ValueError,match='Invalid teacher cache'):
            placement.verify_cache([*reg.LADDER,bad])
    for k,f in reg.FITS.items():
        assert all(parent in reg.LADDER or placement.family(parent)==placement.family(k)
                   for parent in f.parents)
    spec = local(tmp_path,tech=True)
    for k in cp.tasks(cp.TECH):
        cmd = cp.command(spec,k,1)
        if k=='accept':
            assert not any(x.startswith(('--gres','--exclude')) for x in cmd)
            continue
        assert '--gres='+p['gres'][placement.family(k)] in cmd
        assert ('--mem=114688M' if k.startswith(cp.TASK) else '--mem=98304M') in cmd
    for k,f in placement.MECHANICS.items():
        a = hardware(k)
        placement.verify_hardware(a,f,p)
        alternate = next(v for v in placement.BUILDS[f] if v!=a['driver'][0])
        with pytest.raises(ValueError,match='driver mismatch'):
            placement.verify_hardware(dict(a,driver=[alternate]),f,p)
        for mutation in [dict(names=a['names'][:3]),dict(capability=[9,0]),dict(runtime='11.2'),
                         dict(driver=['x','y']),dict(transport={}),dict(family='other')]:
            with pytest.raises(ValueError):
                placement.verify_hardware({**a,**mutation},f,p)
    for ram in range(96,193,16):
        b = ram*r.GIB*85//100
        assert r.memory(b)==ram*1024 and r.memory(b+1)==(ram+16)*1024
    with pytest.raises(ValueError):
        r.quota(38*r.GIB,100000,7,2880,196608,'compute')
    with pytest.raises(ValueError):
        r.technical(dict(host_mib=98304))


def test_cross_family_bank_loss_cannot_fall_back_to_inference(tmp_path,monkeypatch):
    run = tiny(tmp_path,monkeypatch)
    monkeypatch.setattr(run,'cold',lambda *args:pytest.fail('Attempted cross-family inference'))
    assert placement.family('OFFLINE')!=placement.family('M03')
    checked = {'OFFLINE':dict(bank=dict(data=dict(cache=None)))}
    with pytest.raises(ValueError,match='Cannot regenerate'):
        run.materialize('M03',checked,CPU)


def test_reviewed_driver_pools(tmp_path):
    # sinfo inventory, including drained, busy and unmeasured hosts.
    pascal = (1701,1702,1703,1704,1705,1706,1707,1708,1801,1802,1905,1906)
    turing = (1901,1902,1903,1904,2002,2003)
    inventory = ['gpu1601|gpu:geforce_gtx_1080:4','other|(null)']
    inventory += [f'gpu{i}|gpu:geforce_gtx_1080_ti:4' for i in pascal]
    inventory += [f'gpu{i}|gpu:geforce_gtx_2080_ti:8(S:0-1)' for i in turing]
    placement.verify_inventory('\n'.join(inventory))
    for bad in (inventory[:-1],inventory+['gpu9999|gpu:geforce_gtx_1080_ti:4'],['malformed']):
        with pytest.raises(ValueError,match='inventory'):
            placement.verify_inventory('\n'.join(bad))
    policy = placement.policy()
    assert policy['nodes']=={'1080ti':['gpu1703','gpu1708','gpu1801','gpu1802'],
                             '2080ti':['gpu2003']}
    for tech in (False,True):
        spec = local(tmp_path,tech=tech)
        plan = cp.plan(spec)['data']
        assert plan['placement']==policy and plan['recipe']['gpu']==policy['contract']
        for k in [*cp.tasks(spec['scope']),'release']:
            for n in (1,2):
                args = cp.command(spec,k,n)
                exclusions = [arg for arg in args if arg.startswith('--exclude=')]
                if k in r.CPU_TASKS:
                    assert exclusions==[]
                    continue
                family = placement.family(k)
                assert exclusions==['--exclude='+','.join(policy['excluded'][family])]
                eligible = {f'gpu{i}' for i in (pascal if family=='1080ti' else turing)}
                assert eligible-set(exclusions[0].split('=')[1].split(','))==set(policy['nodes'][family])


def survey(**observations):
    readings = {n:'busy' for nodes in placement.INVENTORY.values() for n in nodes}
    return dict(contract=placement.SURVEY,readings={**readings,**observations})


def test_survey_reproduces_december_16_and_catches_drift():
    # Same two builds on Turing, only one high-memory Turing node measured.
    data = survey(gpu1701='unavailable',gpu1708='580.196.07',gpu1801='580.196.07',
                  gpu1802='580.196.07',gpu2003='615.71.09')
    pool = placement.pools(data)
    assert pool['nodes']=={'1080ti':['gpu1708','gpu1801','gpu1802'],'2080ti':['gpu2003']}
    assert pool['prior_observations']=={'1080ti':[],'2080ti':[]}
    busy = placement.pools(survey(gpu1801='580.196.07',gpu1901='620.73.04'))
    assert busy['prior_observations']=={'1080ti':['gpu1703','gpu1708','gpu1802'],'2080ti':['gpu2003']}
    assert 'gpu1901' in pool['excluded']['2080ti']
    data['readings'].update(gpu2002='620.73.04',gpu1903='620.73.04',gpu1703='580.178.04')
    fresh = placement.pools(data)
    assert fresh['nodes']['2080ti']==['gpu1903','gpu2002']
    assert fresh['drivers']['2080ti']=='620.73.04'
    assert 'gpu1703' in fresh['excluded']['1080ti']
    with pytest.raises(ValueError,match='driver mismatch'):
        placement.verify_hardware(hardware('T02'),'2080ti',fresh)
    placement.verify_hardware(dict(hardware('T02'),driver=['620.73.04']),'2080ti',fresh)
    data['readings'].update(gpu2002='unavailable',gpu2003='777.12.34')
    with pytest.raises(ValueError,match='192 GiB'):
        placement.pools(data)
    for bad in (survey(gpu9999='580.196.07'),survey(gpu1703='busy\n'),dict(contract='x',readings={})):
        with pytest.raises(ValueError):
            placement.pools(bad)


def test_survey_can_use_every_measured_node_without_empty_exclusion():
    data = survey(**{n:placement.BUILDS[f][0] for f,ns in placement.INVENTORY.items() for n in ns})
    pool = placement.pools(data)
    for f in placement.GRES:
        assert not pool['excluded'][f] and not pool['prior_observations'][f]
        assert placement.gpu_args(f,pool)==['--gres='+placement.GRES[f]]
    assert all('--exclude=' not in cmd for cmd in placement.probe_commands(pool))


def test_driver_discovery_uses_one_card_only_on_schedulable_hosts(monkeypatch):
    rows = []
    for f,nodes in placement.INVENTORY.items():
        for n in nodes:
            state = {'gpu1703':'mix','gpu2002':'idle','gpu2003':'idle','gpu1701':'drain'}.get(n,'alloc')
            rows.append(f"{n}|{placement.GRES[f]}(S:0-1)|{state}|257000|12")
    monkeypatch.delenv('SLURM_JOB_ID',raising=False)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**kw:'\n'.join(rows))
    calls = []
    def fake(argv,**kw):
        n = argv[argv.index('-w')+1]
        calls.append(n)
        assert argv[:2]==['srun','--immediate=15'] and kw['stdin']==subprocess.DEVNULL
        assert any(arg.startswith('--gres=gpu:') and arg.endswith(':1') for arg in argv)
        if n=='gpu2002':
            return subprocess.CompletedProcess(argv,1,'','Requested nodes are busy')
        m,v = ('GTX 1080','580.196.07') if n=='gpu1703' else ('RTX 2080','615.71.09')
        return subprocess.CompletedProcess(argv,0,n+'\n'+f'NVIDIA GeForce {m} Ti, {v}\n'*4,'')
    monkeypatch.setattr(subprocess,'run',fake)
    result = placement.survey_drivers()
    assert sorted(calls)==['gpu1703','gpu2002','gpu2003']
    assert result['readings']['gpu2002']=='busy' and result['readings']['gpu1701']=='unavailable'
    assert placement.pools(result)['nodes']['2080ti']==['gpu2003']
    monkeypatch.setenv('SLURM_JOB_ID','1')
    with pytest.raises(ValueError,match='outside an allocation'):
        placement.survey_drivers()


@pytest.mark.parametrize('text',[
    'gpu9999\nNVIDIA GeForce GTX 1080 Ti, 580.196.07',
    'gpu1703\nNVIDIA GeForce RTX 2080 Ti, 620.73.04',
    'gpu1703\nGeForce GTX 1080 Ti, 580.196.07\nGeForce GTX 1080 Ti, 580.178.04',
    'gpu1703\nGeForce GTX 1080 Ti, not-a-version'])
def test_driver_survey_rejects_wrong_host_card_and_ambiguous_versions(text,monkeypatch):
    monkeypatch.setattr(subprocess,'run',lambda *a,**kw:subprocess.CompletedProcess([],0,text,''))
    with pytest.raises(ValueError,match='survey'):
        placement._read_driver('gpu1703','1080ti')


def test_all_operator_probes():
    cmds = placement.probe_commands()
    assert len(cmds)==15 and all(cmd[:2]==['sbatch','--test-only'] for cmd in cmds)
    assert not any(x.startswith('--exclude') for x in cmds[0])
    for family in placement.GRES:
        assert sum(all(arg in cmd for arg in placement.gpu_args(family)) for cmd in cmds)==7
    for label in ('geforce_gtx_1080_ti','geforce_gtx_2080_ti'):
        assert {arg for cmd in cmds if '--gres=gpu:'+label+':4' in cmd
                for arg in cmd if arg.startswith('--mem=')}=={f'--mem={k*1024}M' for k in range(96,193,16)}
    records = [dict(command=cmd,code=0) for cmd in cmds]
    placement.verify_probes(records)
    for rows in (records[:-1],records[::-1],records[:-1]+[dict(command=cmds[-1],code=1)],
                 records[:-1]+[dict(command=cmds[-1][1:],code=0)]):
        with pytest.raises(ValueError):
            placement.verify_probes(rows)


@pytest.mark.parametrize('center',[True,False])
def test_chunked_bank_normalization_exact(center):
    x = np.random.default_rng(272).normal(size=(8201,6 if center else 128)).astype(np.float32)
    x[:,0] = 1.
    actual = banks.normalized(x,center)
    if center:
        x = x.astype(np.float64)
        x -= x.mean(1,keepdims=True)
        mu,scale = np.zeros(1),np.array([max(.001,np.sqrt(np.square(x).mean()))])
    else:
        mu = x.mean(axis=0,dtype=np.float64)
        scale = np.maximum(.001,x.std(axis=0,dtype=np.float64))
    expected = ((x-mu)/scale).astype(np.float32),mu,scale
    for a,b in zip(actual,expected,strict=True):
        assert c.array_hash('check',a)==c.array_hash('check',b)


def test_loader_preserves_shard_order_and_tail(monkeypatch):
    monkeypatch.setattr(population,'columns',lambda *args:None)
    monkeypatch.setattr(population.native,'unpack',lambda source,ix:ix)
    ix = np.arange(513)[::-1]
    ids = ix.astype('S64')
    def build(view,a,names,physical):
        assert names==a.astype(str).tolist() and len(a)<=256
        return dict(x=a[:,None]),dict(aux=(a%3).astype(np.float32))
    monkeypatch.setattr(population,'construct',build)
    request = None,'scouting',ix,ids,'aux'
    arrays,targets = population._shard(request)
    assert np.array_equal(arrays['x'][:,0],ix) and np.array_equal(targets['aux'],ix%3)
    monkeypatch.setattr(population,'construct',lambda view,a,*args: (dict(x=a if len(a)>1 else a.astype(float)),{}))
    with pytest.raises(ValueError,match='Changed shard layout'):
        population._shard(request)


def test_preview_is_scoped_no_submission(tmp_path,monkeypatch):
    monkeypatch.setattr(subprocess,'run',lambda *args,**kw:pytest.fail('unexpected submission'))
    p = cli.preview()['plan']['data']
    assert len(p['commands'])==61
    for key,cmd in p['commands'].items():
        actual = [x for x in cmd if x.startswith('--gres=')]
        assert actual==([] if key=='report' else ['--gres='+placement.GRES[placement.family(key)]])
        assert '--ntasks=1' in cmd and '--export=NONE' in cmd and '--cpus-per-task=8' in cmd
        assert cmd[-2:]==[key,'1']
        assert all('\\' not in arg for arg in cmd)
    spec = local(tmp_path)
    with pytest.raises(ValueError):
        s.advance(spec,approval='bad')
    assert not (tmp_path/'approval.json').exists()
    assert '--dependency=afterany:1:2' in cp.command(spec,'release',1,['1','2'])


def test_immutable_envelopes_and_payload(tmp_path):
    obj = c.record('PROOF','technical','b'*64,dict(c='a'*64),k=5)
    f = tmp_path/'proof.json'
    c.publish(f,obj)
    c.publish(f,obj)
    with pytest.raises(ValueError):
        c.read(f,'PROOF','development_validation','b'*64)
    with pytest.raises(ValueError):
        c.read(f,'PROOF','technical','b'*64,dict(c='c'*64))
    with pytest.raises(ValueError):
        c.publish(f,dict(obj,data={}))
    f.write_text('{"x":1,"x":2}')
    with pytest.raises(ValueError):
        c.parse(f)
    p = tmp_path/'payload.npz'
    v = c.arrays(p,{'a':np.arange(8)})
    p.write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        c.load(tmp_path,v)
    with pytest.raises(ValueError):
        c.verify(tmp_path,{'name':'../x'})


def test_host_peak_excludes_shared_counter(tmp_path,monkeypatch):
    job = '364795'
    shared = tmp_path/'system.slice/slurmd.service'
    shared.mkdir(parents=True)
    (shared/'memory.peak').write_text('261073915904')
    current = tmp_path/'membership'
    monkeypatch.setenv('SLURM_JOB_ID',job)
    current.write_text('0::/system.slice/slurmd.service\n7:freezer:/slurm/uid_42/job_364795/step_batch\n')
    with pytest.raises(ValueError,match='job-scoped'):
        hm.read(current,tmp_path)
    # A shared v2 service can coexist with a job-specific v1 memory hierarchy.
    parent = tmp_path/'memory/slurm/uid_42/job_364795'
    parent.mkdir(parents=True)
    peak = parent/'memory.max_usage_in_bytes'
    peak.write_text('123456')
    (parent/'memory.use_hierarchy').write_text('1')
    with current.open('a') as out:
        out.write('2:memory:/slurm/uid_42/job_364795/step_batch/task_0\n')
    row = hm.read(current,tmp_path)
    assert row['job']==job and row['peak_bytes']==123456 and Path(row['path'])==peak
    (parent/'memory.use_hierarchy').write_text('0')
    with pytest.raises(ValueError,match='hierarchy'):
        hm.read(current,tmp_path)


def test_host_peak_covers_job_not_just_main_task(tmp_path,monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID','123')
    job = tmp_path/'system.slice/slurmstepd.scope/job_123'
    leaf = job/'step_batch/user/task_0'
    leaf.mkdir(parents=True)
    (leaf/'memory.peak').write_text('1024')
    current = tmp_path/'membership'
    current.write_text('0::/system.slice/slurmstepd.scope/job_123/step_batch/user/task_0\n')
    peak = job/'memory.peak'
    with pytest.raises(ValueError,match='job-scoped'):
        hm.read(current,tmp_path)
    for invalid in ('0','-10','not a peak'):
        peak.write_text(invalid)
        with pytest.raises(ValueError):
            hm.read(current,tmp_path)
    peak.write_text('131072')
    row = hm.read(current,tmp_path)
    assert row['peak_bytes']==131072 and Path(row['path'])==peak
    for wrong in ('12','1234',''):
        monkeypatch.setenv('SLURM_JOB_ID',wrong)
        with pytest.raises(ValueError):
            hm.read(current,tmp_path)


def test_shared_hydra_v1_process_bound(tmp_path,monkeypatch):
    # Actual layout from 364915, excluding controllers unrelated to the decision.
    current = tmp_path/'membership'
    layout = ('12:freezer:/slurm_gpu1702/uid_140479753/job_364915/step_batch\n'
              '10:memory:/system.slice/slurmd.service\n'
              '0::/system.slice/slurmd.service\n')
    current.write_text(layout)
    shared = tmp_path/'memory/system.slice/slurmd.service'
    shared.mkdir(parents=True)
    (shared/'memory.max_usage_in_bytes').write_text('261491081216')
    job = '364915'
    monkeypatch.setenv('SLURM_JOB_ID',job)
    monkeypatch.setattr(hm,'_identity',lambda:('gpu1702',140479753))
    monkeypatch.setattr(hm,'_rss',lambda:(16*1024**2,0))
    start = hm.read(current,tmp_path)
    assert start['contract']==hm.PROCESS_BOUND and 'peak_bytes' not in start
    limits = dict(host_mib=196608)
    assert r.check_host_budget(start,job,limits,startup=True)==50*r.GIB
    with pytest.raises(ValueError,match='process memory'):
        r.check_host_budget(start,job,limits)
    monkeypatch.setattr(hm,'_rss',lambda:(20*1024**2,3*1024**2))
    with hm.capture_loaders():
        hm._POOLS.get().extend([[dict(pid=i,vmhwm_kib=3*1024**2)] for i in range(1,7)])
        row = hm.read(current,tmp_path)
    assert r.check_host_budget(row,job,limits)==(20+4*3+32+2)*r.GIB
    assert cp.design()['host_memory']==cp.plan(local(tmp_path,tech=True))['data']['host_memory']==hm.policy()
    for field,value in [('bound_bytes',1),('self_kib',0),('workers',1),('node','gpu1703'),
                        ('uid',42),('largest_child_kib',-1),('reserve_gib',{}),('peak_bytes',1),
                        ('loader_peak_kib',1),('loader_pools',row['loader_pools'][:-1]),
                        ('contract','SCOUTING_RUN3_HYDRA_PROCESS_BOUND/v1')]:
        with pytest.raises(ValueError):
            r.check_host_budget(dict(row,**{field:value}),job,limits)
    for old,new in [('gpu1702','gpu1703'),('140479753','42'),('364915','364916'),
                    ('step_batch','step_0'),('slurmd.service','other.service'),
                    ('0::','8:devices:'),('10:memory:','10:cpuset:')]:
        current.write_text(layout.replace(old,new))
        with pytest.raises(ValueError):
            hm.read(current,tmp_path)
    monkeypatch.setattr(hm,'read',lambda:row)
    assert hm.final(start)==row
    with pytest.raises(ValueError,match='reset'):
        hm.final(dict(start,self_kib=21*1024**2,bound_bytes=53*r.GIB))


@pytest.mark.parametrize('job,kib,old_gib',[('365050',31368692,224),('365051',33097356,240)])
def test_hydra_child_accounting_regression(job,kib,old_gib,monkeypatch,tmp_path):
    # The first two counters are from the failed jobs. The individual 2 GiB
    # loader values are synthetic since v1 never measured those processes.
    node = 'gpu1801' if job=='365050' else 'gpu2003'
    path = tmp_path/'membership'
    path.write_text(f'12:freezer:/slurm_{node}/uid_42/job_{job}/step_batch\n'
                    '10:memory:/system.slice/slurmd.service\n0::/system.slice/slurmd.service\n')
    monkeypatch.setenv('SLURM_JOB_ID',job)
    monkeypatch.setattr(hm,'_identity',lambda:(node,42))
    monkeypatch.setattr(hm,'_rss',lambda:(kib,kib))
    limits = dict(host_mib=196608)
    assert r.memory(5*kib*1024+34*r.GIB)==old_gib*1024
    with hm.capture_loaders():
        pools = hm._POOLS.get()
        pools.extend([[dict(pid=i,vmhwm_kib=2*1024**2) for i in range(1,5)] for _ in range(6)])
        row = hm.read(path,tmp_path)
        peak = r.check_host_budget(row,job,limits)
        assert peak==kib*1024+42*r.GIB and r.memory(peak)==96*1024
        monkeypatch.setattr(hm,'_rss',lambda:(kib,kib+1024))
        assert r.check_host_budget(hm.read(path,tmp_path),job,limits)==peak+r.MIB
        pools[0][0]['vmhwm_kib'] = 40*1024**2
        with pytest.raises(ValueError,match='requires'):
            r.check_host_budget(hm.read(path,tmp_path),job,limits)


def test_loader_receipts_and_units(tmp_path,monkeypatch):
    import multiprocessing
    ctx = multiprocessing.get_context('spawn')
    path = tmp_path/'status'
    path.write_text('VmRSS: 128 kB\nVmHWM:\t 256 kB\n')
    assert hm._vmhwm(path)==256
    for value in ('','VmHWM: 1 MB','VmHWM: 0 kB','VmHWM: 1 kB\nVmHWM: 2 kB'):
        path.write_text(value)
        with pytest.raises(ValueError,match='VmHWM'):
            hm._vmhwm(path)
    monkeypatch.setattr(hm,'read',lambda:dict(contract=hm.PROCESS_BOUND))
    with hm.capture_loaders():
        for slots in ([0,0],[123,0],[123,20,123,10],[123,20,0,10]):
            with pytest.raises(ValueError,match='loader'):
                with hm.loader_options(ctx,4) as options:
                    options['initargs'][0][:len(slots)] = slots
        assert hm._POOLS.get()==[]
        with hm.loader_options(ctx,4) as options:
            options['initargs'][0][:4] = [123,10,456,17]
        assert hm._loader_peak(hm._POOLS.get())==17
        monkeypatch.setattr(hm,'read',lambda:dict(contract=hm.JOB_MEMORY))
        with hm.loader_options(ctx,4) as options:
            assert options=={}
    assert hm._POOLS.get() is None


def test_shared_memory_mechanics_requires_reaped_loader(tmp_path,monkeypatch):
    run = SimpleNamespace(scope=cp.TECH,workers=4,spec=local(tmp_path,tech=True))
    monkeypatch.setenv('SLURM_JOB_ID','364915')
    row = dict(contract=hm.PROCESS_BOUND,job='364915',node='gpu1702',uid=42,
               path='/slurm_gpu1702/uid_42/job_364915/step_batch',
               memory_group=hm.SERVICE,self_kib=1024,largest_child_kib=0,
               workers=4,reserve_gib=hm.RESERVE,bound_bytes=32*r.GIB+r.MIB,
               loader_pools=[],loader_peak_kib=0)
    monkeypatch.setattr(hm,'read',lambda:row)
    monkeypatch.setattr(qualification,'replay_layouts',lambda run:{})
    monkeypatch.setattr(qualification,'parity',lambda run,k:{})
    monkeypatch.setattr(qualification,'continuation',lambda run:{})
    with pytest.raises(ValueError,match='process memory'):
        qualification.mechanics(run)
    run.workers = 5
    with pytest.raises(ValueError,match='concurrency'):
        qualification.mechanics(run)


def test_job_memory_evidence_and_limits():
    job = '364795'
    limits = dict(host_mib=196608)
    folder = '/sys/fs/cgroup/system.slice/slurmstepd.scope/job_'+job
    row = dict(contract=hm.JOB_MEMORY,job=job,path=folder+'/memory.peak',peak_bytes=64*r.GIB)
    assert r.check_host_budget(row,job,limits)==66*r.GIB
    legacy = '/sys/fs/cgroup/memory/slurm/uid_42/job_'+job+'/memory.max_usage_in_bytes'
    assert r.check_host_budget(dict(row,path=legacy),job,limits)==66*r.GIB
    for bad in (None,{},dict(row,job='364796'),dict(row,contract='v0'),dict(row,peak_bytes=True),
                dict(row,peak_bytes=0),dict(row,peak_bytes=1.5)):
        with pytest.raises(ValueError,match='evidence'):
            r.check_host_budget(bad,job,limits)
    for path in (folder+'/step_batch/memory.peak',folder+'/memory.current',
                 folder+'0/memory.peak','/sys/fs/cgroup/system.slice/slurmd.service/memory.peak',
                 '/tmp/job_'+job+'/memory.peak',folder+'/../job_'+job+'/memory.peak'):
        with pytest.raises(ValueError,match='outside'):
            r.check_host_budget(dict(row,path=path),job,limits)
    with pytest.raises(ValueError,match='requires 311296 MiB'):
        r.check_host_budget(dict(row,peak_bytes=261073915904),job,limits)


def test_mechanics_stops_before_layouts_if_host_limit_exceeded(tmp_path,monkeypatch):
    run = SimpleNamespace(scope=cp.TECH,workers=4,spec=local(tmp_path,tech=True))
    monkeypatch.setenv('SLURM_JOB_ID','364795')
    monkeypatch.setattr(hm,'read',lambda:dict(
        contract=hm.JOB_MEMORY,job='364795',peak_bytes=261073915904,
        path='/sys/fs/cgroup/slurm/job_364795/memory.peak'))
    monkeypatch.setattr(qualification,'replay_layouts',lambda run:pytest.fail('Unexpected GPU work'))
    with pytest.raises(ValueError,match='requires 311296 MiB'):
        qualification.mechanics(run)


def test_acceptance_binds_profile_memory_to_its_slurm_attempt(tmp_path,monkeypatch):
    spec = local(tmp_path,tech=True)
    for key in reg.FITS:
        folder = s.root(spec)/'fits'/key
        folder.mkdir(parents=True)
        (folder/'fit.json').touch()
    rows,records = {},{}
    for number,key in enumerate(cp.tasks(cp.TECH)['accept'],1):
        job = str(number)
        rows[key] = dict(job=job)
        counter = dict(contract=hm.JOB_MEMORY,job=job,peak_bytes=64*r.GIB,
                       path=f'/sys/fs/cgroup/slurm/job_{job}/memory.peak')
        records[key] = dict(hardware=hardware(key),output=dict(host_counter=counter,host_peak=66*r.GIB))
    monkeypatch.setattr(workflow,'state',lambda _:rows)
    monkeypatch.setattr(workflow,'outputs',lambda *args:records)
    monkeypatch.setattr(r,'admit',lambda *args:pytest.fail('Unverified memory evidence'))
    key = cp.TASK+r.PROFILES[-1]
    with monkeypatch.context() as ctx:
        ctx.setitem(records['profile-T02'],'hardware',hardware('OFFLINE'))
        with pytest.raises(ValueError,match='Inconsistent technical hardware'):
            workflow.acceptance(spec)
    records[key]['output']['host_peak'] -= 1
    with pytest.raises(ValueError,match='differs from the measured peak'):
        workflow.acceptance(spec)
    records[key]['output'] = records['mechanics']['output']
    with pytest.raises(ValueError,match='foreign job'):
        workflow.acceptance(spec)


def test_admission_and_limits():
    t = dict(startup=2.,build=3.,warmup=16,blocks=[.2,.3,.2,.4],tail=.3,probe=3.,
             validation=12.,commit=8.,replay=9.,export=12.,teardown=1.)
    cache = dict(cold=60.,warm=10.,write=9.,peak_bytes=r.GIB//4)
    def sample(k):
        return dict(runs=[t]*3,selected=4000000,unpublished=5000000,state=20000000,
                    benchmark={'ref':{'bytes':r.GIB//4}},
                    cache=cache if k in reg.SLOTS and k not in reg.CORE else None,
                    devices=[dict(total=11*r.GIB,allocated=4*r.GIB,reserved=6*r.GIB,peak=7*r.GIB)]*4,
                    host_peak=64*r.GIB)
    limits = r.quota(30*r.GIB,50000,3,2880,196608,'test')
    evidence = {k:sample(k) for k in r.PROFILES}
    out = r.admit(evidence,limits,3)
    assert len(out['fits'])==60 and out['cache_bytes']<=2*r.GIB
    assert {'OFFLINE','DE050','CONCAT','M0HLT','FROZEN'}<=set(out['cache'])
    assert out['fits']['R07_W30']==out['fits']['R07']
    assert out['fits']['R00']['minutes']==r.duration(r.forecast(evidence['R00']))
    assert all(row['memory_mib']==96*1024 for row in out['fits'].values())
    # A same-family cold rebuild must leave space for all already held banks.
    larger = {**evidence,'EXTRA':dict(sample('EXTRA'),cache=dict(cache,cold=8.),
                                     host_peak=81*r.GIB)}
    sized = r.admit(larger,limits,3)
    assert 'EXTRA' not in sized['cache']
    assert sized['fits']['EXTRA']['memory_mib']==96*1024
    assert sized['fits']['R09']['memory_mib']==112*1024
    assert sized['fits']['R09']['host_sizing']==dict(profile='R09',profile_bytes=64*r.GIB,
            cold_producers=['EXTRA'],held_bank_bytes=r.GIB,cold_bytes=82*r.GIB)
    larger['EXTRA']['host_peak']=164*r.GIB
    with pytest.raises(ValueError,match='host request'):
        r.admit(larger,limits,3)
    with pytest.raises(ValueError):
        r.admit(evidence,limits,2)
    evidence['Q07']['devices'][0]['peak'] = 10*r.GIB
    with pytest.raises(ValueError):
        r.admit(evidence,limits,4)
    with pytest.raises(ValueError):
        r.choose_cache({'M0HLT':cache},{},budget=1)
    assert r.memory(110*1024*r.MIB)==147456


def test_charge_storage_once(tmp_path,monkeypatch):
    spec = local(tmp_path)
    limits = spec['data']['limits']
    rows = s.state(spec)
    cost = s.reservation(spec,rows,['R00'])
    folder = tmp_path/'fits'/'R00'/'live'
    folder.mkdir(parents=True)
    (folder/'epoch-01.pt').write_bytes(b'abcd')
    assert s.reservation(spec,rows,['R00'])==cost-4
    monkeypatch.setattr(r.shutil,'disk_usage',lambda path:SimpleNamespace(free=limits['reserve']+123))
    r.headroom(tmp_path,limits,123)
    with pytest.raises(ValueError):
        r.headroom(tmp_path,limits,124)


def fake_scheduler(monkeypatch,events):
    def submit(argv,**kwargs):
        job = str(len(events)+1)
        assert kwargs['check'] is False
        values = dict(x.split('=',1) for x in argv if '=' in x)
        events[job] = dict(job=job,name=values['--job-name'],comment=values['--comment'],
                           state='PENDING',code='0:0')
        return SimpleNamespace(stdout=job+';cluster\n',stderr='',returncode=0)
    monkeypatch.setattr(s,'accounting',lambda jobs:{k:events[k] for k in jobs if k in events})
    monkeypatch.setattr(s,'matching_jobs',lambda *args:set(events))
    monkeypatch.setattr(subprocess,'run',submit)
    monkeypatch.setattr(r,'headroom',lambda *args,**kw:dict(free=99))


def test_recovery_and_no_unreviewed_retries(tmp_path,monkeypatch):
    spec = local(tmp_path,tech=True)
    events = {}
    fake_scheduler(monkeypatch,events)
    first = s.advance(spec,approval=s.token(spec))
    assert first['submitted']==list(placement.MECHANICS)
    assert s.status(spec)['tasks']['M0HLT']['missing']==list(placement.MECHANICS)
    with pytest.raises(ValueError):
        s.advance(spec,approval=s.token(spec))
    assert len(events)==2
    events['1']['state']='FAILED'
    events['2']['state']='COMPLETED'
    other = cp.folder_for(spec,'mechanics_2080',1)
    c.publish(other/'result.json',s.record(spec,'RESULT',key='mechanics_2080',attempt=1,output={},
              accepted=c.parse(other/'accepted.json')['content_hash']))
    plan = s.recovery(spec,'mechanics')
    assert plan['data']['next']['data']['attempt']==2
    retry = s.advance(spec,approval='RETRY_'+plan['content_hash'],retry='mechanics')
    assert retry['jobs']==['3']
    events['3']['state']='COMPLETED'
    f = cp.folder_for(spec,'mechanics',2)
    c.publish(f/'result.json',s.record(spec,'RESULT',key='mechanics',attempt=2,output={},
               accepted=c.parse(f/'accepted.json')['content_hash']))
    assert s.advance(spec,approval=s.token(spec))['submitted']==['OFFLINE','M0HLT','CONCAT']
    events['4']['comment']='foreign'
    with pytest.raises(ValueError,match='Slurm job'):
        s.state(spec)


@pytest.mark.parametrize('technical',[True,False])
def test_all_reviewed_waves(tmp_path,monkeypatch,technical):
    """Drive the real journal with fake Slurm and tiny inert artifacts, never call sbatch."""
    events = {}
    fake_scheduler(monkeypatch,events)
    spec = local(tmp_path,technical,'auto')
    limits = r.quota(36*r.GIB,100000,6,2880,196608,'cpu-long')
    spec = cp.bind(tmp_path,spec['scope'],dict(project='/tmp/code',commit='1'*40),{},'/tmp/bundle',
                   SimpleNamespace(fingerprints={}),limits,'auto',r.technical(limits),{})
    graph = cp.tasks(spec['scope'])
    complete = set()
    accepted = s.record(spec,'QUALIFICATION',fixture=True)
    def finish(k,n,value):
        folder = cp.folder_for(spec,k,n)
        acc = c.parse(folder/'accepted.json')
        c.publish(folder/'result.json',s.record(spec,'RESULT',key=k,attempt=n,hardware='mock',output=value,
                  accepted=acc['content_hash']))
        events[acc['data']['job']]['state']='COMPLETED'
    wave = s.advance(spec,approval=s.token(spec))
    n = 0
    while wave['submitted']:
        n += 1
        keys = set(wave['submitted'])
        assert keys.isdisjoint(complete) and len(keys)<=limits['writers']
        families = [placement.family(k) for k in keys if k not in r.CPU_TASKS]
        assert all(families.count(f)<=3 for f in placement.GRES)
        if 'OFFLINE' in keys or (not technical and keys!={'report'}):
            assert sorted(families)==['1080ti']*3+['2080ti']*3
        assert all(set(graph[k])<=complete for k in keys)
        for k in keys:
            out = {}
            if k in reg.FITS:
                obj = s.record(spec,'FIT',id=k)
                c.publish(tmp_path/'fits'/k/'fit.json',obj)
                out = obj['content_hash']
            if k.startswith(cp.TASK) and k[len(cp.TASK):] in reg.SLOTS:
                path = cp.folder_for(spec,k,1)/'benchmark.npz'
                path.write_bytes(b'fixture')
                out = dict(benchmark=dict(ref=c.ref(path)))
            if k=='accept':
                c.publish(tmp_path/'accepted.json',accepted)
                out = accepted['content_hash']
            finish(k,1,out)
        complete.update(keys)
        dep = c.parse(cp.folder_for(spec,'release',n)/'intent.json')['data']['dependencies']
        assert dep==wave['jobs']
        wave = s.advance(spec,helper=n)
        finish('release',n,wave)
    assert complete==set(graph)
    assert n==(22 if technical else 11)
    assert all(v['state']=='done' for v in s.state(spec).values())
    if not technical:
        with pytest.raises(ValueError):
            workflow.retire_profiles(spec)
        return
    monkeypatch.setattr(workflow,'acceptance',lambda x:accepted)
    dry = workflow.retire_profiles(spec)
    assert dry['remaining']==len(reg.SLOTS)*len(b'fixture')
    with pytest.raises(ValueError):
        workflow.retire_profiles(spec,'bad')
    target = cp.folder_for(spec,'profile-Q07',1)/'benchmark.npz'
    target.write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        workflow.retire_profiles(spec,dry['approval'])
    assert len(list(tmp_path.rglob('benchmark.npz')))==len(reg.SLOTS)
    target.write_bytes(b'fixture')
    workflow.retire_profiles(spec,dry['approval'])
    assert workflow.retire_profiles(spec)['remaining']==0
    assert len(list(tmp_path.rglob('fit.json')))==60


def test_numeric_guard():
    values = [torch.tensor([1.,2.]),torch.tensor([torch.finfo(torch.float32).max])]
    training.finite(values,'example')
    for bad in (float('nan'),float('inf'),-float('inf')):
        with pytest.raises(ValueError):
            training.finite([*values,torch.tensor([1.,bad,0.])],'example')


@pytest.mark.parametrize('lost',['before','during','after'])
def test_interrupted_submission(tmp_path,monkeypatch,lost):
    spec = local(tmp_path,tech=True)
    events = {}
    fake_scheduler(monkeypatch,events)
    exchange = subprocess.run
    def submit(argv,**kwargs):
        assert (cp.folder_for(spec,'mechanics',1)/'intent.json').exists()
        if lost=='before':
            raise TimeoutError()
        response = exchange(argv,**kwargs)
        if lost=='during':
            raise TimeoutError()
        response.stdout='contact lost'
        return response
    monkeypatch.setattr(subprocess,'run',submit)
    with pytest.raises((TimeoutError,ValueError)):
        s.advance(spec,approval=s.token(spec))
    assert s.state(spec)['mechanics']['state']=='uncertain'
    with pytest.raises(ValueError):
        s.advance(spec,approval=s.token(spec))
    if events:
        events['2'] = dict(events['1'],job='2')
        with pytest.raises(ValueError,match='exactly one'):
            s.reconcile(spec,'mechanics','1')
        del events['2']
        s.reconcile(spec,'mechanics','1')
        assert s.state(spec)['mechanics']['state']=='active'
    else:
        proof = dict(intent=c.parse(cp.folder_for(spec,'mechanics',1)/'intent.json')['content_hash'],
                     confirmed_not_accepted=True,operator=s.getpass.getuser(),queue_review='clear',accounting_review='clear')
        path = tmp_path/'negative.json'
        c.publish(path,proof)
        s.reject(spec,'mechanics',path,'REJECT_'+c.digest(proof))
        assert s.state(spec)['mechanics']['state']=='failed'


def test_live_accounting_comments_and_terminal_identity(tmp_path,monkeypatch):
    """Hydra records the job comment at completion. In-flight comments come from Slurm."""
    spec = local(tmp_path,tech=True,mode='auto')
    user = s.getpass.getuser()
    prefix = spec['content_hash'][:24]
    for job,key,deps in [('364381','mechanics',[]),('364382','release',['364381'])]:
        folder = cp.folder_for(spec,key,1)
        intent = c.publish(folder/'intent.json',s.propose(spec,key,1,deps))
        s.seal(spec,intent,folder,job)
    views = {
        'sacct':f'364381|{user}|r3h_mechanics||RUNNING|0:0\n364382|{user}|r3h_release||PENDING|0:0\n',
        'squeue':f'364381|{user}|r3h_mechanics|{prefix}-mechanics-1\n364382|{user}|r3h_release|{prefix}-release-1\n',
    }
    calls = []
    def invoke(argv,**kwargs):
        calls.append(argv[0])
        if argv[0]=='squeue':
            assert '--format=%i|%u|%j|%k' in argv and '--user='+user in argv
        return views[argv[0]]
    monkeypatch.setattr(subprocess,'check_output',invoke)
    rows = s.state(spec,persist=True)
    assert calls==['sacct','squeue']
    assert rows['mechanics']['slurm']=='RUNNING' and rows['release']['slurm']=='PENDING'
    assert not list(tmp_path.rglob('outcome.json'))
    good = views['squeue']
    for wrong in [good.replace(prefix,'foreign'),good.replace('r3h_release','other'),
                  good.replace('|'+user+'|','|other|'),good+good,'']:
        views['squeue'] = wrong
        with pytest.raises(ValueError):
            s.state(spec,persist=True)
    views['squeue'] = good
    for state,comment in [('RUNNING','foreign'),('COMPLETED',''),('FAILED','foreign')]:
        views['sacct'] = f'364381|{user}|r3h_mechanics|{comment}|{state}|0:0\n'
        calls.clear()
        with pytest.raises(ValueError,match='364381'):
            s.state(spec,persist=True)
        assert calls==['sacct']
    assert not list(tmp_path.rglob('outcome.json'))
    views['sacct'] = (f'364381|{user}|r3h_mechanics|{prefix}-mechanics-1|FAILED|1:0\n'
                      f'364382|{user}|r3h_release|{prefix}-release-1|FAILED|1:0\n')
    calls.clear()
    rows = s.state(spec,persist=True)
    assert rows['mechanics']['state']==rows['release']['state']=='failed'
    assert calls==['sacct'] and len(list(tmp_path.rglob('outcome.json')))==2


def test_accounting_finishes_during_controller_lookup(monkeypatch):
    user = s.getpass.getuser()
    def run(argv,**kwargs):
        return next(replies)
    monkeypatch.setattr(subprocess,'check_output',run)
    for final in (f'123|{user}|r3h_release|tag|COMPLETED|0:0\n',''):
        replies = iter([f'123|{user}|r3h_release||RUNNING|0:0\n','',final])
        if final:
            assert s.accounting(['123'])['123']==dict(job='123',name='r3h_release',comment='tag',
                                                     state='COMPLETED',code='0:0')
        else:
            with pytest.raises(ValueError,match='123'):
                s.accounting(['123'])


@pytest.mark.parametrize('key',list(placement.MECHANICS))
def test_live_and_historical_reconciliation_and_gpu_contract(tmp_path,monkeypatch,key):
    spec = local(tmp_path,tech=True)
    folder = cp.folder_for(spec,key,1)
    intent = c.publish(folder/'intent.json',s.propose(spec,key,1,[]))
    tag = next(x.split('=',1)[1] for x in intent['data']['argv'] if x.startswith('--comment='))
    job = '315'
    title = 'r3h_'+key
    fields = dict(JobId=job,Comment=tag,Command='/tmp/code/sbatch/run3_hydra_worker.sh',JobName=title,
                  WorkDir='/tmp/code',StdOut=(folder/'slurm-315.out').as_posix(),NumTasks='1',Partition='gpus',
                  NumNodes='1',Account='default',QOS='normal',JobState='RUNNING',
                  NodeList=spec['data']['placement']['nodes'][placement.family(key)][0],
                  TresPerNode='gres/'+placement.GRES[placement.family(key)])
    def invoke(args,**kw):
        if args[0]=='scontrol':
            return ' '.join(f'{k}={v}' for k,v in fields.items())
        if args[0]=='squeue':
            return f'315|{tag}\n'
        assert args[0]=='sacct'
        return f'315|{s.getpass.getuser()}|{title}|{tag}\n'
    monkeypatch.setattr(subprocess,'check_output',invoke)
    assert s.matching_jobs(folder,intent)=={job}
    monkeypatch.setenv('SLURM_MEM_PER_NODE','98304')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','8')
    monkeypatch.setenv('SLURM_JOB_ID',job)
    c.publish(tmp_path/'approval.json',s.record(spec,'APPROVAL',token=s.token(spec)))
    s.seal(spec,intent,folder,job)
    assert s.allocation(spec,key,1)==folder
    with monkeypatch.context() as ctx:
        ctx.setitem(fields,'NodeList','gpu1905')
        with pytest.raises(ValueError,match='driver pool'):
            s.allocation(spec,key,1)
    with monkeypatch.context() as ctx:
        ctx.setitem(fields,'BatchHost','gpu1906')
        with pytest.raises(ValueError,match='driver pool'):
            s.allocation(spec,key,1)
    fields['TresPerNode']='gres/'+next(v for k,v in placement.GRES.items() if k!=placement.family(key))
    with pytest.raises(ValueError,match='typed GPU'):
        s.allocation(spec,key,1)
    fields['TresPerNode']='gres/gpu:geforce_gtx_1080_ti:2'
    with pytest.raises(ValueError,match='typed GPU'):
        s.allocation(spec,key,1)


def test_receiver(tmp_path,monkeypatch):
    # Exercise the exact embedded receiver. No network.
    monkeypatch.setattr(stage,'receive_files',stage.transfer.receive,raising=False)
    payload = b'npz'
    header = (json.dumps([['row',len(payload),hashlib.sha256(payload).hexdigest()]])+'\n').encode()
    digest = hashlib.sha256(header).hexdigest()
    for data in (payload,b''):
        replies = io.StringIO()
        stage.receive(str(tmp_path),digest,32*r.GIB,io.BytesIO(header+data),replies)
        assert replies.getvalue().strip().endswith(digest)
    with pytest.raises(ValueError,match='trailing'):
        stage.receive(str(tmp_path),digest,32*r.GIB,io.BytesIO(header+b'x'),io.StringIO())
    with pytest.raises(ValueError):
        stage.receive(str(tmp_path),'f'*64,32*r.GIB,io.BytesIO(header+payload),io.StringIO())


def test_stage_identity_and_local_roundtrip(tmp_path,monkeypatch,capsys):
    """Run the exact remote command locally with a tiny fixture and no SSH."""
    import shlex
    destination = tmp_path/'remote'
    source = tmp_path/'source'
    source.mkdir()
    key = tmp_path/'test identity'
    key.touch()
    payload = b'binary\x00\xff\n'
    (source/'train_00.npz').write_bytes(payload)
    items = [('train_00.npz',len(payload),hashlib.sha256(payload).hexdigest())]
    monkeypatch.setattr(stage,'DEST',str(destination))
    monkeypatch.setattr(stage,'inventory',lambda *args,**kw:({},items))
    launch = subprocess.Popen
    calls = []
    def simulate_ssh(args,**kw):
        calls.append(args)
        assert args[0]=='ssh' and 'StrictHostKeyChecking=yes' in args
        assert args[-2]=='user@cluster' and str(key) not in args[-1]
        command = shlex.split(args[-1])
        return launch([sys.executable,*command[1:]],**kw)
    monkeypatch.setattr(subprocess,'Popen',simulate_ssh)
    base = ['stage','--bundle',str(source),'--host','user@cluster','--free-bytes',str(20*r.GIB),'--upload']
    with pytest.raises(ValueError,match='identity'):
        cli.dispatch(cli.parser().parse_args(base+['--identity',str(tmp_path/'missing')]),0)
    assert not calls
    for extra in (['--identity',str(key)],[]):
        assert cli.dispatch(cli.parser().parse_args(base+extra),0)==str(destination)
        assert (destination/'train_00.npz').read_bytes()==payload
    assert calls[0][-6:-2]==['-o','IdentitiesOnly=yes','-i',str(key)]
    assert '-i' not in calls[1]
    assert 'Sending 0.' in capsys.readouterr().out


def site_proofs(folder,commit):
    proofs = {}
    for name in ('installed_weaver','site_inventory','read_burst'):
        path = folder/(name+'.log')
        path.write_bytes(name.encode())
        proofs[name] = dict(file=str(path),sha256=c.sha256_file(path),commit=commit,passed=True)
    data = survey()
    report = Path(proofs['site_inventory']['file'])
    report.write_bytes(c.encode(dict(commit=commit,driver_survey=data,requests=[
        dict(command=v,code=0) for v in placement.probe_commands(placement.pools(data))])))
    proofs['site_inventory'].update(sha256=c.sha256_file(report),driver_survey=data)
    proofs['read_burst']['concurrent'] = 3
    return proofs


def test_hydra_site_evidence(tmp_path):
    commit = 'a'*40
    proofs = site_proofs(tmp_path,commit)
    single = {k:proofs[k] for k in ('installed_weaver','site_inventory')}
    assert cp.provenance(single,commit,dict(writers=1))==single
    assert cp.provenance(proofs,commit,dict(writers=3))==proofs
    for k in single:
        with pytest.raises(ValueError,match='evidence keys'):
            cp.provenance({k:single[k]},commit,dict(writers=1))
        for change in (dict(commit='b'*40),dict(passed=False),dict(sha256='0'*64),dict(file='relative')):
            with pytest.raises(ValueError,match='evidence'):
                cp.provenance({**single,k:{**single[k],**change}},commit,dict(writers=1))
    with pytest.raises(ValueError,match='evidence keys'):
        cp.provenance(dict(single,tigris=dict(site='tigris',job='1')),commit,dict(writers=1))
    with pytest.raises(ValueError,match='evidence keys'):
        cp.provenance(single,commit,dict(writers=2))
    for n in (2,3.5,True):
        with pytest.raises(ValueError,match='read-burst'):
            cp.provenance(dict(proofs,read_burst=dict(proofs['read_burst'],concurrent=n)),
                          commit,dict(writers=3))


def test_hydra_qualification_registration_and_drift(tmp_path,monkeypatch):
    from hlt_classification.run3_hydra import population
    bundle = tmp_path/'bundle'
    monkeypatch.setattr(stage,'HOME',str(tmp_path))
    monkeypatch.setattr(stage,'DEST',str(bundle))
    commit = 'a'*40
    sources = dict(commit=commit,project='/tmp/code')
    limits = r.quota(30*r.GIB,100000,3,2880,196608,'compute')
    monkeypatch.setattr(site,'source',lambda p,commit:sources)
    monkeypatch.setattr(site,'environment',lambda:{})
    monkeypatch.setattr(population,'register',lambda *_:SimpleNamespace(fingerprints={}))
    monkeypatch.setattr(r,'headroom',lambda *_:None)
    design = cli.dispatch(cli.parser().parse_args(['design','--commit',commit]),None)
    assert design['site_evidence']['contract']=='SCOUTING_RUN3_HYDRA_SITE_EVIDENCE/v2'
    root = tmp_path/'campaigns'/('tech_'+design['technical_prefix']+'_r1')
    index = tmp_path/'review.json'
    evidence = site_proofs(tmp_path,commit)
    sample = survey(gpu1702='580.196.07',gpu2002='620.73.04',gpu1902='620.73.04')
    pool = placement.pools(sample)
    requests = [dict(command=v,code=0) for v in placement.probe_commands(pool)]
    inv = evidence['site_inventory']
    report = Path(inv['file'])
    report.write_bytes(c.encode(dict(commit=commit,driver_survey=sample,requests=requests)))
    inv.update(sha256=c.sha256_file(report),driver_survey=survey())
    with pytest.raises(ValueError,match='Changed driver survey'):
        cp.provenance(evidence,commit,limits)
    inv.update(driver_survey=sample)
    stale = [dict(command=v,code=0) for v in placement.probe_commands()]
    report.write_bytes(c.encode(dict(commit=commit,driver_survey=sample,requests=stale)))
    inv.update(sha256=c.sha256_file(report))
    with pytest.raises(ValueError,match='Slurm request test'):
        cp.provenance(evidence,commit,limits)
    report.write_bytes(c.encode(dict(commit=commit,driver_survey=sample,requests=requests)))
    inv.update(sha256=c.sha256_file(report))
    c.publish(index,evidence)
    spec = cp.register(root,cp.TECH,bundle,commit,limits,'operator',index)
    monkeypatch.setattr(placement,'survey_drivers',lambda:pytest.fail('Re-survey after registration'))
    assert cp.load(root)==spec
    locked = spec['data']['placement']
    assert locked['drivers']['2080ti']=='620.73.04' and 'gpu1702' in locked['nodes']['1080ti']
    assert c.parse(root/'design.json')['placement']==locked
    assert c.parse(root/'plan.json')['data']['placement']==locked
    for k in ['mechanics_2080','T02','profile-T02']:
        assert all(arg in cp.command(spec,k,2) for arg in placement.gpu_args('2080ti',pool))
    with monkeypatch.context() as ctx:
        accepted = c.record('QUALIFICATION',cp.TECH,spec['source'],dict(spec=spec['content_hash']),
                            driver_survey=sample,admission=r.technical(limits))
        ctx.setattr(cp,'check_qualification',lambda *args:accepted)
        target = root.parent/('science_'+design['development_validation_prefix']+'_r2')
        full = cp.register(target,cp.SCIENCE,bundle,commit,limits,'operator',root/'accepted.json')
        assert cp.load(target)==full and full['parents']['design']==spec['parents']['design']
        assert full['data']['placement']==locked
        assert '--exclude=gpu1901,gpu1903,gpu1904,gpu2003' in cp.command(full,'M03',1)
        edited = c.parse(target/'spec.json')
        edited['data']['placement']['drivers']['2080ti']='615.71.09'
        (target/'spec.json').write_bytes(c.encode(edited))
        with pytest.raises(ValueError,match='spec mismatch'):
            cp.load(target)
    graph = cp.plan(spec)['data']['graph']
    assert set(graph['accept'])=={*placement.MECHANICS,*reg.FITS,*(cp.TASK+k for k in r.PROFILES)}
    assert [k for k,parents in graph.items() if not parents]==list(placement.MECHANICS)
    # Site proofs alone must never qualify a science root.
    science = root.parent/('science_'+design['development_validation_prefix']+'_r1')
    with pytest.raises(ValueError,match='technical admission'):
        cp.register(science,cp.SCIENCE,bundle,commit,limits,'operator',index)
    assert not science.exists()
    (tmp_path/'installed_weaver.log').write_bytes(b'changed')
    with pytest.raises(ValueError,match='installed_weaver'):
        cp.load(root)
    (tmp_path/'installed_weaver.log').write_bytes(b'installed_weaver')
    (root/'plan.json').write_text('{}')
    with pytest.raises(ValueError,match='Plan or spec mismatch'):
        cp.load(root)


def test_science_needs_completed_hydra_acceptance(tmp_path,monkeypatch):
    tech = local(tmp_path,tech=True)
    inputs = dict(project='/tmp/code',commit='1'*40)
    args = (tmp_path/'accepted.json',inputs,{},tech['data']['limits'],'operator')
    obj = c.publish(args[0],c.record('QUALIFICATION',cp.TECH,tech['source'],
                                   dict(spec=tech['content_hash']),admission={}))
    monkeypatch.setattr(cp,'load',lambda _:tech)
    monkeypatch.setattr(workflow,'acceptance',lambda _:obj)
    row = dict(state='active',attempt=1)
    monkeypatch.setattr(workflow,'state',lambda _:dict(accept=row))
    result = dict(output='0'*64)
    monkeypatch.setattr(s,'result',lambda *_:result)
    with pytest.raises(ValueError,match='Incomplete scheduler closure'):
        cp.check_qualification(*args)
    row['state']='done'
    with pytest.raises(ValueError,match='Technical acceptance failed'):
        cp.check_qualification(*args)
    result['output']=obj['content_hash']
    assert cp.check_qualification(*args)==obj


def test_restart_and_export_only(tmp_path,monkeypatch):
    pytest.importorskip('weaver.nn.model.ParticleTransformer')
    torch.set_num_threads(1)
    run = tiny(tmp_path,monkeypatch)
    run.cfg['epochs']=2
    key = 'M0HLT'
    train,val = (run.store(key,x) for x in ('train','validation'))
    states = []
    for mode in ('regular','resumed'):
        for stop in ([None] if mode=='regular' else [1,None]):
            net = run.create(key,{})
            journal = restart.Journal(tmp_path/mode,run.scope,run.source,dict(spec=run.lock),run.cfg)
            training.train(net,train,val,{},journal,CPU,stop_after=stop)
        last = journal.chain[-1]['data']
        blob = restart.load(journal.live,last['state'],'epoch-02.pt')
        blob.pop('parents')
        states.append(blob)
    qualification.equal(*states)
    original = run.replay
    monkeypatch.setattr(run,'replay',lambda *args:(_ for _ in ()).throw(RuntimeError('lost')))
    with pytest.raises(RuntimeError,match='lost'):
        run.execute(key,CPU)
    monkeypatch.setattr(run,'replay',original)
    monkeypatch.setattr(training,'update',lambda *args,**kw:pytest.fail('Unexpected retraining'))
    # The independent reader must still reject a single changed FP32 bit.
    predict = training.predict
    def changed(*args,**kwargs):
        result = predict(*args,**kwargs)
        result['logits'].view(np.uint32)[0,0] ^= 1
        return result
    with monkeypatch.context() as ctx:
        ctx.setattr(training,'predict',changed)
        with pytest.raises(ValueError,match='Independent replay differs for M0HLT: 1/72 logits'):
            run.replay(key,CPU)
    assert not (run.folder(key)/'fit.json').exists()
    run.execute(key,CPU)
    assert run.verify(key,{})['fit']['data']['id']==key
