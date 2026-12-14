import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from hlt_classification.luka_target_diversity_600k_hydra import memory_observer as m,contracts as c,artifacts as a
from hlt_classification.luka_target_diversity_600k_hydra import mechanics,workers

PARENTS=dict(source='a'*64,environment='b'*64)


def put(path,text):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')


def observations(root,task='teacher_FUSION_s10'):
    paths=sorted((root/'technical/qualification/memory'/task).glob('*.json'))
    result=[];previous=None
    for index,path in enumerate(paths):
        value=c.validate(json.loads(path.read_text()),'PROGRESS',technical=True)
        assert value['sequence']==index and value['parents']['source']==PARENTS['source']
        assert value['parents'].get('previous_observation')==previous
        assert value['acceptance_eligible'] is False and value['particle_reads'] is False
        previous=value['content_hash'];result.append(value)
    return result


@pytest.mark.parametrize('version',[1,2])
def test_process_memory_and_inherited_job_cgroup_limit_are_distinct(tmp_path,version):
    proc=tmp_path/'proc';mount=tmp_path/'cgroup';pid=123
    put(proc/'123/status','Name:\tpython\nVmRSS:\t10 kB\nVmHWM:\t25 kB\nVmLck:\t3 kB\nVmPin:\t0 kB\n')
    put(proc/'meminfo','MemTotal: 1000 kB\nMemAvailable: 25 kB\nSwapTotal: 10 kB\nSwapFree: 1 kB\n')
    put(proc/'123/cgroup',('0::' if version==2 else '5:memory:')+'/slurm/job_55/step_batch\n')
    base=mount if version==2 else mount/'memory';job=base/'slurm/job_55';step=job/'step_batch'
    put(step/'cgroup.procs','123\n')
    if version==2:
        put(step/'memory.current','1024');put(step/'memory.max','max');put(step/'memory.events','oom 1\noom_kill 0\n')
        put(job/'memory.max',str(125*1024**3));put(job/'memory.current','2048')
    else:
        put(step/'memory.usage_in_bytes','1024');put(step/'memory.failcnt','7')
        put(job/'memory.limit_in_bytes',str(125*1024**3));put(job/'memory.max_usage_in_bytes','2048')
    value=m.snapshot(proc=proc,cgroups=mount,pid=pid)
    assert value['process']['VmRSS_bytes']==10240 and value['process']['VmHWM_bytes']==25600
    assert value['node_memory']['MemAvailable_bytes']==25600 and value['node_memory_available'] is True
    assert value['cgroups'][0]['pid_listed'] is True and value['cgroups'][0]['direct_process_group'] is True
    assert value['cgroups'][1]['direct_process_group'] is False
    key='memory.max' if version==2 else 'memory.limit_in_bytes'
    assert value['cgroups'][1]['values'][key]==str(125*1024**3)


def test_unavailable_memory_is_unknown_and_cgroup_escape_is_rejected(tmp_path):
    proc=tmp_path/'proc';mount=tmp_path/'cgroup'
    value=m.snapshot(proc=proc,cgroups=mount,pid=123)
    assert value['process']=={} and not value['process_status_available'] and value['cgroups']==[]
    put(proc/'123/cgroup','0::/../../outside\n')
    with pytest.raises(ValueError,match='escaped'):m.snapshot(proc=proc,cgroups=mount,pid=123)


def test_periodic_memory_is_durable_chained_and_survives_operation_failure(tmp_path):
    with pytest.raises(RuntimeError,match='injected model failure'):
        with m.Watch(tmp_path,'teacher_FUSION_s10',parents=PARENTS,period=.01,observe=lambda:{'rss':123}) as watch:
            watch.checkpoint('full128_begin');time.sleep(.06)
            raise RuntimeError('injected model failure')
    rows=observations(tmp_path)
    assert rows[0]['event']=='begin' and rows[-1]['event']=='failed'
    assert any(row['event']=='periodic' for row in rows) and rows[-1]['memory']['rss']==123
    with pytest.raises(FileExistsError):m.Watch(tmp_path,'teacher_FUSION_s10',parents=PARENTS)


def test_process_abrupt_exit_retains_completed_observations_without_success(tmp_path):
    src=Path(__file__).resolve().parents[1]/'src'
    code="import sys,os,time;sys.path.insert(0,"+repr(str(src))+");from hlt_classification.luka_target_diversity_600k_hydra.memory_observer import Watch\n"
    code+="with Watch("+repr(str(tmp_path))+",'teacher_FUSION_s10',parents="+repr(PARENTS)+",period=.01,observe=lambda:{'rss':456}) as watch:\n watch.checkpoint('full128_begin');time.sleep(.05);os._exit(9)\n"
    result=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True)
    assert result.returncode==9,(result.stdout,result.stderr)
    rows=observations(tmp_path)
    assert len(rows)>=2 and rows[-1]['event']!='end'
    assert not (tmp_path/'technical/qualification/mechanics.json').exists()


def test_observation_write_failure_stops_probe_instead_of_claiming_success(monkeypatch,tmp_path):
    original=m.a.publish;calls=[]
    def publish(*args):
        calls.append(1)
        if len(calls)>1:raise OSError('expired filesystem credential')
        return original(*args)
    monkeypatch.setattr(m.a,'publish',publish)
    with pytest.raises(RuntimeError,match='observation failed'):
        with m.Watch(tmp_path,'teacher_FUSION_s10',parents=PARENTS,period=.01,observe=lambda:{}):time.sleep(.06)
    assert len(observations(tmp_path))==1


def test_fusion_selection_does_not_run_other_shapes_or_weaken_support(monkeypatch,tmp_path):
    assert mechanics.selected('teacher_FUSION_s10')==(('teacher_FUSION_s10',280,316),)
    assert len(mechanics.selected('all'))==4
    with pytest.raises(ValueError):mechanics.selected('unsupported')
    calls=[]
    monkeypatch.setattr(workers.qualification,'allocation',lambda:calls.append('allocation') or {'allocated_memory_mib':196608})
    monkeypatch.setattr(workers,'runtime_preflight',lambda *args:calls.append('runtime'))
    monkeypatch.setattr(workers.a,'read',lambda *args:{'content_hash':'a'*64})
    monkeypatch.setattr(workers.qualification,'mechanics',lambda *args,**kwargs:calls.append(kwargs) or {})
    workers.qualify_mechanics(tmp_path,project=tmp_path,task='teacher_FUSION_s10')
    assert calls[2]['stress_task']=='teacher_FUSION_s10' and calls[2]['stress'] is True


def test_probe_pass_is_published_before_later_probe_failure(monkeypatch,tmp_path):
    from hlt_classification.luka_target_diversity_600k_hydra import training
    original=training.new_model
    monkeypatch.setattr(mechanics,'SHAPES',(('B00_s10',8,None),('teacher_OFFLINE_s10',8,None)))
    def model(task):
        if task=='teacher_OFFLINE_s10':raise RuntimeError('later probe failure')
        return original(task)
    monkeypatch.setattr(training,'new_model',model)
    with pytest.raises(RuntimeError,match='later probe failure'):
        mechanics.maximum_shapes(device='cpu',root=tmp_path,parents=PARENTS)
    receipt=c.validate(a.read(tmp_path,'technical/qualification/mechanics_probes/B00_s10.json'),'TECHNICAL_RECEIPT',PARENTS,technical=True)
    assert receipt['passed'] and not receipt['acceptance_eligible']
    assert observations(tmp_path,'B00_s10')[-1]['event']=='end'
    failed=observations(tmp_path,'teacher_OFFLINE_s10')
    assert failed[-1]['event']=='failed' and failed[-1]['stage']=='construction_begin'


def test_full_qualification_requires_all_probes_even_after_targeted_debugging(monkeypatch,tmp_path):
    class StopBeforeData(RuntimeError):pass
    calls=[]
    def mechanics(root,*,project):
        calls.append('all');raise StopBeforeData()
    monkeypatch.setattr(workers,'_mechanics_process',mechanics)
    monkeypatch.setattr(workers,'setup',lambda *args,**kwargs:pytest.fail('Early checks must precede data'))
    with pytest.raises(StopBeforeData):
        workers.qualification_campaign(tmp_path,project=tmp_path,dataset='unused',original_population='unused',working_root=tmp_path/'work',ram_bytes=1)
    assert calls==['all']
