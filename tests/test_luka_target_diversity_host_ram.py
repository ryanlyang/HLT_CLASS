import subprocess
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from hlt_classification.luka_target_diversity_600k_hydra import resources,contracts as c,workers,artifacts as a,execution


def test_host_request_scales_with_measured_bound_without_changing_small_profiles():
    assert resources.QUALIFICATION_MEMORY_MIB==192*1024
    assert resources.host_request_mib(32*1024**3)==128000
    assert resources.host_request_mib(int(141.76*1024**3))==176*1024
    assert resources.host_request_mib(int(161.76*1024**3))==192*1024
    for gib in (0,32,110,141.76,161.76,210):
        peak=int(gib*1024**3);request=resources.host_request_mib(peak)
        assert peak*100<=85*request*1024**2
    for bad in (-1,1.5,None,True):
        with pytest.raises(ValueError):resources.host_request_mib(bad)


def test_larger_profiles_only_use_nodes_with_enough_cards_and_ram():
    site=dict(nodes=[dict(node='small',typed_gpus=4,memory_mib='128000'),
        dict(node='large',typed_gpus=8,memory_mib='256000'),dict(node='unknown',typed_gpus=8,memory_mib='unknown')])
    assert resources.placement_for_memory(site,128000)['maximum_simultaneous_fits']==3
    big=resources.placement_for_memory(site,196608)
    assert [item['node'] for item in big['nodes']]==['large'] and big['maximum_simultaneous_fits']==1
    with pytest.raises(ValueError,match='No inventoried'):resources.placement_for_memory(site,300000)


def test_site_probe_requires_known_sufficient_memory_before_submission(monkeypatch):
    output='small|gpu:geforce_gtx_1080_ti:8|128000\nlarge|gpu:geforce_gtx_1080_ti:8|256000\nunknown|gpu:geforce_gtx_1080_ti:8|unknown\n'
    monkeypatch.setattr(resources.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(stdout=output))
    value=resources.site_inventory(memory_mib=196608)
    assert value['maximum_simultaneous_fits']==1
    assert [item['maximum_simultaneous_fits'] for item in value['nodes']]==[1,0,0]
    with pytest.raises(ValueError,match='No measured'):resources.site_inventory(memory_mib=300000)
    with pytest.raises(ValueError,match='Invalid inventory'):resources.site_inventory(memory_mib=0)


@pytest.mark.parametrize('environ,tres,expected',[
    ({'SLURM_MEM_PER_NODE':'196608'},'192G',196608),
    ({'SLURM_MEM_PER_NODE':'128000'},'125G',128000),
    ({'SLURM_MEM_PER_CPU':'16384','SLURM_CPUS_PER_TASK':'8'},'128G',131072)])
def test_explicit_memory_budget_is_authenticated_against_scheduler(environ,tres,expected):
    assert resources.allocated_host_memory_mib(dict(NumNodes='1',ReqTRES='cpu=8,mem='+tres),environ=environ)==expected


@pytest.mark.parametrize('environ,fields',[
    ({},dict(NumNodes='1',ReqTRES='mem=192G')),
    ({'SLURM_MEM_PER_NODE':'0'},dict(NumNodes='1',ReqTRES='mem=192G')),
    ({'SLURM_MEM_PER_NODE':'196608'},dict(NumNodes='2',ReqTRES='mem=192G')),
    ({'SLURM_MEM_PER_NODE':'128000'},dict(NumNodes='1',ReqTRES='mem=192G')),
    ({'SLURM_MEM_PER_NODE':'196608'},dict(NumNodes='1'))])
def test_missing_ambiguous_or_mismatched_memory_fails_closed(environ,fields):
    with pytest.raises(PermissionError):resources.allocated_host_memory_mib(fields,environ=environ)


def test_under_requested_qualification_stops_before_model_preflight(monkeypatch,tmp_path):
    monkeypatch.setattr(workers.qualification,'allocation',lambda:dict(allocated_memory_mib=128000))
    monkeypatch.setattr(workers,'runtime_preflight',lambda *args,**kwargs:pytest.fail('No preflight with insufficient RAM'))
    with pytest.raises(PermissionError,match='192 GiB'):workers.qualify_mechanics(tmp_path,project=tmp_path)


def test_old_resource_contract_cannot_silently_retain_fixed_125g_policy():
    value=c.artifact('RESOURCES')
    assert value['schema_version']==3
    old=c.with_content_hash(dict(value,contract=c.PREFIX+'_RESOURCES/v2',schema_version=2))
    with pytest.raises(ValueError):c.validate(old,'RESOURCES')


def child_fixture(root,*,job=42001,task='all'):
    src=c.artifact('SOURCE');env=c.artifact('ENVIRONMENT',parents=dict(source=src['content_hash']))
    a.publish(root,'control/source.json',src);a.publish(root,'control/environment.json',env)
    site=dict(slurm_job_id=job,allocated_memory_mib=196608,cpus=8,hostname='fixture_node',
        gpu_identity=dict(gpu_count=4),execution_profile=c.execution_profile())
    receipt=c.artifact('TECHNICAL_RECEIPT',technical=True,parents=dict(source=src['content_hash'],environment=env['content_hash']),
        passed=True,stress_task=task,all_support_probes=task=='all',allocation=site,execution_profile=c.execution_profile(),
        conservative_support_stress=[dict(task=name,updates=2,cpu_snapshot_restored=True) for name in c.MECHANICS_TASKS[1:]])
    a.publish(root,'technical/qualification/mechanics.json',receipt)
    return site


def test_mechanics_child_is_required_to_exit_before_parent_cuda_and_preparation(monkeypatch,tmp_path):
    monkeypatch.setenv('SLURM_JOB_ID','42001')
    monkeypatch.setattr(workers.torch.cuda,'is_initialized',lambda:False)
    calls=[]
    def runner(command,**kwargs):
        assert command[-2:]==['--task','all'] and 'qualify-mechanics' in command and kwargs==dict(check=True)
        calls.append('child_exited');child_fixture(tmp_path)
        return SimpleNamespace(returncode=0)
    value=workers._mechanics_process(tmp_path,project=tmp_path,runner=runner)
    assert calls==['child_exited'] and value['separate_process'] and value['child_returncode']==0
    assert value['process_owned_allocator_state_released_by_child_exit'] and not value['acceptance_eligible']


@pytest.mark.parametrize('job,task',[(42002,'all'),(42001,'teacher_FUSION_s10')])
def test_foreign_job_or_partial_child_cannot_authorize_full_preparation(monkeypatch,tmp_path,job,task):
    monkeypatch.setenv('SLURM_JOB_ID','42001');monkeypatch.setattr(workers.torch.cuda,'is_initialized',lambda:False)
    with pytest.raises(ValueError,match='same-allocation'):
        workers._mechanics_process(tmp_path,project=tmp_path,runner=lambda *args,**kwargs:child_fixture(tmp_path,job=job,task=task))
    assert not (tmp_path/'technical/qualification/mechanics_process.json').exists()


def test_failed_child_cannot_reach_data_or_parent_cuda(monkeypatch,tmp_path):
    monkeypatch.setattr(workers.torch.cuda,'is_initialized',lambda:False)
    def failed(*args,**kwargs):raise subprocess.CalledProcessError(-9,args[0])
    monkeypatch.setattr(workers.subprocess,'run',failed)
    monkeypatch.setattr(workers.qualification,'allocation',lambda:pytest.fail('Parent must wait for successful child'))
    monkeypatch.setattr(workers,'setup',lambda *args,**kwargs:pytest.fail('Data preparation must not run'))
    with pytest.raises(subprocess.CalledProcessError):
        workers.qualification_campaign(tmp_path,project=tmp_path,dataset='unused',original_population='unused',working_root='unused',ram_bytes=1)


def test_real_child_working_payloads_do_not_survive_in_parent(monkeypatch,tmp_path):
    from hlt_classification.luka_target_diversity_600k_hydra import ram_store
    monkeypatch.setenv('SLURM_JOB_ID','42001');monkeypatch.setattr(workers.torch.cuda,'is_initialized',lambda:False)
    project=tmp_path/'project';script=project/'scripts/luka_target_diversity_600k_hydra.py';script.parent.mkdir(parents=True)
    src=Path(__file__).resolve().parents[1]/'src';root=tmp_path/'run'
    code="import sys,os,json;from pathlib import Path;sys.path.insert(0,"+repr(str(src))+")\n"
    code+="from hlt_classification.luka_target_diversity_600k_hydra import contracts as c,artifacts as a,ram_store\n"
    code+="root=Path(sys.argv[sys.argv.index('--root')+1]);pool=ram_store.register(root/'child_ram');ram_store.put(pool/'payload',b'x'*(16*1024**2))\n"
    code+="src=c.artifact('SOURCE');env=c.artifact('ENVIRONMENT',parents=dict(source=src['content_hash']));a.publish(root,'control/source.json',src);a.publish(root,'control/environment.json',env)\n"
    code+="site=dict(slurm_job_id=42001,allocated_memory_mib=196608);guard=c.artifact('TECHNICAL_RECEIPT',technical=True,parents=dict(source=src['content_hash'],environment=env['content_hash']),passed=True,stress_task='all',all_support_probes=True,allocation=site,execution_profile=c.execution_profile(),conservative_support_stress=[dict(task=name,updates=2,cpu_snapshot_restored=True) for name in c.MECHANICS_TASKS[1:]]);a.publish(root,'technical/qualification/mechanics.json',guard)\n"
    code+="(root/'child.json').write_text(json.dumps(dict(pid=os.getpid(),bytes=ram_store.statistics()['current_unique_payload_bytes'])))\n"
    script.write_text(code,encoding='utf-8')
    before=ram_store.statistics()['current_unique_payload_bytes']
    workers._mechanics_process(root,project=project)
    child=json.loads((root/'child.json').read_text())
    assert child['pid']!=os.getpid() and child['bytes']==16*1024**2
    assert ram_store.statistics()['current_unique_payload_bytes']==before


def test_allocation_change_between_child_and_parent_stops_before_data(monkeypatch,tmp_path):
    site=dict(slurm_job_id=42001,allocated_memory_mib=196608,cpus=8,hostname='fixture',gpu_identity={},execution_profile=c.execution_profile())
    monkeypatch.setattr(workers,'_mechanics_process',lambda *args,**kwargs:dict(allocation=site))
    monkeypatch.setattr(workers.qualification,'allocation',lambda:dict(site,allocated_memory_mib=262144))
    monkeypatch.setattr(workers,'setup',lambda *args,**kwargs:pytest.fail('Changed allocation must stop before data'))
    with pytest.raises(PermissionError,match='changed across'):
        workers.qualification_campaign(tmp_path,project=tmp_path,dataset='unused',original_population='unused',working_root='unused',ram_bytes=1)


def test_scientific_worker_requires_the_exact_requested_ram_before_inputs(monkeypatch,tmp_path):
    identity=dict(memory_bytes=11*1024**3,gpu_count=4)
    profile=dict(cpus=8,memory_mib=196608,gpu_memory_bytes=11*1024**3,gpu_type='geforce_gtx_1080_ti',gpu_identity=identity)
    values=dict(resources=dict(profiles=dict(fusion=profile),task_profiles={'B00_s10':'fusion'}))
    monkeypatch.setattr(workers.execution,'load',lambda *args,**kwargs:({'content_hash':'a'*64},values))
    monkeypatch.setattr(workers.qualification,'allocation',lambda:dict(cpus=8,allocated_memory_mib=128000,slurm_job_id=42001,
        gpu_identity=identity,scontrol='geforce_gtx_1080_ti'))
    monkeypatch.setattr(workers.submission,'accepted_attempt',lambda *args:dict(attempt=1,content_hash='b'*64))
    monkeypatch.setattr(workers.transport,'verify_known_values',lambda:{})
    monkeypatch.setattr(workers.population,'Population',lambda *args,**kwargs:pytest.fail('No particles under wrong RAM request'))
    with pytest.raises(PermissionError,match='allocation differs'):workers._fit(tmp_path,'B00_s10',1)
