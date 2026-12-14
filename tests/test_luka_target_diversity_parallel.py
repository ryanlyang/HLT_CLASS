"""CPU replica references; these do not claim real four-CUDA qualification."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

from hlt_classification.luka_target_diversity_600k_hydra import parallel,contracts as c,losses,resources,execution
from test_luka_target_diversity_kernel_inventory import TASKS


@pytest.fixture
def cpu_replicas(monkeypatch):
    old=torch.get_num_threads(); torch.set_num_threads(1)
    def replicate(module,devices,detach=False):
        copies=[]
        for index in range(len(devices)):
            replica=deepcopy(module)
            for name,parameter in module.named_parameters():
                parent,_,leaf=name.rpartition('.')
                child=replica.get_submodule(parent)
                child._parameters.pop(leaf)
                value=parameter*1 # Non-leaf broadcast reference, as on real CUDA replicas.
                setattr(child,leaf,value)
                if not hasattr(child,'_former_parameters'): child._former_parameters={}
                child._former_parameters[leaf]=value
            if index==0:
                for name,buffer in module.named_buffers():
                    parent,_,leaf=name.rpartition('.')
                    replica.get_submodule(parent)._buffers[leaf]=buffer
            # Reproduce PyTorch's shallow-copied hook dictionaries explicitly.
            for name,original in module.named_modules():
                replica.get_submodule(name)._forward_pre_hooks=original._forward_pre_hooks
                replica.get_submodule(name)._forward_hooks=original._forward_hooks
            copies.append(replica)
        return copies
    def apply(modules,args,kwargs,devices):
        # Threaded taps exercise the same hook-isolation hazard as CUDA replicas.
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(module,**batch) for module,batch in zip(modules,kwargs)]
            return [future.result() for future in futures]
    monkeypatch.setattr(torch.nn.parallel,'replicate',replicate)
    monkeypatch.setattr(torch.nn.parallel,'parallel_apply',apply)
    from torch.nn.parallel import comm
    monkeypatch.setattr(comm,'broadcast_coalesced',lambda values,devices:
        [tuple(value.detach().clone() for value in values) for device in devices])
    yield lambda net,task,inputs,indices:parallel._run(net,task,inputs,indices,[torch.device('cpu')]*4)
    torch.set_num_threads(old)


@pytest.mark.parametrize('size,expected',[(128,[32]*4),(64,[16]*4),(111,[28,28,28,27]),(3,[1,1,1])])
def test_order_repeats_and_tail_are_preserved(size,expected):
    indices=np.arange(size,dtype=np.int64)%11
    chunks=parallel.split(indices)
    assert [len(value) for value in chunks]==expected
    np.testing.assert_array_equal(np.concatenate(chunks),indices)


def test_gathered_global_q07_conditional_means_and_parameter_gradients(cpu_replicas):
    class Net(nn.Module):
        def __init__(self): super().__init__(); self.head=nn.Linear(2,6)
        def forward(self,features,vectors,mask):
            return self.head(features),{'class0_rank0':features}
    x=torch.linspace(-2,3,256).reshape(128,2)
    labels=torch.tensor([0]*32+[1]*32+[2]*32+[3]*16+[4]*8+[5]*8)
    class Inputs:
        def batch(self,indices,*,device): return dict(features=x[indices],vectors=None,mask=None)
    net=Net(); reference=deepcopy(net)
    logits,slots=cpu_replicas(net,'teacher_Q07_s10',Inputs(),np.arange(128))
    actual=losses.teacher('Q07',logits,labels)
    expected=losses.teacher('Q07',reference.head(x),labels)
    actual.backward(); expected.backward()
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    for one,two in zip(net.parameters(),reference.parameters()): torch.testing.assert_close(one.grad,two.grad,rtol=1e-6,atol=1e-7)
    naive=torch.stack([losses.teacher('Q07',reference.head(x[i:i+32]),labels[i:i+32]) for i in range(0,128,32)]).mean()
    assert not torch.isclose(actual,naive,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(slots['class0_rank0'],x)


def test_gradient_reduction_has_a_fixed_floating_point_order():
    values=[torch.tensor([value],dtype=torch.float32) for value in (1e20,-1e20,3.25,4.75)]
    torch.testing.assert_close(parallel.ordered_sum(values,'cpu'),torch.tensor([8.]),rtol=0,atol=0)
    with pytest.raises(ValueError): parallel.ordered_sum([values[0].double()],'cpu')


def test_repeated_component_probes_do_not_accumulate_parameter_gradients(cpu_replicas):
    class Net(nn.Module):
        def __init__(self): super().__init__(); self.head=nn.Linear(2,6)
        def forward(self,features,vectors,mask): return self.head(features),{'global':features}
    x=torch.linspace(-1,2,256).reshape(128,2)
    class Inputs:
        def batch(self,indices,*,device): return dict(features=x[indices],vectors=None,mask=None)
    net=Net(); reference=deepcopy(net)
    output,_=cpu_replicas(net,'teacher_Q07_s10',Inputs(),np.arange(128))
    expected=reference.head(x)
    for actual_loss,expected_loss in ((output.square().mean(),expected.square().mean()),(output[:,0].sum(),expected[:,0].sum())):
        actual=torch.autograd.grad(actual_loss,tuple(net.parameters()),retain_graph=True)
        correct=torch.autograd.grad(expected_loss,tuple(reference.parameters()),retain_graph=True)
        for one,two in zip(actual,correct): torch.testing.assert_close(one,two,rtol=1e-6,atol=1e-6)
        assert all(parameter.grad is None for parameter in net.parameters())


def test_native_taps_are_thread_local_and_master_bn_buffers_are_retained(cpu_replicas):
    from hlt_classification.luka_target_diversity_600k_hydra import native
    from test_luka_target_diversity_kernel import Train
    net=native.fresh(10); net.train(); train=Train()
    train.task='teacher_OFFLINE_s10'
    before={name:value.clone() for name,value in net.named_buffers() if name.endswith('num_batches_tracked')}
    logits,slots=cpu_replicas(net,train.task,train,np.arange(128))
    logits.square().mean().backward()
    assert logits.shape==(128,6) and slots['global'].shape==(128,128)
    assert all(not module._forward_pre_hooks and not module._forward_hooks for module in net.modules())
    after=dict(net.named_buffers())
    assert before and all(after[name].item()==value.item()+1 for name,value in before.items())
    assert net._td_parallel_layout['local_rows']==[32]*4


@pytest.mark.parametrize('task',TASKS)
def test_real_ragged_paired_and_query_paths_full_tail_updates(cpu_replicas,monkeypatch,task):
    from test_luka_target_diversity_kernel_inventory import Train,Bank
    from hlt_classification.luka_target_diversity_600k_hydra import training,registry
    train=Train(task)
    frozen={name:Bank(name,len(train)) for name in registry.required_banks(task)}
    monkeypatch.setattr(parallel,'forward',lambda net,task,inputs,indices,**kwargs:cpu_replicas(net,task,inputs,indices))
    kernel=training.Kernel(task,training.new_model(task),train,frozen,device='cpu',technical=True,draws_per_epoch=192)
    full=kernel.update(np.arange(128),epoch=1)
    tail=kernel.update(np.arange(128,192),epoch=1)
    assert full['draws']==128 and tail['draws']==192 and tail['updates']==2
    assert kernel.net._td_parallel_layout['local_rows']==[16]*4
    assert np.isfinite(list(tail['losses'].values())).all()


def test_profile_is_versioned_and_old_single_gpu_recipe_is_rejected():
    value=c.recipe()
    assert value['schema_version']==2 and value['execution_profile']==parallel.profile()
    assert value['batch']==128 and value['execution_profile']['gpu_count']==4
    old=c.with_content_hash(dict(value,contract=c.PREFIX+'_RECIPE/v1',schema_version=1))
    with pytest.raises(ValueError): c.validate(old,'RECIPE')


def test_scheduler_capacity_counts_four_cards_per_fit_and_host_ram(monkeypatch):
    text='gpu1|gpu:geforce_gtx_1080_ti:8|257000\ngpu2|gpu:geforce_gtx_1080_ti:7|128000\ngpu3|gpu:geforce_gtx_1080_ti:3|257000\n'
    monkeypatch.setattr(resources.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(stdout=text))
    value=resources.site_inventory()
    assert value['gpus_per_fit']==4 and value['maximum_simultaneous_fits']==3
    assert [row['maximum_simultaneous_fits'] for row in value['nodes']]==[2,1,0]


def test_scientific_submission_requests_exactly_four_typed_gpus(tmp_path):
    from test_luka_target_diversity_execution import fixture
    _,_,plan=fixture(tmp_path)
    # The exact request is checked through the actual durable submission intent.
    from hlt_classification.luka_target_diversity_600k_hydra import submission
    spec,res,_=fixture(tmp_path)
    submission.submit(tmp_path,'B00_s10',spec=spec,resources=res,plan=plan,authorization=c.AUTH,
        runner=lambda argv:SimpleNamespace(returncode=0,stdout='42001\n',stderr=''))
    intent,_=submission.latest(tmp_path,'B00_s10')
    assert '--gres=gpu:geforce_gtx_1080_ti:4' in intent['argv']
    assert '--nodes=1' in intent['argv'] and '--ntasks=1' in intent['argv']


def test_per_card_resource_admission_rejects_pooled_memory_and_one_hot_card():
    cap=11*1024**3
    profile=dict(partition='gpus',account='default',qos='normal',gpu_count=4,gpu_type='geforce_gtx_1080_ti',
        execution_profile=c.execution_profile(),precision='FP32_TF32_off',batch=128,full_support=True,qualified=True,
        cpus=8,memory_mib=128000,time_seconds=172800,gpu_memory_bytes=cap,gpu_identity=dict(gpu_count=4,memory_bytes=cap),
        peak_gpu_bytes=1024,per_gpu_peak_bytes=[1024]*4,peak_host_bytes=1024,conservative_seconds=100,measurement_receipts=['fixture'])
    helper=dict(partition='gpus',account='default',qos='normal',cpus=1,memory_mib=4096,time_seconds=1200,
        qualified=True,measurement_receipts=['fixture'],peak_host_bytes=10,conservative_seconds=10)
    from hlt_classification.luka_target_diversity_600k_hydra import registry
    def resource(value):
        site=dict(nodes=[dict(node='fixture_node',typed_gpus=8,memory_mib='524288')])
        value=dict(value,host_memory_placement=resources.placement_for_memory(site,value['memory_mib']))
        return c.artifact('RESOURCES',profiles=dict(gpu=value),task_profiles={task:'gpu' for task in registry.fits()},
            helper_profiles=dict(release=helper,report=helper),site_inventory=site,host_ram_policy=resources.HOST_RAM_POLICY)
    assert execution.validate_resources(resource(profile))
    with pytest.raises(ValueError): execution.validate_resources(resource(dict(profile,gpu_memory_bytes=4*cap)))
    with pytest.raises(ValueError): execution.validate_resources(resource(dict(profile,peak_gpu_bytes=cap,per_gpu_peak_bytes=[cap,1024,1024,1024])))
    with pytest.raises(ValueError): execution.validate_resources(resource(dict(profile,gpu_count=1)))


def test_four_replica_production_miniature_restart_and_outgoing_bank(cpu_replicas,monkeypatch,tmp_path):
    from hlt_classification.luka_target_diversity_600k_hydra import training
    import test_luka_target_diversity_qualification as miniature
    original=training.new_model
    def no_dropout(task):
        net=original(task)
        for module in net.modules():
            if isinstance(module,nn.Dropout): module.p=0.
            if isinstance(getattr(module,'dropout',None),float): module.dropout=0.
        return net
    monkeypatch.setattr(training,'new_model',no_dropout)
    # CPU numerical continuation reference fixes CPU execution order as well;
    # separate threaded tests cover concurrent hooks and real model forwards.
    monkeypatch.setattr(torch.nn.parallel,'parallel_apply',lambda modules,args,kwargs,devices:
        [module(**batch) for module,batch in zip(modules,kwargs)])
    monkeypatch.setattr(parallel,'forward',lambda net,task,inputs,indices,**kwargs:cpu_replicas(net,task,inputs,indices))
    # CPU threads share one RNG, so this reference disables dropout explicitly.
    # Genuine CUDA qualification must retain dropout and restore all4 generators.
    miniature.test_complete_disposable_qualification_worker_exact_restart_and_ram_bank_rebuild(tmp_path,monkeypatch)


@pytest.mark.parametrize('count,name,capability,valid',[
    (4,'NVIDIA GeForce GTX 1080 Ti',(6,1),True),
    (1,'NVIDIA GeForce GTX 1080 Ti',(6,1),False),
    (4,'NVIDIA RTX A6000',(8,6),False),
    (4,'NVIDIA GeForce GTX 1080',(6,1),False)])
def test_real_allocation_guard_checks_every_device(monkeypatch,count,name,capability,valid):
    from hlt_classification.luka_target_diversity_600k_hydra import qualification
    monkeypatch.setenv('SLURM_JOB_ID','42001'); monkeypatch.setenv('SLURM_JOB_PARTITION','gpus')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','8'); monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    monkeypatch.setenv('NCCL_P2P_DISABLE','1')
    monkeypatch.setenv('SLURM_MEM_PER_NODE','196608')
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:count)
    visited=[]
    def properties(index):
        visited.append(index)
        return SimpleNamespace(name=name,major=capability[0],minor=capability[1],total_memory=11*1024**3)
    monkeypatch.setattr(torch.cuda,'get_device_properties',properties)
    monkeypatch.setattr(torch,'use_deterministic_algorithms',lambda value:None)
    monkeypatch.setattr(torch,'set_num_threads',lambda value:None)
    monkeypatch.setattr(qualification.subprocess,'run',lambda argv,**kwargs:SimpleNamespace(stdout=
        'JobId=42001 Partition=gpus NumNodes=1 ReqTRES=cpu=8,mem=192G,node=1 AllocTRES=gres/gpu:geforce_gtx_1080_ti=4' if argv[0]=='scontrol' else '535.1\n'))
    if valid:
        value=qualification.allocation()
        assert visited==list(range(4)) and value['gpu_identity']['gpu_count']==4
        assert value['execution_profile']==c.execution_profile()
    else:
        with pytest.raises(PermissionError): qualification.allocation()


def test_qualification_failure_retains_memory_for_every_card(monkeypatch,tmp_path):
    from hlt_classification.luka_target_diversity_600k_hydra import qualification,artifacts as a
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:4)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda index=0:1000*(index+1))
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda index=0:2000*(index+1))
    def fail(*args,**kwargs): raise RuntimeError('Synthetic resource failure')
    monkeypatch.setattr(qualification,'_qualify_task',fail)
    with pytest.raises(RuntimeError):
        qualification.qualify_task('B00_s10',tmp_path,None,source_hash='a'*64,environment_hash='b'*64,require_hydra=False)
    value=a.read(tmp_path,'qualification/failures/B00_s10/local.json')
    assert [row['peak_reserved_bytes'] for row in value['memory']['per_gpu']]==[2000,4000,6000,8000]


@pytest.mark.parametrize('task',['teacher_T01_s10','teacher_T04_s10','teacher_T11_s10'])
def test_empty_graph_replicas_keep_all_required_gradients(cpu_replicas,monkeypatch,task):
    from test_luka_target_diversity_kernel_inventory import Train
    from hlt_classification.luka_target_diversity_600k_hydra import training
    train=Train(task)
    # Every selected jet has one leaf: all split graphs are empty.
    indices=np.zeros(128,np.int64)
    monkeypatch.setattr(parallel,'forward',lambda net,task,inputs,indices,**kwargs:cpu_replicas(net,task,inputs,indices))
    kernel=training.Kernel(task,training.new_model(task),train,{},device='cpu',technical=True,draws_per_epoch=192)
    value=kernel.update(indices,epoch=1)
    assert np.isfinite(value['losses']['total']) and kernel.updates==1


def test_synthetic_mechanics_is_data_free_disposable_and_rng_neutral(cpu_replicas,monkeypatch,tmp_path):
    from hlt_classification.luka_target_diversity_600k_hydra import qualification,runtime_state
    monkeypatch.setattr(parallel,'forward',lambda net,task,inputs,indices,**kwargs:cpu_replicas(net,task,inputs,indices))
    before=runtime_state.rng_state()
    value=qualification.mechanics(tmp_path,source_hash='a'*64,environment_hash='b'*64,device='cpu')
    after=runtime_state.rng_state()
    assert value['passed'] and value['mechanical_updates']==2 and value['scientific_updates']==0
    assert not value['particle_reads'] and not value['real_original_roles'] and not value['acceptance_eligible']
    assert value['full_layout']['local_rows']==[32]*4 and value['tail_layout']['local_rows']==[16]*4
    torch.testing.assert_close(before['torch'],after['torch'],rtol=0,atol=0)
    np.testing.assert_array_equal(before['numpy'][1],after['numpy'][1])
    assert before['python']==after['python'] and not list(tmp_path.rglob('*.pt'))


def test_failed_gpu_mechanics_prevents_population_preparation(monkeypatch,tmp_path):
    from hlt_classification.luka_target_diversity_600k_hydra import workers,artifacts as a
    src=c.artifact('SOURCE'); env=c.artifact('ENVIRONMENT',parents=dict(source=src['content_hash']))
    a.publish(tmp_path,'control/source.json',src); a.publish(tmp_path,'control/environment.json',env)
    monkeypatch.setattr(workers.qualification,'allocation',lambda:{})
    monkeypatch.setattr(workers,'runtime_preflight',lambda *args,**kwargs:None)
    def fail(*args,**kwargs): raise RuntimeError('Synthetic mechanics failed')
    monkeypatch.setattr(workers,'_mechanics_process',fail)
    monkeypatch.setattr(workers,'setup',lambda *args,**kwargs:pytest.fail('Real population preparation must not run'))
    with pytest.raises(RuntimeError):
        workers.qualification_campaign(tmp_path,project=tmp_path,dataset=tmp_path/'data',original_population=tmp_path/'original',
            working_root=tmp_path/'working',ram_bytes=90*1024**3)
