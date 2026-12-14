from copy import deepcopy
from threading import get_ident
from contextlib import nullcontext
import numpy as np
import pytest
import torch
from torch import nn

from hlt_classification.luka_target_diversity_600k_hydra import activation_storage as storage
from hlt_classification.luka_target_diversity_600k_hydra import runtime_state,parallel,native,qualification
from test_luka_target_diversity_kernel import Train
from test_luka_target_diversity_parallel import cpu_replicas


def test_cpu_checkpoint_restores_registered_counter_in_place_on_destination_device():
    model=native.Native()
    counters={name:child._counter for name,child in model.named_modules() if hasattr(child,'_counter')}
    assert counters
    saved=runtime_state.trimmers(model)
    for value in saved.values(): value['counter'].fill_(7)
    identities={name:id(value) for name,value in counters.items()}
    runtime_state.restore_trimmers(model,saved)
    for name,child in model.named_modules():
        if name in counters:
            assert id(child._counter)==identities[name] and child._counter.item()==7
    model.to('meta')
    identities={name:id(child._counter) for name,child in model.named_modules() if name in counters}
    runtime_state.restore_trimmers(model,saved)
    for name,child in model.named_modules():
        if name in counters:
            assert child._counter.device.type=='meta' and id(child._counter)==identities[name]
            assert child._buffers['_counter'] is child._counter and '_counter' in child._non_persistent_buffers_set
    wrong=deepcopy(saved);next(iter(wrong.values()))['counter']=torch.zeros(2,dtype=torch.long)
    with pytest.raises(ValueError,match='counter shape/dtype'): runtime_state.restore_trimmers(model,wrong)


@pytest.mark.parametrize('layout',['transpose','gaps','expand','scalar','empty'])
def test_storage_preserves_view_values_strides_and_independent_snapshot(layout):
    base=torch.arange(60,dtype=torch.float32).reshape(6,10)
    value={'transpose':base.T,'gaps':base[1:5:2,2:9:2],'expand':base[:1,:1].expand(4,7),
           'scalar':base[2,3],'empty':base[:0]}[layout]
    expected=value.clone();packed=storage.pack(value,copy_cpu=True)
    restored=storage.unpack(packed)
    assert restored.shape==value.shape and restored.stride()==value.stride()
    torch.testing.assert_close(restored,expected,rtol=0,atol=0)
    base.add_(100)
    torch.testing.assert_close(storage.unpack(packed),expected,rtol=0,atol=0)


def test_native_offload_reference_preserves_three_updates_bn_rng_gradients_and_adamw(monkeypatch):
    pack=storage.pack
    monkeypatch.setattr(storage,'pack',lambda value:pack(value,copy_cpu=True))
    left=native.Native();right=deepcopy(left);train=Train();labels=torch.tensor(train.labels[:32])
    optimizers=[torch.optim.AdamW(model.parameters(),lr=3e-4) for model in (left,right)]
    wrapper=parallel._Forward(right,'teacher_CONCAT_s10')
    for step in range(3):
        results=[];inputs=[]
        for index,(model,optimizer) in enumerate(zip((left,right),optimizers)):
            batch=train.batch(np.arange(32),device='cpu');batch['features'].requires_grad_();inputs.append(batch['features'])
            optimizer.zero_grad(set_to_none=True);torch.manual_seed(901+step)
            logits=model(**batch) if index==0 else wrapper(**batch)['logits']
            loss=nn.functional.cross_entropy(logits,labels);loss.backward();results.append((logits.detach(),loss.detach()))
            optimizer.step()
        for one,two in zip(results[0],results[1]): torch.testing.assert_close(one,two,rtol=0,atol=0)
        torch.testing.assert_close(inputs[0].grad,inputs[1].grad,rtol=0,atol=0)
        for one,two in zip(left.parameters(),right.parameters()): torch.testing.assert_close(one.grad,two.grad,rtol=0,atol=0)
        for name,value in left.state_dict().items(): torch.testing.assert_close(value,right.state_dict()[name],rtol=0,atol=0)
        for one,two in zip(optimizers[0].state.values(),optimizers[1].state.values()):
            for key in one: torch.testing.assert_close(one[key],two[key],rtol=0,atol=0)


def test_offload_hooks_are_entered_inside_replica_threads(cpu_replicas,monkeypatch):
    seen=[];pack=storage.pack
    def recording(value):
        seen.append(get_ident());return pack(value,copy_cpu=True)
    monkeypatch.setattr(storage,'pack',recording)
    net=native.Native();logits,_=cpu_replicas(net,'teacher_CONCAT_s10',Train(),np.arange(64))
    logits.square().mean().backward()
    assert len(set(seen))>1 and get_ident() not in seen
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_replication_reports_nonpersistent_buffer_on_wrong_device_before_broadcast():
    net=nn.Linear(2,6);net.register_buffer('_counter',torch.zeros(1,device='meta'),persistent=False)
    with pytest.raises(ValueError,match='_counter=meta'):
        parallel._run(net,'teacher_OFFLINE_s10',None,np.arange(128),[torch.device('cpu')]*4)


def test_early_mechanics_exercises_cpu_snapshot_restore(monkeypatch,tmp_path):
    from hlt_classification.luka_target_diversity_600k_hydra.kernel import Kernel
    original=Kernel.restore;calls=[]
    def restore(self,state):
        calls.append(state['draws']);return original(self,state)
    monkeypatch.setattr(Kernel,'restore',restore)
    value=qualification.mechanics(tmp_path,source_hash='a'*64,environment_hash='b'*64,device='cpu')
    assert calls==[128] and value['cpu_snapshot_restore_before_tail'] and not value['acceptance_eligible']


@pytest.mark.parametrize('manual',[False,True])
def test_standalone_parity_is_rng_neutral_and_shape_probes_keep_full_support(monkeypatch,manual):
    from hlt_classification.luka_target_diversity_600k_hydra import mechanics
    original=native.Native.__init__;pack=storage.pack
    def initialized(self):
        original(self)
        if manual:
            for module in self.modules():
                if hasattr(module,'use_sdpa'):module.use_sdpa=False
    monkeypatch.setattr(native.Native,'__init__',initialized)
    monkeypatch.setattr(storage,'pack',lambda value:pack(value,copy_cpu=True))
    state=torch.get_rng_state().clone();value=mechanics.storage_parity(device='cpu')
    torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)
    assert value['passed'] and value['updates']==3 and not value['acceptance_eligible']
    assert mechanics.SHAPES==(('B00_s10',280,None),('teacher_OFFLINE_s10',316,None),
        ('teacher_CONCAT_s10',596,None),('teacher_FUSION_s10',280,316))
    monkeypatch.setattr(mechanics,'SHAPES',tuple((task,8,8 if context else None) for task,_,context in mechanics.SHAPES))
    result=mechanics.maximum_shapes(device='cpu')
    assert len(result)==4 and all(row['cpu_snapshot_restored'] and row['updates']==2 for row in result)
    torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)


def test_mechanics_command_cannot_prepare_particles_and_has_thin_shell_dispatch(monkeypatch,tmp_path):
    from pathlib import Path
    from hlt_classification.luka_target_diversity_600k_hydra import workers
    calls=[]
    monkeypatch.setattr(workers.qualification,'allocation',lambda:calls.append('allocation') or {'allocated_memory_mib':196608})
    monkeypatch.setattr(workers,'runtime_preflight',lambda *args:calls.append('runtime'))
    monkeypatch.setattr(workers.a,'read',lambda root,name:{'content_hash':'a'*64})
    monkeypatch.setattr(workers.qualification,'mechanics',lambda *args,**kwargs:calls.append(kwargs) or {'passed':True})
    monkeypatch.setattr(workers,'setup',lambda *args,**kwargs:pytest.fail('No jet preparation allowed'))
    monkeypatch.setattr(workers,'qualify_all',lambda *args,**kwargs:pytest.fail('No real fit paths allowed'))
    assert workers.qualify_mechanics(tmp_path,project=tmp_path)['passed']
    assert calls[:2]==['allocation','runtime'] and calls[2]['stress'] is True
    root=Path(__file__).resolve().parents[1]
    assert 'qualify-mechanics --root "$ROOT"' in (root/'sbatch/luka_target_diversity_600k_hydra_qualify.sh').read_text()


def test_storage_scope_follows_native_training_mode_and_gradient_flag(monkeypatch):
    enabled=[]
    monkeypatch.setattr(storage,'storing',lambda **kwargs:enabled.append(kwargs['enabled']) or nullcontext())
    net=native.Native();wrapper=parallel._Forward(net,'teacher_CONCAT_s10');batch=Train().batch(np.arange(4),device='cpu')
    net.eval();wrapper(**batch)
    net.train();wrapper(**batch)
    with torch.no_grad():wrapper(**batch)
    net.train();parallel._Forward(net,'teacher_OFFLINE_s10')(**batch)
    assert enabled==[False,True,False,False]
    assert storage.applies('teacher_CONCAT_s10')
    assert not any(storage.applies(task) for task in ('B00_s10','B03_s10','teacher_OFFLINE_s10','teacher_FUSION_s10'))
