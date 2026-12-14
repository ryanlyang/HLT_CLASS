"""Disposable synthetic parity and conservative support probes, never acceptance."""
from copy import deepcopy
from contextlib import nullcontext
import gc
import numpy as np
import torch

from . import activation_storage,parallel,native,resources,runtime_state,contracts as c,artifacts as a,memory_observer
from .initialization import optimizer_groups

# Upper bounds from the operator's registered population scalar inventory.
# CONCAT deliberately combines endpoint maxima; joint attainment is not claimed.
SHAPES=(("B00_s10",280,None),("teacher_OFFLINE_s10",316,None),
        ("teacher_CONCAT_s10",596,None),("teacher_FUSION_s10",280,316))


class Synthetic:
    role="train"
    def __init__(self,task="B00_s10",support=8,context=None):
        self.task=task;self.labels=np.arange(192,dtype=np.int64)%6
        self.arrays=self._arrays(support,901)
        if context is not None:
            self.arrays.update({"context_"+key:value for key,value in self._arrays(context,902).items()})
    @staticmethod
    def _arrays(support,seed):
        features=np.random.default_rng(seed).normal(size=(192,17,support)).astype(np.float32)
        vectors=np.zeros((192,4,support),np.float32)
        vectors[:,0]=np.arange(1,support+1);vectors[:,1]=.1;vectors[:,2]=.2
        vectors[:,3]=np.sqrt((vectors[:,:3]**2).sum(1)+1)
        return dict(features=features,vectors=vectors,mask=np.ones((192,1,support),bool))
    def __len__(self):return 192
    def batch(self,indices,*,device):
        return {name:torch.tensor(value[indices],device=device) for name,value in self.arrays.items()}


def storage_parity(*,device):
    """Three direct native/reference updates at local32, exact FP32 comparisons."""
    rng=runtime_state.rng_state()
    try:
        left=native.Native().to(device);right=deepcopy(left);train=Synthetic()
        optimizers=[torch.optim.AdamW(optimizer_groups(model)[0],lr=3e-4) for model in (left,right)]
        wrapper=parallel._Forward(right,"teacher_CONCAT_s10")
        for step in range(3):
            outputs=[];features=[];states=[]
            for side,(model,optimizer) in enumerate(zip((left,right),optimizers)):
                batch=train.batch(np.arange(32),device=device);batch["features"].requires_grad_()
                features.append(batch["features"])
                optimizer.zero_grad(set_to_none=True);torch.manual_seed(901+step)
                logits=model(**batch) if side==0 else wrapper(**batch)["logits"]
                loss=torch.nn.functional.cross_entropy(logits,torch.tensor(train.labels[:32],device=device))
                loss.backward();optimizer.step();outputs.append((logits.detach(),loss.detach()))
                state=runtime_state.rng_state();states.append((state["torch"],state["cuda"]))
            for one,two in zip(outputs[0],outputs[1]):torch.testing.assert_close(one,two,rtol=0,atol=0)
            torch.testing.assert_close(features[0].grad,features[1].grad,rtol=0,atol=0)
            for one,two in zip(left.parameters(),right.parameters()):torch.testing.assert_close(one.grad,two.grad,rtol=0,atol=0)
            for name,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[name],rtol=0,atol=0)
            for one,two in zip(optimizers[0].state.values(),optimizers[1].state.values()):
                for key in one:torch.testing.assert_close(one[key],two[key],rtol=0,atol=0)
            for one,two in zip(states[0],states[1]):
                if one is None:assert two is None
                else:
                    if isinstance(one,torch.Tensor):one,two=[one],[two]
                    for a,b in zip(one,two):torch.testing.assert_close(a,b,rtol=0,atol=0)
        return dict(passed=True,device=str(device),updates=3,local_rows=32,
            logits_loss_feature_gradients_parameter_gradients_bn_rng_adamw_exact=True,
            policy=activation_storage.POLICY,synthetic_only=True,acceptance_eligible=False)
    finally:
        runtime_state.restore_rng(rng)


def selected(task):
    if task not in c.MECHANICS_TASKS:raise ValueError("Unknown synthetic mechanics task")
    return SHAPES if task=="all" else tuple(row for row in SHAPES if row[0]==task)


def live_gpu_allocator():
    if not torch.cuda.is_initialized():return None
    return [dict(index=index,allocated_bytes=torch.cuda.memory_allocated(index),
        reserved_bytes=torch.cuda.memory_reserved(index)) for index in range(torch.cuda.device_count())]


def maximum_shapes(*,device,task="all",root=None,parents=None):
    from . import training
    from .kernel import Kernel
    rng=runtime_state.rng_state();results=[]
    try:
        for task,support,context in selected(task):
            print(f"TD600K synthetic support probe started: {task} support={support} context={context}",flush=True)
            watch=memory_observer.Watch(root,task,parents=parents,extra=live_gpu_allocator) if root is not None else None
            def exercise():
                kernel=Kernel(task,net,train,{},device=device,technical=True,draws_per_epoch=192)
                parallel.seed_dropout(901,device=device)
                if watch:watch.checkpoint("full128_begin")
                kernel.update(np.arange(128),epoch=1)
                if watch:watch.checkpoint("full128_done_restore_begin")
                kernel.restore(kernel.snapshot())
                if watch:watch.checkpoint("restore_done_tail64_begin")
                kernel.update(np.arange(128,192),epoch=1)
                if watch:watch.checkpoint("tail64_done")
            with watch if watch is not None else nullcontext():
                if watch:watch.checkpoint("construction_begin")
                train=Synthetic(task,support,context);net=training.new_model(task).to(device)
                if watch:watch.checkpoint("construction_done")
                _,measurement=resources.measure(exercise,device=device)
            result=dict(task=task,support=support,context_support=context,measurement=measurement,
                updates=2,cpu_snapshot_restored=True,synthetic_only=True,conservative_shape_only=True)
            results.append(result)
            if root is not None:
                a.publish(root,f"technical/qualification/mechanics_probes/{task}.json",c.artifact("TECHNICAL_RECEIPT",
                    technical=True,parents=parents,passed=True,probe=result,particle_reads=False,
                    original_roles=False,acceptance_eligible=False))
            del net,train;gc.collect()
            if torch.device(device).type=="cuda":
                for index in range(4):
                    with torch.cuda.device(index):torch.cuda.empty_cache()
            print(f"TD600K synthetic support probe passed: {task}",flush=True)
        return results
    finally:runtime_state.restore_rng(rng)
