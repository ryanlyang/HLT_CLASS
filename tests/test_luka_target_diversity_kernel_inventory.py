"""Every registered model/objective through the actual full-update kernel.

The bank objects below are explicitly in-memory unit fixtures. They cannot
validate as reusable banks or satisfy any Hydra acceptance receipt.
"""
import hashlib
import numpy as np
import pytest
import torch

from hlt_classification.luka_target_diversity_600k_hydra import registry as r,training,inputs,trees,diagnostics
from hlt_classification.luka_target_diversity_600k_hydra.physics import Physical
from hlt_classification.luka_target_diversity_600k_hydra.kernel import Kernel


class Bank:
    def __init__(self,name,rows): self.name,self.rows,self.manifest=name,rows,dict(bank=name)
    def gather(self,indices):
        return {name:np.sin(np.asarray(indices)[:,None]*.013+np.arange(width)[None,:]*.07+slot).astype(np.float32)
                for slot,(name,width) in enumerate(r.slots(self.name))}
    def gather_logits(self,indices):
        return np.cos(np.asarray(indices)[:,None]*.01+np.arange(6)[None,:]).astype(np.float32)


class Train:
    role="train"
    def __init__(self,task):
        self.task,self.definition=task,r.cell(task)
        self.labels=np.arange(5400,dtype=np.int64)%6
        self.pt=650.+100*((np.arange(5400)//6)%20)
        self.identities=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(5400)])
        self.ps=[]
        for n in (1,3,5):
            x=np.zeros((n,4)); x[:,0]=np.arange(n)+1; x[:,1]=.2*np.arange(n); x[:,3]=np.sqrt((x[:,:3]**2).sum(1)+.1)
            self.ps.append(Physical(x,np.zeros(n,np.int8),np.ones(n,np.int8),np.zeros((n,4)),np.zeros((n,4),bool),tuple(map(str,range(n)))))
        self.ts=[trees.cluster(p.p4) for p in self.ps]
    def __len__(self): return len(self.labels)
    def batch(self,indices,*,device):
        ps=[self.ps[i%3] for i in indices]; kind=self.definition.get("bank")
        if kind is not None and kind.startswith("T"):
            return inputs.teacher_batch(ps,kind,device=device,tree_values=[self.ts[i%3] for i in indices],tree_moments=(np.zeros(5),np.ones(5)))
        batch=inputs.frontend(ps,device=device)
        if kind=="F": batch.update({"context_"+k:v.clone() for k,v in batch.copy().items()})
        return batch


TASKS=tuple(task for task in r.fits() if r.cell(task)["role"]=="teacher" or r.cell(task)["seed"]==10)


@pytest.mark.parametrize("task",TASKS)
def test_registered_full128_and_tail64_update(task):
    old=torch.get_num_threads(); torch.set_num_threads(1)
    try:
        train=Train(task)
        banks={name:Bank(name,len(train)) for name in r.required_banks(task)}
        net=training.new_model(task)
        kernel=Kernel(task,net,train,banks,device="cpu",technical=True,draws_per_epoch=192)
        full=kernel.update(np.arange(128),epoch=1)
        tail=kernel.update(np.arange(128,192),epoch=1)
        assert full["batch"]==128 and tail["batch"]==64 and kernel.draws==192 and kernel.updates==2
        assert np.isfinite(list(full["losses"].values())).all() and np.isfinite(list(tail["losses"].values())).all()
    finally: torch.set_num_threads(old)


def test_full_contrastive_query_probe_preserves_next_update_and_drops_probe_graph():
    old=torch.get_num_threads(); torch.set_num_threads(1)
    try:
        task="Q10_W10_s10"; train=Train(task)
        frozen={name:Bank(name,len(train)) for name in r.required_banks(task)}
        left=Kernel(task,training.new_model(task),train,frozen,device="cpu",technical=True,draws_per_epoch=192)
        torch.manual_seed(91); left.update(np.arange(128),epoch=1)
        snapshot=left.snapshot(); predictions,query=left.net.predictions,left.net.query
        evidence=diagnostics.gradients(left,1)
        assert set(evidence["components"])=={"ce","base_embedding","contrastive","Q10"}
        assert left.net.predictions is predictions and left.net.query is query
        expected=left.update(np.arange(128,192),epoch=1)
        right=Kernel(task,training.new_model(task),train,frozen,device="cpu",technical=True,draws_per_epoch=192)
        right.restore(snapshot)
        assert right.update(np.arange(128,192),epoch=1)==expected
        for name,value in left.net.state_dict().items(): torch.testing.assert_close(value,right.net.state_dict()[name],rtol=0,atol=0)
    finally: torch.set_num_threads(old)
