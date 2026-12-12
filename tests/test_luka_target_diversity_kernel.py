import hashlib
import numpy as np
import pytest
import torch

from hlt_classification.luka_target_diversity_600k_hydra.students import Student
from hlt_classification.luka_target_diversity_600k_hydra.kernel import Kernel


class Train:
    role="train"; task="B00_s10"
    def __init__(self):
        self.labels=np.arange(384,dtype=np.int64)%6
        self.identities=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(384)])
        self.features=np.random.default_rng(1).normal(size=(384,17,16)).astype(np.float32)
        self.features[:,:,4:]=0
        self.vectors=np.zeros((384,4,16),np.float32)
        self.vectors[:,0,:4]=[4,3,2,1]; self.vectors[:,1,:4]=[.1,.3,-.4,.5]
        self.vectors[:,3,:4]=np.sqrt(self.vectors[:,0,:4]**2+self.vectors[:,1,:4]**2+.1)
        self.mask=np.zeros((384,1,16),bool); self.mask[:,:,:4]=True
    def __len__(self): return len(self.labels)
    def batch(self,indices,*,device):
        return {name:torch.tensor(getattr(self,name)[indices],device=device) for name in ("features","vectors","mask")}


def test_real_native_update_exact_resume_clock_and_optimizer_state():
    old=torch.get_num_threads(); torch.set_num_threads(1)
    try:
        train=Train(); left=Kernel("B00_s10",Student("B00",10),train,{},device="cpu",technical=True,draws_per_epoch=320)
        torch.manual_seed(91)
        left.update(np.arange(128),epoch=1); left.update(np.arange(128,256),epoch=1)
        saved=left.snapshot()
        expected=left.update(np.arange(256,320),epoch=1)
        resumed=Kernel("B00_s10",Student("B00",10),train,{},device="cpu",technical=True,draws_per_epoch=320)
        resumed.restore(saved)
        actual=resumed.update(np.arange(256,320),epoch=1)
        assert actual==expected and actual["draws"]==320 and actual["updates"]==3
        for name,value in left.net.state_dict().items(): torch.testing.assert_close(value,resumed.net.state_dict()[name],rtol=0,atol=0)
        for a,b in zip(left.optimizer.state.values(),resumed.optimizer.state.values()):
            for name in a: torch.testing.assert_close(a[name],b[name],rtol=0,atol=0)
        with pytest.raises(ValueError): resumed.update(np.arange(128),epoch=1)
        wrong=dict(saved); wrong["technical"]=False
        with pytest.raises(ValueError): resumed.restore(wrong)
    finally:
        torch.set_num_threads(old)
