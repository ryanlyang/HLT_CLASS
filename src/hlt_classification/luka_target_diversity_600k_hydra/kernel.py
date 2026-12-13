"""The full production update and exact state restore used by training and probes."""
from copy import deepcopy
import numpy as np
import torch
import os

from . import contracts as c,registry as r,teacher_models,losses,parallel
from .contrastive import Sampler,keys_from_targets
from .initialization import optimizer_groups
from .readouts import Averages
from .runtime_state import rng_state,restore_rng,trimmers,restore_trimmers
from .targets import Targets


def cpu(value):
    if isinstance(value,torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value,dict): return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list): return [cpu(x) for x in value]
    if isinstance(value,tuple): return tuple(cpu(x) for x in value)
    return deepcopy(value)


def finite_tensors(values, message):
    groups = {}
    for value in values: groups.setdefault(value.device,[]).append(value)
    for values in groups.values():
        if not torch.stack([torch.isfinite(x).all() for x in values]).all(): raise ValueError(message)


class Kernel:
    def __init__(self, task, net, train, banks, *, device, technical=False, draws_per_epoch=c.DRAWS):
        self.task,self.definition,self.net,self.train = task,r.cell(task),net,train
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda",torch.cuda.current_device())
        if self.device.type == "cpu": self.device = torch.device("cpu")
        if (type(technical) is not bool or type(draws_per_epoch) is not int or not 1 <= draws_per_epoch <= c.DRAWS
                or draws_per_epoch%64 or (not technical and draws_per_epoch != c.DRAWS)):
            raise ValueError("Scientific and disposable technical draw budgets differ")
        self.technical,self.draws_per_epoch = technical,draws_per_epoch
        if train.role != "train" or train.task != task:
            raise PermissionError("Update requires task-bound TRAIN inputs")
        if any(p.dtype != torch.float32 or p.device != self.device for p in net.parameters()):
            raise ValueError("Update requires the registered device and FP32 parameters")
        if self.device.type == "cuda":
            if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8":
                raise PermissionError("Qualified CUDA workers require CUBLAS_WORKSPACE_CONFIG=:4096:8 before runtime initialization")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark=False
            torch.use_deterministic_algorithms(True)
        self.targets = Targets(task,banks,device=self.device)
        self.sampler = None
        if self.definition["role"] == "student" and self.definition["base"] == "MULTI3_C":
            bank = banks["O"]
            targets = bank.gather(np.arange(bank.rows,dtype=np.int64))["global"]
            keys = keys_from_targets(targets)
            self.sampler = Sampler(keys,train.identities,train.labels,seed=self.definition["seed"],device=self.device)
        groups,self.groups = optimizer_groups(net)
        self.optimizer = torch.optim.AdamW(groups,lr=3e-4,betas=(.9,.999),eps=1e-8)
        self.averages = Averages() if self.definition["role"] == "student" or self.definition.get("bank") in ("O",None) else None
        self.draws,self.updates = 0,0

    def update(self, indices, *, epoch):
        indices = np.asarray(indices)
        if (indices.dtype.kind not in "iu" or indices.ndim != 1 or len(indices) not in (64,128)
                or np.any(indices < 0) or np.any(indices >= len(self.train))
                or type(epoch) is not int or epoch < 1 or epoch > 20):
            raise ValueError("Invalid registered TRAIN update batch")
        if epoch != self.draws//self.draws_per_epoch+1 or len(indices) != min(128,self.draws_per_epoch-self.draws%self.draws_per_epoch):
            raise ValueError("Epoch/batch disagrees with the committed draw cursor")
        endpoint = self.draws+len(indices)
        t = c.position(endpoint)
        lr = c.learning_rate(t)
        for group in self.optimizer.param_groups: group["lr"] = lr
        self.net.train()
        self.optimizer.zero_grad(set_to_none=True)
        value,parts = self.objective(indices,epoch=epoch,position=t)
        finite_tensors([value],"Nonfinite required loss")
        value.backward()
        missing = [name for name,p in self.net.named_parameters() if p.requires_grad and p.grad is None]
        if missing: raise ValueError("Disconnected required trainable parameters: "+", ".join(missing))
        finite_tensors([p.grad for p in self.net.parameters() if p.grad is not None],"Nonfinite required parameter gradient")
        self.optimizer.step()
        finite_tensors([p for p in self.net.parameters() if p.requires_grad],"Nonfinite updated parameter")
        finite_tensors([value for state in self.optimizer.state.values() for value in state.values() if isinstance(value,torch.Tensor)],"Nonfinite AdamW state")
        self.draws,self.updates = endpoint,self.updates+1
        if self.averages is not None: self.averages.update(self.net,endpoint,len(indices))
        names = list(parts)
        scalar = torch.stack([parts[k].detach() for k in names]).cpu().tolist()
        return dict(losses=dict(zip(names,scalar)),draws=self.draws,updates=self.updates,position=t,lr=lr,batch=len(indices))

    def objective(self, indices, *, epoch, position, sampler=None):
        labels = torch.as_tensor(self.train.labels[indices],device=self.device,dtype=torch.long)
        keys = None
        if self.sampler is not None:
            candidates = (self.sampler if sampler is None else sampler).sample(indices,epoch)
            if not np.array_equal(candidates[:,0],indices): raise ValueError("Paired positive identity differs")
            keys = self.sampler.candidate_keys(candidates)
        with torch.autocast(self.device.type,enabled=False):
            if self.definition["role"] == "student":
                self.net.capture = True
                logits,_ = parallel.forward(self.net,self.task,self.train,indices,device=self.device)
                value,parts = losses.student(self.net,logits,labels,self.targets.gather(indices),position=position,keys=keys)
            else:
                logits,_ = parallel.forward(self.net,self.task,self.train,indices,device=self.device)
                kind = self.definition.get("bank") or "O"
                value,parts = losses.teacher_components(kind,logits,labels,
                    offline_logits=self.targets.incoming_logits(indices) if kind == "U" else None)
        return value,parts

    def snapshot(self):
        return dict(task=self.task,recipe_hash=c.recipe()["content_hash"],groups=deepcopy(self.groups),
            technical=self.technical,draws_per_epoch=self.draws_per_epoch,
            model=cpu(self.net.state_dict()),optimizer=cpu(self.optimizer.state_dict()),
            averages=self.averages.snapshot() if self.averages is not None else None,
            rng=cpu(rng_state()),trimmers=cpu(trimmers(self.net)),draws=self.draws,updates=self.updates)

    def restore(self, state):
        if (state["task"] != self.task or state["recipe_hash"] != c.recipe()["content_hash"]
                or state["groups"] != self.groups or type(state["draws"]) is not int or type(state["updates"]) is not int
                or state["technical"] is not self.technical or state["draws_per_epoch"] != self.draws_per_epoch
                or not 0 <= state["draws"] <= self.draws_per_epoch*c.EPOCHS or state["updates"] < 0):
            raise ValueError("Restart task/recipe/groups/clocks differ")
        completed,remainder = divmod(state["draws"],self.draws_per_epoch)
        if remainder%128 or state["updates"] != completed*((self.draws_per_epoch+127)//128)+remainder//128:
            raise ValueError("Restart draw/update clocks disagree")
        current = self.net.state_dict()
        if set(state["model"]) != set(current): raise ValueError("Restart model inventory differs")
        for name,value in state["model"].items():
            if value.shape != current[name].shape or value.dtype != current[name].dtype or not torch.isfinite(value).all():
                raise ValueError("Restart tensor shape/dtype/finiteness differs")
        self.net.load_state_dict(state["model"],strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        if state["updates"] and len(self.optimizer.state) != sum(p.requires_grad for p in self.net.parameters()):
            raise ValueError("Restart AdamW parameter inventory incomplete")
        for parameter,values in self.optimizer.state.items():
            step = values.get("step")
            if not isinstance(step,torch.Tensor) or step.numel() != 1 or not torch.isfinite(step) or step.item() != state["updates"]:
                raise ValueError("Restart AdamW step clock differs")
            for name in ("exp_avg","exp_avg_sq"):
                if (name not in values or values[name].shape != parameter.shape or values[name].dtype != torch.float32
                        or not torch.isfinite(values[name]).all() or (name == "exp_avg_sq" and torch.any(values[name] < 0))):
                    raise ValueError("Restart AdamW state differs")
        if (state["averages"] is None) != (self.averages is None): raise ValueError("Restart EMA capability differs")
        if self.averages is not None: self.averages.restore(state["averages"],self.device)
        self.draws,self.updates = state["draws"],state["updates"]
        restore_trimmers(self.net,state["trimmers"])
        restore_rng(state["rng"])
