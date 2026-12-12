"""Ordered validation and TRAIN-only bank export; no final-test capability."""
import numpy as np
import torch

from . import registry as r,teacher_models,banks,native,metrics
from .runtime_state import preserve
from .initialization import isolated,seeds


@torch.no_grad()
def predict(net, task, inputs, *, device):
    row = r.cell(task)
    if inputs.role != "validation" or inputs.task != task:
        raise PermissionError("Prediction requires the exact task's validation role")
    probabilities = np.empty((len(inputs),6),np.float32)
    logits_saved = np.empty_like(probabilities)
    capture = getattr(net,"capture",None)
    try:
        with preserve(net):
            net.eval()
            if capture is not None: net.capture = False
            for start in range(0,len(inputs),128):
                stop = min(start+128,len(inputs))
                batch = inputs.batch(np.arange(start,stop,dtype=np.int64),device=device)
                logits = net(**batch) if row["role"] == "student" else teacher_models.forward(net,task,batch)[0]
                if logits.shape != (stop-start,6) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                    raise ValueError("Invalid native validation predictions")
                logits_saved[start:stop] = logits.cpu().numpy()
                probabilities[start:stop] = torch.softmax(logits,dim=1).cpu().numpy()
    finally:
        if capture is not None: net.capture = capture
    return probabilities,logits_saved


def evaluate(net, task, inputs, *, device):
    p,logits = predict(net,task,inputs,device=device)
    measured = metrics.evaluate(inputs.labels,p,pt=inputs.pt)
    if r.cell(task).get("bank") == "Q06":
        from sklearn.metrics import roc_auc_score
        sigmoid = torch.sigmoid(torch.from_numpy(logits)).numpy().astype(np.float64)
        measured["sigmoid_diagnostic"] = dict(macro_binary_ovr_auc=float(np.mean([
            roc_auc_score(inputs.labels == cls,sigmoid[:,cls]) for cls in range(6)])),selection_eligible=False)
    return measured,p


@torch.no_grad()
def export_bank(folder, net, task, train, *, parents, technical=False,raw_root=None,compression=None):
    row = r.cell(task)
    if row["role"] != "teacher" or row["bank"] is None or train.role != "train" or train.task != task:
        raise PermissionError("Only declared RAW teacher producers export TRAIN banks")
    with preserve(net):
        net.eval()
        def export(start,stop):
            batch = train.batch(np.arange(start,stop,dtype=np.int64),device=next(net.parameters()).device)
            logits,slots = teacher_models.forward(net,task,batch)
            if logits.dtype != torch.float32 or any(x.dtype != torch.float32 for x in slots.values()):
                raise ValueError("RAW bank export requires the qualified FP32 model path")
            result = {name:x.detach().float().cpu().numpy().copy() for name,x in slots.items()}
            if row["bank"] == "O": result["__raw_logits__"] = logits.detach().float().cpu().numpy().copy()
            return result
        return banks.build(folder,bank=row["bank"],identities=train.identities,labels=train.labels,parents=parents,
                           export=export,technical=technical,raw_root=raw_root,compression=compression)


def verify_native(net, task, validation, state, *, device):
    row = r.cell(task)
    if row["role"] != "student": raise PermissionError("Only students certify HLT deployment")
    with isolated(seeds(row["seed"])["native"]): deployed = native.Native().to(device)
    deployed.load_state_dict(state,strict=True)
    expected,logits1 = predict(net,task,validation,device=device)
    actual,logits2 = predict(deployed,task,validation,device=device)
    if not np.array_equal(expected,actual) or not np.array_equal(logits1,logits2):
        raise ValueError("Full validation native deployment parity differs")
    return dict(rows=len(actual),native_only=True,strict_load=True,probabilities_exact=True,logits_exact=True),actual
