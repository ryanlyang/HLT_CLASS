"""All registered paths through twenty disposable epochs and publication.

Tiny test-only models replace architecture factories. The draw denominator is
scaled only inside this fixture to reach the real EMA/BN/late-selection code.
These artifacts are technical, have synthetic lineage, and cannot qualify any
scientific execution. Separate tests exercise every real architecture/update.
"""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from hlt_classification.luka_target_diversity_600k_hydra import (
    artifacts as a, contracts as c, registry as r, training, native,
    teacher_models, publication, verification, loaders, reporting, ram_store,
)
from hlt_classification.luka_target_diversity_600k_hydra.initialization import isolated


class TinyCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(17,4)
        self.bn=nn.BatchNorm1d(4)
        self.dropout=nn.Dropout(.2)
        self.fc=nn.Linear(4,6)

    def hidden(self,features):
        return self.dropout(torch.tanh(self.bn(self.embed(features[:,:,0]))))


class TinyNative(nn.Module):
    def __init__(self):
        super().__init__()
        self.mod=TinyCore()

    def forward(self,features,vectors,mask):
        return self.mod.fc(self.mod.hidden(features))

    def native_state(self):
        return {k:v.detach().cpu().clone() for k,v in self.state_dict().items() if k.startswith("mod.")}


class TinyStudent(TinyNative):
    def __init__(self,task):
        super().__init__()
        self.definition=r.cell(task)
        base=self.definition["base"]
        targets=[] if base=="CE" else ["U"] if base=="W5" else ["U","C","F"]
        targets += [group["target"] for group in self.definition["groups"]]
        self.predictors=nn.ModuleDict({target:nn.ModuleDict({slot:nn.Linear(4,width)
            for slot,width in r.slots(target)}) for target in targets})
        self.matching=nn.Linear(4,128) if base=="MULTI3_C" else None
        self.capture=True
        self.predictions={}
        self.query=None

    def forward(self,features,vectors,mask):
        h=self.mod.hidden(features)
        self.predictions={target:{slot:head(h) for slot,head in heads.items()}
            for target,heads in self.predictors.items()} if self.capture else {}
        self.query=self.matching(h) if self.capture and self.matching is not None else None
        return self.mod.fc(h)


class TinyRepresentation(nn.Module):
    def __init__(self,bank):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(17,4),nn.Tanh(),nn.Dropout(.2))
        self.heads=nn.ModuleDict({slot:nn.Linear(4,width) for slot,width in r.slots(bank)})
        self.fc=nn.Linear(sum(width for _,width in r.slots(bank)),6)

    def forward(self,features,vectors,mask):
        h=self.encoder(features[:,:,0])
        slots={slot:head(h) for slot,head in self.heads.items()}
        return self.fc(torch.cat(list(slots.values()),dim=-1)),slots


def tiny_model(task):
    row=r.cell(task)
    with isolated(training.seeds(row["seed"])["native"]):
        if row["role"]=="student": return TinyStudent(task)
        if row["bank"] in (None,"O","U","C"): return TinyNative()
        return TinyRepresentation(row["bank"])


def tiny_teacher_forward(net,task,batch):
    if isinstance(net,TinyRepresentation): return net(**batch)
    h=net.mod.hidden(batch["features"])
    return net.mod.fc(h),{"global":h.repeat(1,32)}


class SyntheticInputs:
    def __init__(self,task,role,arrays,manifest):
        self.task,self.role,self.manifest=task,role,manifest
        for key,value in arrays.items(): setattr(self,key,value)

    def __len__(self): return len(self.labels)

    def batch(self,indices,*,device):
        # No label information: every row has precisely the same features.
        return dict(features=torch.zeros((len(indices),17,1),device=device),
            vectors=torch.zeros((len(indices),4,1),device=device),
            mask=torch.ones((len(indices),1,1),dtype=torch.bool,device=device))


def test_all_122_twenty_epoch_cycles_publish_poor_targets_raw_ema_and_complete_reports(tmp_path,monkeypatch):
    old=torch.get_num_threads(); torch.set_num_threads(1)
    root=ram_store.register(tmp_path/"working",max_bytes=2*1024**3)
    try:
        monkeypatch.setattr(c,"DRAWS",192)
        monkeypatch.setattr(training,"new_model",tiny_model)
        monkeypatch.setattr(teacher_models,"new",tiny_model)
        monkeypatch.setattr(teacher_models,"forward",tiny_teacher_forward)
        monkeypatch.setattr(native,"Native",TinyNative)
        metadata={}
        for role,rows in (("train",5400),("validation",120)):
            metadata[role]=dict(identities=np.array([np.frombuffer(hashlib.sha256((role+str(i)).encode()).digest(),np.uint8)
                for i in range(rows)]),labels=np.arange(rows,dtype=np.int64)%6,
                pt=650.+100*((np.arange(rows)//6)%20))
        source_hash="a"*64
        pop=SimpleNamespace(manifest=c.artifact("POPULATION_BINDING",technical=True,
            parents=dict(source=source_hash),purpose="synthetic_twenty_epoch_control_flow_only"),arrays=metadata.__getitem__)
        inp=c.artifact("INPUTS",technical=True,parents=dict(source=source_hash,population=pop.manifest["content_hash"]))
        a.publish(root/"inputs","inputs.json",inp)
        completed={}; pending=list(r.fits())
        progress=tmp_path/"completed_rows.jsonl"
        while pending:
            ready=[task for task in pending if all(parent in completed for parent in r.dependencies()[task])]
            assert ready
            for task in ready:
                train=SyntheticInputs(task,"train",metadata["train"],inp)
                val=SyntheticInputs(task,"validation",metadata["validation"],inp)
                bank=loaders.targets(root,task,pop,source_hash=source_hash,technical=True)
                parents=dict(source=source_hash,inputs=inp["content_hash"],
                    **{"bank_"+name:value.manifest["content_hash"] for name,value in bank.items()})
                folder=root/"fits"/task
                report,selected,kernel,store=training.fit(task,folder,train,val,bank,parents=parents,
                    job_id=0,device="cpu",budget=training.Budget(epochs=20,draws=192,technical=True))
                assert report["epochs"]==20 and report["updates"]==40 and report["completed_draws"]==3840
                row=r.cell(task)
                readouts={"RAW","EMA05"} if row["role"]=="student" or row["bank"] in (None,"O") else {"RAW"}
                assert set(selected)==readouts
                assert all(value is not None for value in report["late16_20_auc"].values())
                for frame in selected.values():
                    assert frame["metrics"]["primary"]["accuracy"]<=1/6+1e-8
                    assert frame["metrics"]["primary"]["macro_ovr_auc"]==.5
                result=publication.finalize(task,folder,train,val,report,selected,parents=parents,
                    population_hash=pop.manifest["content_hash"],device="cpu",technical=True)
                assert verification.fit(folder,task,train,val,parents=parents,
                    population_hash=pop.manifest["content_hash"],technical=True)==result
                assert set(result["readouts"])==readouts and not result["scientific_publication"]
                marker=c.artifact("TASK",technical=True,parents=dict(fit=result["content_hash"]),
                    task=task,stage="published_and_verified")
                store.retire_completed(marker)
                completed[task]=dict(fit_hash=result["content_hash"],epochs=20,readouts=sorted(readouts))
                with progress.open("a",encoding="utf-8") as handle:
                    handle.write(json.dumps(dict(task=task,**completed[task]))+"\n")
                pending.remove(task)
                del kernel,bank,selected
        assert set(completed)==set(r.fits()) and len(completed)==122
        results=reporting.results(root,technical=True)
        assert len(results["rows"])==122 and all(row["status"]=="published_metadata_only" for row in results["rows"])
        assert all(value["available_seeds"]==2 for item in results["seed_aggregates"].values()
            for readout in item.values() for value in readout.values())
        assert not list(root.rglob("*.npy")) and not list(root.rglob("*.pt"))
    finally:
        ram_store.release(root); torch.set_num_threads(old)


@pytest.mark.parametrize("task",["B00_s11","Q10_W10_s10","teacher_OFFLINE_s11"])
def test_twenty_epoch_resume_across_ema_start_and_late_window(tmp_path,monkeypatch,task):
    from test_luka_target_diversity_kernel_inventory import Bank
    old=torch.get_num_threads(); torch.set_num_threads(1)
    root=ram_store.register(tmp_path/"working")
    try:
        monkeypatch.setattr(c,"DRAWS",192)
        monkeypatch.setattr(training,"new_model",tiny_model)
        monkeypatch.setattr(teacher_models,"new",tiny_model)
        monkeypatch.setattr(teacher_models,"forward",tiny_teacher_forward)
        monkeypatch.setattr(native,"Native",TinyNative)
        rows=5400
        arrays=dict(identities=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8)
            for i in range(rows)]),labels=np.arange(rows,dtype=np.int64)%6,
            pt=650.+100*((np.arange(rows)//6)%20))
        inp=c.artifact("INPUTS",technical=True,purpose="synthetic_resume_only")
        train=SyntheticInputs(task,"train",arrays,inp)
        val=SyntheticInputs(task,"validation",{key:value[:120] for key,value in arrays.items()},inp)
        bank={name:Bank(name,rows) for name in r.required_banks(task)}
        parents=dict(source="a"*64,inputs=inp["content_hash"])
        budget=training.Budget(epochs=20,draws=192,technical=True)
        report,selected,reference,_=training.fit(task,root/"reference",train,val,bank,
            parents=parents,job_id=0,device="cpu",budget=budget)
        class Interrupted(RuntimeError): pass
        for boundary in (3,17):
            def stop(epoch,boundary=boundary):
                if epoch==boundary: raise Interrupted("controlled synthetic interruption")
            with pytest.raises(Interrupted):
                training.fit(task,root/"resumed",train,val,bank,parents=parents,
                    job_id=0,device="cpu",budget=budget,after_epoch=stop)
        resumed_report,resumed_selected,resumed,store=training.fit(task,root/"resumed",train,val,bank,
            parents=parents,job_id=0,device="cpu",budget=budget)
        assert len(store.history())==20 and resumed.updates==reference.updates==40
        assert resumed_report["selection"]==report["selection"]
        assert resumed_report["late16_20_auc"]==report["late16_20_auc"]
        assert resumed.averages.started_draws==reference.averages.started_draws==576
        for name,value in reference.net.state_dict().items():
            torch.testing.assert_close(value,resumed.net.state_dict()[name],rtol=0,atol=0)
        for name,value in reference.averages.values.items():
            torch.testing.assert_close(value,resumed.averages.values[name],rtol=0,atol=0)
        for left,right in zip(reference.optimizer.state.values(),resumed.optimizer.state.values()):
            assert set(left)==set(right)
            for key in left: torch.testing.assert_close(left[key],right[key],rtol=0,atol=0)
        for name in ("RAW","EMA05"):
            np.testing.assert_array_equal(selected[name]["probabilities"],resumed_selected[name]["probabilities"])
    finally:
        ram_store.release(root); torch.set_num_threads(old)
