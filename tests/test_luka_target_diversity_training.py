import numpy as np
import pytest
import torch

from test_luka_target_diversity_kernel import Train
from hlt_classification.luka_target_diversity_600k_hydra import training,contracts as c,inference,publication,verification,diagnostics,banks
from hlt_classification.luka_target_diversity_600k_hydra import ram_store


class Inputs(Train):
    def __init__(self,role):
        super().__init__()
        self.role=role
        self.pt=650.+100*((np.arange(len(self.labels))//6)%20)
        self.manifest=c.artifact("INPUTS",technical=True,purpose="local_synthetic_fixture")


def test_whole_native_fit_interrupted_epoch_resume_report_and_deployment(tmp_path):
    old=torch.get_num_threads(); torch.set_num_threads(1)
    try:
        train,val=Inputs("train"),Inputs("validation")
        parents=dict(source="a"*64,spec="b"*64,inputs=train.manifest["content_hash"])
        budget=training.Budget(epochs=2,draws=320,technical=True)
        report,selected,kernel,store=training.fit("B00_s10",tmp_path/"reference",train,val,{},parents=parents,job_id=0,device="cpu",budget=budget)
        def interruption(epoch):
            if epoch==1: raise RuntimeError("injected interruption after durable epoch")
        with pytest.raises(RuntimeError):
            training.fit("B00_s10",tmp_path/"resumed",train,val,{},parents=parents,job_id=0,device="cpu",budget=budget,after_epoch=interruption)
        resumed_report,resumed_selected,resumed_kernel,resumed_store=training.fit("B00_s10",tmp_path/"resumed",train,val,{},parents=parents,job_id=0,device="cpu",budget=budget)
        assert report["selection"]==resumed_report["selection"]
        assert report["completed_draws"]==640 and report["updates"]==6 and report["epochs"]==2
        assert report["late16_20_auc"]["RAW"] is None
        assert len(resumed_store.history())==2
        for name,value in kernel.net.state_dict().items(): torch.testing.assert_close(value,resumed_kernel.net.state_dict()[name],rtol=0,atol=0)
        for readout,frame in selected.items():
            np.testing.assert_array_equal(frame["probabilities"],resumed_selected[readout]["probabilities"])
        kernel.net.load_state_dict(selected["RAW"]["state"],strict=True)
        native_state={name:value for name,value in selected["RAW"]["state"].items() if name.startswith("mod.")}
        evidence,p=inference.verify_native(kernel.net,"B00_s10",val,native_state,device="cpu")
        assert evidence["probabilities_exact"] and evidence["rows"]==len(val)
        np.testing.assert_array_equal(p,selected["RAW"]["probabilities"])
        published=publication.finalize("B00_s10",tmp_path/"reference",train,val,report,selected,
            parents=parents,population_hash="c"*64,device="cpu",technical=True)
        assert not published["scientific_publication"] and published["deployable_hlt_only"]
        assert verification.fit(tmp_path/"reference","B00_s10",train,val,parents=parents,population_hash="c"*64,technical=True)==published
        assert publication.finalize("B00_s10",tmp_path/"reference",train,val,report,selected,
            parents=parents,population_hash="c"*64,device="cpu",technical=True)==published
        marker=c.artifact("TASK",technical=True,parents=dict(fit=published["content_hash"]),task="B00_s10",stage="published_and_verified")
        retirement=store.retire_completed(marker)
        assert retirement["action"]=="retire_full_restart_only_after_complete_verified_publication"
        assert not list((tmp_path/"reference/epochs").glob("*/state.pt"))
        assert len(store.history())==2
        with pytest.raises(PermissionError): store.restore()
        assert verification.fit(tmp_path/"reference","B00_s10",train,val,parents=parents,population_hash="c"*64,technical=True)==published
        assert store.retire_completed(marker)==retirement
        payload=tmp_path/"reference"/published["readouts"]["RAW"]["probabilities"]["path"]
        with payload.open("r+b") as f: f.seek(-1,2); f.write(b"x")
        with pytest.raises(ValueError): verification.fit(tmp_path/"reference","B00_s10",train,val,parents=parents,population_hash="c"*64,technical=True)
    finally:
        torch.set_num_threads(old)


def test_scientific_budget_and_sealed_prediction_role():
    for budget in (training.Budget(epochs=2),training.Budget(draws=320),training.Budget(technical=True,draws=319)):
        with pytest.raises(ValueError): budget.validate()
    train=Inputs("train")
    with pytest.raises(PermissionError): inference.predict(None,"B00_s10",train,device="cpu")


def test_teacher_whole_fit_raw_bank_logit_parent_and_diagnostic_neutrality(tmp_path):
    old=torch.get_num_threads(); torch.set_num_threads(1)
    try:
        task="teacher_OFFLINE_s10"
        train,val=Inputs("train"),Inputs("validation"); train.task=val.task=task
        parents=dict(source="a"*64,inputs=train.manifest["content_hash"])
        root=tmp_path/task
        report,selected,kernel,store=training.fit(task,root,train,val,{},parents=parents,job_id=0,device="cpu",budget=training.Budget(epochs=1,draws=192,technical=True))
        fit=publication.finalize(task,root,train,val,report,selected,parents=parents,population_hash="c"*64,device="cpu",technical=True,
            bank_mode="reconstructable",bank_working_root=tmp_path/"node_ram_bank")
        assert verification.fit(root,task,train,val,parents=parents,population_hash="c"*64,technical=True)==fit
        assert fit["teacher_diagnostics"]["classification"]["selection_eligible"] is False
        assert set(fit["aliases"])=={"T12","O_REPEAT_POOL","O_REPEAT_QUERY"}
        assert fit["bank_storage"]=="reconstructable" and not (root/"bank/targets").exists()
        manifest=banks.a.read(tmp_path/"node_ram_bank","bank.json")
        bank=banks.Bank(tmp_path/"node_ram_bank",bank="O",identities=train.identities,labels=train.labels,parents=manifest["parents"],technical=True)
        assert bank.gather_logits(np.arange(128)).shape==(128,6)
        assert fit["teacher_diagnostics"]["bank"]["slots"]["global"]["rows"]>0
        # A gradient probe must leave parameters, buffers, gradients, optimizer,
        # scientific RNG and the next update exactly unchanged.
        train.task="B00_s10"
        net=training.new_model(train.task)
        left=training.Kernel(train.task,net,train,{},device="cpu",technical=True,draws_per_epoch=320)
        torch.manual_seed(91); left.update(np.arange(128),epoch=1)
        before=left.snapshot()
        existing={n:None if p.grad is None else p.grad.clone() for n,p in net.named_parameters()}
        probe=diagnostics.gradients(left,1)
        assert probe["rng_restored"] and probe["optimizer_steps"]==0
        for n,p in net.named_parameters():
            assert (p.grad is None)==(existing[n] is None)
            if p.grad is not None: torch.testing.assert_close(p.grad,existing[n],rtol=0,atol=0)
        expected=left.update(np.arange(128,256),epoch=1)
        right=training.Kernel(train.task,training.new_model(train.task),train,{},device="cpu",technical=True,draws_per_epoch=320)
        right.restore(before)
        assert right.update(np.arange(128,256),epoch=1)==expected
        for n,p in left.net.state_dict().items(): torch.testing.assert_close(p,right.net.state_dict()[n],rtol=0,atol=0)
    finally: torch.set_num_threads(old)


def test_entire_technical_training_publication_verification_and_retirement_in_process_ram(tmp_path):
    old=torch.get_num_threads(); torch.set_num_threads(1)
    root=ram_store.register(tmp_path/"ram")
    try:
        task="teacher_OFFLINE_s10"; train,val=Inputs("train"),Inputs("validation")
        train.task=val.task=task
        parents=dict(source="a"*64,inputs=train.manifest["content_hash"])
        report,selected,kernel,store=training.fit(task,root/"fit",train,val,{},parents=parents,job_id=0,device="cpu",budget=training.Budget(epochs=1,draws=192,technical=True))
        fit=publication.finalize(task,root/"fit",train,val,report,selected,parents=parents,population_hash="c"*64,
            device="cpu",technical=True,bank_mode="reconstructable",bank_working_root=root/"working_bank")
        assert verification.fit(root/"fit",task,train,val,parents=parents,population_hash="c"*64,technical=True)==fit
        marker=c.artifact("TASK",technical=True,parents=dict(fit=fit["content_hash"]),task=task,stage="published_and_verified")
        store.retire_completed(marker)
        assert verification.fit(root/"fit",task,train,val,parents=parents,population_hash="c"*64,technical=True)==fit
        assert not list(root.rglob("*.npy")) and not list(root.rglob("*.pt"))
    finally:
        ram_store.release(root); torch.set_num_threads(old)
