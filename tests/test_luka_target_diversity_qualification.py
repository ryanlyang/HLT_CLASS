import hashlib
from types import SimpleNamespace
import numpy as np
import torch

from hlt_classification.luka_fullstat.cache import conventions
from hlt_classification.luka_target_diversity_600k_hydra import contracts as c,data,reader,qualification,ram_store
from test_luka_target_diversity_data import p


def test_complete_disposable_qualification_worker_exact_restart_and_ram_bank_rebuild(tmp_path,monkeypatch):
    old=torch.get_num_threads(); torch.set_num_threads(1)
    root=ram_store.register(tmp_path/"ram")
    try:
        metadata={}
        for role,n in (("train",384),("validation",120)):
            ids=np.array([np.frombuffer(hashlib.sha256((role+str(i)).encode()).digest(),np.uint8) for i in range(n)])
            metadata[role]=dict(identities=ids,labels=np.arange(n,dtype=np.int64)%6,
                pt=650.+100*((np.arange(n)//6)%20),parent_indices=np.arange(n,dtype=np.int64))
        pop=SimpleNamespace(manifest=c.artifact("POPULATION_BINDING",technical=True,conventions=conventions("a"*64)),arrays=metadata.__getitem__)
        def selected(population,role,*,sides):
            values=metadata[role]
            for i in range(len(values["labels"])):
                yield bytes(values["identities"][i]),int(values["labels"][i]),{side:p(1+i%3,.1 if side=="hlt" else .2) for side in sides}
        monkeypatch.setattr(reader,"selected",selected)
        data.prepare(pop,root/"inputs",source_hash="a"*64,technical=True)
        receipt=qualification.qualify_task("teacher_OFFLINE_s10",root,pop,source_hash="a"*64,environment_hash="b"*64,device="cpu",require_hydra=False)
        assert receipt["weights_optimizer_predictions_exact"] and receipt["outgoing_rebuild_manifest_exact"]
        assert receipt["export_only_updates"]==0 and receipt["restart_trajectory_updates"]==6
        assert receipt["update_distribution"]["measured_updates"]==31
        assert receipt["cluster"]=="local" and not receipt["acceptance_eligible"] and not receipt["real_original_roles"]
        assert not list(root.rglob("*.npy")) and not list(root.rglob("*.pt"))
    finally: ram_store.release(root); torch.set_num_threads(old)
