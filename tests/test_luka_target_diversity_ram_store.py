import hashlib
import numpy as np
import pytest
import torch

from hlt_classification.luka_target_diversity_600k_hydra import artifacts as a,ram_store,banks,bank_recipes
from hlt_classification.luka_target_diversity_600k_hydra.checkpoints import Store
from test_luka_target_diversity_checkpoints import state


def test_process_ram_arrays_are_zero_copy_authenticated_immutable_and_budgeted(tmp_path):
    root=ram_store.register(tmp_path/"ram",max_bytes=1024*1024)
    try:
        x=np.arange(128*32,dtype=np.float32).reshape(128,32)
        ref=a.array(root,"arrays/data.npy",x)
        assert not (root/ref["path"]).exists() and a.exists(root,ref["path"])
        one,two=a.load_array(root,ref),a.load_array(root,ref)
        np.testing.assert_array_equal(one,x)
        assert np.shares_memory(one,two) and not one.flags.writeable
        assert a.reference(root,ref["path"])==ref
        with pytest.raises(FileExistsError): a.array(root,ref["path"],x+1)
        with pytest.raises(MemoryError): a.array(root,"too_large.npy",np.ones(1024*1024,np.uint8))
        a.authenticate(root,ref).unlink()
        assert not a.exists(root,ref["path"])
    finally: ram_store.release(root)


def test_ram_epoch_resume_and_exact_owned_retirement_without_named_checkpoints(tmp_path):
    root=ram_store.register(tmp_path/"ram")
    try:
        store=Store(root/"fit","B00_s10",parents=dict(source="a"*64,spec="b"*64,inputs="c"*64),technical=True,draws_per_epoch=320)
        for epoch in range(1,4): store.commit(epoch,state(epoch),{},job_id=0)
        assert len(store.history())==3
        assert not a.exists(store.root,"epochs/01/state.pt") and a.exists(store.root,"epochs/03/state.pt")
        torch.testing.assert_close(store.restore()["kernel"]["model"]["w"],torch.full((8,),3.))
        assert not list(root.rglob("*.pt"))
    finally: ram_store.release(root)


def test_ram_bank_recipes_archive_small_proof_and_rebuild_all_target_bytes(tmp_path):
    root=ram_store.register(tmp_path/"ram")
    try:
        n=270
        ids=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(n)])
        labels=np.arange(n,dtype=np.int64)%6
        raw=np.random.default_rng(8).normal(size=(n,128)).astype(np.float32)
        parents={key:"a"*64 for key in ("source","population","checkpoint","selection","architecture","inputs")}
        def export(lo,hi): return {"global":raw[lo:hi]}
        banks.build(root/"initial",bank="O",identities=ids,labels=labels,parents=parents,export=export,technical=True)
        full=banks.Bank(root/"initial",bank="O",identities=ids,labels=labels,parents=parents,technical=True)
        persistent=tmp_path/"persistent"
        bank_recipes.archive(full,persistent)
        recipe=bank_recipes.Recipe(persistent,bank="O",identities=ids,labels=labels,parents=parents,technical=True)
        def rebuild(folder): banks.build(folder,bank="O",identities=ids,labels=labels,parents=parents,export=export,technical=True)
        # A separate child namespace excludes the initial-bank hint, exercising
        # a genuine fresh export and atomic RAM namespace publication.
        rebuilt=bank_recipes.materialize(recipe,root/"fresh",rebuild)
        assert rebuilt.manifest==full.manifest
        np.testing.assert_array_equal(rebuilt.gather(np.arange(n))["global"],full.gather(np.arange(n))["global"])
        assert not list(root.rglob("*.npy")) and not (persistent/"targets").exists()
    finally: ram_store.release(root)
