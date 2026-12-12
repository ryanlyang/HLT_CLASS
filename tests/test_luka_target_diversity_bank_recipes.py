import hashlib
import numpy as np
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import artifacts as a,banks,bank_recipes as recipes


def fixture(tmp_path):
    n=270
    ids=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest(),np.uint8) for i in range(n)])
    labels=np.arange(n,dtype=np.int64)%6
    raw=np.random.default_rng(8).normal(size=(n,128)).astype(np.float32)
    logits=np.random.default_rng(9).normal(size=(n,6)).astype(np.float32)
    parents={key:"a"*64 for key in ("source","population","checkpoint","selection","architecture","inputs")}
    def export(lo,hi): return {"global":raw[lo:hi],"__raw_logits__":logits[lo:hi]}
    initial=tmp_path/"initial_ram"
    banks.build(initial,bank="O",identities=ids,labels=labels,parents=parents,export=export,technical=True)
    full=banks.Bank(initial,bank="O",identities=ids,labels=labels,parents=parents,technical=True)
    archive=tmp_path/"persistent_recipe"
    recipe=recipes.archive(full,archive)
    opened=recipes.Recipe(archive,bank="O",identities=ids,labels=labels,parents=parents,technical=True)
    return ids,labels,parents,export,raw,logits,full,recipe,opened


def test_small_persistent_recipe_exact_rebuild_readonly_logits_and_corruption(tmp_path):
    ids,labels,parents,export,raw,logits,original,metadata,recipe=fixture(tmp_path)
    assert not (recipe.folder/"targets").exists()
    assert recipe.manifest==original.manifest
    np.testing.assert_array_equal(recipe.gather_logits(np.array([0,269],np.int64)),logits[[0,269]])
    with pytest.raises(PermissionError): recipe.gather(np.arange(2))
    calls=[]
    def rebuild(folder):
        calls.append(folder)
        banks.build(folder,bank="O",identities=ids,labels=labels,parents=parents,export=export,technical=True)
    cache=tmp_path/"node_ram"
    rebuilt=recipes.materialize(recipe,cache,rebuild)
    ix=np.array([269,1,0,128],np.int64)
    np.testing.assert_array_equal(rebuilt.gather(ix)["global"],original.gather(ix)["global"])
    assert rebuilt.manifest["content_hash"]==metadata["parents"]["full_bank"]
    recipes.materialize(recipe,cache,rebuild)
    assert len(calls)==1
    target=a.confined(rebuilt.folder,rebuilt.manifest["shards"][0]["slots"]["global"]["path"])
    with target.open("r+b") as handle: handle.seek(-1,2); handle.write(b"x")
    with pytest.raises(ValueError): recipes.materialize(recipe,cache,rebuild)
    assert len(calls)==1  # Corrupt completed caches are not silently rebuilt.


def test_rebuild_different_values_or_population_cannot_satisfy_frozen_recipe(tmp_path):
    ids,labels,parents,export,raw,logits,original,metadata,recipe=fixture(tmp_path)
    with pytest.raises(ValueError): recipes.Recipe(recipe.folder,bank="O",identities=ids[::-1],labels=labels,parents=parents,technical=True)
    changed=raw.copy(); changed[0,0]+=.1
    def rebuild(folder):
        banks.build(folder,bank="O",identities=ids,labels=labels,parents=parents,
            export=lambda lo,hi:{"global":changed[lo:hi],"__raw_logits__":logits[lo:hi]},technical=True)
    cache=tmp_path/"node_ram"
    with pytest.raises(ValueError): recipes.materialize(recipe,cache,rebuild)
    assert not (cache/"banks"/recipe.manifest["content_hash"]).exists()
    assert list((cache/"pending").glob("*"))
