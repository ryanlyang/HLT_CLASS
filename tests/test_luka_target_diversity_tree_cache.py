import hashlib
import numpy as np
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import physical_cache,tree_cache,trees,graph_inputs
from hlt_classification.luka_target_diversity_600k_hydra.physics import Physical


def physical(tmp_path,role,counts):
    ps=[]
    for n in counts:
        rng=np.random.default_rng(n)
        p=rng.normal(size=(n,3)); e=np.sqrt((p*p).sum(-1)+.01)
        ps.append(Physical(np.column_stack((p,e)),np.zeros(n,np.int8),np.ones(n,np.int8),np.zeros((n,4)),np.zeros((n,4),bool),tuple(map(str,range(n)))))
    ids=np.array([np.frombuffer(hashlib.sha256((role+str(i)).encode()).digest(),np.uint8) for i in range(len(ps))]); y=np.arange(len(ps),dtype=np.int64)%6
    parents=dict(source="a"*64,population="b"*64,conventions="c"*64)
    root=tmp_path/(role+"_physical")
    physical_cache.build(root,zip(map(bytes,ids),y,ps),view="OFFLINE",role=role,identities=ids,labels=y,parents=parents,technical=True)
    return physical_cache.Cache(root,view="OFFLINE",role=role,identities=ids,labels=y,parents=parents,technical=True)


def test_tree_cache_norm_unique_train_validation_reuse_and_model_collation(tmp_path):
    pc=physical(tmp_path,"train",[1,2,7,4])
    parents=dict(source="a"*64,physical=pc.manifest["content_hash"])
    folder=tmp_path/"train_tree"
    v=tree_cache.build(folder,pc,parents=parents,technical=True)
    loaded=tree_cache.Cache(folder,pc,parents=parents,technical=True)
    all_features=[]
    for i in range(len(pc)):
        tree,relation=loaded.get(i); authority=trees.reference_cluster(pc.particle(i).p4)
        np.testing.assert_array_equal(tree.features,authority.features)
        np.testing.assert_array_equal(relation[0],trees.relations(authority)[0])
        np.testing.assert_array_equal(relation[1],trees.relations(authority)[1])
        all_features.append(authority.features)
    all_features=np.concatenate(all_features)
    np.testing.assert_allclose(loaded.mean,all_features.mean(0),atol=1e-14)
    np.testing.assert_allclose(loaded.scale,np.maximum(all_features.std(0),.001),atol=1e-14)
    batch=loaded.batch(np.array([3,0,2],np.int64))
    assert batch["graph_full"]["counts"]==[3,0,6]
    assert batch["relation"][0].dtype.is_floating_point is False
    val=physical(tmp_path,"validation",[8,2])
    vp=dict(source="a"*64,physical=val.manifest["content_hash"])
    tree_cache.build(tmp_path/"val_tree",val,parents=vp,normalization=v["normalization"],technical=True)
    frozen=tree_cache.Cache(tmp_path/"val_tree",val,parents=vp,normalization_hash=v["normalization"]["content_hash"],technical=True)
    np.testing.assert_array_equal(loaded.mean,frozen.mean)
    with pytest.raises(ValueError): tree_cache.Cache(tmp_path/"val_tree",val,parents=vp,normalization_hash="d"*64,technical=True)
    with pytest.raises(PermissionError): tree_cache.build(tmp_path/"bad_val",val,parents=vp,technical=True)
    ref=v["shards"][0]["payloads"]["features"]
    with (folder/ref["path"]).open("r+b") as f: f.seek(-1,2); f.write(b"z")
    with pytest.raises(ValueError): tree_cache.Cache(folder,pc,parents=parents,technical=True)


def test_all_single_leaf_tree_population_is_valid_scientific_poor_case(tmp_path):
    pc=physical(tmp_path,"train",[1,1])
    parents=dict(source="a"*64,physical=pc.manifest["content_hash"])
    tree_cache.build(tmp_path/"tree",pc,parents=parents,technical=True)
    loaded=tree_cache.Cache(tmp_path/"tree",pc,parents=parents,technical=True)
    assert loaded.manifest["splits"]==0
    np.testing.assert_array_equal(loaded.mean,np.zeros(5))
    np.testing.assert_array_equal(loaded.scale,np.full(5,.001))
    assert loaded.batch(np.array([0,1]))["graph_full"]["counts"]==[0,0]


def test_bounded_spawn_tree_preparation_reproduces_every_serial_byte(tmp_path):
    pc=physical(tmp_path,"train",[1,2,7,4,12]*14)
    parents=dict(source="a"*64,physical=pc.manifest["content_hash"])
    serial=tree_cache.build(tmp_path/"serial",pc,parents=parents,technical=True,workers=1)
    parallel=tree_cache.build(tmp_path/"parallel",pc,parents=parents,technical=True,workers=2)
    assert serial==parallel
    loaded=tree_cache.Cache(tmp_path/"parallel",pc,parents=parents,technical=True)
    assert loaded.manifest["normalization"]["count"]==sum(n-1 for n in [1,2,7,4,12]*14)
