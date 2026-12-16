"""Prepared-cache recovery retains science bytes, lineage and resource evidence."""
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
import pytest

from hlt_classification.run2_campaign import contracts as c, data, oscar, prepared_reuse as reuse, ema


def producer_fixture(root):
    for name in ("data/cache_contracts.py","operations/run2_extra_features.py",
                 "jetclass2_delphes/inventory.py","run2_campaign/contracts.py","run2_campaign/views.py"):
        p=root/"src/hlt_classification"/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text("VALUE = 1\n")
    (root/"src/hlt_classification/run2_campaign/data.py").write_text(
        "def prepare():\n    return 1\n\ndef load():\n    return 2\n")
    p=root/oscar.WORKER;p.parent.mkdir(parents=True);p.write_text("worker\n")


def test_producer_proof_allows_only_loader_changes(tmp_path):
    producer_fixture(tmp_path)
    initial=reuse.producers(tmp_path)
    p=tmp_path/"src/hlt_classification/run2_campaign/data.py"
    p.write_text(p.read_text().replace("return 2","return 99"))
    assert initial==reuse.producers(tmp_path)
    p.write_text(p.read_text().replace("return 1","return 99"))
    assert initial!=reuse.producers(tmp_path)


@pytest.fixture
def prepared(tmp_path,monkeypatch):
    old_project=tmp_path/"old_source";new_project=tmp_path/"new_source"
    producer_fixture(old_project);producer_fixture(new_project)
    root=tmp_path/"old";root.mkdir()
    cache=tmp_path/"old_cache";cache.mkdir()
    recipe=c.recipe("mini");recipe["quotas"]=dict(train=[1]*6,validation=[1]*6)
    old=c.publish(root/"campaign_spec.json","SPEC",dict(membership=c.MEMBERSHIP),root=str(root),
                  cache=str(cache),recipe=recipe,raw="/raw",foundation=str(tmp_path/"foundation"),environment={"same":True},
                  source=dict(project=str(old_project),commit=reuse.PARENT_COMMIT,tree="tree",
                              worker_sha256=c.sha256_file(old_project/oscar.WORKER)))
    rows=[]
    for role in ("train","validation"):
        folder=cache/"shards/block"/role
        folder.mkdir(parents=True)
        ids=data.identity_keys("a"*64 if role=="train" else "b"*64,np.arange(6))
        common=c.save_arrays(folder/"rows.npz",dict(identities=ids,labels=np.arange(6,dtype=np.int64)))
        views={}
        for view,layout in c.LAYOUTS.items():
            views[view]={}
            for i,(width,_) in enumerate(layout):
                for key,values in ((f"offsets{i}",np.arange(7,dtype=np.int64)),
                                   (f"values{i}",np.full((6,width+4),i+1,np.float32))):
                    views[view][key]=data.save_npy(folder/view/(key+".npy"),values)
        rows.append(dict(role=role,rows=6,counts=[1]*6,common=common,views=views,
                         identity_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
    shard=c.publish(cache/"shards/block/shard.json","CACHE_SHARD",
                    dict(spec=old["content_hash"],membership=c.MEMBERSHIP),name="block",roles=rows,
                    builder_seconds=19.,source="a"*64,start=0,stop=6,final_test_returned=False)
    population=c.publish(root/"population.json","POPULATION",dict(spec=old["content_hash"]),
                         shards=[shard],seconds=25.,job=dict(id="10643143",attempt=1),bytes=12345,
                         view_bytes={k:123 for k in c.LAYOUTS})
    c.publish(root/"submit_1/ledger.json","LEDGER",dict(spec=old["content_hash"]),
              jobs=dict(prepare="10643143",miniature="10643144"))
    new=dict(old,root=str(tmp_path/"new"),cache=str(tmp_path/"new_cache"),
             source=dict(project=str(new_project),commit="c"*40))
    monkeypatch.setattr(oscar,"locations",lambda *a:(root,cache))
    calls=[]
    def command(args):
        assert args[0]=="git"
        if args[-1]=="HEAD": return reuse.PARENT_COMMIT
        if args[-1]=="HEAD^{tree}": return "tree"
        return ""
    monkeypatch.setattr(oscar,"_run",command)
    monkeypatch.setattr(oscar,"_accepted",lambda *a:calls.append(("accepted",a[1:])))
    monkeypatch.setattr(oscar,"_terminal",lambda *a,**k:calls.append(("terminal",a,k)))
    proof=reuse.binding(root,new)
    new=c.record("SPEC",dict(membership=c.MEMBERSHIP,prepared_reuse=proof["content_hash"]),
                 **{k:v for k,v in new.items() if k not in ("contract","content_hash","schema_version","parents")},
                 prepared_reuse=proof,ema=ema.policy())
    return old,population,new,calls


def test_reuse_hardlinks_identical_views_and_preserves_original_timing(prepared,monkeypatch):
    old,population,new,calls=prepared
    monkeypatch.setattr(data,"selected_arrays",lambda *a,**k:pytest.fail("No ROOT decoding during reuse"))
    result=reuse.prepare(new,job=dict(id="999",attempt=1))
    assert result["seconds"]==25. and result["original_job"]["id"]=="10643143"
    assert result["shards"][0]["builder_seconds"]==19.
    assert result["reused_from"]==population["content_hash"]
    assert any(row[0]=="terminal" and row[1]==("10643144","miniature") for row in calls)
    for view in c.LAYOUTS:
        for role in ("train","validation"):
            stage=next(k for k,v in c.VIEWS.items() if v==view)
            a=data.load(old,population,stage,role);b=data.load(new,result,stage,role)
            np.testing.assert_array_equal(a.ids,b.ids)
            for key in a.arrays:
                np.testing.assert_array_equal(a.arrays[key],b.arrays[key])
                source=Path(old["cache"])/"shards/block"/role/view/(key+".npy")
                target=Path(new["cache"])/source.relative_to(old["cache"])
                assert source.samefile(target)
    assert reuse.prepare(new,job=dict(id="1000",attempt=2))==result


@pytest.mark.parametrize("field",["recipe","environment","foundation","raw"])
def test_changed_science_or_runtime_refuses_reuse(prepared,field):
    old,_,new,_=prepared
    changed=deepcopy(new);changed[field]={} if field in ("recipe","environment") else "/other"
    if field=="recipe":changed[field]["mode"]="mini"
    with pytest.raises(ValueError,match="differs"):
        reuse.binding(old["root"],changed)


def test_corrupt_payload_does_not_publish_rebound_population(prepared):
    old,_,new,_=prepared
    payload=Path(old["cache"])/"shards/block/train/hlt/values0.npy"
    payload.write_bytes(payload.read_bytes()+b"broken")
    with pytest.raises(ValueError,match="corrupt"):
        reuse.prepare(new,job=dict(id="999",attempt=1))
    assert not (Path(new["root"])/"population.json").exists()
    assert not Path(new["cache"]).exists()


def test_interrupted_linking_resumes_without_overwriting_any_payload(prepared,monkeypatch):
    _,_,new,_=prepared
    real=reuse.os.link;calls=[]
    def interrupted(source,target):
        calls.append(target)
        if len(calls)==4:raise OSError("simulated interruption")
        real(source,target)
    with monkeypatch.context() as patch:
        patch.setattr(reuse.os,"link",interrupted)
        with pytest.raises(OSError,match="interruption"):
            reuse.prepare(new,job=dict(id="999",attempt=1))
    first=calls[0];before=first.stat().st_mtime_ns
    result=reuse.prepare(new,job=dict(id="1000",attempt=2))
    assert first.stat().st_mtime_ns==before and result["job"]["id"]=="1000"


def test_source_edits_and_proof_tampering_are_rejected(prepared):
    old,_,new,_=prepared
    proof=deepcopy(new);proof["prepared_reuse"]["population_payload"]["sha256"]="0"*64
    with pytest.raises(ValueError,match="proof differs"):
        reuse.validate(proof)
    p=Path(new["source"]["project"])/"src/hlt_classification/run2_campaign/views.py"
    p.write_text("VALUE=2\n")
    with pytest.raises(ValueError,match="Cache-producing code"):
        reuse.binding(old["root"],new)


def test_full_registration_still_needs_genuine_qualification_after_reuse(prepared,monkeypatch):
    _,_,mini,_=prepared
    root=Path(mini["root"])
    c.write_immutable_json(root/"campaign_spec.json",mini)
    monkeypatch.setattr(oscar,"locations",lambda *a:(root.parent/"full",Path(mini["cache"]).parent/"full"))
    # specification looks up the matching mini next to the full root.
    monkeypatch.setattr(oscar,"read_spec",lambda p:mini)
    monkeypatch.setattr(oscar,"source",lambda commit:mini["source"])
    monkeypatch.setattr(oscar,"environment",lambda:mini["environment"])
    monkeypatch.setattr(oscar,"FOUNDATION",Path(mini["foundation"]))
    monkeypatch.setattr(oscar.frozen,"verify",lambda p:dict(content_hash=c.MEMBERSHIP,execution=dict(path="spec")))
    monkeypatch.setattr(oscar.frozen,"read",lambda *a:dict(raw=mini["raw"]))
    real_recipe=c.recipe
    monkeypatch.setattr(c,"recipe",lambda mode:mini["recipe"] if mode=="mini" else real_recipe(mode))
    verified=[]
    def validate(spec):
        assert spec==mini
        verified.append(spec)
    monkeypatch.setattr(reuse,"validate",validate)
    def missing(spec):raise FileNotFoundError("No genuine qualification")
    monkeypatch.setattr(oscar,"_qualification",missing)
    with pytest.raises(FileNotFoundError,match="genuine qualification"):
        oscar.specification("c"*40,"full","r1")
    assert verified
    q=c.record("QUALIFICATION",{},resources={})
    monkeypatch.setattr(oscar,"_qualification",lambda spec:q)
    full=oscar.specification("c"*40,"full","r1")
    assert full["parents"]["qualification"]==q["content_hash"]
    assert "prepared_reuse" not in full  # full preparation is always fresh
    with pytest.raises(ValueError,match="miniature-only"):
        oscar.specification("c"*40,"full","r1",reuse_prepared=root)
