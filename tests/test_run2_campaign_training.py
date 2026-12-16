"""Real native models, scratch banks, restart and matched readout reporting."""
import numpy as np
import pytest

from hlt_classification.run2_campaign import contracts as c, data, training


def tiny_population(role, view):
    from hlt_classification.scouting.inputs import ParticleInputs
    y=np.repeat(np.arange(6,dtype=np.int64),8 if role=="train" else 2)
    rng=np.random.default_rng(351)
    groups=[]
    for width,cap in c.LAYOUTS[view]:
        x=rng.normal(size=(len(y),width,3)).astype(np.float32)
        v=rng.normal(size=(len(y),4,3)).astype(np.float32)
        v[:,3]=np.linalg.norm(v[:,:3],axis=1)+.1
        groups.append(ParticleInputs(x,v,np.ones((len(y),1,3),bool),np.full(len(y),3,np.int32)))
    arrays=data.pack_groups(groups)
    for i,(width,_) in enumerate(c.LAYOUTS[view]):
        arrays[f"values{i}"]=np.r_[arrays[f"values{i}"],np.zeros((1,width+4),np.float32)]
    return data.Population(role,view,np.array([f"{role}-{i}".encode() for i in range(len(y))],"S64"),y,arrays)


def test_five_real_models_restart_banks_and_stripped_native_export(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    pytest.importorskip("weaver.nn.model.ParticleTransformer")
    # This deliberately tiny unit-test recipe is not admissible to Oscar registration.
    r=c.recipe("mini")
    r.update(batch=8,draws_per_epoch=48,quotas=dict(train=[8]*6,validation=[2]*6))
    r["contrastive"].update(broad=6,same=2,pool=15,hard=2,ranks=[2,8])
    spec=c.record("SPEC",{},root=str(tmp_path/"root"),cache=str(tmp_path/"scratch"),recipe=r)
    cache=c.record("POPULATION",dict(spec=spec["content_hash"]))
    monkeypatch.setattr(data,"load",lambda s,p,k,r:tiny_population(r,c.VIEWS[k]))
    device=torch.device("cpu")
    assert training.fit(spec,cache,"M0HLT",device,"1",stop_after_epoch=1) is None
    assert not (tmp_path/"root/M0HLT/training_report.json").exists()
    for stage in c.STAGES:
        result=training.fit(spec,cache,stage,device,"2")
        assert result["stage"]==stage and result["native_replay_exact"]
        assert (result["bank"] is None)==(stage=="DE000")
        payload=c.load_state(tmp_path/"root"/stage,result["checkpoint"],"selected.pt")
        assert not any("heads" in k or "query" in k for k in payload["state"])
        if stage!="DE000":
            assert (tmp_path/"scratch/targets"/stage/"train_targets.npz").is_file()
            assert not (tmp_path/"root"/stage/"train_targets.npz").exists()
    again=c.record("SPEC",{},root=str(tmp_path/"again"),cache=str(tmp_path/"scratch2"),recipe=r)
    other=c.record("POPULATION",dict(spec=again["content_hash"]))
    training.fit(again,other,"M0HLT",device,"3")
    resumed=c.read(tmp_path/"root/M0HLT/epoch_02.json","EPOCH")
    repeat=c.read(tmp_path/"again/M0HLT/epoch_02.json","EPOCH")
    assert resumed["validation"]==repeat["validation"] and resumed["losses"]==repeat["losses"]
    assert resumed["sampling"]==repeat["sampling"]
    summary=training.summarize(spec,cache)
    assert summary["validation_rows"]==12 and len(summary["recovery_pct"]["R50"])==5
    assert training.fit(spec,cache,"DE000",device,"4")["job"]=="2"
    (tmp_path/"scratch/targets/OFFLINE/train_targets.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="corrupt"):
        training.completed(spec,cache,"DE000")


def test_full_five_epoch_chunks_match_uninterrupted_twenty_epoch_state(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    pytest.importorskip("weaver.nn.model.ParticleTransformer")
    r=c.recipe("full")
    r.update(batch=8,draws_per_epoch=48,quotas=dict(train=[8]*6,validation=[2]*6))
    spec=c.record("SPEC",{},root=str(tmp_path/"chunked"),cache=str(tmp_path/"chunked_cache"),recipe=r)
    cache=c.record("POPULATION",dict(spec=spec["content_hash"]))
    monkeypatch.setattr(data,"load",lambda s,p,k,r:tiny_population(r,c.VIEWS[k]))
    device=torch.device("cpu")
    for end in (5,10,15):
        assert training.fit(spec,cache,"M0HLT",device,str(end),stop_after_epoch=end) is None
        assert (tmp_path/f"chunked/M0HLT/epoch_{end:02d}.json").exists()
        assert not (tmp_path/f"chunked/M0HLT/epoch_{end+1:02d}.json").exists()
        # Retrying an already committed chunk must not train the next chunk.
        assert training.fit(spec,cache,"M0HLT",device,str(end),stop_after_epoch=end) is None
        assert not (tmp_path/f"chunked/M0HLT/epoch_{end+1:02d}.json").exists()
    training.fit(spec,cache,"M0HLT",device,"20")
    other=c.record("SPEC",{},root=str(tmp_path/"whole"),cache=str(tmp_path/"whole_cache"),recipe=r)
    whole=c.record("POPULATION",dict(spec=other["content_hash"]))
    training.fit(other,whole,"M0HLT",device,"21")
    a=c.read(tmp_path/"chunked/M0HLT/epoch_20.json","EPOCH")
    b=c.read(tmp_path/"whole/M0HLT/epoch_20.json","EPOCH")
    assert a["validation"]==b["validation"] and a["losses"]==b["losses"] and a["sampling"]==b["sampling"]
    sa=training._checkpoint(tmp_path/"chunked/M0HLT",a)
    sb=training._checkpoint(tmp_path/"whole/M0HLT",b)
    assert all(torch.equal(sa["net"][k],sb["net"][k]) for k in sa["net"])
    assert all(torch.equal(sa["trim"][k],sb["trim"][k]) for k in sa["trim"])
