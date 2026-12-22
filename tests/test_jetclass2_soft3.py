"""Scale-up invariants for the single SoftW development run."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hlt_classification.jetclass2_six import (
    contracts as c, controller as ctl, design as cfg, inputs, membership, training, views,
)
from hlt_classification.jetclass2_trigger import public_data


def synthetic(layout):
    return c.record("SPEC", {"source":"local"}, layout=layout,
                    design=cfg.design(layout),membership={"quotas":{}})


@pytest.mark.parametrize("layout,total,gpus",[("soft3mini",4,2),("soft3",11,6)])
def test_single_strategy(layout,total,gpus,tmp_path):
    spec=synthetic(layout)
    assert spec["contract"]=="JETCLASS2_TRIGGER_SIX_SPEC/v3"
    assert spec["design"]["recipes"]=={"SoftW":cfg.design("weaker")["recipes"]["SoftW"]}
    assert ctl.token_for(layout)==cfg.SCALE_AUTH!=ctl.token_for("weaker")
    assert spec["design"]["final_test_sealed"] and spec["design"]["pt_sampling"] is None
    assert spec["design"]["equal_class_train"] and spec["design"]["batch"]==512
    graph=ctl.graph(tmp_path,tmp_path,spec)
    assert len(graph)==total
    gpu=[n for n in graph.values() if "--partition=gpus" in n["args"]]
    assert len(gpu)==gpus
    assert all("--gres=gpu:geforce_gtx_1080_ti:4" in n["args"] for n in gpu)
    if layout=="soft3":
        assert all("--mem=60G" in n["args"] and "--time=2-00:00:00" in n["args"] for n in gpu)
        assert graph["SoftW_DE050"]["parents"]==["SoftW_half","OFFLINE","SoftW_CONCAT","SoftW_M0HLT"]
        assert graph["SoftW_DE000"]["parents"]==["SoftW_views","OFFLINE","SoftW_CONCAT","SoftW_DE050"]
        assert graph["SoftW_DirectKD"]["parents"]==["SoftW_views","OFFLINE"]
        assert spec["design"]["counts"]=={"train":3000000,"validation":1000000}
        assert spec["design"]["draws"]==6*499968==5859*512
        for name in cfg.TEACHERS:
            r=training.recipe(spec,name)
            assert r["draws_per_epoch"]==5859*512 and r["batch"]==512
            assert r["epochs"]==(7 if name in ("CONCAT","DE050") else 15)
            assert r["pt_sampling"] is None and r["loss_class_weights"] is None
        assert inputs.folder(tmp_path,"SoftW","OFFLINE",spec)==tmp_path/"fits/OFFLINE"
        assert views.payload_folder(tmp_path,None,"offline",spec)!=tmp_path/"offline"
        assert views.payload_folder(tmp_path,"SoftW","hlt",spec)==tmp_path/"SoftW/hlt"
    else:
        assert views.payload_folder(tmp_path,None,"offline",spec)==tmp_path/"offline"


def test_miniature_capacity():
    rows={cfg.task("SoftW",s):dict(card="1080",peak=5,total=11,train=1.,validation=.2,
                                    export=1.,epochs=2,tokens=279,stage=s) for s in cfg.TEACHERS}
    s={"resources":rows}
    estimates=ctl.resources(s,18*2**30,"soft3mini")
    assert estimates["OFFLINE"]["hours"]==round((5859/3*15+.2*1e6/576*16+3e6/5760)/3600,3)
    with pytest.raises(ValueError,match="free"):
        ctl.resources(s,10*2**30,"soft3mini")
    rows["OFFLINE"]["train"]=10
    with pytest.raises(ValueError,match="resources"):
        ctl.resources(s,18*2**30,"soft3mini")


def test_local_scratch_selection(monkeypatch):
    monkeypatch.setattr(training.tempfile,"gettempdir",lambda:"/tmp")
    monkeypatch.setattr(Path,"is_dir",lambda p:True)
    free={Path("/tmp"):23,Path("/dev/shm"):40}
    monkeypatch.setattr(training.shutil,"disk_usage",lambda p:SimpleNamespace(free=free[p]*2**30))
    assert training.scratch_parent("soft3","M0HLT")==Path("/tmp")
    assert training.scratch_parent("soft3","CONCAT")==Path("/dev/shm")
    free[Path("/dev/shm")]=3
    with pytest.raises(OSError):
        training.scratch_parent("soft3","CONCAT")


def test_bounded_gather_preserves_export_order(monkeypatch):
    parts=np.arange(5*4*3*6,dtype=np.float32).reshape(5,4,3,6)
    def gather(dst,t):
        assert t.shape[0]<=2
        for rank,value in enumerate(dst):
            value.copy_(t+rank*18)
    monkeypatch.setattr(training.dist,"all_gather",gather)
    assert np.array_equal(training.gather_blocks(parts[:,0],0,4,"cpu",rows=6),parts)
    assert training.gather_blocks(parts[:,1],1,4,"cpu",rows=6) is None


def test_original_masks_and_sealed_split():
    art=Path(__file__).resolve().parents[1]/"artifacts"
    path=art/"jc2_soft3"
    if not (path/"membership.json").exists() or not (art/"jetclass2_public_v1/bundle/manifest.json").exists():
        pytest.skip("Requires local public development membership")
    manifest=public_data.registered(art/"jetclass2_public_v1/bundle",cfg.BUNDLE)
    obj=c.read_record(path/"membership.json","MEMBERSHIP",cfg.SCALE_MEMBERSHIP)
    for mini,layout in [(False,"soft3"),(True,"soft3mini")]:
        spec=c.specification(path,layout,"mock",None if mini else "qualification")
        selection=membership.validate(obj,manifest,mini,True)
        assert selection==spec["membership"]
        assert {r["role"] for r in selection["rows"]}=={"train","validation"}
    assert obj["full"]["quotas"]==manifest["counts"]
    assert len(obj["full"]["rows"])==56
    obj["full"]["rows"][0]["mask"]=obj["full"]["rows"][1]["mask"]
    with pytest.raises(ValueError,match="Wrong public rows"):
        membership.validate(obj,manifest,False,True)


def test_full_submission_bindings_no_retained_or_external_jobs(tmp_path,monkeypatch):
    calls=[]
    spec=c.record("SPEC",dict(source="new",qualification="checked"),
                  layout="soft3",design=cfg.design("soft3"))
    root=tmp_path/"soft3"
    c.atomic(root/"spec.json",c.canonical(spec))

    def fake(args,**kwargs):
        assert args[0]=="sbatch"
        calls.append(args)
        return SimpleNamespace(stdout=str(100+len(calls)),returncode=0)

    monkeypatch.setattr(ctl.subprocess,"run",fake)
    review=ctl.dry(tmp_path,root,spec)
    assert len(calls)==11 and all(arg[1]=="--test-only" for arg in calls)
    q=c.publish(tmp_path/"qualified.json","QUALIFIED",dict(source="new",summary="checked"),
                dry={"soft3":review})
    with pytest.raises(FileNotFoundError):
        ctl.submit(tmp_path,root,spec)
    c.publish(root/"authorization.json","AUTH",dict(qualified=q["content_hash"],spec=spec["content_hash"]),
              pushed_commit="1"*40,token=cfg.SCALE_AUTH)
    jobs=ctl.submit(tmp_path,root,spec)
    assert len(calls)==22 and list(jobs)==list(cfg.plan("soft3"))
    for task,cmd in zip(jobs,calls[11:],strict=True):
        parents=cfg.plan("soft3")[task][1]
        assert "--job-name=jcS3_"+task in cmd
        if parents:
            assert "--dependency=afterok:"+":".join(jobs[p] for p in parents) in cmd
    monkeypatch.setattr(ctl,"command",lambda *args:"\n".join(
        f"{i}|jcS3_{task}|PENDING|rlyang" for task,i in jobs.items()))
    ctl.revision.confirm(root,spec,jobs)
    with pytest.raises(FileExistsError):
        ctl.submit(tmp_path,root,spec)
