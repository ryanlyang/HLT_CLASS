"""Check recovery of the interrupted DirectW campaign on public JetClass-II."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from hlt_classification.jetclass2_six import (
    contracts as c, controller as ctl, design as cfg, directw_retry as retry,
    inputs, revision, training, views,
)


def spec(layout="directw"):
    return c.record("SPEC",dict(source="new",membership=cfg.MEMBERSHIP,reused=retry.ANCHORS),
                    layout=layout,design=cfg.design(layout),membership={"quotas":{}})


def test_new_graph_and_unchanged_training(tmp_path):
    current=spec()
    old=spec("weaker")
    assert current["schema_version"]==6 and old["schema_version"]==2
    assert ctl.token_for("directw")==cfg.DIRECTW_AUTH!=ctl.token_for("weaker")
    assert current["design"]["recipes"]["DirectW"]==old["design"]["recipes"]["DirectW"]
    assert all(training.recipe(current,s)==training.recipe(old,s) for s in cfg.TEACHERS)
    graph=ctl.graph(tmp_path,tmp_path,current)
    assert list(graph)==["prepare","DirectW_views","DirectW_half","DirectW_M0HLT","DirectW_CONCAT",
                         "DirectW_DE050","DirectW_DE000","DirectW_report","summary"]
    assert graph["DirectW_DE050"]["parents"]==["DirectW_half","DirectW_M0HLT","DirectW_CONCAT"]
    assert graph["DirectW_DE000"]["parents"]==["DirectW_DE050"]
    for task,node in graph.items():
        args=node["args"]
        assert "--job-name=jcDWr_"+task in args
        gpu=task in {"DirectW_"+s for s in ("M0HLT","CONCAT","DE050","DE000")}
        assert ("--exclude=gpu1701" in args)==gpu
        assert ("--gres=gpu:geforce_gtx_1080_ti:4" in args)==gpu
        assert ("--mem=36G" in args)==gpu
    assert list(cfg.plan("directwmini"))==["prepare","OFFLINE","DirectW","summary"]


def test_reuse_only_complete_fits(tmp_path,monkeypatch):
    current=spec()
    old=spec("weaker")
    old["parents"]["source"]=retry.SOURCE
    monkeypatch.setattr(c,"read_record",lambda *args:old)
    assert retry.original(current)==old
    for stage in cfg.TEACHERS:
        owner={"OFFLINE":revision.ROOT,"DirectKD":retry.ROOT}.get(stage,tmp_path)
        assert inputs.folder(tmp_path,"DirectW",stage,current)==owner/"fits"/cfg.task("DirectW",stage)
        assert inputs.folder(tmp_path,"DirectW",stage,spec("directwmini"))==tmp_path/"fits"/cfg.task("DirectW",stage)
    current["membership"]["quotas"]["train"]=[1,2,3,4,5,6]
    with pytest.raises(ValueError,match="registration"):
        retry.original(current)


@pytest.mark.parametrize("kind",["hlt","half"])
def test_reject_changed_or_reordered_shards(kind,monkeypatch):
    rows=[dict(index=i,payload=dict(name=f"{kind}_{i:03d}.npz",sha256=str(i))) for i in range(56)]
    monkeypatch.setattr(retry,"original",lambda _:None)
    monkeypatch.setattr(views,"read",lambda *args:dict(rows=rows,content_hash=retry.VIEWS[kind]))
    retry.check_rebuild(spec(),kind,rows)
    for stale in (rows[:-1],rows[::-1],[dict(rows[0],payload={}),*rows[1:]]):
        with pytest.raises(ValueError,match="shards"):
            retry.check_rebuild(spec(),kind,stale)


def test_bounded_scratch_fallback(tmp_path,monkeypatch):
    gib=2**30
    shm=Path("/dev/shm")
    free={tmp_path:7*gib,shm:100*gib}
    monkeypatch.setattr(retry.tempfile,"gettempdir",lambda:str(tmp_path))
    monkeypatch.setattr(retry.os,"access",lambda *a:True)
    monkeypatch.setattr(Path,"is_dir",lambda self:True)
    monkeypatch.setattr(retry.shutil,"disk_usage",lambda p:SimpleNamespace(free=free[p]))
    assert retry.scratch_directory(5*gib)==tmp_path
    free[tmp_path]-=1
    assert retry.scratch_directory(5*gib)==shm
    with pytest.raises(OSError,match="local bytes"):
        retry.scratch_directory(11*gib)
    free[shm]=6*gib
    with pytest.raises(OSError,match="local bytes"):
        retry.scratch_directory(5*gib)


def test_require_failed_parent_and_cancelled_children(monkeypatch):
    monkeypatch.setattr(retry,"check_registration",lambda _:None)
    rows=[]
    for t,j in retry.JOBS.items():
        state="COMPLETED|0:0" if int(j)<371375 or j=="371376" else "FAILED|1:0" if j=="371375" else "CANCELLED|0:0"
        rows.append(f"{j}|jcW_{t}|{state}|rlyang|gpu2601")
    monkeypatch.setattr(ctl,"command",lambda *args:"\n".join(rows))
    retry.check_history(spec())
    rows[-1]=rows[-1].replace("CANCELLED","RUNNING")
    with pytest.raises(ValueError,match="371404"):
        retry.check_history(spec())
    rows[4]=rows[4].replace("FAILED","COMPLETED")
    with pytest.raises(ValueError,match="371375"):
        retry.check_history(spec())


def test_receipt_and_resource_limits(tmp_path,monkeypatch):
    current=spec()
    monkeypatch.setattr(c,"job_for",lambda *args:"123")
    c.publish(tmp_path/"reused.json","REUSE",dict(spec=current["content_hash"],reused=retry.ANCHORS),
              job="123")
    retry.check_receipt(tmp_path,current)
    current["content_hash"]="stale"
    with pytest.raises(ValueError,match="receipt"):
        retry.check_receipt(tmp_path,current)
    rows={cfg.task("DirectW",s):dict(card="1080",stage=s,peak=1,total=2,train=2.,validation=1.,
                                    export=0.,tokens=1,epochs=2) for s in cfg.TEACHERS}
    ctl.resources(dict(resources=rows),7*2**30,"directwmini")
    rows["DirectW_CONCAT"]["train"]=100.
    with pytest.raises(ValueError,match="wall time"):
        ctl.resources(dict(resources=rows),7*2**30,"directwmini")
